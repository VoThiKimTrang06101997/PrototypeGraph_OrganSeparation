import torch
from .extensions import VQGAN, FrozenVision, CLIPGuidance, display
from .research import PrototypeBank, OrganGraph, FrequencyBank, MaskedFeatureKD
from torch import nn
import torch.nn.functional as F


def block(dim,a,b):
    Conv=nn.Conv3d if dim==3 else nn.Conv2d
    return nn.Sequential(Conv(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),Conv(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class Teacher3D(nn.Module):
    """Spatial supervised 3D CT encoder. Train on existing organ masks only."""
    def __init__(self,c=16,organ_adapters=False):
        super().__init__(); self.organ_adapters=organ_adapters; self.enc=block(3,1,c); self.deep=block(3,c,c*2); self.fuse=block(3,c*3,c); self.head=nn.Conv3d(c,4,1)
        if organ_adapters:
            self.organ_projections=nn.ModuleList([nn.Conv3d(c,c,1,bias=False) for _ in range(4)]); self.organ_heads=nn.ModuleList([nn.Conv3d(c,1,1) for _ in range(4)])
            for w in self.organ_projections:nn.init.eye_(w.weight[:,:,0,0,0])
    def organ_logits(self,f):
        if not self.organ_adapters:raise ValueError('Teacher has no source-specific adapters')
        return torch.cat([head(w(f)) for w,head in zip(self.organ_projections,self.organ_heads)],1)
    def forward(self,x):
        a=self.enc(x); b=self.deep(F.avg_pool3d(a,2,ceil_mode=True)); f=self.fuse(torch.cat([a,F.interpolate(b,size=a.shape[-3:],mode='trilinear',align_corners=False)],1)); return self.head(f),f


class Student2D(nn.Module):
    """Same trainable capacity across KD modes. Optional advanced blocks are ablated."""
    def __init__(self,c=16,prototypes=4,advanced=False,exact=True,vq=False,backbone="cnn",vqgan=False,vlm=False,backbone_revision=None,vlm_revision=None,implementation="legacy",filter_mode="F3",graph_enabled=True,random_edges=False,quantized=True,presence_enabled=True,prompt=False,multiview=False):
        super().__init__(); self.c=c; self.advanced=advanced; self.exact=exact; self.vq=vq; self.use_vqgan=vqgan; self.use_vlm=vlm; self.implementation=implementation; self.filter_mode=filter_mode; self.graph_enabled=graph_enabled; self.random_edges=random_edges; self.quantized=quantized; self.presence_enabled=presence_enabled; self.use_prompt=prompt; self.multiview=multiview
        if vq and vqgan: raise ValueError("Select either pilot VQ or full VQGAN")
        self.vision=FrozenVision(backbone,c,backbone_revision) if backbone not in ("cnn","convnext") else None
        self.convnext=None
        if backbone=="convnext":
            from .research import ConvNeXtFeatures
            self.convnext=ConvNeXtFeatures(c); self.convnext_proj=nn.Conv2d(4*c,c,1)
        self.vlm=CLIPGuidance(c,vlm_revision) if vlm else None
        if vqgan:
            self.codec=VQGAN(c); self.codec_fusion=nn.Conv2d(3*c,c,1)
            if implementation=="v2":
                self.fusion_gate=nn.Conv2d(3*c,c,1); self.vq_adapt=nn.ModuleList([nn.Conv2d(c,c,1) for _ in range(4)])
        self.enc=block(2,1,c); self.down=block(2,c,c*2); self.deep=block(2,c*2,c*4); self.up1=block(2,c*6,c*2); self.up2=block(2,c*3,c)
        self.org=nn.Conv2d(c,4*c,1); self.out=nn.Conv2d(c,1,1); self.pres=nn.Conv2d(c,1,1); self.sigma=nn.Conv2d(c,1,1)
        if implementation=="v2":
            self.teacher_adapters=nn.ModuleList([nn.Conv2d(c,c,1,bias=False) for _ in range(4)])
            for a in self.teacher_adapters: nn.init.eye_(a.weight[:,:,0,0])
            self.mgd=MaskedFeatureKD(c)
            self.image_presence=nn.Linear(c,1)
            if advanced:
                self.bank=PrototypeBank(c,prototypes); self.teacher_bank=PrototypeBank(c,prototypes)
                self.relation_graph=OrganGraph(c); self.freq=FrequencyBank(c,filter_mode)
                self.coord_h2=nn.Conv2d(c,c,1); self.coord_w2=nn.Conv2d(c,c,1)
                self.query=nn.Linear(2*c,c)
            if prompt: self.prompt_encoder=nn.Sequential(nn.Conv2d(4,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,4*c,1))
            if multiview: self.volume_head=nn.Sequential(nn.Linear(c+2,128),nn.SiLU(),nn.Linear(128,4*8**3))
        if advanced and implementation=="legacy":
            self.proto=nn.Parameter(torch.randn(4,prototypes,c)*.1)
            self.graph=nn.Linear(c,c); self.band=nn.Conv2d(4,4*c,1,groups=4); self.gate=nn.Linear(c*2,4); self.spatial=nn.Conv2d(c,4,1)
            self.coord_h=nn.Conv2d(c,c,1); self.coord_w=nn.Conv2d(c,c,1)
        if vq:
            self.codebook=nn.Parameter(torch.randn(64,c)*.1); self.vq_fuse=nn.Conv2d(c*2,c,1)

    def forward(self,y,prompts=None,known_absent=None):
        # fixed scaling across cases; decoder always uses original attenuation.
        x=torch.log1p(y.clamp_min(0)); a=self.enc(x); b=self.down(F.avg_pool2d(a,2,ceil_mode=True)); d=self.deep(F.avg_pool2d(b,2,ceil_mode=True)); b2=self.up1(torch.cat([b,F.interpolate(d,size=b.shape[-2:],mode='bilinear',align_corners=False)],1)); f=self.up2(torch.cat([a,F.interpolate(b2,size=a.shape[-2:],mode='bilinear',align_corners=False)],1)); B,C,H,W=f.shape
        vqloss=f.new_zeros(())
        if self.vision is not None: f=f+self.vision(y,(H,W))
        if self.convnext is not None:
            cc=self.convnext(F.interpolate(x,size=(max(H,16),max(W,16)),mode="bilinear",align_corners=False)); f=f+F.interpolate(self.convnext_proj(cc),size=(H,W),mode="bilinear",align_corners=False)
        if self.use_vqgan:
            _,z,q,vqloss,_=self.codec(display(y))
            z=F.interpolate(z,size=(H,W),mode='bilinear',align_corners=False); q=F.interpolate(q,size=(H,W),mode='bilinear',align_corners=False)
            if self.implementation=='v2':
                if not self.quantized:q=z
                cat=torch.cat([f,z,q],1); gate_vq=self.fusion_gate(cat).sigmoid(); f=gate_vq*f+(1-gate_vq)*self.codec_fusion(cat)
            else:f=self.codec_fusion(torch.cat([f,z,q],1))
        if self.vq:
            # VQ latent pilot, not full adversarial/perceptual VQGAN training.
            z=f.permute(0,2,3,1).reshape(-1,C); emb=self.codebook
            idx=(z.square().sum(1,keepdim=True)-2*z@emb.T+emb.square().sum(1)).argmin(1)
            q=emb[idx]; vqloss=F.mse_loss(q,z.detach())+.25*F.mse_loss(z,q.detach()); qst=(z+(q-z).detach()).reshape(B,H,W,C).permute(0,3,1,2); f=self.vq_fuse(torch.cat([f,qst],1))
        g=self.org(f).reshape(B,4,C,H,W);
        if self.vlm is not None: g=g+self.vlm(y,spatial=self.implementation=="v2")
        if self.use_vqgan and self.implementation=='v2':g=g+torch.stack([a(q) for a in self.vq_adapt],1)
        if self.use_prompt:
            if prompts is None:
                # At inference use only a detector-image-predicted soft region prompt.
                prompts=self.pres(g.flatten(0,1)).reshape(B,4,H,W).sigmoid()
            if prompts.shape!=(B,4,H,W):raise ValueError('Expected detector prompts [B,4,H,W]')
            g=g+self.prompt_encoder(prompts).reshape_as(g)
        unfiltered=g; gate=None; filtered=None; extra={}; score=None
        if self.advanced and self.implementation=='v2':
            p=self.bank.centers.detach().clone(); summary=p.mean(1); proto_scores=torch.einsum('bkchw,kmc->bkmhw',F.normalize(g,dim=2),p)
            soft=proto_scores.mul(8).softmax(2); pmap=torch.einsum('bkmhw,kmc->bkchw',soft,p)
            context,extra=self.relation_graph(g,summary,self.random_edges)
            if not self.graph_enabled:context=torch.zeros_like(context)
            filtered,gate=self.freq(x,f,summary,context); g=g+pmap+filtered+context[:,:,:,None,None]
            flat=g.flatten(0,1); g=(flat*(1+self.coord_h2(flat.mean(3,keepdim=True)).sigmoid()*self.coord_w2(flat.mean(2,keepdim=True)).sigmoid())).reshape_as(g)
            query=self.query(torch.cat([summary[None].expand(B,-1,-1),context],-1)); score=torch.einsum('bkc,bkchw->bkhw',F.normalize(query,dim=-1),F.normalize(g,dim=2))+.2*proto_scores.logsumexp(2)
            extra['assignments']=soft
        if self.advanced and self.implementation=='legacy':
            # Organ prototypes form graph nodes. Self-attention yields projected context.
            p=self.proto.mean(1); relation=(F.normalize(p,dim=-1)@F.normalize(p,dim=-1).T).softmax(-1); context=self.graph(relation@p)
            # Haar decomposition (LL,LH,HL,HH); one-level fixed filter bank.
            h=F.pad(x,(0,W%2,0,H%2),mode='replicate'); a0=h[:,:,0::2,0::2]; b0=h[:,:,0::2,1::2]; c0=h[:,:,1::2,0::2]; d0=h[:,:,1::2,1::2]
            bands=torch.cat([a0+b0+c0+d0,a0-b0+c0-d0,a0+b0-c0-d0,a0-b0-c0+d0],1)/2
            bands=bands/(bands.square().mean((2,3),keepdim=True)+1e-6).sqrt()
            bf=F.interpolate(self.band(bands),size=(H,W),mode='bilinear',align_corners=False).reshape(B,4,C,H,W)
            base=self.gate(torch.cat([p.detach(),context],-1))[None,:,:,None,None]
            gate=(base+self.spatial(f)[:,None]).softmax(2)
            gf=torch.einsum('bkqhw,bqchw->bkchw',gate,bf)
            filtered=gf
            g=g+gf+context[None,:,:,None,None]; flat=g.reshape(B*4,C,H,W)
            g=(flat*(1+torch.sigmoid(self.coord_h(flat.mean(3,keepdim=True)))*torch.sigmoid(self.coord_w(flat.mean(2,keepdim=True))))).reshape(B,4,C,H,W)
        q=g.reshape(B*4,C,H,W)
        pres=self.pres(q).reshape(B,4,H,W); logits=self.out(q).reshape(B,4,H,W)
        # Residual is always available; presence is soft gating, not a guarantee of zero.
        if score is not None:logits=logits+score
        if self.implementation=='v2':
            image_presence=self.image_presence(g.mean((-1,-2))).squeeze(-1); extra['image_presence']=image_presence
        if self.presence_enabled:logits=logits+torch.cat([F.logsigmoid(pres[:,:3]),torch.zeros_like(pres[:,3:])],1)
        if known_absent is not None:
            if known_absent.shape!=(B,3):raise ValueError('known_absent must be [B,3] verified absence only')
            logits=torch.cat([logits[:,:3].masked_fill(known_absent[:,:,None,None].bool(),-torch.inf),logits[:,3:]],1)
        frac=logits.softmax(1); pred=frac*y.clamp_min(0) if self.exact else F.softplus(logits)
        sig=F.softplus(self.sigma(q).reshape(B,4,H,W))+.001
        return {'layers':pred,'frac':frac,'support':pres,'sigma':sig,'features':g,'unfiltered':unfiltered,'vq':vqloss,'gates':gate,'filtered':filtered,**extra}

    def latent_volume(self,o,angles):
        if not self.multiview:raise RuntimeError('Enable multiview')
        a=angles.to(o['features'].dtype)*torch.pi/180; pooled=o['features'].mean((1,3,4)); return F.softplus(self.volume_head(torch.cat([pooled,a.sin()[:,None],a.cos()[:,None]],1))).reshape(-1,4,8,8,8)*.02
