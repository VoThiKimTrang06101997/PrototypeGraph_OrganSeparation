"""Trainable VQGAN, frozen Hugging Face vision/VLM adapters, conditional latent diffusion.
All modules take calibrated projections or training-only targets; no CT at inference.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

BACKBONES={'rad-dino':'microsoft/rad-dino','dinov3':'facebook/dinov3-vits16-pretrain-lvd1689m'}
CLIP_ID='openai/clip-vit-base-patch32'
PROMPTS=['an X-ray projection of the heart','an X-ray projection of the lungs','an X-ray projection of the liver','an X-ray projection of remaining anatomy including bones and soft tissue']

def display(y):
    # Fixed monotonic transfer, not independently normalized per image.
    return -torch.expm1(-y.float().clamp_min(0))

class FrozenVision(nn.Module):
    def __init__(self,kind,c,revision=None):
        super().__init__()
        from transformers import AutoModel,AutoImageProcessor
        mid=BACKBONES[kind]; self.model=AutoModel.from_pretrained(mid,revision=revision).eval().requires_grad_(False)
        self.resolved_revision=getattr(self.model.config,'_commit_hash',None)
        proc=AutoImageProcessor.from_pretrained(mid,revision=self.resolved_revision or revision)
        self.register_buffer('mean',torch.tensor(proc.image_mean).view(1,3,1,1)); self.register_buffer('std',torch.tensor(proc.image_std).view(1,3,1,1))
        patch=self.model.config.patch_size; self.patch=patch if isinstance(patch,int) else patch[0]
        # Whole-frame resize rather than center crop, preserving detector correspondence.
        size=getattr(proc,'crop_size',None) or proc.size
        n=size.get('height',size.get('shortest_edge',224)) if isinstance(size,dict) else int(size)
        self.side=max(self.patch,int(n)//self.patch*self.patch)
        self.proj=nn.Conv2d(self.model.config.hidden_size,c,1)
    def forward(self,y,size):
        x=F.interpolate(display(y).repeat(1,3,1,1),size=(self.side,self.side),mode='bilinear',align_corners=False)
        self.model.eval()
        with torch.no_grad():
            z=self.model(pixel_values=((x-self.mean)/self.std).to(next(self.model.parameters()).dtype)).last_hidden_state
            h=self.side//self.patch; z=z[:,-h*h:].transpose(1,2).reshape(len(y),-1,h,h).float()
        return F.interpolate(self.proj(z),size=size,mode='bilinear',align_corners=False)

class CLIPGuidance(nn.Module):
    """Frozen CLIP image/text scores + learnable text-to-organ projection. No report generation."""
    def __init__(self,c,revision=None):
        super().__init__()
        from transformers import CLIPModel,CLIPProcessor
        self.model=CLIPModel.from_pretrained(CLIP_ID,revision=revision).eval().requires_grad_(False)
        self.resolved_revision=getattr(self.model.config,'_commit_hash',None)
        proc=CLIPProcessor.from_pretrained(CLIP_ID,revision=self.resolved_revision or revision)
        ip=proc.image_processor; self.side=int(self.model.config.vision_config.image_size)
        self.register_buffer('mean',torch.tensor(ip.image_mean).view(1,3,1,1)); self.register_buffer('std',torch.tensor(ip.image_std).view(1,3,1,1))
        with torch.no_grad():
            tokens=proc.tokenizer(PROMPTS,padding=True,return_tensors='pt'); text=self.model.text_projection(self.model.text_model(**tokens).pooler_output)
        self.register_buffer('text',F.normalize(text.float(),dim=-1)); self.adapter=nn.Linear(text.shape[-1],c)
        self.strength=nn.Parameter(torch.tensor(.1))
    def forward(self,y,spatial=False):
        self.model.eval(); x=F.interpolate(display(y).repeat(1,3,1,1),size=(self.side,self.side),mode='bilinear',align_corners=False)
        with torch.no_grad():
            result=self.model.vision_model(pixel_values=((x-self.mean)/self.std).to(next(self.model.parameters()).dtype)); im=self.model.visual_projection(result.pooler_output)
            sim=F.normalize(im.float(),dim=-1)@self.text.T
            if spatial:
                tokens=result.last_hidden_state[:,1:]; n=int(tokens.shape[1]**.5); tokens=self.model.visual_projection(self.model.vision_model.post_layernorm(tokens)); logits=(F.normalize(tokens.float(),dim=-1)@self.text.T).transpose(1,2).reshape(len(y),4,n,n); sim=F.interpolate(logits,size=y.shape[-2:],mode='bilinear',align_corners=False)
        if spatial:return self.strength*torch.sigmoid(4*sim)[:,:,None]*self.adapter(self.text)[None,:,:,None,None]
        # Similarity is a weak semantic gate, NOT calibrated probability of organ presence.
        return self.strength*torch.sigmoid(4*sim)[:,:,None,None,None]*self.adapter(self.text)[None,:,:,None,None]

class VQGAN(nn.Module):
    """Shared 1-channel autoencoder for display projections and source fractions.
    Train with pixel reconstruction, codebook + commitment, perceptual and adversarial losses.
    """
    def __init__(self,c=16,n_codes=256):
        super().__init__(); self.c=c
        self.encoder=nn.Sequential(nn.Conv2d(1,c,4,2,1),nn.GroupNorm(4,c),nn.SiLU(),nn.Conv2d(c,c*2,4,2,1),nn.GroupNorm(4,c*2),nn.SiLU(),nn.Conv2d(c*2,c,3,padding=1))
        self.codebook=nn.Embedding(n_codes,c); nn.init.uniform_(self.codebook.weight,-1/n_codes,1/n_codes)
        self.decoder=nn.Sequential(nn.Conv2d(c,c*2,3,padding=1),nn.GroupNorm(4,c*2),nn.SiLU(),nn.ConvTranspose2d(c*2,c,4,2,1),nn.GroupNorm(4,c),nn.SiLU(),nn.ConvTranspose2d(c,1,4,2,1),nn.Sigmoid())
    def encode(self,x):
        # Pad to multiple of 4 so odd-sized inputs retain original spatial dimensions.
        h,w=x.shape[-2:]; return self.encoder(F.pad(x,(0,(-w)%4,0,(-h)%4),mode='replicate'))
    def quantize(self,z):
        b,c,h,w=z.shape; v=z.permute(0,2,3,1).reshape(-1,c); e=self.codebook.weight
        ids=(v.float().square().sum(1,keepdim=True)-2*v.float()@e.float().T+e.float().square().sum(1)).argmin(1)
        q=e[ids].reshape(b,h,w,c).permute(0,3,1,2); loss=F.mse_loss(q,z.detach())+.25*F.mse_loss(z,q.detach())
        return z+(q-z).detach(),loss,ids
    def decode(self,z,size):return self.decoder(z)[...,:size[0],:size[1]]
    def forward(self,x):
        z=self.encode(x); q,loss,ids=self.quantize(z); return self.decode(q,x.shape[-2:]),z,q,loss,ids

class PatchDiscriminator(nn.Module):
    def __init__(self,c=32):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,c,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(c,c*2,4,2,1),nn.GroupNorm(4,c*2),nn.LeakyReLU(.2),nn.Conv2d(c*2,c*4,3,1,1),nn.GroupNorm(4,c*4),nn.LeakyReLU(.2),nn.Conv2d(c*4,1,3,1,1))
    def forward(self,x):return self.net(x)

class Perceptual(nn.Module):
    def __init__(self,mode='lpips'):
        super().__init__(); self.mode=mode
        if mode=='lpips':
            import lpips
            self.net=lpips.LPIPS(net='vgg').eval().requires_grad_(False)
    def forward(self,a,b):
        if self.mode=='lpips':
            self.net.eval()
            if min(a.shape[-2:])<32:
                a=F.interpolate(a,size=(32,32),mode='bilinear',align_corners=False); b=F.interpolate(b,size=(32,32),mode='bilinear',align_corners=False)
            return self.net(a.repeat(1,3,1,1)*2-1,b.repeat(1,3,1,1)*2-1).mean()
        # Lightweight offline test only; not pretrained perceptual features.
        return sum(F.l1_loss(F.avg_pool2d(a,s),F.avg_pool2d(b,s)) for s in [1,2,4])/3

class LatentDenoiser(nn.Module):
    """Conditional DDPM on the frozen VQGAN's continuous organ latents (4*C)."""
    def __init__(self,c=16,width=64,steps=100):
        super().__init__(); self.c=c; self.steps=steps
        self.time=nn.Sequential(nn.Linear(1,width),nn.SiLU(),nn.Linear(width,width))
        self.inp=nn.Conv2d(8*c,width,3,padding=1); self.body=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1)); self.out=nn.Conv2d(width,4*c,3,padding=1)
        t=torch.linspace(0,1,steps+1); ac=torch.cos((t+.008)/1.008*math.pi/2).square(); beta=(1-ac[1:]/ac[:-1]).clamp(.0001,.999); self.register_buffer('beta',beta); self.register_buffer('abar',(1-beta).cumprod(0))
    def forward(self,z,cond,t):
        f=self.inp(torch.cat([z,cond],1))+self.time(t.float()[:,None]/max(1,self.steps-1))[:,:,None,None]; return self.out(f+self.body(f))
    def loss(self,z,cond):
        t=torch.randint(self.steps,(len(z),),device=z.device); a=self.abar[t,None,None,None]; noise=torch.randn_like(z); return F.mse_loss(self(a.sqrt()*z+(1-a).sqrt()*noise,cond,t),noise)
    @torch.no_grad()
    def sample(self,cond):
        z=torch.randn_like(cond)
        for i in reversed(range(self.steps)):
            t=torch.full((len(z),),i,device=z.device,dtype=torch.long); beta=self.beta[i]; a=1-beta; ab=self.abar[i]; eps=self(z,cond,t); mean=(z-beta*eps/(1-ab).sqrt())/a.sqrt()
            if i:mean=mean+(beta*(1-self.abar[i-1])/(1-ab)).sqrt()*torch.randn_like(z)
            z=mean
        return z

@torch.no_grad()
def source_latents(codec,frac):
    b,k,h,w=frac.shape; z=codec.encode(frac.reshape(b*k,1,h,w)); return z.reshape(b,k*codec.c,*z.shape[-2:])

@torch.no_grad()
def decode_sources(codec,z,y):
    b,_,h,w=z.shape; q,_,_=codec.quantize(z.reshape(b*4,codec.c,h,w)); x=codec.decode(q,y.shape[-2:]).reshape(b,4,*y.shape[-2:]).clamp_min(0)
    # The final measurement projection prevents a generative model inventing total attenuation.
    return x.clamp_min(1e-8).log().softmax(1)*y.clamp_min(0)
