"""Train-only prototype statistics, patient/view-conditioned graph and geometric objectives.
All inference graph features are derived from the mixed image, never from CT masks.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def descriptors(features, support, limit=256):
    """Verified organ-conditioned rays; different organs can share a detector pixel."""
    return [v[torch.randperm(len(v),device=v.device)[:limit]] if len(v) else v
            for k in range(4) for v in [features[:,k].permute(0,2,3,1)[support[:,k]]]]

class PrototypeBank(nn.Module):
    def __init__(self,c,m,momentum=.95):
        super().__init__(); self.m=m; self.momentum=momentum
        self.register_buffer('centers',F.normalize(torch.randn(4,m,c),dim=-1))
        self.register_buffer('ready',torch.zeros(4,dtype=torch.bool))
        self.register_buffer('occupancy',torch.zeros(4,m))
        self.register_buffer('idle',torch.zeros(4,m,dtype=torch.long))
    @torch.no_grad()
    def update(self,features,support):
        for k,x in enumerate(descriptors(features.detach(),support,1024)):
            if not len(x):continue
            x=F.normalize(x,dim=-1)
            if not self.ready[k]:
                if len(x)<self.m:continue
                # Spherical k-means, initialized from verified training rays only.
                p=x[torch.randperm(len(x),device=x.device)[:self.m]].clone()
                for _ in range(8):
                    ids=(x@p.T).argmax(1)
                    for j in range(self.m):
                        p[j]=F.normalize(x[ids==j].mean(0),dim=0) if (ids==j).any() else x[(x@p.T).amax(1).argmin()]
                self.centers[k].copy_(p); self.ready[k]=True
            p=self.centers[k]; sim=x@p.T; ids=sim.argmax(1); counts=torch.bincount(ids,minlength=self.m); q=(sim/.12).softmax(-1)
            self.occupancy[k].mul_(self.momentum).add_(counts/counts.sum().clamp_min(1),alpha=1-self.momentum)
            for j in range(self.m):
                if counts[j]:
                    center=F.normalize((x*q[:,j:j+1]).sum(0)/q[:,j].sum().clamp_min(1e-6),dim=0); p[j].copy_(F.normalize(self.momentum*p[j]+(1-self.momentum)*center,dim=0)); self.idle[k,j]=0
                else:
                    self.idle[k,j]+=1
                    if self.idle[k,j]>=30:
                        p[j].copy_(x[(x@p.T).amax(1).argmin()]); self.idle[k,j]=0


def multi_positive(anchor, positives, negatives, tau=.12, hard=32):
    """All supplied positives remain in denominator; hard negatives chosen by similarity."""
    a=F.normalize(anchor,dim=-1); p=F.normalize(positives,dim=-1)
    ps=torch.einsum('nc,nmc->nm',a,p)/tau
    ns=(a@F.normalize(negatives,dim=-1).T)/tau
    if ns.shape[1]:ns=ns.topk(min(hard,ns.shape[1]),dim=1).values
    return (torch.logsumexp(torch.cat([ps,ns],dim=1),dim=1)-ps.mean(1)).mean()


def enhanced_prototype_loss(bank,features,support,contrast=True):
    xs=descriptors(features,support); vals=[]; compact=[]; bal=[]; div=[]; ctr=[]
    p=bank.centers.detach().clone()
    for k,v in enumerate(xs):
        if not len(v):continue
        x=F.normalize(v,dim=-1); scores=torch.einsum('nc,kmc->nkm',x,p)/.12
        q=scores[:,k].softmax(-1); vals.append((scores.flatten(1).logsumexp(1)-scores[:,k].logsumexp(1)).mean())
        compact.append((q*(1-x@p[k].T)).sum(-1).mean())
        occupancy=q.mean(0); bal.append((occupancy*(occupancy.clamp_min(1e-8).log()+math.log(bank.m))).sum())
        cent=F.normalize(q.T@x,dim=-1); cos=cent@cent.T; mask=~torch.eye(bank.m,dtype=torch.bool,device=x.device)
        if mask.any():div.append(F.relu(cos[mask]-.8).square().mean())
        neg=[z for j,z in enumerate(xs) if j!=k and len(z)]
        if contrast and neg and len(x)>1:
            # Same verified organ family, not an assumed same 3D voxel. Use two distinct
            # family positives, preferentially from same detached subtype assignment.
            sim=x@x.detach().T; sim.fill_diagonal_(-float('inf')); pos=sim.topk(min(2,len(x)-1),dim=1).indices
            ctr.append(multi_positive(x,x.detach()[pos],torch.cat(neg).detach()))
    def avg(v):return torch.stack(v).mean() if v else features.new_zeros(())
    logs={'protonce':avg(vals),'compact':avg(compact),'balance':avg(bal),'diversity':avg(div),'multipos':avg(ctr)}
    return logs['protonce']+.25*logs['compact']+.05*logs['balance']+.05*logs['diversity']+.25*logs['multipos'],logs


class OrganGraph(nn.Module):
    def __init__(self,c):
        super().__init__(); self.support=nn.Conv2d(c,1,1); self.depth=nn.Conv2d(c,1,1)
        self.node=nn.Linear(2*c+4,c); self.edge=nn.Sequential(nn.Linear(2*c+6,c),nn.SiLU(),nn.Linear(c,1)); self.message=nn.Linear(c+6,c); self.update=nn.Sequential(nn.Linear(2*c,c),nn.SiLU(),nn.Linear(c,c)); self.adjacency=nn.Sequential(nn.Linear(2*c+6,c),nn.SiLU(),nn.Linear(c,1))
    def forward(self,g,proto,random_edges=False):
        b,k,c,h,w=g.shape; flat=g.flatten(0,1); support=self.support(flat).reshape(b,k,h,w).sigmoid(); depth=self.depth(flat).reshape(b,k,h,w).tanh()
        area=support.sum((-1,-2)).clamp_min(1e-6); pooled=(g*support[:,:,None]).sum((-1,-2))/area[:,:,None]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=g.device,dtype=g.dtype),torch.linspace(-1,1,w,device=g.device,dtype=g.dtype),indexing='ij')
        cx=(support*xx).sum((-1,-2))/area; cy=(support*yy).sum((-1,-2))/area; dz=(support*depth).sum((-1,-2))/area
        stats=torch.stack([cx,cy,dz,area/(h*w)],-1); node=self.node(torch.cat([pooled,proto[None].expand(b,-1,-1),stats],-1))
        inter=torch.einsum('bkhw,bjhw->bkj',support,support); union=area[:,:,None]+area[:,None,:]-inter; iou=inter/union.clamp_min(1e-6)
        delta=stats[:,:,None,:3]-stats[:,None,:,:3]
        edge=torch.cat([node[:,:,None].expand(-1,-1,k,-1),node[:,None].expand(-1,k,-1,-1),iou[...,None],delta,stats[:,:,None,3:].expand(-1,-1,k,-1),stats[:,None,:,3:].expand(-1,k,-1,-1)],-1)
        weights=self.edge(edge).squeeze(-1).softmax(-1)
        if random_edges:weights=weights.roll(1,dims=-1)
        messages=self.message(torch.cat([node[:,None].expand(-1,k,-1,-1),edge[...,-6:]],-1)); ctx=node+self.update(torch.cat([node,(weights[...,None]*messages).sum(2)],-1))
        return ctx,{'graph_weights':weights,'graph_support':support,'graph_depth':depth,'graph_adjacency':self.adjacency(edge).squeeze(-1)}


class FrequencyBank(nn.Module):
    def __init__(self,c,mode):
        super().__init__(); self.mode=mode; self.project=nn.Conv2d(4,4*c,1,groups=4); self.learn=nn.Conv2d(1,16,3,stride=2,padding=1,bias=False); self.kernel_gate=nn.Linear(c,4)
        haar=torch.tensor([[[1.,1.],[1.,1.]],[[1.,-1.],[1.,-1.]],[[1.,1.],[-1.,-1.]],[[1.,-1.],[-1.,1.]]])[:,None]/2
        self.register_buffer('haar',haar); self.shared=nn.Conv2d(c,4,1); self.spatial=nn.Conv2d(c,4,1); self.conditional=nn.Linear(c*2,4); self.gamma=nn.Parameter(torch.full((4,),.1))
    def forward(self,x,f,proto,context):
        b,c,h,w=f.shape; pad=F.pad(x,(0,w%2,0,h%2),mode='replicate')
        if self.mode=='F2':
            kernels=self.learn(pad).reshape(b,4,4,pad.shape[-2]//2,pad.shape[-1]//2); mixture=self.kernel_gate(f.mean((-1,-2))).softmax(-1); bands=torch.einsum('bn,bnqhw->bqhw',mixture,kernels)
        else:bands=F.conv2d(pad,self.haar,stride=2)
        bands=bands/(bands.square().mean((-1,-2),keepdim=True)+1e-6).sqrt(); bf=F.interpolate(self.project(bands),size=(h,w),mode='bilinear',align_corners=False).reshape(b,4,c,h,w)
        if self.mode=='F0':return f.new_zeros(b,4,c,h,w),None
        if self.mode=='F1':gate=f.new_full((b,4,4,h,w),.25)
        elif self.mode=='F2':gate=self.shared(f).softmax(1)[:,None].expand(-1,4,-1,-1,-1)
        else:gate=(self.conditional(torch.cat([proto[None].expand(b,-1,-1),context],-1))[:,:,:,None,None]+self.spatial(f)[:,None]).softmax(2)
        return torch.einsum('bkqhw,bqchw->bkchw',gate,bf)*self.gamma[None,:,None,None,None],gate


def affine_grid_for(x,kind):
    b=x.shape[0]; theta=x.new_zeros(b,2,3); theta[:,0,0]=1; theta[:,1,1]=1
    if kind=='flip':theta[:,0,0]=-1
    elif kind=='rotate':
        a=(torch.rand(b,device=x.device)*2-1)*math.pi/12; theta[:,0,0]=a.cos(); theta[:,0,1]=-a.sin(); theta[:,1,0]=a.sin(); theta[:,1,1]=a.cos()
    elif kind=='scale':
        s=.85+.3*torch.rand(b,device=x.device); theta[:,0,0]=s; theta[:,1,1]=s
    elif kind=='translate':theta[:,:,2]=torch.rand(b,2,device=x.device)*.3-.15
    else:raise ValueError(kind)
    grid=F.affine_grid(theta,x.shape,align_corners=False); valid=F.grid_sample(torch.ones_like(x),grid,align_corners=False)>0.999
    return grid,valid


def equivariance_loss(net,x,out,kind):
    grid,valid=affine_grid_for(x,kind); warp=lambda a:F.grid_sample(a,grid,align_corners=False)
    pred=net(warp(x)); target=warp(out['layers'].detach()); err=((pred['layers']-target).abs()*valid).sum()/(valid.sum()*4).clamp_min(1)
    # Independent feature-coordinate action on the same valid detector-plane transform.
    f=out['features']; b,k,c,h,w=f.shape; warped=warp(f.detach().reshape(b,k*c,h,w)).reshape_as(f)
    feat=((F.normalize(pred['features'],dim=2)-F.normalize(warped,dim=2)).square()*valid[:,:,None]).sum()/(valid.sum()*k*c).clamp_min(1)
    if 'assignments' in out and 'assignments' in pred:
        m=out['assignments'].shape[2]; qa=warp(out['assignments'].detach().reshape(b,k*m,h,w)).reshape(b,k,m,h,w); sub=((qa-pred['assignments']).square()*valid[:,:,None]).sum()/(valid.sum()*k*m).clamp_min(1)
    else:sub=err.new_zeros(())
    return err+.05*feat+.05*sub,err


class MaskedFeatureKD(nn.Module):
    def __init__(self,c):super().__init__(); self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,f):
        b,k,c,h,w=f.shape; x=f.reshape(b*k,c,h,w); m=torch.rand(b*k,1,h,w,device=f.device)>.5; return self.net(x*m).reshape_as(f)

class ConvNeXtBlock(nn.Module):
    """ConvNeXt-style depthwise 7x7, channels-last LayerNorm, inverted MLP, layer scale."""
    def __init__(self,c):
        super().__init__(); self.dw=nn.Conv2d(c,c,7,padding=3,groups=c);self.norm=nn.LayerNorm(c);self.mlp=nn.Sequential(nn.Linear(c,4*c),nn.GELU(),nn.Linear(4*c,c));self.gamma=nn.Parameter(torch.ones(c)*1e-6)
    def forward(self,x):
        v=self.dw(x).permute(0,2,3,1);return x+(self.mlp(self.norm(v))*self.gamma).permute(0,3,1,2)
class ConvNeXtFeatures(nn.Module):
    """Compact randomly initialized ConvNeXt-style comparator (not pretrained Tiny)."""
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(1,2*c,4,4),ConvNeXtBlock(2*c),ConvNeXtBlock(2*c),nn.Conv2d(2*c,4*c,2,2),ConvNeXtBlock(4*c),ConvNeXtBlock(4*c))
    def forward(self,x):return self.net(x)
