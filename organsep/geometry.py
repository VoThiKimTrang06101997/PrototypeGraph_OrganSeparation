import math
import torch
import torch.nn.functional as F


def attenuation(hu, mu_water=0.02):
    """Idealized monochromatic linear attenuation, mm^-1; not scanner calibration."""
    return (1 + hu / 1000).clamp_min(0) * mu_water


def project(fields, spacing, angle=0., size=128, samples=192, geometry='cone', chunk=512, backend='torch'):
    """fields [C,Z,Y,X]; spacing [x,y,z] in mm. Return [C,H,W] ray integrals.
    Centered RAS coordinates; angle 0 integrates along +Y (posterior-to-anterior).
    All fields use identical midpoint samples and trilinear interpolation. This
    is a numerical quadrature renderer, not Siddon or clinical DRR simulation.
    """
    if fields.ndim != 4 or min(fields.shape[-3:]) < 2:
        raise ValueError('Expected [C,Z,Y,X] with spatial dimensions >=2')
    if geometry not in ('parallel', 'cone') or samples < 2 or size < 2 or chunk < 1:
        raise ValueError('Invalid renderer configuration')
    if backend not in ('torch','diffdrr'):raise ValueError('Unknown renderer backend')
    if backend=='diffdrr':
        from diffdrr.renderers import Siddon
        siddon=Siddon(voxel_shift=.5,mode='nearest')
    device, dtype = fields.device, fields.dtype
    z,y,x = fields.shape[-3:]
    lengths = torch.tensor([x*spacing[0],y*spacing[1],z*spacing[2]],device=device,dtype=dtype)
    radius = float(torch.linalg.vector_norm(lengths).item()/2)
    a = math.radians(angle)
    d = fields.new_tensor([math.sin(a),math.cos(a),0.])
    u = fields.new_tensor([math.cos(a),-math.sin(a),0.])
    v = fields.new_tensor([0.,0.,1.])
    half = radius * 1.03
    coords = (torch.arange(size,device=device,dtype=dtype)+.5)/size*2-1
    yy,xx = torch.meshgrid(-coords,coords,indexing='ij')
    offset = (xx.flatten()[:,None]*u+yy.flatten()[:,None]*v)*half
    if geometry == 'cone':
        # Source and detector centered symmetrically, magnification 2 at origin.
        distance = 4*radius
        origin = -distance*d
        det = distance*d + 2*offset
        direction = F.normalize(det-origin,dim=-1)
        origins = origin.expand_as(direction)
    else:
        origins = offset - 2*radius*d
        direction = d.expand_as(origins)
    # Exact box intersections; integrate inside the CT physical voxel bounds.
    lower, upper = -lengths/2, lengths/2
    eps = 1e-8
    t = (torch.arange(samples,device=device,dtype=dtype)+.5)/samples
    out=[]
    for i in range(0,len(origins),chunk):
        o, r = origins[i:i+chunk], direction[i:i+chunk]
        parallel = r.abs()<eps
        safe = torch.where(parallel,torch.ones_like(r),r)
        a0,b0=(lower-o)/safe,(upper-o)/safe
        lo,hi=torch.minimum(a0,b0),torch.maximum(a0,b0)
        lo=torch.where(parallel,torch.full_like(lo,-float('inf')),lo)
        hi=torch.where(parallel,torch.full_like(hi,float('inf')),hi)
        valid=~(parallel & ((o<lower)|(o>upper))).any(-1)
        near=lo.amax(-1).clamp_min(0); far=hi.amin(-1)
        width=torch.where(valid,(far-near).clamp_min(0),torch.zeros_like(near))
        near=torch.where(width>0,near,torch.zeros_like(near))
        if backend=='diffdrr':
            # Exact piecewise-constant Siddon integration using the same physical rays.
            # DiffDRR volume order is XYZ and coordinates are voxel-center indices.
            hit=width>0; results=fields.new_zeros(fields.shape[0],len(o)); sp=fields.new_tensor(spacing)
            if hit.any():
                start=o[hit]; end=start+r[hit]*(10*radius); sv=(start+lengths/2)/sp-.5; tv=(end+lengths/2)/sp-.5
                ray_mm=(end-start).norm(dim=-1)[None,None]; values=[]
                for field in fields:
                    v=siddon(field.permute(2,1,0).contiguous(),sv[None],tv[None],ray_mm,align_corners=False); values.append(v.reshape(-1))
                results[:,hit]=torch.stack(values)
            out.append(results); continue
        pos=o[:,None,:]+r[:,None,:]*(near[:,None]+width[:,None]*t)[...,None]
        grid=(2*pos/lengths)[None,None] # [1,1,R,S,3], align_corners=False
        val=F.grid_sample(fields[None],grid,mode='bilinear',padding_mode='border',align_corners=False)[0,:,0]
        out.append(val.mean(-1)*width[None])
    return torch.cat(out,dim=1).reshape(fields.shape[0],size,size)


def render_layers(mu, labels, spacing, **kwargs):
    masks=F.one_hot(labels.long(),4).movedim(-1,0).to(mu.dtype)
    layers=project(torch.cat([mu[None],masks*mu],0),spacing,**kwargs)
    mixed,source=layers[:1],layers[1:]
    err=(mixed-source.sum(0,keepdim=True)).abs().max().item()
    if err>1e-4+1e-5*mixed.max().item():
        raise RuntimeError(f'Conservation failed: {err}')
    return mixed,source,err


def ray_teacher(features, mu, labels, spacing, source, adapters=None, **kwargs):
    """Eq. (30–32): render attenuation-weighted features, normalize by Y_k.
    Return ray and global features, [K,C,H,W] and [K,C]. No student mask input.
    """
    ray=[]; glob=[]
    for k in range(4):
        w=mu*(labels==k)
        field=adapters[k](features[None])[0] if adapters is not None else features
        weighted=field*w[None]
        numerator=project(weighted,spacing,**kwargs)
        den=source[k:k+1]
        ray.append(torch.where(den>1e-6,numerator/den.clamp_min(1e-6),torch.zeros_like(numerator)))
        glob.append(weighted.sum((1,2,3))/w.sum().clamp_min(1e-6))
    return torch.stack(ray),torch.stack(glob)


def anatomy_targets(mu, labels, spacing, source, **kwargs):
    """Training-only CT projected depth along the nominal central ray and 3D contact.
    Depth is centered and normalized by CT radius, not a recovered 3D position.
    """
    z,y,x=labels.shape; device=mu.device; dtype=mu.dtype
    xx=(torch.arange(x,device=device,dtype=dtype)+.5-x/2)*spacing[0]; yy=(torch.arange(y,device=device,dtype=dtype)+.5-y/2)*spacing[1]
    a=math.radians(kwargs.get('angle',0.)); radius=math.sqrt(sum((n*s)**2 for n,s in zip((x,y,z),spacing)))/2
    depth=(math.sin(a)*xx[None,None,:]+math.cos(a)*yy[None,:,None])/max(radius,1e-6)
    w=F.one_hot(labels,4).movedim(-1,0).to(dtype)*mu
    d=project(w*depth,spacing,**kwargs)/source.clamp_min(1e-6); d=torch.where(source>1e-6,d,torch.zeros_like(d)).clamp(-1,1)
    contacts=torch.zeros(4,4,device=device,dtype=dtype)
    # Exclude zero-attenuation exterior air when defining tissue contact.
    for axis in range(3):
        a0=labels.narrow(axis,0,labels.shape[axis]-1); a1=labels.narrow(axis,1,labels.shape[axis]-1)
        ok=(mu.narrow(axis,0,mu.shape[axis]-1)>1e-5)&(mu.narrow(axis,1,mu.shape[axis]-1)>1e-5)&(a0!=a1)
        counts=torch.bincount((a0[ok]*4+a1[ok]),minlength=16).reshape(4,4); contacts+=counts+counts.T
    return d,(contacts>0).float()


def multiview_loss(net,out,b,paired,geom):
    """Optional coarse 3D latent field from a single 2D view; project to paired known pose.
    No ground-truth CT volume is passed to the student. The 3D branch is auxiliary only.
    """
    other=net(paired['mixed']); a=net.latent_volume(out,b['angle']); z=net.latent_volume(other,paired['angle']); terms=[]
    for i in range(len(a)):
        sp=(b['extent'][i]/a.shape[-1]).detach().cpu().tolist()
        for v,tgt,ang in [(a[i],paired['layers'][i],paired['angle'][i]),(z[i],b['layers'][i],b['angle'][i])]:
            r=project(v,sp,angle=float(ang),size=tgt.shape[-1],samples=min(geom['samples'],64),geometry=geom['geometry'],chunk=geom['chunk'],backend=geom.get('backend','torch'))
            terms.append(F.l1_loss(r,tgt))
    return torch.stack(terms).mean()+.1*F.l1_loss(a,z)


def normalized_dlt(src,dst):
    """Optional detector-plane homography calibration; not an organ inverse solver."""
    import numpy as np
    src=np.asarray(src,dtype=float); dst=np.asarray(dst,dtype=float)
    if src.shape!=dst.shape or src.ndim!=2 or src.shape[1]!=2 or len(src)<4:raise ValueError('Need >=4 paired 2D points')
    def norm(x):
        center=x.mean(0); spread=np.linalg.norm(x-center,axis=1).mean()
        if spread<1e-12:raise ValueError('degenerate point set')
        s=2**.5/spread; t=np.array([[s,0,-s*center[0]],[0,s,-s*center[1]],[0,0,1.]])
        return (np.c_[x,np.ones(len(x))]@t.T)[:,:2],t
    a,t=norm(src); b,u=norm(dst); rows=[]
    for (x,y),(v,w) in zip(a,b):rows.extend([[-x,-y,-1,0,0,0,v*x,v*y,v],[0,0,0,-x,-y,-1,w*x,w*y,w]])
    A=np.asarray(rows)
    if np.linalg.matrix_rank(A)<8:raise ValueError('degenerate homography')
    _,_,V=np.linalg.svd(A,full_matrices=True); H=np.linalg.inv(u)@V[-1].reshape(3,3)@t
    if abs(H[2,2])>1e-10:H/=H[2,2]
    else:H/=np.linalg.norm(H)
    return H


def homography_errors(H,src,dst):
    import numpy as np
    p=np.c_[src,np.ones(len(src))]@H.T; ok=np.abs(p[:,2])>1e-12; e=np.full(len(src),np.inf); e[ok]=np.linalg.norm(p[ok,:2]/p[ok,2:]-dst[ok],axis=1); return e


def ransac_dlt(src,dst,threshold=2.,iterations=500,seed=42):
    import numpy as np
    src=np.asarray(src,float); dst=np.asarray(dst,float); rng=np.random.default_rng(seed); best=None; score=(-1,-np.inf)
    for _ in range(iterations):
        try:
            ids=rng.choice(len(src),4,replace=False); H=normalized_dlt(src[ids],dst[ids]); e=homography_errors(H,src,dst); m=e<threshold; s=(int(m.sum()),-e[m].sum())
            if s>score:score=s; best=m
        except (ValueError,np.linalg.LinAlgError):continue
    if best is None or best.sum()<4:raise ValueError('No valid RANSAC fit')
    H=normalized_dlt(src[best],dst[best]); e=homography_errors(H,src,dst); return H,e<threshold,e
