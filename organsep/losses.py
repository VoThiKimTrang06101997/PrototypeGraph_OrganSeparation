import torch
import torch.nn.functional as F


def masked_mean(x,m):
    return (x*m).sum()/m.expand_as(x).sum().clamp_min(1)


def pool_features(f, mask):
    return (f*mask[:,:,None]).sum((-1,-2))/mask.sum((-1,-2))[:,:,None].clamp_min(1)


def prototype_loss(model, feats, support, max_points=512):
    # Organ-conditioned descriptors on verified support; negatives are different
    # organ branches, never assumed from mutually exclusive 2D pixel locations.
    xs=[]; ys=[]
    for k in range(4):
        v=feats[:,k].permute(0,2,3,1)[support[:,k]]
        if v.shape[0]:
            v=v[torch.randperm(v.shape[0],device=v.device)[:max_points]]; xs.append(v); ys.append(torch.full((len(v),),k,device=v.device,dtype=torch.long))
    if not xs:return feats.new_zeros(())
    x=F.normalize(torch.cat(xs),dim=-1); y=torch.cat(ys); p=F.normalize(model.proto,dim=-1); scores=torch.einsum('nc,kmc->nkm',x,p)/.12
    # logsumexp within organ is multi-positive prototype contrastive objective.
    loss=F.cross_entropy(scores.logsumexp(-1),y)
    sim=p@p.transpose(-1,-2); eye=torch.eye(p.shape[1],device=p.device)[None]; diversity=((sim-eye).square()).mean()
    return loss+.05*diversity


def kd_losses(out,b,mode,model):
    y=b['mixed']; target=b['layers']; f=out['features']; valid=target>1e-4
    loss=f.new_zeros(()); logs={}
    if mode=='none':return loss,logs
    t=b['ray']; global_t=b['global']; m=valid[:,:,None].float()
    if mode=='global':
        s=pool_features(f,valid.float()); ok=valid.any((-1,-2)).float(); kd=masked_mean((F.normalize(s,dim=-1)-F.normalize(global_t,dim=-1)).square(),ok[:,:,None]); loss=kd; logs['kd_global']=kd
        return loss,logs
    # Dense feature alignment at precisely the same detector samples (Eq. 32).
    kd=masked_mean((F.normalize(f,dim=2)-F.normalize(t,dim=2)).square(),m); loss=kd; logs['kd_ray']=kd
    if mode=='full':
        # Ground-truth source-fraction supervision (not a teacher prediction).
        frac=target/y.clamp_min(1e-6); sem=masked_mean(-(frac*out['frac'].clamp_min(1e-7).log()).sum(1,keepdim=True),(y>1e-5).float())
        s=F.normalize(pool_features(f,valid.float()),dim=-1); g=F.normalize(pool_features(t,valid.float()),dim=-1)
        vv=valid.any((-1,-2)); edge=(vv[:,:,None]&vv[:,None,:]).float(); inter=torch.einsum('bkhw,bjhw->bkj',valid.float(),valid.float()); area=valid.float().sum((-1,-2)); iou=inter/(area[:,:,None]+area[:,None,:]-inter).clamp_min(1); graph=masked_mean((s@s.transpose(-1,-2)-g@g.transpose(-1,-2)).square(),edge*iou)
        # Same ray organ branch is positive; cross-organ prototypes are negatives.
        crd=[]
        for k in range(4):
            si=f[:,k].permute(0,2,3,1)[valid[:,k]]; ti=t[:,k].permute(0,2,3,1)[valid[:,k]]
            if not len(si):continue
            ids=torch.randperm(len(si),device=si.device)[:256]; si=F.normalize(si[ids],dim=-1); ti=F.normalize(ti[ids],dim=-1)
            neg=[]
            for j in range(4):
                if j==k:continue
                tj=t[:,j].permute(0,2,3,1)[valid[:,j]]
                if len(tj):neg.append(F.normalize(tj[torch.randperm(len(tj),device=tj.device)[:64]],dim=-1))
            if neg:
                hard=(si@torch.cat(neg).T); hard=hard.topk(min(32,hard.shape[1]),dim=1).values; logits=torch.cat([(si*ti).sum(-1,keepdim=True),hard],1)/.12; crd.append(F.cross_entropy(logits,torch.zeros(len(si),device=si.device,dtype=torch.long)))
        contrast=torch.stack(crd).mean() if crd else f.new_zeros(())
        filterkd=masked_mean((F.normalize(out['filtered'],dim=2)-F.normalize(t,dim=2)).square(),m) if model.advanced else f.new_zeros(())
        # shared detached prototype anchors avoid index-permutation mismatch.
        pk=f.new_zeros(())
        if model.advanced:
            p=F.normalize(model.proto.detach(),dim=-1); ss=torch.einsum('bkchw,kmc->bkmhw',F.normalize(f,dim=2),p)/.12; tt=torch.einsum('bkchw,kmc->bkmhw',F.normalize(t,dim=2),p)/.12
            pk=masked_mean((tt.softmax(2)*(tt.log_softmax(2)-ss.log_softmax(2))).sum(2),valid.float())
        loss=loss+.15*sem+.1*graph+.1*contrast+.1*filterkd+.1*pk
        logs.update(semantic=sem,graphkd=graph,crd=contrast,filterkd=filterkd,protokd=pk)
    return loss,logs


def research_kd(out,b,mode,model,filterkd=False,extra_kd='none'):
    """Cumulative KD0–KD7 (paper Sec. XX); optional add-ons independently toggled."""
    from .research import multi_positive
    levels={'none':0,'global':1,'ray':2,'full':6,**{f'KD{i}':i for i in range(8)}}
    level=levels[mode]; f=out['features']; target=b['layers']; valid=target>1e-4; m=valid[:,:,None].float(); zero=f.new_zeros(()); logs={}
    if level==0:return zero,logs
    t=b['ray'].detach(); gt=b['global'].detach()
    # Apply student-side trainable per-organ alignment (identity init) to avoid moving frozen targets.
    s=torch.stack([a(f[:,k]) for k,a in enumerate(model.teacher_adapters)],1)
    if level==1:
        loss=masked_mean((F.normalize(pool_features(s,valid.float()),dim=-1)-F.normalize(gt,dim=-1)).square(),valid.any((-1,-2))[:,:,None].float()); return loss,{'kd_global':loss}
    logs['kd_ray']=masked_mean((F.normalize(s,dim=2)-F.normalize(t,dim=2)).square(),m); loss=logs['kd_ray']
    if level>=3:
        frac=target/b['mixed'].clamp_min(1e-6); logp=out['frac'].clamp_min(1e-8).log(); sem=masked_mean((frac*(frac.clamp_min(1e-8).log()-logp)).sum(1,keepdim=True),(b['mixed']>1e-5).float()); logs['semantic']=sem; loss=loss+.15*sem
    if level>=4 and model.advanced:
        p=model.teacher_bank.centers.detach().clone(); st=torch.einsum('bkchw,kmc->bkmhw',F.normalize(s,dim=2),p)/.12; tt=torch.einsum('bkchw,kmc->bkmhw',F.normalize(t,dim=2),p)/.12
        pk=masked_mean((tt.softmax(2)*(tt.log_softmax(2)-st.log_softmax(2))).sum(2),valid.float()); logs['protokd']=pk; loss=loss+.1*pk
    if level>=5:
        crd=[]
        for k in range(4):
            si=s[:,k].permute(0,2,3,1)[valid[:,k]]; ti=t[:,k].permute(0,2,3,1)[valid[:,k]]
            if not len(si):continue
            idx=torch.randperm(len(si),device=si.device)[:128]; si=si[idx]; ti=ti[idx]; neg=[]
            for j in range(4):
                if j==k:continue
                v=t[:,j].permute(0,2,3,1)[valid[:,j]]
                if len(v):neg.append(v[torch.randperm(len(v),device=v.device)[:128]])
            if not neg:continue
            # Source-identity positives are the same registered teacher ray, with
            # two channel-dropout feature augmentations (never another ray's magnitude).
            # Other verified same-organ rays are semantic positives only (prototype loss).
            pos=torch.stack([ti,F.dropout(ti,p=.1,training=True),F.dropout(ti,p=.1,training=True)],1)
            crd.append(multi_positive(si,pos,torch.cat(neg)))
        logs['crd']=torch.stack(crd).mean() if crd else zero; loss=loss+.1*logs['crd']
    if level>=6:
        a=F.normalize(pool_features(s,valid.float()),dim=-1); z=F.normalize(pool_features(t,valid.float()),dim=-1); v=valid.any((-1,-2)); inter=torch.einsum('bkhw,bjhw->bkj',valid.float(),valid.float()); area=valid.float().sum((-1,-2)); iou=inter/(area[:,:,None]+area[:,None,:]-inter).clamp_min(1); edge=(v[:,:,None]&v[:,None,:])*iou*(~torch.eye(4,dtype=torch.bool,device=s.device))
        logs['graphkd']=masked_mean((a@a.transpose(-1,-2)-z@z.transpose(-1,-2)).square(),edge.float()); loss=loss+.1*logs['graphkd']
        if model.advanced and 'depth' in b:
            logs['depthkd']=masked_mean((out['graph_depth']-b['depth']).square(),valid.float()); logs['adjacencykd']=F.binary_cross_entropy_with_logits(out['graph_adjacency'],b['adjacency']); loss=loss+.05*(logs['depthkd']+logs['adjacencykd'])
    if level>=7 and extra_kd=='cwd':
        # Normalize spatially only across verified nonempty organ support.
        a=s.flatten(-2); z=t.flatten(-2); mask=valid.flatten(-2)[:,:,None]; a=a.masked_fill(~mask,-1e4); z=z.masked_fill(~mask,-1e4); cwd=(z.softmax(-1)*(z.log_softmax(-1)-a.log_softmax(-1))).sum(-1); logs['cwd']=masked_mean(cwd,valid.any((-1,-2))[:,:,None].float()); loss=loss+.1*logs['cwd']
    if level>=7 and extra_kd=='mgd':
        pred=model.mgd(s); logs['mgd']=masked_mean((F.normalize(pred,dim=2)-F.normalize(t,dim=2)).square(),m); loss=loss+.1*logs['mgd']
    if filterkd and out['filtered'] is not None and model.filter_mode!='F0':
        logs['filterkd']=masked_mean((F.normalize(out['filtered'],dim=2)-F.normalize(t,dim=2)).square(),m); loss=loss+.1*logs['filterkd']
    return loss,logs
