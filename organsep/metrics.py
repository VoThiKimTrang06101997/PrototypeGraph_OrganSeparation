import numpy as np
import torch
import torch.nn.functional as F
NAMES=['heart','lungs','liver','residual']


def image_metrics(pred,target,peak=1.):
    """Fixed common mapping Y -> 1-exp(-Y) in [0,1]; capped PSNR only at numerical floor."""
    from skimage.metrics import structural_similarity
    p=-np.expm1(-np.maximum(pred,0)); t=-np.expm1(-np.maximum(target,0)); mse=float(np.mean((p-t)**2)); win=min(7,*p.shape); win-=1-win%2
    return float(10*np.log10(peak**2/max(mse,1e-12))),float(structural_similarity(t,p,data_range=peak,win_size=win)) if win>=3 else None


def sample_metrics(out,b,scale=1.,threshold=1e-4,detailed=True):
    pred=out['layers'].float(); target=b['layers'].float(); sigma=(out['sigma'].float()*torch.as_tensor(scale,device=pred.device).reshape(1,-1,1,1)).clamp_min(1e-6); support=target>threshold
    err=pred-target; n=support[:,:3].sum(1); records=[]
    for i in range(len(pred)):
        r={'subject':b['subject'][i],'patient':b.get('patient',b['subject'])[i],'view':b['view'][i]}; total=b['mixed'][i,0]; true_total=target[i].sum(0); valid=true_total>threshold
        for k,name in enumerate(NAMES):
            e=err[i,k]; mask=support[i,k]; p=out['support'][i,k].sigmoid(); hard=p>=.5; sk=sigma[i,k]
            r[f'{name}_mae']=e.abs().mean().item(); r[f'{name}_rmse']=e.square().mean().sqrt().item()
            r[f'{name}_support_mae']=e[mask].abs().mean().item() if mask.any() else None
            r[f'{name}_support_dice']=(2*(hard&mask).sum()/(hard.sum()+mask.sum()).clamp_min(1)).item() if (hard|mask).any() else None
            r[f'{name}_brier']=(p-mask.float()).square().mean().item()
            r[f'{name}_coverage95']=(e.abs()[mask]<=1.96*sk[mask]).float().mean().item() if mask.any() else None
            if not detailed:continue
            from sklearn.metrics import roc_auc_score,average_precision_score
            r[f'{name}_psnr'],r[f'{name}_ssim']=image_metrics(pred[i,k].cpu().numpy(),target[i,k].cpu().numpy())
            r[f'{name}_nll']=(.5*(e/sk).square()+sk.log()+.5*np.log(2*np.pi)).mean().item()
            r[f'{name}_sensitivity']=(hard[mask].float().mean().item() if mask.any() else None); r[f'{name}_specificity']=((~hard[~mask]).float().mean().item() if (~mask).any() else None)
            y=mask.cpu().numpy().ravel(); score=p.cpu().numpy().ravel(); both=y.any() and (~y).any()
            r[f'{name}_auroc']=float(roc_auc_score(y,score)) if both else None; r[f'{name}_auprc']=float(average_precision_score(y,score)) if both else None
            frac_err=(pred[i,k]/pred[i].sum(0).clamp_min(threshold)-target[i,k]/true_total.clamp_min(threshold)).abs()
            r[f'{name}_fraction_mae']=frac_err[valid].mean().item() if valid.any() else None
            m=mask[None,None].float(); boundary=(F.max_pool2d(m,3,1,1)+F.max_pool2d(-m,3,1,1))[0,0]>0; bmask=boundary&(n[i]>=2)
            r[f'{name}_overlap_boundary_mae']=e[bmask].abs().mean().item() if bmask.any() else None
            for q in range(4):
                mm=n[i]==q; r[f'{name}_overlap{q}_mae']=e[mm].abs().mean().item() if mm.any() else None
            # Reliability bins with patient-level Brier and ECE.
            ece=0.
            for q in range(10):
                mb=(p>=q/10)&((p<(q+1)/10) if q<9 else (p<=1)); count=int(mb.sum())
                if count:ece+=count/p.numel()*abs(p[mb].mean().item()-mask[mb].float().mean().item())
                r[f'{name}_reliability_bin{q}_n']=count; r[f'{name}_reliability_bin{q}_confidence']=p[mb].mean().item() if count else None; r[f'{name}_reliability_bin{q}_frequency']=mask[mb].float().mean().item() if count else None
            r[f'{name}_ece']=ece
            if 'image_presence' in out:r[f'{name}_image_presence_probability']=out['image_presence'][i,k].sigmoid().item();r[f'{name}_image_present']=int(mask.any())
        r['mae']=err[i].abs().mean().item(); r['conservation']=(pred[i].sum(0)-total).abs().mean().item(); r['nonnegative_min']=pred[i].min().item()
        r['named_macro_mae']=err[i,:3].abs().mean().item(); r['intensity_mae']=(torch.exp(-pred[i].sum(0))-torch.exp(-total)).abs().mean().item()
        for q in range(4):
            m=n[i]==q; r[f'overlap{q}_pixels']=int(m.sum()); r[f'overlap{q}_mae']=err[i,:3,m].abs().mean().item() if m.any() else None
        valid=valid.expand(3,-1,-1); v=sigma[i,:3][valid]; e=err[i,:3][valid].abs()
        if len(v):
            ix=v.argsort()
            for f in [.25,.5,.75,1.]:r[f'risk_at_{f}']=e[ix[:max(1,int(f*len(v)))]].mean().item()
        if out.get('gates') is not None:
            g=out['gates'][i]; r['filter_entropy']=-(g*g.clamp_min(1e-8).log()).sum(1).mean().item()
            for k,name in enumerate(NAMES):
                for j,band in enumerate(['LL','LH','HL','HH']):r[f'{name}_gate_{band}']=g[k,j].mean().item()
        records.append(r)
    return records


def summarize(records):
    if not records:raise ValueError('No evaluation records')
    by={}
    for r in records:by.setdefault(r.get('patient',r['subject']),[]).append(r)
    def avg(rows,key):
        v=[r.get(key) for r in rows if r.get(key) is not None]; return float(np.mean(v)) if v else None
    keys=sorted(set().union(*(r.keys() for r in records))-{'subject','patient','view','condition'})
    return {'patients_or_scan_groups':len(by),'projections':len(records),**{k:avg([{k:avg(rows,k)} for rows in by.values()],k) for k in keys}}


def patient_bootstrap(records,reps=1000,seed=42):
    """Patient-cluster bootstrap; 1 group is insufficient for a CI."""
    by={}
    for r in records:by.setdefault(r.get('patient',r['subject']),[]).append(r)
    rng=np.random.default_rng(seed); out={}
    keys=['mae','named_macro_mae','conservation',*[f'{n}_mae' for n in NAMES+['unresolved']],*[f'overlap{k}_mae' for k in range(4)]]
    for key in keys:
        vals=[]
        for rows in by.values():
            v=[r[key] for r in rows if r.get(key) is not None]
            if v:vals.append(np.mean(v))
        if len(vals)>1:
            a=np.asarray(vals); z=a[rng.integers(0,len(a),size=(reps,len(a)))].mean(1); out[key]={'groups':len(a),'lo95':float(np.quantile(z,.025)),'hi95':float(np.quantile(z,.975))}
        else:out[key]={'groups':len(vals),'lo95':None,'hi95':None}
    return out
