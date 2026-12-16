"""Independent evaluation and calibration utilities. External GT is never a student input."""
import csv,json,math,time
from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm
from .geometry import attenuation,render_layers,ransac_dlt
from .research import affine_grid_for
from .data import read_splits,volume,save_npz
from .checkpoint import atomic_json
from .metrics import summarize,patient_bootstrap,image_metrics,sample_metrics


def write_results(out,records,extra=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if not records:raise ValueError('No eligible evaluation records')
    keys=sorted(set().union(*(r.keys() for r in records)))
    with (out/'per_view.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)
    summary=summarize(records); summary.update(extra or {}); atomic_json(out/'metrics.json',summary); atomic_json(out/'patient_bootstrap.json',patient_bootstrap(records)); print(json.dumps(summary,indent=2)); return summary


def detector_prompts(x,regions=None,points=None):
    """Inference prompts are separately supplied 2D regions or detector pixel landmarks.
    JSON points: [{'organ':'heart','x':20,'y':40,'sigma':5}]. Never assume a point is a source truth.
    """
    names=['heart','lungs','liver','residual']; h,w=x.shape[-2:]; p=x.new_zeros((1,4,h,w)); yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    if regions:
        a=torch.as_tensor(np.load(regions),device=x.device,dtype=x.dtype)
        if a.ndim==3:a=a[None]
        if a.shape!=p.shape or not torch.isfinite(a).all():raise ValueError('Expected finite region array [4,H,W]')
        p=torch.maximum(p,a.clamp(0,1))
    if points:
        for row in json.loads(Path(points).read_text()):
            k=names.index(row['organ']); px,py=float(row['x']),float(row['y']); sd=float(row.get('sigma',5))
            if not (0<=px<w and 0<=py<h and sd>0):raise ValueError('Point outside detector or invalid sigma')
            p[:,k]=torch.maximum(p[:,k],torch.exp(-((xx-px)**2+(yy-py)**2)/(2*sd**2)))
    return p


def discover_external(a):
    root=Path(a.raw); rows=[]
    if a.manifest:
        with open(a.manifest,newline='') as f:
            for r in csv.DictReader(f):
                if r.get('modality','').upper()!='CT':raise ValueError('Manifest must explicitly identify CT modality')
                rows.append((r['subject'],root/r['ct'],root/r['label']))
        return rows
    if a.dataset=='ct-org':
        # CT-ORG article: 0–20 official test split; train masks not reliable evaluation.
        for p in sorted(root.rglob('volume-*.nii*')):
            n=p.name.split('-')[-1].split('.')[0]
            if not n.isdigit() or int(n)>20:continue
            candidates=list(root.rglob(f'labels-{n}.nii*'))
            if len(candidates)==1:rows.append((n,p,candidates[0]))
    else:raise ValueError('AMOS22 requires a CT-only CSV manifest with modality=CT (exclude MRI).')
    if not rows:raise FileNotFoundError('No matched official external CT/label files. Supply --manifest if archive layout differs.')
    return rows


def external_volume(ct_path,mask_path,dataset,max_axis):
    import nibabel as nib
    from nibabel.processing import resample_to_output,resample_from_to
    im=nib.as_closest_canonical(nib.load(str(ct_path))); ext=np.asarray(im.shape[:3])*np.asarray(im.header.get_zooms()[:3]); sp=max(ext.max()/(max_axis-2),min(im.header.get_zooms()[:3])); ct=resample_to_output(im,voxel_sizes=(sp,)*3,order=1,cval=-1000)
    hu=np.asarray(ct.dataobj,dtype=np.float32).transpose(2,1,0).copy(); mask=np.asarray(resample_from_to(nib.load(str(mask_path)),(ct.shape,ct.affine),order=0,cval=0).dataobj).transpose(2,1,0)
    if not np.isfinite(hu).all() or not np.isfinite(mask).all():raise ValueError('Non-finite CT or label')
    lab=np.full(hu.shape,3,np.uint8); lab[mask==(1 if dataset=='ct-org' else 6)]=2
    if dataset=='ct-org':lab[mask==3]=1
    if not (lab==2).any() or (dataset=='ct-org' and not (lab==1).any()):raise ValueError('Missing annotated source coverage')
    return torch.from_numpy(hu),torch.from_numpy(lab).long(),[float(sp)]*3


def aggregate_external(pred,truth,dataset):
    """CT-ORG H+O and AMOS H+L+O are unresolved. Never invent independent labels."""
    if dataset=='ct-org':return {'lungs':(pred[1],truth[1]),'liver':(pred[2],truth[2]),'unresolved':(pred[0]+pred[3],truth[0]+truth[3])}
    return {'liver':(pred[2],truth[2]),'unresolved':(pred[0]+pred[1]+pred[3],truth[0]+truth[1]+truth[3])}

@torch.no_grad()
def external(a):
    import run
    dev=run.device(a); net,ck=run.frozen_student(a.checkpoint,dev); rows=discover_external(a); records=[]; audit=[]; out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for sid,ct,lab in tqdm(rows,desc='External annotated CT'):
        try:hu,labels,sp=external_volume(ct,lab,a.dataset,a.max_axis)
        except (ValueError,OSError) as e:audit.append({'subject':sid,'status':'excluded','reason':str(e)});continue
        audit.append({'subject':sid,'status':'included','reason':'label coverage only; full FOV not certified'})
        for angle in a.angles:
            y,t,e=render_layers(attenuation(hu.to(dev),a.mu_water),labels.to(dev),sp,size=a.size,samples=a.samples,angle=angle,geometry=a.geometry,backend=a.backend); pred=net(y[None])['layers'][0]; r={'subject':sid,'patient':sid,'view':str(angle),'conservation':(pred.sum(0)-y[0]).abs().mean().item()}
            pairs=aggregate_external(pred,t,a.dataset)
            for name,(p,g) in pairs.items():
                err=(p-g).abs();r[name+'_mae']=err.mean().item();r[name+'_rmse']=err.square().mean().sqrt().item();r[name+'_psnr'],r[name+'_ssim']=image_metrics(p.cpu().numpy(),g.cpu().numpy())
            r['mae']=float(np.mean([r[n+'_mae'] for n in pairs]));records.append(r)
    atomic_json(out/'audit.json',audit); write_results(out,records,{'dataset':a.dataset,'valid_sources':['lungs','liver','unresolved'] if a.dataset=='ct-org' else ['liver','unresolved'],'patient_ids_verified':False,'note':'Unresolved is aggregate, not independent residual. External calibration not established.'})

@torch.no_grad()
def robustness(a):
    import run
    dev=run.device(a); run.seed_all(a.seed); net,ck=run.frozen_student(a.checkpoint,dev); root=Path(a.root); cfg=json.loads((root/'geometry.json').read_text()); ids=read_splits(root)['test']; out=Path(a.out); records={}; held=[float(v) for v in a.angles]
    if any(any(abs((v-u+180)%360-180)<1e-6 for u in cfg['angles']) for v in held):raise ValueError('Robustness angles must be unseen during training (check geometry.json)')
    from .data import ProjectionDataset
    mapping=ProjectionDataset(root,'test').patient_map
    for sid in tqdm(ids,desc='Robustness held-out CT'):
        hu,lab,sp=volume(root,sid); mu=attenuation(hu.to(dev),cfg['mu_water']); lab=lab.to(dev)
        for angle in held:
            params={k:cfg[k] for k in ['size','samples','geometry','chunk','backend']}; y,t,_=render_layers(mu,lab,sp,angle=angle,**params)
            # Targets stay clean for noise/scatter/exposure. Changed effective mu has its own GT.
            conditions={'heldout_angle':(y,t),'gaussian':((y+torch.randn_like(y)*a.noise).clamp_min(0),t),'poisson':(-torch.log((torch.poisson(torch.exp(-y)*a.photons)/a.photons).clamp(1/a.photons,1)),t),'scatter_surrogate':(-torch.log((torch.exp(-y)+a.scatter).div(1+a.scatter).clamp_min(1e-8)),t),'exposure_bias':((y+math.log(1.1)).clamp_min(0),t)}
            e_y,e_t,_=render_layers(mu*.9,lab,sp,angle=angle,**params); conditions['mu_scale_0.9']=(e_y,e_t)
            for name,(mix,gt) in conditions.items():
                b={'mixed':mix[None],'layers':gt[None],'subject':[sid],'patient':[mapping.get(sid,sid)],'view':[str(angle)]}; rec=sample_metrics(net(b['mixed']),b,ck.get('uncertainty_scale',1.),detailed=True)[0];rec['clean_mixture_mae']=(mix-gt.sum(0,keepdim=True)).abs().mean().item();records.setdefault(name,[]).append(rec)
            # Detector-plane crop/transform consistency, not a new 3D camera angle.
            pred=net(y[None]);
            for kind in ['flip','rotate','scale','translate']:
                grid,valid=affine_grid_for(y[None],kind); warp=lambda v:torch.nn.functional.grid_sample(v,grid,align_corners=False); yp=warp(y[None]); pp=net(yp)['layers']; target=warp(pred['layers']); err=((pp-target).abs()*valid).sum()/(4*valid.sum()).clamp_min(1); records.setdefault('equivariance_'+kind,[]).append({'subject':sid,'patient':mapping.get(sid,sid),'view':str(angle),'mae':err.item()})
    for name,rec in records.items():write_results(out/name,rec,{'condition':name})


def geometry_fit(a):
    data=np.load(a.points); src=data['source']; dst=data['target']; H,ok,e=ransac_dlt(src,dst,a.threshold,a.iterations,a.seed); atomic_json(a.out,{'homography':H.tolist(),'inliers':ok.tolist(),'errors':[float(v) if np.isfinite(v) else None for v in e],'mean_inlier_error':float(e[ok].mean()) if ok.any() else None,'scope':'detector-plane landmark calibration only'})

@torch.no_grad()
def resources(a):
    import run
    dev=run.device(a);net,ck=run.frozen_student(a.checkpoint,dev); x=torch.rand(1,1,a.size,a.size,device=dev); net(x)
    if dev.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for _ in range(a.repeats):net(x)
    if dev.type=='cuda':torch.cuda.synchronize()
    latency=(time.perf_counter()-t)/a.repeats; peak=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None
    activities=[torch.profiler.ProfilerActivity.CPU]
    if dev.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        with torch.profiler.profile(activities=activities,with_flops=True) as prof:net(x)
        flops=sum(evt.flops or 0 for evt in prof.key_averages())
    except Exception:flops=None
    atomic_json(a.out,{'device':str(dev),'resolution':a.size,'parameters':sum(p.numel() for p in net.parameters()),'seconds_per_projection':latency,'gpu_peak_allocated_bytes':peak,'profiler_supported_ops_flops':flops,'note':'Profiler FLOPs are incomplete (only supported operators); inference no teacher.'})


def register_commands(sub,runtime):
    q=sub('external',external); runtime(q); q.add_argument('--dataset',choices=['ct-org','amos22'],required=True); q.add_argument('--raw',required=True); q.add_argument('--manifest'); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True); q.add_argument('--max-axis',type=int,default=112); q.add_argument('--size',type=int,default=128); q.add_argument('--samples',type=int,default=192); q.add_argument('--angles',type=float,nargs='+',default=[0,15,-15,90]); q.add_argument('--geometry',choices=['cone','parallel'],default='cone'); q.add_argument('--mu-water',type=float,default=.02); q.add_argument('--backend',choices=['torch','diffdrr'],default='torch')
    q=sub('robustness',robustness); runtime(q); q.add_argument('--root',required=True); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True); q.add_argument('--angles',nargs='+',type=float,default=[30,-30,60]); q.add_argument('--noise',type=float,default=.05); q.add_argument('--photons',type=float,default=10000); q.add_argument('--scatter',type=float,default=.02); q.add_argument('--seed',type=int,default=42)
    q=sub('geometry-fit',geometry_fit); q.add_argument('--points',required=True); q.add_argument('--out',required=True); q.add_argument('--threshold',type=float,default=2.); q.add_argument('--iterations',type=int,default=500); q.add_argument('--seed',type=int,default=42)
    q=sub('resources',resources);runtime(q);q.add_argument('--checkpoint',required=True);q.add_argument('--out',required=True);q.add_argument('--size',type=int,default=128);q.add_argument('--repeats',type=int,default=10)
