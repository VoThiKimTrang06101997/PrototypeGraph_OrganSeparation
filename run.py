#!/usr/bin/env python3
import argparse, csv, json, hashlib, random, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, default_collate
from tqdm.auto import tqdm
from organsep.checkpoint import Journal, atomic_save, atomic_json, snapshot, restore_model, fingerprint, batch_indices
from organsep.extensions import PatchDiscriminator, Perceptual, LatentDenoiser, display, source_latents, decode_sources
from organsep.data import prepare, synthetic, read_splits, volume, save_npz, ProjectionDataset
from organsep.geometry import attenuation, render_layers, ray_teacher, anatomy_targets, multiview_loss
from organsep.research import enhanced_prototype_loss, equivariance_loss, affine_grid_for
from organsep.models import Teacher3D, Student2D
from organsep.losses import kd_losses, prototype_loss, research_kd
from organsep.metrics import sample_metrics, summarize, patient_bootstrap

URL='https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip?download=1'


def dump(path,obj):
    atomic_json(path,obj)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device(a):return torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)


def load(path,dev):return torch.load(path,map_location=dev,weights_only=True)


def download(a):
    import requests
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); archive=out/'Totalsegmentator_dataset_small_v201.zip'; partial=archive.with_suffix('.part')
    if not archive.exists():
        # Explicit network request by the user running this command.
        offset=partial.stat().st_size if partial.exists() else 0
        headers={'Range':f'bytes={offset}-'} if offset else {}
        with requests.get(URL,headers=headers,stream=True,timeout=(30,180)) as resp:
            resp.raise_for_status()
            resumed=offset>0 and resp.status_code==206 and resp.headers.get('Content-Range','').startswith(f'bytes {offset}-')
            if resp.status_code==206 and not resumed:raise RuntimeError('Unexpected HTTP Content-Range')
            if not resumed:offset=0
            length=resp.headers.get('Content-Length'); total=offset+int(length) if length else None
            with partial.open('ab' if resumed else 'wb') as f, tqdm(total=total,initial=offset,unit='B',unit_scale=True,desc='Download TotalSegmentator') as bar:
                for c in resp.iter_content(chunk_size=4*1024*1024):
                    if c:f.write(c); bar.update(len(c))
        if not zipfile.is_zipfile(partial):raise RuntimeError('Download is not a complete ZIP. Check or remove .part before retry.')
        partial.rename(archive)
    dest=out/'raw'; dest.mkdir(exist_ok=True)
    if (out/'extracted.json').exists() and any(dest.rglob('ct.nii.gz')):print('Archive already extracted'); return
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not (dest/member.filename).resolve().is_relative_to(dest.resolve()):raise RuntimeError('Unsafe archive path')
        for member in tqdm(z.infolist(),desc='Extract dataset'):
            target=dest/member.filename
            if not member.is_dir() and target.is_file() and target.stat().st_size==member.file_size:continue
            z.extract(member,dest)
    dump(out/'extracted.json',{'archive':archive.name}); print('Extracted:',dest)


def render(a):
    root=Path(a.root); dev=device(a); splits=read_splits(root)
    config={k:getattr(a,k) for k in ['size','samples','geometry','angles','chunk','mu_water','backend']}
    if (root/'geometry.json').exists() and json.loads((root/'geometry.json').read_text())!=config:raise RuntimeError('Render configuration changed; use new dataset directory.')
    digest=fingerprint(root,False); mf=root/'render_input.json'
    if mf.exists() and json.loads(mf.read_text())['sha256']!=digest:raise RuntimeError('Source CT/masks changed; use a new render directory.')
    if not mf.exists() and any((root/'projections').rglob('*.npz')):raise RuntimeError('Old projections lack a volume fingerprint; use a new experiment folder.')
    dump(mf,{'sha256':digest}); dump(root/'geometry.json',config)
    for ids in splits.values():
        for s in tqdm(ids,desc="Render subjects"):
            hu,lab,sp=volume(root,s); mu=attenuation(hu.to(dev),a.mu_water); lab=lab.to(dev)
            for i,angle in enumerate(a.angles):
                dst=root/'projections'/s/f'view{i:03}.npz'
                if valid_npz(dst,['mixed','layers','angle','max_conservation','extent']):continue
                with torch.no_grad():y,ys,err=render_layers(mu,lab,sp,angle=angle,size=a.size,samples=a.samples,geometry=a.geometry,chunk=a.chunk,backend=a.backend)
                save_npz(root/'projections'/s/f'view{i:03}.npz',mixed=y.cpu().numpy(),layers=ys.cpu().numpy(),angle=np.float32(angle),max_conservation=np.float32(err),extent=np.asarray(list(reversed(hu.shape))*np.asarray(sp),dtype=np.float32))
            # Delete stale views from previous configurations.
            for p in (root/'projections'/s).glob('*.npz'):
                if p.stem not in {f'view{i:03}' for i in range(len(a.angles))}:p.unlink()
            print('Rendered',s,'views',len(a.angles),flush=True)


def valid_npz(path,keys):
    try:
        with np.load(path) as z:
            return all(k in z and np.isfinite(z[k]).all() for k in keys)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):return False


def random_patch(hu,lab,size):
    # Sample within actual volume; pad with air and residual, only if needed.
    dims=hu.shape; sl=[]
    for d in dims:
        p=min(size,d); start=random.randint(0,d-p); sl.append(slice(start,start+p))
    hu=hu[tuple(sl)]; lab=lab[tuple(sl)]
    return hu,lab


def teacher(a):
    root=Path(a.root); dev=device(a); seed_all(a.seed); net=Teacher3D(a.channels,a.organ_adapters).to(dev); opt=torch.optim.AdamW(net.parameters(),lr=a.lr); ids=sorted(read_splits(root)['train']); path=Path(a.out)
    cfg={'stage':'teacher','data':fingerprint(root),'channels':a.channels,'patch':a.patch,'patches':a.patches,'seed':a.seed,'lr':a.lr,'organ_adapters':a.organ_adapters}
    j=Journal(path.parent/(path.stem+'_checkpoints'),cfg,{'teacher':net},{'optimizer':opt},dev,a.save_steps,not a.no_resume)
    for ep in range(j.state['epoch'],a.epochs):
        net.train(); jobs=[ids[i] for batch in batch_indices(len(ids),1,a.seed,ep) for i in batch for _ in range(a.patches)]
        bar=tqdm(range(j.state['batch'],len(jobs)),total=len(jobs),initial=j.state['batch'],desc=f'Teacher {ep+1}/{a.epochs}')
        last=None
        for idx in bar:
            sid=jobs[idx]
            if sid!=last:hu,lab,_=volume(root,sid); last=sid
            h,l=random_patch(hu,lab,a.patch); h=h[None,None].to(dev); l=l[None].to(dev)
            logits,features=net((h/1000).clamp(-1,3)); ce=F.cross_entropy(logits,l,weight=h.new_tensor([2.,2.,2.,.5])); one=F.one_hot(l,4).movedim(-1,1).float(); p=logits.softmax(1); dice=(2*(p*one).sum((0,2,3,4))+1)/((p+one).sum((0,2,3,4))+1); loss=ce+1-dice.mean()
            if a.organ_adapters:loss=loss+.2*F.binary_cross_entropy_with_logits(net.organ_logits(features),one)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite teacher loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); j.batch_done({'loss':loss,'ce':ce,'dice':dice.mean()}); bar.set_postfix(loss=f'{loss.item():.4f}')
            if a.stop_at_step and j.state['step']>=a.stop_at_step:j.save(); return
        j.finish_epoch()
    if not path.exists() or load(path,'cpu').get('epoch')!=j.state['epoch']:atomic_save(path,{'model':snapshot(net),'channels':a.channels,'organ_adapters':a.organ_adapters,'train_ids':ids,'epoch':j.state['epoch'],'data_sha256':cfg['data']}); dump(path.with_suffix('.json'),j.state['history'])


@torch.no_grad()
def cache(a):
    root=Path(a.root); dev=device(a); ck=load(a.teacher,dev); ids=read_splits(root)['train']; assert sorted(ids)==ck['train_ids'],'Teacher training subjects mismatch'; net=Teacher3D(ck['channels'],ck.get('organ_adapters',False)).to(dev); net.load_state_dict(ck['model']); net.eval(); cfg=json.loads((root/'geometry.json').read_text()); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    # Cache only training subjects. No held-out 3D features enter the student.
    meta={'train_ids':sorted(ids),'geometry':cfg,'channels':ck['channels'],'teacher_sha256':hashlib.sha256(Path(a.teacher).read_bytes()).hexdigest(),'data_sha256':fingerprint(root),'cache_version':2}
    if ck.get('data_sha256') and ck['data_sha256']!=meta['data_sha256']:raise RuntimeError('Teacher data fingerprint mismatch')
    manifest=out/'cache_config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:raise RuntimeError('Teacher or geometry changed; use a new cache directory.')
    dump(manifest,meta)
    for sid in tqdm(ids,desc='Cache ray features'):
        files=sorted((root/'projections'/sid).glob('*.npz'))
        if files and all(valid_npz(out/sid/p.name,['ray','global','depth','adjacency']) for p in files):continue
        hu,lab,sp=volume(root,sid); hu=hu.to(dev); lab=lab.to(dev); mu=attenuation(hu,cfg['mu_water']); _,f=net((hu[None,None]/1000).clamp(-1,3)); f=f[0]
        for p in files:
            if valid_npz(out/sid/p.name,['ray','global','depth','adjacency']):continue
            with np.load(p) as v:source=torch.from_numpy(v['layers'].copy()).to(dev); angle=float(v['angle'])
            params={'angle':angle,**{k:cfg[k] for k in ['size','samples','geometry','chunk','backend']}}; ray,g=ray_teacher(f,mu,lab,sp,source,adapters=net.organ_projections if net.organ_adapters else None,**params); depth,adj=anatomy_targets(mu,lab,sp,source,**params); save_npz(out/sid/p.name,ray=ray.cpu().numpy().astype('float16'),depth=depth.cpu().numpy().astype('float16'),adjacency=adj.cpu().numpy(),**{'global':g.cpu().numpy().astype('float16')})
        print('Cached teacher',sid,flush=True)
    dump(out/'metadata.json',meta)


def move(b,dev):return {k:v.to(dev) if torch.is_tensor(v) else v for k,v in b.items()}


def loader(root,split,batch,cache_path=None,shuffle=False):return DataLoader(ProjectionDataset(root,split,cache_path),batch_size=batch,shuffle=shuffle,num_workers=0)


def supervised(out,b,presence=True,uncertainty=True):
    target=b['layers']; pred=out['layers']; sig=out['sigma']; support=target>1e-4
    # source error + support-weighted error to avoid empty background dominating.
    e=(pred-target).abs(); per=e.mean((0,2,3)); roi=(e*support).sum((0,2,3))/support.sum((0,2,3)).clamp_min(1); loss=per.mean()+.5*roi.mean()
    pres=F.binary_cross_entropy_with_logits(out['support'],support.float()); nll=(.5*((pred-target)/sig).square()+sig.log()).mean(); cons=(pred.sum(1,keepdim=True)-b['mixed']).abs().mean()
    presence_loss=F.binary_cross_entropy_with_logits(out['image_presence'],support.any((-1,-2)).float()) if 'image_presence' in out else pred.new_zeros(())
    struct=(F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],target[:,:,:,1:]-target[:,:,:,:-1])+F.l1_loss(pred[:,:,1:]-pred[:,:,:-1],target[:,:,1:]-target[:,:,:-1]))/2
    intensity=F.l1_loss(torch.exp(-pred.sum(1,keepdim=True)),torch.exp(-b['mixed']))
    return loss+(.1*pres+.05*presence_loss if presence else 0)+(.02*nll if uncertainty else 0)+.1*cons+.05*struct+.05*intensity+.1*out['vq']


@torch.no_grad()
def validate(net,dl,dev,scale=1.,detailed=False,mask_only=False):
    net.eval(); records=[]; sec=0.
    for b in tqdm(dl,desc='Evaluate',leave=False):
        b=move(b,dev)
        if dev.type=='cuda':torch.cuda.synchronize()
        t=time.perf_counter(); out=net(b['mixed'])
        if dev.type=='cuda':torch.cuda.synchronize()
        sec+=time.perf_counter()-t
        if mask_only:
            p=out['support'].sigmoid(); out['layers']=p/p.sum(1,keepdim=True).clamp_min(1e-6)*b['mixed']
        records.extend(sample_metrics(out,b,scale,detailed=detailed))
    summary=summarize(records); summary['seconds_per_projection']=sec/len(records); return records,summary


@torch.no_grad()
def calibrate(net,dl,dev):
    # Fit one multiplicative uncertainty scale using validation data only.
    net.eval(); sums=torch.zeros(4,device=dev); counts=torch.zeros(4,device=dev)
    for b in dl:
        b=move(b,dev); o=net(b['mixed']); m=b['layers']>1e-4; q=((o['layers']-b['layers'])/o['sigma']).square(); sums+=(q*m).sum((0,2,3)); counts+=m.sum((0,2,3))
    scale=torch.where(counts>0,(sums/counts.clamp_min(1)).sqrt().clamp_min(.01),torch.ones_like(counts)); return scale.cpu().tolist()


def export_student(net,kw,a,root,epoch,scale=1.):
    return {'model':snapshot(net),'kwargs':kw,'mode':a.mode,'epoch':epoch,'train_ids':sorted(read_splits(root)['train']),'uncertainty_scale':scale,'mask_only':a.mask_only,'uncertainty_enabled':not a.no_uncertainty,'data_sha256':a.data_sha256}


def student(a):
    root=Path(a.root); dev=device(a); seed_all(a.seed); cp=Path(a.cache) if a.mode not in ('none','KD0') else None
    digest=fingerprint(root); a.data_sha256=digest
    if a.mode in ('KD4','KD5','KD6','KD7','full') and not a.advanced:raise ValueError('Enable --advanced for prototype/graph KD')
    if a.filter_mode=='F4' and cp is None:raise ValueError('F4 requires ray KD and teacher cache')
    if a.mode=='KD7' and a.extra_kd=='none':raise ValueError('Choose --extra-kd cwd or mgd separately')
    if cp:
        meta=json.loads((cp/'metadata.json').read_text()); assert meta['train_ids']==sorted(read_splits(root)['train']); assert meta['geometry']==json.loads((root/'geometry.json').read_text()); assert meta['channels']==a.channels; assert meta.get('data_sha256')==digest,'Cache fingerprint mismatch; regenerate in new folder'
    kw={'c':a.channels,'advanced':a.advanced,'exact':not a.direct,'vq':a.vq,'prototypes':a.prototypes,'backbone':a.backbone,'vqgan':a.vqgan,'vlm':a.vlm,'backbone_revision':a.backbone_revision,'vlm_revision':a.vlm_revision,'implementation':'v2','filter_mode':a.filter_mode,'graph_enabled':not a.no_graph,'random_edges':a.random_edges,'quantized':not a.continuous_only,'presence_enabled':not a.no_presence,'prompt':a.prompt,'multiview':a.multiview}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    # Resolve the exact pretrained revisions once, then load those versions on subsequent sessions.
    cfgfile=out/'config.json'
    if cfgfile.exists() and not a.no_resume:
        old=json.loads(cfgfile.read_text())['kwargs']
        for k in ['backbone_revision','vlm_revision']:
            if kw[k] is None:kw[k]=old.get(k)
    net=Student2D(**kw).to(dev)
    if net.vision is not None:kw['backbone_revision']=net.vision.resolved_revision or kw['backbone_revision']
    if net.vlm is not None:kw['vlm_revision']=net.vlm.resolved_revision or kw['vlm_revision']
    if a.init_checkpoint and not (out/'latest.pt').exists() and not (out/'previous.pt').exists():
        prior=load(a.init_checkpoint,'cpu')['model']; current=net.state_dict(); shared={k:v for k,v in prior.items() if k in current and v.shape==current[k].shape}; net.load_state_dict(shared,strict=False); print('Warm-started compatible tensors:',len(shared),'(not exact optimizer resume)')
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=a.lr)
    models={'student':net}; opts={'student':opt}
    disc=percept=None
    if a.vqgan:
        disc=PatchDiscriminator().to(dev); percept=Perceptual(a.perceptual).to(dev); models['discriminator']=disc; opts['discriminator']=torch.optim.AdamW(disc.parameters(),lr=a.lr,betas=(.5,.9))
    tr=ProjectionDataset(root,'train',cp); va=loader(root,'val',a.batch)
    cfg={'stage':'student','data':digest,'kwargs':kw,'mode':a.mode,'batch':a.batch,'lr':a.lr,'seed':a.seed,'kd_weight':a.kd_weight,'equivariance':a.equivariance,'perceptual':a.perceptual,'gan_weight':a.gan_weight,'gan_start':a.gan_start,'teacher_sha256':meta['teacher_sha256'] if cp else None,'extra_kd':a.extra_kd,'contrast':not a.no_contrast,'no_uncertainty':a.no_uncertainty,'mask_only':a.mask_only,'warmstart':hashlib.sha256(Path(a.init_checkpoint).read_bytes()).hexdigest() if a.init_checkpoint else None}
    j=Journal(out,cfg,models,opts,dev,a.save_steps,not a.no_resume)
    geom=json.loads((root/'geometry.json').read_text())
    for ep in range(j.state['epoch'],a.epochs):
        net.train(); batches=batch_indices(len(tr),a.batch,a.seed,ep); bar=tqdm(range(j.state['batch'],len(batches)),initial=j.state['batch'],total=len(batches),desc=f'Student {ep+1}/{a.epochs}')
        for idx in bar:
            b=move(default_collate([tr[i] for i in batches[idx]]),dev); o=net(b['mixed']); support=b['layers']>1e-4
            if a.mask_only:
                sup=F.binary_cross_entropy_with_logits(o['support'],support.float()); kd=sup.new_zeros(()); logs={}; loss=sup
            else:
                sup=supervised(o,b,not a.no_presence,not a.no_uncertainty); kd,logs=research_kd(o,b,a.mode,net,a.filter_mode=='F4',a.extra_kd); loss=sup+a.kd_weight*kd
            if a.advanced:
                pl,plogs=enhanced_prototype_loss(net.bank,o['unfiltered'],support,not a.no_contrast); loss=loss+.05*pl; logs.update(plogs)
                if not a.no_graph:
                    gs=F.binary_cross_entropy(o['graph_support'],support.float()); loss=loss+.05*gs; logs['graph_support']=gs
                if o['gates'] is not None:
                    gates=o['gates']; ent=-(gates*gates.clamp_min(1e-8).log()).sum(2).mean(); tv=(gates[:,:,:,:,1:]-gates[:,:,:,:,:-1]).abs().mean()+(gates[:,:,:,1:]-gates[:,:,:,:-1]).abs().mean(); loss=loss+.001*tv; logs.update(gate_entropy=ent,gate_tv=tv)
            if a.equivariance:
                kind=['flip','rotate','scale','translate'][j.state['step']%4]; eq,err=equivariance_loss(net,b['mixed'],o,kind); loss=loss+.1*eq; logs['equivariance']=err
            if a.multiview:
                paired=move(default_collate([tr.pair(i) for i in batches[idx]]),dev); mv=multiview_loss(net,o,b,paired,geom); loss=loss+.05*mv; logs['multiview']=mv
            if a.prompt:
                # CT-derived region prompts teach a soft 2D prompt branch; never used for validation/inference.
                prompt=F.avg_pool2d(support.float(),5,stride=1,padding=2)
                if j.state['step']%2==0:
                    h,w=support.shape[-2:]; yy,xx=torch.meshgrid(torch.arange(h,device=dev),torch.arange(w,device=dev),indexing='ij'); area=support.sum((-1,-2)).clamp_min(1); cx=(support*xx).sum((-1,-2))/area; cy=(support*yy).sum((-1,-2))/area; prompt=torch.exp(-((xx-cx[:,:,None,None])**2+(yy-cy[:,:,None,None])**2)/(2*max(h,w)**2*.01))*support.any((-1,-2))[:,:,None,None]
                po=net(b['mixed'],prompts=prompt); ploss=F.l1_loss(po['layers'],b['layers']); loss=loss+.05*ploss; logs['prompt_teacher']=ploss
            if a.vqgan:
                frac=b['layers']/b['mixed'].clamp_min(1e-6); real=torch.cat([display(b['mixed']),frac.reshape(-1,1,*frac.shape[-2:])],0).clamp(0,1)
                fake,_,_,vq,ids=net.codec(real); rec=F.l1_loss(fake,real); lp=percept(fake,real); adv=fake.new_zeros(()); dloss=fake.new_zeros(())
                if ep>=a.gan_start:
                    disc.train(); disc.requires_grad_(True); dopt=opts['discriminator']; dopt.zero_grad(); dloss=.5*(F.relu(1-disc(real)).mean()+F.relu(1+disc(fake.detach())).mean())
                    if not torch.isfinite(dloss):raise RuntimeError('Non-finite GAN discriminator loss')
                    dloss.backward(); torch.nn.utils.clip_grad_norm_(disc.parameters(),5); dopt.step(); disc.requires_grad_(False); adv=-disc(fake).mean()
                loss=loss+.2*(rec+.1*lp+vq+a.gan_weight*adv); logs.update(vqgan_recon=rec,vqgan_perceptual=lp,vqgan_codebook=vq,vqgan_generator=adv,vqgan_discriminator=dloss,codebook_used=ids.unique().numel())
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
            if a.advanced:
                net.bank.update(o['unfiltered'],support)
                if cp:net.teacher_bank.update(b['ray'],support)
            j.batch_done({'loss':loss,'supervised':sup,'kd':kd,**logs}); bar.set_postfix(loss=f'{loss.item():.4f}',kd=f'{kd.item():.4f}')
            if a.stop_at_step and j.state['step']>=a.stop_at_step:j.save(); return
        records,v=validate(net,va,dev,mask_only=a.mask_only); dump(out/f'validation_epoch_{ep+1:04d}.json',v); dump(out/f'validation_views_epoch_{ep+1:04d}.json',records)
        if v['mae']<j.state['best']:
            j.state['best']=v['mae']; atomic_save(out/'best.pt',export_student(net,kw,a,root,ep+1))
        j.finish_epoch({'val_mae':v['mae']})
    ck=load(out/'best.pt',dev); restore_model(net,ck['model']); scale=calibrate(net,va,dev) if not a.no_uncertainty and not a.mask_only else [1.]*4
    if not ck.get('calibrated',False):
        ck['uncertainty_scale']=scale; ck['calibrated']=not a.no_uncertainty and not a.mask_only; atomic_save(out/'best.pt',ck)
    dump(out/'validation.json',validate(net,va,dev,ck['uncertainty_scale'],mask_only=a.mask_only)[1]); print('Saved',out/'best.pt')


def frozen_student(path,dev):
    ck=load(path,dev); net=Student2D(**ck['kwargs']).to(dev); restore_model(net,ck['model']); net.eval().requires_grad_(False); return net,ck


def diffusion(a):
    root=Path(a.root); dev=device(a); seed_all(a.seed); net,ck=frozen_student(a.student,dev)
    if not net.use_vqgan:raise ValueError('Train a --vqgan student before latent diffusion.')
    assert ck['train_ids']==sorted(read_splits(root)['train'])
    kw={'c':net.c,'width':a.width,'steps':a.diffusion_steps}; den=LatentDenoiser(**kw).to(dev); opt=torch.optim.AdamW(den.parameters(),lr=a.lr); tr=ProjectionDataset(root,'train'); va=loader(root,'val',a.batch)
    cfg={'stage':'diffusion','data':fingerprint(root),'student_sha256':hashlib.sha256(Path(a.student).read_bytes()).hexdigest(),'kwargs':kw,'batch':a.batch,'lr':a.lr,'seed':a.seed}
    j=Journal(a.out,cfg,{'denoiser':den},{'optimizer':opt},dev,a.save_steps,not a.no_resume); out=Path(a.out)
    for ep in range(j.state['epoch'],a.epochs):
        den.train(); batches=batch_indices(len(tr),a.batch,a.seed,ep); bar=tqdm(range(j.state['batch'],len(batches)),total=len(batches),initial=j.state['batch'],desc=f'Diffusion {ep+1}/{a.epochs}')
        for idx in bar:
            b=move(default_collate([tr[i] for i in batches[idx]]),dev)
            with torch.no_grad():
                o=net(b['mixed']); frac=b['layers']/b['mixed'].clamp_min(1e-6); z=source_latents(net.codec,frac); cond=source_latents(net.codec,o['frac'])
            loss=den.loss(z,cond)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite diffusion loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(den.parameters(),5); opt.step(); j.batch_done({'noise_mse':loss}); bar.set_postfix(loss=f'{loss.item():.4f}')
            if a.stop_at_step and j.state['step']>=a.stop_at_step:j.save(); return
        # fixed validation RNG for reproducible sampling; restore training RNG after validation
        from organsep.checkpoint import rng_state,restore_rng
        r=rng_state(); seed_all(a.seed+123); den.eval(); es=[]
        with torch.no_grad():
            for b in tqdm(va,desc='Diffusion validation',leave=False):
                b=move(b,dev); o=net(b['mixed']); layers=decode_sources(net.codec,den.sample(source_latents(net.codec,o['frac'])),b['mixed']); es.extend((layers-b['layers']).abs().mean((1,2,3)).cpu().tolist())
        restore_rng(r); score=float(np.mean(es))
        if score<j.state['best']:
            j.state['best']=score; atomic_save(out/'best.pt',{'model':den.state_dict(),'kwargs':kw,'student_sha256':cfg['student_sha256'],'epoch':ep+1})
        j.finish_epoch({'val_mae':score})


class DiffusionInference(nn.Module):
    def __init__(self,net,den):super().__init__(); self.net=net; self.den=den
    @torch.no_grad()
    def forward(self,y):
        o=self.net(y); layers=decode_sources(self.net.codec,self.den.sample(source_latents(self.net.codec,o['frac'])),y); o['layers']=layers
        # The base student uncertainty is NOT calibrated for diffusion outputs.
        return o


def attach_diffusion(net,a,dev):
    if not getattr(a,'diffusion_checkpoint',None):return net
    ck=load(a.diffusion_checkpoint,dev)
    if ck['student_sha256']!=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest():raise RuntimeError('Diffusion checkpoint trained with a different student.')
    den=LatentDenoiser(**ck['kwargs']).to(dev); den.load_state_dict(ck['model']); den.eval(); return DiffusionInference(net,den).eval()


def evaluate(a):
    seed_all(42); dev=device(a); ck=load(a.checkpoint,dev); root=Path(a.root); assert ck['train_ids']==sorted(read_splits(root)['train']); net=Student2D(**ck['kwargs']).to(dev); restore_model(net,ck['model']); net=attach_diffusion(net,a,dev); dl=loader(root,a.split,a.batch); rec,s=validate(net,dl,dev,ck.get('uncertainty_scale',1.),detailed=True,mask_only=ck.get('mask_only',False));
    if a.diffusion_checkpoint or not ck.get('uncertainty_enabled',True) or ck.get('mask_only',False):
        # Base-student contour/uncertainty metrics are not valid for the generative variant.
        for r in rec:
            for k in list(r):
                if any(v in k for v in (['support_dice','brier','sensitivity','specificity','auroc','auprc','reliability','ece','image_presence'] if a.diffusion_checkpoint else [])+['coverage95','risk_at_','nll']):r.pop(k)
        sec=s['seconds_per_projection']; s=summarize(rec); s['seconds_per_projection']=sec; s['uncertainty_calibrated']=False
    if ck.get('data_sha256') and ck['data_sha256']!=fingerprint(root):raise RuntimeError('Evaluation dataset differs from training fingerprint; use external/robustness command')
    s['parameters']=sum(p.numel() for p in net.parameters()); s['trainable_parameters']=sum(p.numel() for p in net.parameters() if p.requires_grad)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); dump(out/'metrics.json',s); dump(out/'patient_bootstrap.json',patient_bootstrap(rec))
    keys=sorted(set().union(*(r.keys() for r in rec))); 
    with (out/'per_view.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rec)
    print(json.dumps(s,indent=2)); b=move(next(iter(dl)),dev); save_prediction(net,b['mixed'][:1],out/'example',ck.get('uncertainty_scale',1.),b['layers'][:1],mask_only=ck.get('mask_only',False))


@torch.no_grad()
def save_prediction(net,x,prefix,scale=1.,truth=None,prompts=None,known_absent=None,mask_only=False):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    net.eval(); o=net(x,prompts=prompts,known_absent=known_absent) if prompts is not None or known_absent is not None else net(x);
    if mask_only:
        p=o['support'].sigmoid(); o['layers']=p/p.sum(1,keepdim=True).clamp_min(1e-6)*x
    y=x[0,0].cpu().numpy(); layers=o['layers'][0].cpu().numpy(); unc=o['sigma'][0].cpu().numpy()*np.asarray(scale).reshape(-1,1,1) if isinstance(scale,(list,tuple)) else o['sigma'][0].cpu().numpy()*scale; support=o['support'][0].sigmoid().cpu().numpy(); rec=layers.sum(0); Path(prefix).parent.mkdir(parents=True,exist_ok=True)
    d={'mixed':y,'layers':layers,'reconstruction':rec,'support_probability':support,'sigma':unc,'base_student_uncertainty_only':isinstance(net,DiffusionInference)};
    if truth is not None:d['ground_truth']=truth[0].cpu().numpy()
    save_npz(str(prefix)+'.npz',**d)
    fig,ax=plt.subplots(2,4,figsize=(13,7)); panels=[y,*layers,rec,y,unc[:3].mean(0)]; titles=['Mixed','Heart','Lungs','Liver','Residual','Reconstructed','Support overlay','Mean named-organ uncertainty'];
    if isinstance(net,DiffusionInference):titles[-2]='Base student support'; titles[-1]='Base student uncertainty (not calibrated for diffusion)'
    for i,(a,p,t) in enumerate(zip(ax.flat,panels,titles)):
        a.imshow(p,cmap='magma' if i==7 else 'gray'); a.set_title(t); a.axis('off')
        if i==6:
            for k,c in enumerate(['red','cyan','orange']):
                if support[k].min()<.5<support[k].max():a.contour(support[k],levels=[.5],colors=[c],linewidths=.7)
    fig.tight_layout(); fig.savefig(str(prefix)+'.png',dpi=150); plt.close(fig)
    if truth is not None:
        gt=truth[0].cpu().numpy(); fig,ax=plt.subplots(3,4,figsize=(13,9)); err=np.abs(gt-layers)
        for k,name in enumerate(['Heart','Lungs','Liver','Residual']):
            vmax=max(float(gt[k].max()),float(layers[k].max()),1e-6)
            for row,arr,cmap,lim,label in [(0,gt[k],'gray',vmax,'Ground truth'),(1,layers[k],'gray',vmax,'Prediction'),(2,err[k],'magma',max(float(err[k].max()),1e-6),'Absolute error')]:
                im=ax[row,k].imshow(arr,cmap=cmap,vmin=0,vmax=lim); ax[row,k].set_title(name+' | '+label); ax[row,k].axis('off'); fig.colorbar(im,ax=ax[row,k],fraction=.046,pad=.04)
        fig.tight_layout(); fig.savefig(str(prefix)+'_comparison.png',dpi=180); plt.close(fig)


def infer(a):
    seed_all(42); dev=device(a); ck=load(a.checkpoint,dev); net=Student2D(**ck['kwargs']).to(dev); restore_model(net,ck['model']); net=attach_diffusion(net,a,dev); x=np.load(a.input)
    if isinstance(x,np.lib.npyio.NpzFile):x=x['mixed']
    x=torch.as_tensor(x,dtype=torch.float32,device=dev)
    if x.ndim==2:x=x[None,None]
    elif x.ndim==3:x=x[None]
    if x.ndim!=4 or x.shape[:2]!=(1,1) or not torch.isfinite(x).all() or (x<0).any():raise ValueError('Expected one calibrated nonnegative log-attenuation projection [H,W] or [1,H,W]')
    prompts=None; absent=None
    if a.prompts or a.points:
        if a.diffusion_checkpoint:raise ValueError('Prompt injection not supported in diffusion wrapper')
        if not net.use_prompt:raise ValueError('Checkpoint was not trained with --prompt')
        from organsep.protocol import detector_prompts
        prompts=detector_prompts(x,a.prompts,a.points)
    if a.absent:
        if a.diffusion_checkpoint:raise ValueError('Verified absence mask not supported in diffusion wrapper')
        absent=torch.tensor([[k in a.absent for k in ['heart','lungs','liver']]],device=dev)
    save_prediction(net,x,a.out,ck.get('uncertainty_scale',1.),prompts=prompts,known_absent=absent,mask_only=ck.get('mask_only',False))


def main():
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest='cmd',required=True)
    def sub(name,fn):q=subs.add_parser(name); q.set_defaults(fn=fn); return q
    def runtime(q):q.add_argument('--device',default='auto'); q.add_argument('--threads',type=int,default=2)
    def resumable(q):
        q.add_argument('--save-steps',type=int,default=1); q.add_argument('--no-resume',action='store_true'); q.add_argument('--stop-at-step',type=int,default=0,help='Testing: stop after a committed global step; rerun without this flag.')
    q=sub('download',download); q.add_argument('--out',default='data')
    q=sub('prepare',lambda a:prepare(a.raw,a.out,a.max_axis,a.min_ml,a.reject_border,a.seed,a.patient_map)); q.add_argument('--patient-map'); q.add_argument('--raw',required=True); q.add_argument('--out',required=True); q.add_argument('--max-axis',type=int,default=112); q.add_argument('--min-ml',type=float,default=30); q.add_argument('--reject-border',action='store_true'); q.add_argument('--seed',type=int,default=42)
    q=sub('synthetic',lambda a:synthetic(a.out,a.n,a.size,a.seed)); q.add_argument('--out',required=True); q.add_argument('--n',type=int,default=8); q.add_argument('--size',type=int,default=24); q.add_argument('--seed',type=int,default=42)
    q=sub('render',render); runtime(q); q.add_argument('--root',required=True); q.add_argument('--size',type=int,default=128); q.add_argument('--samples',type=int,default=192); q.add_argument('--chunk',type=int,default=512); q.add_argument('--angles',nargs='+',type=float,default=[0,15,-15,90]); q.add_argument('--geometry',choices=['cone','parallel'],default='cone'); q.add_argument('--mu-water',type=float,default=.02); q.add_argument('--backend',choices=['torch','diffdrr'],default='torch')
    q=sub('teacher',teacher); runtime(q); resumable(q); q.add_argument('--root',required=True); q.add_argument('--out',required=True); q.add_argument('--epochs',type=int,default=10); q.add_argument('--channels',type=int,default=16); q.add_argument('--patch',type=int,default=48); q.add_argument('--patches',type=int,default=4); q.add_argument('--organ-adapters',action='store_true'); q.add_argument('--lr',type=float,default=.001); q.add_argument('--seed',type=int,default=42)
    q=sub('cache',cache); runtime(q); q.add_argument('--root',required=True); q.add_argument('--teacher',required=True); q.add_argument('--out',required=True)
    q=sub('student',student); runtime(q); resumable(q); q.add_argument('--root',required=True); q.add_argument('--out',required=True); q.add_argument('--cache'); q.add_argument('--mode',choices=['none','global','ray','full']+[f'KD{i}' for i in range(8)],default='ray'); q.add_argument('--epochs',type=int,default=20); q.add_argument('--batch',type=int,default=2); q.add_argument('--channels',type=int,default=16); q.add_argument('--prototypes',type=int,default=4); q.add_argument('--lr',type=float,default=.001); q.add_argument('--kd-weight',type=float,default=.2); q.add_argument('--seed',type=int,default=42); q.add_argument('--advanced',action='store_true'); q.add_argument('--vq',action='store_true'); q.add_argument('--direct',action='store_true'); q.add_argument('--equivariance',action='store_true')
    q.add_argument('--backbone',choices=['cnn','convnext','rad-dino','dinov3'],default='cnn'); q.add_argument('--backbone-revision'); q.add_argument('--vqgan',action='store_true'); q.add_argument('--vlm',action='store_true'); q.add_argument('--vlm-revision'); q.add_argument('--perceptual',choices=['lpips','pyramid'],default='lpips'); q.add_argument('--gan-start',type=int,default=1); q.add_argument('--gan-weight',type=float,default=.1)
    q.add_argument('--filter-mode',choices=['F0','F1','F2','F3','F4'],default='F3'); q.add_argument('--extra-kd',choices=['none','cwd','mgd'],default='none'); q.add_argument('--no-graph',action='store_true'); q.add_argument('--random-edges',action='store_true'); q.add_argument('--no-contrast',action='store_true'); q.add_argument('--continuous-only',action='store_true'); q.add_argument('--no-presence',action='store_true'); q.add_argument('--no-uncertainty',action='store_true'); q.add_argument('--prompt',action='store_true'); q.add_argument('--multiview',action='store_true'); q.add_argument('--mask-only',action='store_true'); q.add_argument('--init-checkpoint');
    q=sub('diffusion',diffusion); runtime(q); resumable(q); q.add_argument('--root',required=True); q.add_argument('--student',required=True); q.add_argument('--out',required=True); q.add_argument('--epochs',type=int,default=20); q.add_argument('--batch',type=int,default=2); q.add_argument('--lr',type=float,default=.001); q.add_argument('--seed',type=int,default=42); q.add_argument('--width',type=int,default=64); q.add_argument('--diffusion-steps',type=int,default=100)
    q=sub('evaluate',evaluate); runtime(q); q.add_argument('--diffusion-checkpoint'); q.add_argument('--root',required=True); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True); q.add_argument('--split',choices=['val','test'],default='test'); q.add_argument('--batch',type=int,default=2)
    q=sub('infer',infer); runtime(q); q.add_argument('--diffusion-checkpoint'); q.add_argument('--checkpoint',required=True); q.add_argument('--input',required=True); q.add_argument('--out',required=True); q.add_argument('--prompts'); q.add_argument('--points'); q.add_argument('--absent',nargs='+',choices=['heart','lungs','liver']);
    from organsep.protocol import register_commands
    register_commands(sub,runtime)
    a=p.parse_args();
    if getattr(a,'save_steps',1)<1: p.error('--save-steps must be >=1')
    torch.set_num_threads(getattr(a,'threads',2)); a.fn(a)

if __name__=='__main__':main()
