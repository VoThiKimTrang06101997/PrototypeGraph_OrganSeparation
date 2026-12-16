"""Crash-safe local/Drive checkpoints. Only load checkpoints you created/trust."""
import os, json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm


def atomic_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def atomic_save(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('wb') as f:torch.save(obj,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def snapshot(model):
    # Re-download frozen pretrained backbones by recorded revisions; do not duplicate them every step.
    return {k:v for k,v in model.state_dict().items() if not k.startswith(('vision.model.','vlm.model.'))}

def restore_model(model,state):
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys or any(not k.startswith(('vision.model.','vlm.model.')) for k in result.missing_keys):
        raise RuntimeError(f'Incompatible checkpoint: {result}')

def rng_state():
    n=np.random.get_state(); return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),n[2],n[3],n[4]],'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(r):
    random.setstate(r['python']); n=r['numpy']; np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4])); torch.set_rng_state(r['torch'].cpu())
    if torch.cuda.is_available() and r['cuda'] and len(r['cuda'])==torch.cuda.device_count():torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])

def fingerprint(root,include_projections=True):
    """Content hash, not just file names. Only active split cases are hashed."""
    p=Path(root); h=hashlib.sha256(); split=json.loads((p/'splits.json').read_text()) if (p/'splits.json').exists() else None
    for name in ['splits.json','patient_groups.json','geometry.json'] if include_projections else ['splits.json','patient_groups.json']:
        if (p/name).exists():h.update(name.encode()); h.update((p/name).read_bytes())
    if split:
        files=[]
        for sid in sorted(set(sum(split.values(),[]))):
            files.append(p/'volumes'/f'{sid}.npz')
            if include_projections:files.extend(sorted((p/'projections'/sid).glob('*.npz')))
        for f in tqdm(files,desc='Verify dataset fingerprint',leave=False):
            h.update(str(f.relative_to(p)).encode())
            with f.open('rb') as r:
                for chunk in iter(lambda:r.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

class Journal:
    def __init__(self,folder,config,models,opts,device,save_steps=1,resume=True):
        self.folder=Path(folder); self.folder.mkdir(parents=True,exist_ok=True); self.config=config; self.models=models; self.opts=opts; self.device=device; self.save_steps=save_steps
        self.state={'epoch':0,'batch':0,'step':0,'sums':{},'count':0,'history':[],'best':float('inf')}
        existing=[self.folder/'latest.pt',self.folder/'previous.pt']
        if any(p.exists() for p in existing) and not resume:raise RuntimeError('Existing checkpoints: use a new run directory or resume.')
        if resume:
            loaded=False; errors=[]
            for p in existing:
                if not p.exists():continue
                try: ck=torch.load(p,map_location='cpu',weights_only=True)
                except Exception as e:errors.append(f'{p}: {e}'); continue
                if ck['config']!=config:raise RuntimeError(f'Run configuration differs: {p}. Choose a new run directory.')
                for k,m in models.items():restore_model(m,ck['models'][k])
                for k,o in opts.items():o.load_state_dict(ck['optimizers'][k])
                self.state=ck['state']; restore_rng(ck['rng']); loaded=True
                if p.name=='previous.pt' and existing[0].exists():existing[0].unlink()
                print(f'Resumed {p}: epoch={self.state["epoch"]}, next_batch={self.state["batch"]}, step={self.state["step"]}',flush=True); break
            if not loaded and errors:raise RuntimeError('Cannot resume any saved checkpoint: '+str(errors))
        atomic_json(self.folder/'config.json',config); atomic_json(self.folder/'history.json',self.state['history'])
        log=self.folder/'steps.jsonl'
        if log.exists():
            kept={}
            for line in log.read_text().splitlines():
                try:
                    row=json.loads(line)
                    if row['step']<=self.state['step']:kept[row['step']]=row
                except (ValueError,KeyError):pass
            tmp=log.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(kept[k])+'\n' for k in sorted(kept))); os.replace(tmp,log)
    def save(self,epoch_end=False):
        s=self.state; ck={'config':self.config,'state':s,'models':{k:snapshot(m) for k,m in self.models.items()},'optimizers':{k:o.state_dict() for k,o in self.opts.items()},'rng':rng_state()}
        # Alternating two validated generations; keep old checkpoint while writing new one.
        latest=self.folder/'latest.pt'; prev=self.folder/'previous.pt'
        if latest.exists():os.replace(latest,prev)
        atomic_save(latest,ck)
        if epoch_end:atomic_save(self.folder/f'epoch_{s["epoch"]:04d}.pt',ck)
        atomic_json(self.folder/'history.json',s['history'])
        atomic_json(self.folder/'progress.json',{k:v for k,v in s.items() if k not in ('best','history')})
    def batch_done(self,logs):
        s=self.state; s['step']+=1; s['batch']+=1; s['count']+=1
        for k,v in logs.items():s['sums'][k]=s['sums'].get(k,0.)+float(v.detach() if torch.is_tensor(v) else v)
        # persist metrics for every committed step, idempotently named files are avoided by using a single JSONL log.
        with (self.folder/'steps.jsonl').open('a') as f:f.write(json.dumps({'step':s['step'],'epoch':s['epoch']+1,'batch':s['batch'],**{k:float(v.detach() if torch.is_tensor(v) else v) for k,v in logs.items()}},allow_nan=False)+'\n'); f.flush()
        if s['step']%self.save_steps==0:self.save()
    def finish_epoch(self,extra=None):
        s=self.state; row={'epoch':s['epoch']+1,**{k:v/max(s['count'],1) for k,v in s['sums'].items()},**(extra or {})}; s['history'].append(row); s['epoch']+=1; s['batch']=0; s['sums']={}; s['count']=0; self.save(epoch_end=True); print(row,flush=True)

def batch_indices(n,batch,seed,epoch):
    g=torch.Generator().manual_seed(seed+epoch); ids=torch.randperm(n,generator=g).tolist(); return [ids[i:i+batch] for i in range(0,n,batch)]
