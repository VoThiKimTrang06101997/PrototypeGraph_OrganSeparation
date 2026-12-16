import csv
import os
from tqdm.auto import tqdm
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

LUNGS=['lung_upper_lobe_left','lung_lower_lobe_left','lung_upper_lobe_right','lung_middle_lobe_right','lung_lower_lobe_right']


def save_npz(path, **kwargs):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**kwargs); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def prepare(root, out, max_axis=112, min_ml=30, reject_border=False, seed=42, patient_map=None):
    """Preprocess existing masks in canonical RAS; no manual labels generated.
    Coverage checks are heuristics, not certified complete-organ coverage.
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
    from scipy.ndimage import binary_erosion
    root,out=Path(root),Path(out); out.mkdir(parents=True,exist_ok=True)
    cases=[]; audit=[]
    paths=sorted(root.rglob('ct.nii.gz'))
    if not paths: raise FileNotFoundError(f'No ct.nii.gz in {root}; extract archive first')
    for ct_path in tqdm(paths,desc="Preprocess CT"):
        sid=ct_path.parent.name; row={'subject':sid,'status':'rejected','reason':'','border_organs':'','volumes_ml':''}
        try:
            seg=ct_path.parent/'segmentations'; files=[seg/(n+'.nii.gz') for n in ['heart',*LUNGS,'liver']]
            if not all(p.exists() for p in files): raise ValueError('missing named masks')
            im=nib.as_closest_canonical(nib.load(str(ct_path)))
            # Conservative axis-aligned spacing, capped volume dimensions, no cropping.
            extent=np.asarray(im.shape[:3])*np.asarray(im.header.get_zooms()[:3]); sp=max(float(extent.max())/(max_axis-2),float(min(im.header.get_zooms()[:3])))
            ct=resample_to_output(im,voxel_sizes=(sp,sp,sp),order=1,cval=-1000)
            hu=np.asarray(ct.dataobj,dtype=np.float32); hu=np.nan_to_num(hu,nan=-1000).clip(-1000,4000)
            masks=[]
            for p in files:
                m=nib.load(str(p)); m=resample_from_to(m,(ct.shape,ct.affine),order=0,cval=0)
                masks.append(np.asarray(m.dataobj)>0)
            heart=masks[0]; left=masks[1]|masks[2]; right=masks[3]|masks[4]|masks[5]; lung=left|right; liver=masks[6]
            groups=[heart,lung,liver]; volumes=[float(m.sum()*sp**3/1000) for m in groups]; row['volumes_ml']=json.dumps(volumes)
            if any(v<min_ml for v in volumes) or min(left.sum(),right.sum())*sp**3/1000<min_ml: raise ValueError('insufficient organ occupancy')
            edge=np.ones_like(heart); edge[1:-1,1:-1,1:-1]=False
            border=[n for n,m in zip(['heart','lung','liver'],groups) if (m&edge).any()]; row['border_organs']=','.join(border)
            if reject_border and border: raise ValueError('organ mask touches CT grid boundary')
            overlap=int((np.stack(groups).sum(0)>1).sum()); row['overlap_voxels']=overlap
            # Documented priority heart > lung > liver > remainder.
            lab=np.full(hu.shape,3,np.uint8); lab[liver]=2; lab[lung]=1; lab[heart]=0
            if not all((lab==k).any() for k in range(4)): raise ValueError('empty exclusive group')
            if sid in cases: raise ValueError('duplicate subject ID')
            save_npz(out/'volumes'/f'{sid}.npz',hu=hu.transpose(2,1,0),labels=lab.transpose(2,1,0),spacing=np.array([sp]*3,np.float32),affine=ct.affine)
            cases.append(sid); row['status']='accepted'; row['reason']='occupancy-screened; completeness unverified' if not reject_border else 'occupancy/border screened; completeness unverified'
        except Exception as e: row['reason']=str(e)
        audit.append(row); print(sid,row['status'],row['reason'],flush=True)
    with open(out/'audit.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['subject','status','reason','border_organs','volumes_ml','overlap_voxels']); w.writeheader(); w.writerows(audit)
    make_splits(cases,out,seed,patient_map)


def make_splits(cases,out,seed=42,patient_map=None):
    if len(cases)<5: raise RuntimeError(f'Only {len(cases)} eligible subjects; need >=5 (inspect audit.csv).')
    from .checkpoint import atomic_json
    if patient_map:
        with open(patient_map,newline='') as f: mapping={r['subject']:r['patient'] for r in csv.DictReader(f)}
        if any(s not in mapping or not mapping[s] for s in cases):raise ValueError('Patient mapping incomplete')
        verified=True
    else:
        mapping={s:s for s in cases}; verified=False
        print('WARNING: scan-disjoint split; independent patient IDs not verified (except phantoms). Supply --patient-map CSV for patient-disjoint claims.')
    groups={}
    for s in cases:groups.setdefault(mapping[s],[]).append(s)
    ids=sorted(groups); random.Random(seed).shuffle(ids); n=len(ids)
    if n<5:raise ValueError('Need >=5 patient groups')
    nv=max(1,round(n*.15)); nt=max(1,round(n*.15)); splitids={'train':ids[:n-nv-nt],'val':ids[n-nv-nt:n-nt],'test':ids[n-nt:]}
    splits={k:[s for i in v for s in sorted(groups[i])] for k,v in splitids.items()}
    atomic_json(Path(out)/'patient_groups.json',{'verified_patient_mapping':verified,'mapping':{s:mapping[s] for s in cases}})
    (Path(out)/'splits.json').write_text(json.dumps(splits,indent=2)); print({k:len(v) for k,v in splits.items()}); return splits


def read_splits(root):
    s=json.loads((Path(root)/'splits.json').read_text()); assert not (set(s['train'])&set(s['val']) or set(s['train'])&set(s['test']) or set(s['val'])&set(s['test']))
    mp=Path(root)/'patient_groups.json'
    if mp.exists():
        m=json.loads(mp.read_text())['mapping']; p=[{m[x] for x in s[k]} for k in ['train','val','test']]; assert not(p[0]&p[1] or p[0]&p[2] or p[1]&p[2])
    return s


def volume(root,sid):
    with np.load(Path(root)/'volumes'/f'{sid}.npz') as a:
        return torch.from_numpy(a['hu'].copy()).float(),torch.from_numpy(a['labels'].copy()).long(),a['spacing'].tolist()


class ProjectionDataset(Dataset):
    def __init__(self,root,split,teacher_cache=None):
        self.root=Path(root); self.split=split; self.cache=Path(teacher_cache) if teacher_cache else None
        mp=self.root/'patient_groups.json'; self.patient_map=json.loads(mp.read_text())['mapping'] if mp.exists() else {}
        if self.cache and split!='train': raise ValueError('Teacher cache is training-only')
        self.paths=[]
        for s in read_splits(root)[split]: self.paths.extend(sorted((self.root/'projections'/s).glob('*.npz')))
        if not self.paths: raise RuntimeError(f'No projections for {split}')
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        p=self.paths[i]
        with np.load(p) as a:
            item={k:torch.from_numpy(a[k].copy()).float() for k in ['mixed','layers']}
            item['angle']=torch.tensor(float(a['angle']))
            if 'extent' in a:item['extent']=torch.from_numpy(a['extent'].copy()).float()
        item['subject']=p.parent.name; item['patient']=self.patient_map.get(p.parent.name,p.parent.name); item['view']=p.stem
        if self.cache:
            with np.load(self.cache/p.parent.name/p.name) as a:
                item.update({k:torch.from_numpy(a[k].copy()).float() for k in ['ray','global','depth','adjacency'] if k in a})
        return item
    def pair(self,i):
        candidates=[j for j,p in enumerate(self.paths) if p.parent==self.paths[i].parent and j!=i]
        if not candidates:raise ValueError('Multi-view requires >=2 projections for each training CT')
        return self[random.choice(candidates)]


def synthetic(out,n=8,size=24,seed=42):
    """Toy phantoms for smoke testing only, not patient data or scientific results."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(seed)
    z,y,x=np.meshgrid(*[np.linspace(-1,1,size)]*3,indexing='ij'); cases=[]
    for i in range(n):
        shift=rng.uniform(-.08,.08,3); xx=x-shift[0]; yy=y-shift[1]; zz=z-shift[2]
        body=(xx/.9)**2+(yy/.8)**2+(zz/.95)**2<1; hu=np.where(body,35.,-1000.).astype(np.float32); lab=np.full(hu.shape,3,np.uint8)
        heart=((xx+.08)/.31)**2+((yy+.25)/.25)**2+((zz-.12)/.35)**2<1
        lung=(((abs(xx)-.43)/.32)**2+((yy-.15)/.39)**2+((zz-.23)/.64)**2<1)
        liver=((xx+.24)/.55)**2+((yy-.04)/.49)**2+((zz+.48)/.28)**2<1
        for k,m,h in [(2,liver,65),(1,lung,-700),(0,heart,55)]: lab[m&body]=k; hu[m&body]=h
        hu[body]+=rng.normal(0,15,body.sum()); sid=f'toy{i:03}'; cases.append(sid); save_npz(out/'volumes'/f'{sid}.npz',hu=hu,labels=lab,spacing=np.array([6.,6.,6.],np.float32))
    make_splits(cases,out,seed)
