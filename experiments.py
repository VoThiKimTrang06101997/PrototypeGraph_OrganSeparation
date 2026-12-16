"""Reproducible experiment matrix. Each name has its own checkpoint directory.
All ablations use the same prepared dataset, train IDs, seed and epoch budget.
Changing architecture changes effective trainable parameter counts; report them.
"""
import argparse,json,subprocess,sys
from pathlib import Path
from organsep.checkpoint import atomic_json


def experiment_matrix(backbone='rad-dino',use_vlm=True,use_vqgan=True,groups=('full',)):
    # All cumulative KD controls have the same architecture; extra KD variants
    # change exactly the intended objective. VQ and filter KD ablate separately.
    base=['--advanced','--backbone',backbone,'--equivariance']+(['--vqgan'] if use_vqgan else [])+(['--vlm'] if use_vlm else [])
    configs={}
    if 'full' in groups:configs['full_'+backbone]=base+['--mode','full','--filter-mode','F4','--prompt','--multiview']
    if 'kd' in groups:
        for k in range(7):configs[f'KD{k}']=base+['--mode',f'KD{k}','--filter-mode','F3']
        for extra in ['cwd','mgd']:configs[f'KD7_{extra}']=base+['--mode','KD7','--extra-kd',extra,'--filter-mode','F3']
        configs['KD7_vqgan_toggle']=[x for x in base if x!='--vqgan']+(['--vqgan'] if not use_vqgan else [])+['--mode','KD6','--filter-mode','F3']
    if 'filters' in groups:
        for f in range(5):configs[f'F{f}']=base+['--mode','KD2','--filter-mode',f'F{f}']
    if 'backbones' in groups:
        for b in ['cnn','convnext','rad-dino','dinov3']:
            configs['backbone_'+b]=['--advanced','--equivariance','--mode','KD2','--filter-mode','F3','--backbone',b]+(['--vqgan'] if use_vqgan else [])
    if 'components' in groups:
        plain=['--mode','KD0','--filter-mode','F0','--backbone','cnn']
        adv=plain+['--advanced','--no-graph']
        configs.update(B0=plain+['--direct','--no-presence','--no-uncertainty'],B1=plain+['--no-presence','--no-uncertainty'],B2=adv+['--prototypes','1','--no-contrast','--no-presence','--no-uncertainty'])
        for m in [2,4,8]:configs[f'B3_M{m}']=adv+['--prototypes',str(m),'--no-contrast','--no-presence','--no-uncertainty']
        configs['B4']=adv+['--no-presence','--no-uncertainty']
        b5=plain+['--advanced'];configs['B5']=b5+['--no-presence','--no-uncertainty'];configs['B5_random_edges']=configs['B5']+['--random-edges'];configs['B6']=b5+['--no-uncertainty'];configs['B7']=b5
        configs['B8']=b5+['--vqgan','--continuous-only'];configs['B9']=b5+['--vqgan'];configs['B10_point_region']=b5+['--prompt'];configs['B10_text']=b5+['--vlm'];configs['B11_diffusion_student']=b5+['--vqgan'];configs['B12_equivariance']=b5+['--equivariance'];configs['B12_multiview']=b5+['--multiview'];configs['mask_only']=plain+['--mask-only','--no-uncertainty']
    return configs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--cache',required=True);p.add_argument('--runs',required=True);p.add_argument('--results',required=True);p.add_argument('--groups',nargs='+',choices=['full','kd','filters','backbones','components'],default=['full']);p.add_argument('--backbone',default='rad-dino',choices=['cnn','convnext','rad-dino','dinov3']);p.add_argument('--no-vlm',action='store_true');p.add_argument('--no-vqgan',action='store_true');p.add_argument('--epochs',type=int,default=20);p.add_argument('--diffusion-epochs',type=int,default=20);p.add_argument('--diffusion-steps',type=int,default=100);p.add_argument('--batch',type=int,default=2);p.add_argument('--channels',type=int,default=16);p.add_argument('--seed',type=int,default=42);p.add_argument('--save-steps',type=int,default=1);p.add_argument('--device',default='auto');p.add_argument('--perceptual',choices=['pyramid','lpips'],default='lpips');p.add_argument('--gan-start',type=int,default=1);p.add_argument('--select',nargs='+');p.add_argument('--plan-only',action='store_true');p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--run-diffusion',action='store_true');a=p.parse_args()
    plan=experiment_matrix(a.backbone,not a.no_vlm,not a.no_vqgan,a.groups)
    if a.select:
        missing=set(a.select)-set(plan)
        if missing:raise ValueError(f'Unknown experiments: {missing}')
        plan={k:plan[k] for k in a.select}
    root=Path(a.runs);root.mkdir(parents=True,exist_ok=True);atomic_json(root/'experiment_plan.json',plan);print(json.dumps(plan,indent=2))
    if a.plan_only:return
    def run(*args):subprocess.run([sys.executable,str(Path(__file__).with_name('run.py')),*map(str,args)],check=True)
    import csv
    results=Path(a.results);results.mkdir(parents=True,exist_ok=True); rows=[]
    for name,flags in plan.items():
        print('\n=== EXPERIMENT',name,'===',flush=True); out=root/name; dest=results/name
        run('student','--root',a.root,'--cache',a.cache,'--out',out,'--epochs',a.epochs,'--batch',a.batch,'--channels',a.channels,'--seed',a.seed,'--save-steps',a.save_steps,'--device',a.device,'--perceptual',a.perceptual,'--gan-start',a.gan_start,*flags)
        run('evaluate','--root',a.root,'--checkpoint',out/'best.pt','--out',dest,'--device',a.device,'--batch',a.batch,'--split',a.split)
        rows.append({'experiment':name,**json.loads((dest/'metrics.json').read_text())})
        if a.run_diffusion and (name.startswith('full_') or name=='B11_diffusion_student') and '--vqgan' in flags:
            d=root/(name+'_diffusion'); dr=results/(name+'_diffusion');run('diffusion','--root',a.root,'--student',out/'best.pt','--out',d,'--epochs',a.diffusion_epochs,'--diffusion-steps',a.diffusion_steps,'--batch',a.batch,'--save-steps',a.save_steps,'--device',a.device,'--seed',a.seed);run('evaluate','--root',a.root,'--checkpoint',out/'best.pt','--diffusion-checkpoint',d/'best.pt','--out',dr,'--device',a.device,'--split',a.split);rows.append({'experiment':d.name,**json.loads((dr/'metrics.json').read_text())})
        keys=sorted(set().union(*(r.keys() for r in rows))); temp=results/'comparison.tmp';
        with temp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
        temp.replace(results/'comparison.csv')
if __name__=='__main__':main()
