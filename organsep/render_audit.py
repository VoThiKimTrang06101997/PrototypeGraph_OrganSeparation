"""Independent constant-volume geometry checks and optional DiffDRR comparison."""
import argparse,json
from pathlib import Path
import torch
from .geometry import project,render_layers,ray_teacher
from .checkpoint import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--diffdrr',action='store_true');p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(2);dev=a.device; v=torch.full((1,10,10,10),.02,device=dev); result={}
    for backend in ['torch']+(['diffdrr'] if a.diffdrr else []):
        x=project(v,[2,2,2],size=9,samples=128,geometry='parallel',backend=backend); expected=.4; error=abs(float(x[0,4,4])-expected); assert error<1e-3,(backend,error)
        torch.manual_seed(7); mu=torch.rand(10,10,10,device=dev)*.02; lab=torch.randint(0,4,mu.shape,device=dev); kw=dict(size=12,samples=128,angle=20,backend=backend); y,ys,e=render_layers(mu,lab,[2,2,2],**kw); t,_=ray_teacher(torch.ones(4,*mu.shape,device=dev),mu,lab,[2,2,2],ys,**kw); mask=ys[:,None].expand_as(t)>1e-6; assert torch.allclose(t[mask],torch.ones_like(t[mask]),atol=1e-4); result[backend]={'constant_cube_abs_error':error,'source_conservation_max':e,'constant_teacher_verified':True}
    atomic_json(a.out,result);print(result)
if __name__=='__main__':main()
