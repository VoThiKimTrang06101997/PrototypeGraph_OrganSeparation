"""Optional realistic domain preview, separate CUDA environment.
Do not use this polychromatic output as exact additive source-layer labels.
Targets require separate geometry and material/spectrum calibration.
API: DeepDRR 1.1.0a3 docs https://deepdrr.readthedocs.io/README.html
"""
import argparse
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ct',required=True);p.add_argument('--out',required=True);p.add_argument('--alpha',type=float,default=0);p.add_argument('--beta',type=float,default=0);a=p.parse_args()
    from deepdrr import Volume,MobileCArm
    from deepdrr.projector import Projector
    import matplotlib.pyplot as plt
    ct=Volume.from_nifti(a.ct); carm=MobileCArm(); out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with Projector(ct,carm=carm) as projector:
        ct.orient_patient(head_first=True,supine=True);ct.place_center(carm.isocenter_in_world);carm.move_to(alpha=a.alpha,beta=a.beta,degrees=True); image=np.asarray(projector())
    np.save(str(out)+'.npy',image);plt.imsave(str(out)+'.png',image,cmap='gray')
    print('Domain preview only; not calibrated additive attenuation GT.')
if __name__=='__main__':main()
