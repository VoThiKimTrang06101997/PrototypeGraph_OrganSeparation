import unittest
import torch
from organsep.geometry import project, render_layers, ray_teacher
from organsep.models import Student2D

class GeometryTests(unittest.TestCase):
    def test_parallel_constant_cube(self):
        # 10 voxels at 2 mm; central ray length 20 mm.
        v=torch.full((1,10,10,10),.02)
        y=project(v,[2,2,2],size=9,samples=64,geometry='parallel')
        self.assertAlmostEqual(y[0,4,4].item(),.4,places=5)
    def test_layers_and_teacher(self):
        torch.manual_seed(7)
        mu=torch.rand(12,12,12)*.02; lab=torch.randint(0,4,mu.shape)
        cfg=dict(size=12,samples=40,geometry='cone',angle=25)
        y,l,e=render_layers(mu,lab,[2,2,2],**cfg)
        self.assertLess(e,1e-5)
        t,g=ray_teacher(torch.ones(8,*mu.shape),mu,lab,[2,2,2],l,**cfg)
        support=l[:,None].expand_as(t)>1e-6
        self.assertTrue(torch.allclose(t[support],torch.ones_like(t[support]),atol=1e-5))
        self.assertTrue(torch.allclose(g,torch.ones_like(g),atol=1e-5))
    def test_student_conservation(self):
        m=Student2D(c=8,advanced=True,vq=True)
        y=torch.rand(2,1,23,25)
        o=m(y)
        self.assertTrue(torch.all(o['layers']>=0))
        self.assertTrue(torch.allclose(o['layers'].sum(1,keepdim=True),y,atol=1e-6))

if __name__=='__main__':
    torch.set_num_threads(2); unittest.main()
