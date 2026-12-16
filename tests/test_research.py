import tempfile,unittest,json
from pathlib import Path
import torch,numpy as np
from organsep.models import Student2D
from organsep.research import PrototypeBank,enhanced_prototype_loss,equivariance_loss
from organsep.losses import research_kd
from organsep.geometry import normalized_dlt,ransac_dlt,homography_errors,render_layers,anatomy_targets
from organsep.protocol import aggregate_external,detector_prompts
from organsep.metrics import sample_metrics,patient_bootstrap
from organsep.checkpoint import Journal,fingerprint
from organsep.data import make_splits,read_splits,save_npz
from experiments import experiment_matrix

class ResearchTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42);torch.set_num_threads(2)
    def batch(self):
        x=torch.rand(2,1,16,16); layer=torch.rand(2,4,16,16); layer=layer/layer.sum(1,keepdim=True)*x
        return {'mixed':x,'layers':layer,'ray':torch.randn(2,4,8,16,16),'global':torch.randn(2,4,8),'depth':torch.rand(2,4,16,16),'adjacency':torch.zeros(2,4,4),'subject':['s1','s2'],'view':['v0','v0']}
    def test_prototype_ema_resume(self):
        bank=PrototypeBank(8,4); f=torch.randn(2,4,8,8,8); m=torch.ones(2,4,8,8,dtype=torch.bool); bank.update(f,m);self.assertTrue(bank.ready.all()); self.assertTrue((bank.occupancy.sum(1)>0).all());old=bank.centers.clone();bank.update(torch.randn_like(f),m);self.assertFalse(torch.equal(old,bank.centers));self.assertTrue(torch.allclose(bank.centers.norm(dim=-1),torch.ones(4,4),atol=1e-5));
    def test_all_filters_and_kd(self):
        b=self.batch()
        for fm in ['F0','F1','F2','F3','F4']:
            m=Student2D(c=8,advanced=True,implementation='v2',filter_mode=fm); o=m(b['mixed']); self.assertTrue(torch.allclose(o['layers'].sum(1,keepdim=True),b['mixed'],atol=1e-6));
            if fm=='F0':self.assertIsNone(o['gates'])
            else:self.assertTrue(torch.allclose(o['gates'].sum(2),torch.ones_like(o['gates'][:,:,0]),atol=1e-6))
            for level in range(8):
                for extra in (['cwd','mgd'] if level==7 else ['none']):
                    loss,logs=research_kd(o,b,f'KD{level}',m,fm=='F4',extra);self.assertTrue(torch.isfinite(loss));
                    if level==7:self.assertIn(extra,logs)
                    if fm=='F4' and level>=2:self.assertIn('filterkd',logs)
            l,_=research_kd(o,b,'KD7',m,fm=='F4','mgd'); pl,_=enhanced_prototype_loss(m.bank,o['unfiltered'],b['layers']>1e-4);(l+pl+o['layers'].mean()).backward();self.assertIsNotNone(m.enc[0].weight.grad)
    def test_equivariance_prompt_absent(self):
        b=self.batch(); m=Student2D(c=8,advanced=True,implementation='v2',prompt=True); o=m(b['mixed']);
        for kind in ['flip','rotate','scale','translate']:
            loss,err=equivariance_loss(m,b['mixed'],o,kind);self.assertTrue(torch.isfinite(loss));self.assertGreaterEqual(float(err),0.)
        out=m(b['mixed'],known_absent=torch.tensor([[1,0,0],[0,1,0]],dtype=torch.bool));self.assertEqual(float(out['layers'][0,0].abs().max()),0.);self.assertEqual(float(out['layers'][1,1].abs().max()),0.);self.assertTrue(torch.allclose(out['layers'].sum(1,keepdim=True),b['mixed'],atol=1e-6))
    def test_depth_and_dlt(self):
        mu=torch.ones(8,8,8)*.02; lab=torch.zeros(8,8,8,dtype=torch.long);lab[4:]=1; y,s,e=render_layers(mu,lab,[2]*3,size=8,samples=32);depth,adj=anatomy_targets(mu,lab,[2]*3,s,size=8,samples=32);self.assertEqual(tuple(depth.shape),(4,8,8));self.assertEqual(float(adj[0,1]),1.);self.assertEqual(float(adj[1,0]),1.)
        rng=np.random.default_rng(4);src=rng.uniform(-10,10,(16,2));dst=src+[4,-3];dst[-2:]+=20;H,ok,e=ransac_dlt(src,dst,.01,200);self.assertEqual(int(ok.sum()),14);self.assertLess(float(e[ok].max()),1e-8)
    def test_external_aggregation_and_metrics(self):
        b=self.batch();p=b['layers'][0];t=p.clone();pairs=aggregate_external(p,t,'ct-org');self.assertEqual(set(pairs),{'lungs','liver','unresolved'});self.assertTrue(torch.equal(pairs['unresolved'][0],p[0]+p[3]));self.assertEqual(set(aggregate_external(p,t,'amos22')),{'liver','unresolved'});m=Student2D(c=8,implementation='v2');o=m(b['mixed']);r=sample_metrics({k:v.detach() if torch.is_tensor(v) else v for k,v in o.items()},b,scale=[1]*4);self.assertIn('heart_ssim',r[0]);self.assertEqual(patient_bootstrap(r)['mae']['groups'],2)
    def test_patient_split_content_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); mp=p/'map.csv';mp.write_text('subject,patient\n'+''.join(f's{i},p{i//2}\n' for i in range(12)));cases=[f's{i}' for i in range(12)];make_splits(cases,p,42,mp);read_splits(p)
            for s in cases:save_npz(p/'volumes'/f'{s}.npz',hu=np.zeros(1))
            a=fingerprint(p);save_npz(p/'volumes'/'s0.npz',hu=np.ones(1));self.assertNotEqual(a,fingerprint(p))
    def test_teacher_adapters_and_convnext(self):
        from organsep.models import Teacher3D
        from organsep.geometry import ray_teacher
        t=Teacher3D(8,True); x=torch.rand(1,1,8,8,8); pred,f=t(x); target=torch.randint(0,4,(8,8,8)); one=torch.nn.functional.one_hot(target,4).movedim(-1,0).float()[None]; loss=torch.nn.functional.binary_cross_entropy_with_logits(t.organ_logits(f),one);loss.backward();self.assertIsNotNone(t.organ_projections[0].weight.grad)
        mu=torch.ones(8,8,8)*.02; y,ys,_=render_layers(mu,target,[2]*3,size=8,samples=32); r,g=ray_teacher(f[0].detach(),mu,target,[2]*3,ys,adapters=t.organ_projections,size=8,samples=32);self.assertEqual(tuple(r.shape),(4,8,8,8))
        net=Student2D(c=8,backbone='convnext',implementation='v2'); y=torch.rand(1,1,16,16); self.assertTrue(torch.allclose(net(y)['layers'].sum(1,keepdim=True),y,atol=1e-6))
    def test_ablation_matrix(self):
        m=experiment_matrix('cnn',False,False,['full','kd','filters','backbones','components']);self.assertIn('KD7_mgd',m);self.assertIn('F4',m);self.assertIn('B12_multiview',m);self.assertIn('backbone_dinov3',m);self.assertEqual(m['F3'][:-1],m['F4'][:-1]);self.assertIn('--direct',m['B0'])

if __name__=='__main__':unittest.main()
