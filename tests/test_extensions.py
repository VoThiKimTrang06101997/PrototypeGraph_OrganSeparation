import tempfile
import unittest
import torch
from organsep.extensions import VQGAN, PatchDiscriminator, Perceptual, LatentDenoiser, decode_sources, source_latents
from organsep.models import Student2D
from organsep.checkpoint import Journal, batch_indices

class ExtensionTests(unittest.TestCase):
    def test_gan_and_diffusion_conservation(self):
        torch.manual_seed(5)
        m=Student2D(c=8,advanced=True,vqgan=True)
        x=torch.rand(2,1,17,19); out=m(x)
        self.assertTrue(torch.allclose(out['layers'].sum(1,keepdim=True),x,atol=1e-6))
        real=torch.rand(2,1,17,19); fake,z,q,loss,ids=m.codec(real)
        d=PatchDiscriminator(8); objective=(fake-real).abs().mean()+loss+Perceptual('pyramid')(fake,real)-.01*d(fake).mean(); objective.backward()
        self.assertIsNotNone(m.codec.codebook.weight.grad)
        den=LatentDenoiser(8,16,4); cond=source_latents(m.codec,out['frac']); loss=den.loss(cond,cond); loss.backward()
        y=decode_sources(m.codec,den.sample(cond),x)
        self.assertTrue(torch.allclose(y.sum(1,keepdim=True),x,atol=1e-6))
        self.assertTrue(torch.all(y>=0))
    def test_resume_exact_optimizer_rng(self):
        def make():
            torch.manual_seed(99); m=torch.nn.Linear(2,1); o=torch.optim.AdamW(m.parameters());return m,o
        def step(m,o):
            o.zero_grad(); loss=m(torch.randn(4,2)).square().mean();loss.backward();o.step();return loss
        with tempfile.TemporaryDirectory() as tmp:
            m,o=make(); j=Journal(tmp,{'test':True},{'m':m},{'o':o},'cpu');j.batch_done({'loss':step(m,o)}); expected=step(m,o).item(); weights=[p.clone() for p in m.parameters()]
            m,o=make();j=Journal(tmp,{'test':True},{'m':m},{'o':o},'cpu'); self.assertEqual(j.state['batch'],1); self.assertAlmostEqual(step(m,o).item(),expected,places=7)
            for p,q in zip(m.parameters(),weights):self.assertTrue(torch.equal(p,q))
    def test_corrupt_latest_fallback(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            m=torch.nn.Linear(2,1); o=torch.optim.AdamW(m.parameters()); cfg={'test':True};j=Journal(tmp,cfg,{'m':m},{'o':o},'cpu');j.batch_done({'loss':1.});j.batch_done({'loss':2.}); (Path(tmp)/'latest.pt').write_bytes(b'corrupt')
            j=Journal(tmp,cfg,{'m':m},{'o':o},'cpu');self.assertEqual(j.state['step'],1)

if __name__=='__main__':unittest.main()
