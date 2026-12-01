import unittest
import torch
from marrow.multiscale.flow import ProgramSimplex,MeanVelocity


class TestFlow(unittest.TestCase):
    def test_simplex(self):
        transform=ProgramSimplex(); p=torch.tensor([[.1,.2,0,.05,.1]])
        score=torch.log1p(10000*p)
        self.assertTrue(torch.allclose(transform.decode(transform.encode(score)),score,atol=2e-4))
        sample=transform.decode(torch.randn(32,5)*8)
        self.assertTrue((sample>=0).all())
        self.assertTrue((torch.expm1(sample).sum(-1)<=10000.01).all())

    def test_jvp_and_sampling(self):
        model=MeanVelocity(15,12,32)
        y,c=torch.randn(8,15),torch.randn(8,12)
        loss=model.loss(y,c); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model.sample(c,4).shape,(4,8,15))

    def test_diagonal_matches_flow_matching(self):
        model=MeanVelocity(3,4,8); y,c=torch.randn(4,3),torch.randn(4,4); noise=torch.randn_like(y); t=torch.full((4,1),.6)
        expected=(model((1-t)*y+t*noise,t,t,c)-(noise-y)).square().mean()
        self.assertTrue(torch.allclose(model.loss(y,c,noise,(t,t)),expected))
