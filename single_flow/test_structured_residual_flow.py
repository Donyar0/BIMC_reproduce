import unittest
import torch
import torch.nn.functional as F
from single_flow.structured_residual_flow import PriorBank,train_transport,transport,anchored
from single_flow.distribution_diagnostics import covariance


class StructuredFlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.groups=[F.normalize(torch.randn(20,8)+i,dim=-1) for i in range(3)]
        self.text=F.normalize(torch.randn(3,8),dim=-1)

    def test_prior_excludes_target_and_matches_trace(self):
        bank=PriorBank(self.groups,self.text)
        before=bank.matrix('related',self.text[0],exclude=0)
        bank.covs[0]*=100
        after=bank.matrix('related',self.text[0],exclude=0)
        torch.testing.assert_close(before,after)
        for mode in ('iso','shared','related'):
            mat=bank.matrix(mode,self.text[0],exclude=0)
            self.assertTrue(torch.linalg.eigvalsh(mat).min()>0)
            self.assertAlmostEqual(float(mat.trace()),bank.scale*bank.dim,places=5)

    def test_training_and_transport(self):
        bank=PriorBank(self.groups,self.text)
        for mode,obj in [('iso','absolute'),('iso','residual'),
                         ('shared','residual'),('related','residual'),('related','mlp')]:
            model,hist=train_transport(self.groups,self.text,bank,mode,obj,
                shot=5,epochs=1,iterations=2,batch=8,hidden=16,blocks=1,
                lr=.001,seed=3,device='cpu')
            x=torch.randn(10,8)@bank.factor(mode,self.text[0]).T
            mu=self.groups[0][:5].mean(0)
            raw,path=transport(model,x,mu,self.text[0],obj,4,return_path=True)
            y=anchored(raw,mu)
            self.assertTrue(torch.isfinite(y).all())
            torch.testing.assert_close(y.mean(0),mu,atol=1e-6,rtol=0)
            torch.testing.assert_close(covariance(y),covariance(raw),atol=1e-6,rtol=1e-5)
            self.assertEqual(len(path),2 if obj=='mlp' else 5)


if __name__=='__main__':
    unittest.main()
