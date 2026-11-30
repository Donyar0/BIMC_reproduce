import unittest
import torch
import torch.nn.functional as F
from single_flow.vrpl import VirtualLoop,semantic_mixtures,train_vrpl,SPECS
from single_flow.loop_classifier import initial_weights


class VRPLTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.groups=[F.normalize(torch.randn(24,16),dim=-1) for _ in range(8)]
        self.t=F.normalize(torch.randn(8,16),dim=-1)
        self.v=F.normalize(torch.stack([g.mean(0) for g in self.groups]),dim=-1)
        self.n=torch.full((8,),5)
        self.b=torch.arange(8)<4
        self.d=torch.zeros(8)

    def test_combinations(self):
        c=semantic_mixtures(self.t,10,3)
        self.assertEqual(c.shape[1],3)
        self.assertEqual(len(c.unique(dim=0)),len(c))
        self.assertTrue((c[:,1:]>c[:,:-1]).all())

    def test_static_dynamic_and_cap(self):
        for mode in ('static','dynamic'):
            model=VirtualLoop(16,32,4,4,.2,.35,mode)
            init=initial_weights(self.v,self.t,self.n)
            p,v,c=model(self.v,self.t,self.n,self.b,~self.b,self.d,
                         initial=init,return_virtual=True)
            self.assertEqual(len(p),4)
            for w in p:
                torch.testing.assert_close(w.norm(dim=-1),torch.ones(8))
                self.assertLessEqual(float((w-init).norm(dim=-1).max()),.35001)
            if mode=='static':
                torch.testing.assert_close(v[0],v[-1])
            else:
                torch.testing.assert_close(v[-1],F.normalize(p[-1][c].mean(1),dim=-1))
                self.assertGreater(float((v[-1]-v[0]).abs().sum()),0.)

    def test_train_all(self):
        for name in SPECS:
            model,h=train_vrpl(self.groups,self.t,variant=name,
                epochs=1,iterations=2,hidden=32,heads=4,shot=5,queries=4,
                old_support=12,seed=1,device='cpu',min_classes=6,virtual_count=4)
            self.assertEqual(len(h),1)
            self.assertTrue(torch.isfinite(model(self.v,self.t,self.n,self.b,
                                                 ~self.b,self.d)[-1]).all())


if __name__=='__main__':
    unittest.main()
