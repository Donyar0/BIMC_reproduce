import unittest
import torch
import torch.nn.functional as F
from single_flow.dpcl_adapter import FeatureAdapter,match_virtual,train_adapter
from single_flow.loop_classifier import LoopClassifier,initial_weights


class DPCLTests(unittest.TestCase):
    def test_identity_and_assignment(self):
        x=F.normalize(torch.randn(8,16),dim=-1)
        torch.testing.assert_close(FeatureAdapter(16,32)(x),x)
        slots=match_virtual(x,torch.eye(16)[:10])
        self.assertEqual(len(slots.unique()),len(x))

    def test_adapter_training(self):
        g=[F.normalize(torch.randn(12,16),dim=-1) for _ in range(5)]
        t=F.normalize(torch.randn(5,16),dim=-1)
        for mode in ('global','proto','fixed','dynamic'):
            m,v,h=train_adapter(g,t,mode=mode,epochs=1,iterations=2,
                hidden=16,strength=.2,lr=.001,seed=1,device='cpu',
                way=5,shot=3,queries=3,mix=2,pseudo_count=3,virtual_count=5)
            self.assertTrue(torch.isfinite(m(g[0])).all())
            self.assertEqual(len(h),1)

    def test_stable_loop(self):
        v,t=F.normalize(torch.randn(2,8,16),dim=-1)
        count=torch.full((8,),5)
        flags=torch.arange(8)<4
        model=LoopClassifier(16,32,4,'shared',4,.2,.35)
        init=initial_weights(v,t,count)
        for w in model(v,t,count,flags,~flags,torch.zeros(8),initial=init,steps=8):
            self.assertLessEqual(float((w-init).norm(dim=-1).max()),.35001)
            torch.testing.assert_close(w.norm(dim=-1),torch.ones(8))


if __name__=='__main__':
    unittest.main()
