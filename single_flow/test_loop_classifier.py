import unittest
import torch
from torch.nn import functional as F
from single_flow.loop_classifier import LoopClassifier,make_episode,initial_weights,train_classifier


class LoopClassifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.groups=[F.normalize(torch.randn(24,16),dim=-1) for _ in range(6)]
        self.text=F.normalize(torch.randn(6,16),dim=-1)

    def test_episode_and_training(self):
        rng=torch.Generator().manual_seed(4)
        v,t,n,b,c,d,q,y=make_episode(self.groups,self.text,rng,shot=5,
            old_support=12,queries=4,min_classes=6)
        self.assertEqual(q.shape,(24,16))
        self.assertEqual(y.bincount().tolist(),[4]*6)
        for mode,depth,deep in [('mlp',1,False),('single',1,False),
                                ('shared',4,True),('independent',4,True)]:
            model,hist=train_classifier(self.groups,self.text,mode=mode,
                depth=depth,deep=deep,epochs=1,iterations=2,hidden=32,heads=4,
                shot=5,old_support=12,queries=4,lr=.001,seed=3,device='cpu',
                min_classes=6)
            w=model(v,t,n,b,c,d)[-1]
            self.assertTrue(torch.isfinite(w).all())
            torch.testing.assert_close(w.norm(dim=-1),torch.ones(6))
            self.assertEqual(len(hist),1)

    def test_equivariance_and_frozen_history(self):
        v,t,n,b,c,d,q,y=make_episode(self.groups,self.text,
            torch.Generator().manual_seed(2),shot=5,old_support=12,queries=4,min_classes=6)
        model=LoopClassifier(16,32,4,'shared',4).eval()
        init=initial_weights(v,t,n)
        p=torch.tensor([3,1,5,0,2,4])
        w=model(v,t,n,b,c,d,initial=init)[-1]
        wp=model(v[p],t[p],n[p],b[p],c[p],d[p],initial=init[p])[-1]
        torch.testing.assert_close(wp,w[p],atol=2e-6,rtol=1e-5)
        wf=model(v,t,n,b,c,d,initial=init,freeze_history=True)[-1]
        torch.testing.assert_close(wf[~c],init[~c],atol=1e-6,rtol=1e-5)


if __name__=='__main__':
    unittest.main()
