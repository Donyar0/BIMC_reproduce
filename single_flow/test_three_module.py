import unittest
import torch
import torch.nn.functional as F
from single_flow.global_adapter import FeatureAdapter,train_adapter
from single_flow.loop_classifier import train_r1
from single_flow.classification import make_state,bimc_scores,loop_scores
from types import SimpleNamespace as NS


class ThreeModuleTests(unittest.TestCase):
    def test_pipeline(self):
        torch.manual_seed(1)
        groups=[F.normalize(torch.randn(24,16),dim=-1) for _ in range(6)]
        text=F.normalize(torch.randn(6,16),dim=-1)
        torch.testing.assert_close(FeatureAdapter(16,32)(groups[0]),groups[0])
        a,_=train_adapter(groups,text,epochs=1,iterations=2,hidden=32,strength=.2,
            lr=.001,seed=1,device='cpu',way=6,shot=5,queries=4,virtual_count=4)
        g=[a(x) for x in groups]
        model,_=train_r1(g,text,epochs=1,iterations=2,hidden=32,shot=5,queries=4,
                         old_support=12,device='cpu',min_classes=6)
        cfg=NS(TRAINER=NS(BiMC=NS(GAMMA_BASE=1.,GAMMA_INC=5.,VISION_CALIBRATION=True,
                   TAU=16,LAMBDA_I=.1)),DATASET=NS(BETA=.5,ENSEMBLE_ALPHA=.5))
        state={}
        make_state(g[:4],0,cfg,state)
        make_state([x[:5] for x in g[4:]],1,cfg,state)
        q=torch.cat(g)
        p,_=bimc_scores(q,state,text,text,torch.arange(6),4,cfg,'cpu')
        l,_=loop_scores(q,state,text,model,4,4,1,'cpu')
        self.assertEqual(p.shape,l.shape)
        self.assertTrue(torch.isfinite((p+l.softmax(-1))/2).all())


if __name__=='__main__':
    unittest.main()
