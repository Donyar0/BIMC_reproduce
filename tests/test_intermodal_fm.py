import unittest
from types import SimpleNamespace as NS
import torch
from models.intermodal_fm import IntermodalFM

class TestIntermodalFM(unittest.TestCase):
    def test_base_and_increment(self):
        cfg=NS(SEED=1,DATASET=NS(BETA=.4),TRAINER=NS(
            BiMC=NS(TEXT_CALIBRATION=True,LAMBDA_T=.5),
            INTER_FM=NS(HIDDEN=16,EPOCHS=1,BATCH=4,LR=.001,
                         NOISE=.15,STEPS=2,SAMPLES=8,END_TIME=1.,KEEP_BASE=False)))
        def state(start,n):
            x=torch.nn.functional.normalize(torch.randn(n*5,8),dim=-1)
            v=torch.nn.functional.normalize(x.reshape(n,5,8).mean(1),dim=-1)
            return dict(images_features=x,images_targets=torch.arange(start,start+n).repeat_interleave(5),
                        image_proto=v,text_features=v,description_proto=v,class_index=list(range(start,start+n)))
        fm=IntermodalFM(cfg)
        with torch.no_grad():
            p=fm.build(state(0,3),base=True)
            before=[a.clone() for a in fm.model.parameters()]
            q=fm.build(state(3,2))
        self.assertEqual(p.shape,(3,8))
        self.assertEqual(q.shape,(2,8))
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(torch.allclose(q.norm(dim=-1),torch.ones(2),atol=1e-5))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,fm.model.parameters())))

if __name__=='__main__':
    unittest.main()
