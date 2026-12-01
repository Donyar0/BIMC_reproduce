import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from models.endpoint_calibration import EndpointCalibrator,boundary_terms

class TestEndpoint(unittest.TestCase):
    def test_margin(self):
        s=torch.tensor([[.8,.1,.7,.1]],requires_grad=True)
        o=torch.tensor([[.7,.1,.8,.1]],requires_grad=True)
        ce,fwd,rev=boundary_terms(s,torch.tensor([2]),o,torch.tensor([0]),2,.1)
        self.assertAlmostEqual(fwd.item(),.2,places=5)
        self.assertAlmostEqual(rev.item(),.2,places=5)
        (ce+fwd+rev).backward()
        self.assertTrue(torch.isfinite(s.grad).all())
    def test_two_sessions(self):
        for mode in ("visual","text"):
            torch.manual_seed(1)
            c=SimpleNamespace(ENDPOINT_MODE=mode,ENDPOINT_BIDIR=True,
                ENDPOINT_PROBES=2,ENDPOINT_MIX=.3,ENDPOINT_BASE_EPOCHS=1,
                ENDPOINT_INC_EPOCHS=1,ENDPOINT_EPISODES=1,ENDPOINT_SHOTS=5,
                ENDPOINT_LR=.001,ENDPOINT_ANCHOR=1.,ENDPOINT_MARGIN=.1,
                ENDPOINT_FWD=5.,ENDPOINT_REV=5.,VDT_ORIGINAL_LAMBDA_T=.5,
                VISION_CALIBRATION=False,VDT_BATCH_SIZE=32)
            model=EndpointCalibrator(c,.65,1)
            def state(start,n):
                x=F.normalize(torch.randn(n,6,8),dim=-1)
                v=F.normalize(x.mean(1),dim=-1)
                return dict(images_features=x.flatten(0,1),images_targets=torch.arange(start,start+n).repeat_interleave(6),
                    class_index=list(range(start,start+n)),raw_visual_proto=v.clone(),
                    image_proto=v.clone(),text_features=v.clone(),description_proto=v.clone())
            model.update(state(0,3),{},None,0)
            oldv=model.visual_bank.clone()
            oldt=model.text_bank.clone()
            model.update(state(3,2),{},None,1)
            self.assertTrue(torch.equal(oldv,model.visual_bank[:3]))
            self.assertTrue(torch.equal(oldt,model.text_bank[:3]))
            self.assertTrue(torch.isfinite(model.visual_bank).all())
            self.assertTrue(torch.isfinite(model.text_bank).all())
            self.assertEqual(model.vars.shape,(5,8))

if __name__=="__main__":
    unittest.main()
