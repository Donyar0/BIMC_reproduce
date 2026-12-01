import unittest
import torch
from torch.nn import functional as F
from models.vdt_crossmodal import CrossModalLoop
from models.vdt_mixture import LoopMixer

class TestMixture(unittest.TestCase):
    def test_mixer(self):
        torch.manual_seed(3)
        p=F.normalize(torch.randn(3,4,16),dim=-1)
        x=torch.randn(3,6,16)
        v=torch.randn(3,5,16)
        mask=torch.ones(3,6,dtype=torch.bool)
        for mode in ("uniform","global","router"):
            net=LoopMixer(4,mode)
            out,w=net(p,x,v,mask)
            torch.testing.assert_close(out,F.normalize(p.mean(1),dim=-1))
            torch.testing.assert_close(w,torch.full((3,4),.25))
            if mode!="uniform":
                out[:,0].sum().backward()
                self.assertTrue(any(q.grad is not None and q.grad.abs().sum()>0 for q in net.parameters()))
        self.assertEqual(sum(p.numel() for p in LoopMixer(4,"router").parameters()),292)

    def test_one_trajectory(self):
        torch.manual_seed(5)
        x=torch.randn(3,6,16)
        v=torch.randn(3,5,16,requires_grad=True)
        mask=torch.ones(3,6,dtype=torch.bool)
        mask[:,4:]=False
        for mode in ("mix_uniform","mix_global","mix_router"):
            net=CrossModalLoop(16,8,2,4,dropout=0.,mode=mode).eval()
            calls=[]
            handle=net.block.register_forward_hook(lambda *args:calls.append(1))
            out,info=net(x,mask,v,return_info=True)
            handle.remove()
            self.assertEqual(len(calls),4)
            torch.testing.assert_close(out.norm(dim=-1),torch.ones(3))
            torch.testing.assert_close(torch.tensor(info["mixture_weights"]).sum(1),torch.ones(3))
            self.assertAlmostEqual(sum(info["loop_weights"]),1.)
            x2=x.clone()
            x2[~mask]=100.
            torch.testing.assert_close(out,net(x2,mask,v),atol=1e-6,rtol=1e-6)
            out[:,0].sum().backward()
            self.assertIsNone(v.grad)
            self.assertGreater(net.cross_up.weight.grad.abs().sum().item(),0.)

    def test_class_local(self):
        net=CrossModalLoop(16,8,2,4,dropout=0.,mode="mix_router").eval()
        with torch.no_grad():
            net.mixer.router[-1].weight.normal_()
        x=torch.randn(3,6,16)
        v=torch.randn(3,5,16)
        mask=torch.ones(3,6,dtype=torch.bool)
        out=net(x,mask,v)
        torch.testing.assert_close(out[:1],net(x[:1],mask[:1],v[:1]),atol=1e-6,rtol=1e-5)

if __name__=="__main__":
    unittest.main()
