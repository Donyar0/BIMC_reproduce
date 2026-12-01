import unittest
import torch
from models.vdt_crossmodal import CrossModalLoop, draw_episode, class_pools
from models.vdt_loop import LoopTextAdapter

class TestCrossModal(unittest.TestCase):
    def test_modes_and_gradients(self):
        x=torch.randn(3,6,16)
        mask=torch.ones(3,6,dtype=torch.bool)
        mask[:,4:]=False
        v=torch.randn(3,5,16,requires_grad=True)
        for mode in ("episodic_text","cross","scheduled","gated","memory"):
            net=CrossModalLoop(16,8,2,4,dropout=0.,mode=mode)
            net.eval()
            out,info=net(x,mask,v,return_info=True)
            torch.testing.assert_close(out.norm(dim=-1),torch.ones(3))
            x2=x.clone();x2[:,4:]=100.
            torch.testing.assert_close(out,net(x2,mask,v),atol=1e-6,rtol=1e-6)
            out[:,0].sum().backward()
            self.assertIsNone(v.grad)
            if mode!="episodic_text":
                self.assertGreater(net.cross_up.weight.grad.abs().sum().item(),0)
                self.assertAlmostEqual(sum(info["loop_weights"]),1.)
                self.assertFalse(torch.allclose(out,net(x,mask,v.detach().flip(0))))
            if mode in ("gated","memory"):
                self.assertLessEqual(info["gate_mean"],5/15+1e-6)
    def test_same_episode_and_disjoint(self):
        y=torch.arange(3).repeat_interleave(12)
        pools=class_pools(y,torch.arange(3))
        s,q=draw_episode(pools,5,4,torch.Generator().manual_seed(2))
        self.assertFalse(bool(torch.isin(s,q).any()))
        self.assertTrue(torch.equal(y[s],torch.arange(3)[:,None].expand(3,5)))
        s2,q2=draw_episode(pools,5,4,torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(s,s2) and torch.equal(q,q2))
    def test_text_only_matches_b1(self):
        torch.manual_seed(4)
        a=LoopTextAdapter(16,8,2,4,dropout=0.).eval()
        torch.manual_seed(4)
        b=CrossModalLoop(16,8,2,4,dropout=0.,mode="episodic_text").eval()
        x=torch.randn(3,6,16)
        mask=torch.ones(3,6,dtype=torch.bool)
        torch.testing.assert_close(a(x,mask),b(x,mask))

if __name__=="__main__":
    unittest.main()
