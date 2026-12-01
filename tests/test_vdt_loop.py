import unittest
import torch
from models.vdt_loop import LoopTextAdapter, prototype_memory_loss

class TestLoopText(unittest.TestCase):
    def test_shapes_mask_and_gradients(self):
        torch.manual_seed(1)
        net=LoopTextAdapter(16,8,2,4,rank=2,strategy="lowrank",dropout=0.)
        x=torch.randn(4,6,16)
        mask=torch.ones(4,6,dtype=torch.bool)
        mask[:,4:]=False
        net.eval()
        y=net(x,mask)
        x2=x.clone()
        x2[:,4:]=torch.randn_like(x2[:,4:])*100.
        self.assertTrue(torch.allclose(y,net(x2,mask),atol=1e-6))
        self.assertTrue(torch.allclose(y.norm(dim=-1),torch.ones(4),atol=1e-6))
        self.assertFalse(net.inc_up.weight.requires_grad)
        old=y.detach().clone()
        self.assertLess(abs(prototype_memory_loss(y,old,torch.tensor([True,True,False,False])).item()),1e-6)
        before={k:p.detach().clone() for k,p in net.named_parameters()}
        params=net.configure_trainable(incremental=True)
        opt=torch.optim.AdamW(params,lr=.01)
        loss=net(x,mask)[-1,0]
        loss.backward()
        opt.step()
        self.assertGreater(net.inc_up.weight.abs().sum().item(),0.)
        self.assertTrue(all(torch.equal(before[k],p) for k,p in net.named_parameters() if not k.startswith("inc_")))
        self.assertTrue(all(p.grad is None for k,p in net.named_parameters() if not k.startswith("inc_")))

if __name__=="__main__":
    unittest.main()
