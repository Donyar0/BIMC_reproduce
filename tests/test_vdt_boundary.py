import unittest
import torch
from models.vdt_boundary import old_boundary_losses
from models.vdt_objective import linear_adapter_ce, support_feature_moments

class TestBoundary(unittest.TestCase):
    def test_grad_and_hard_negative(self):
        text=torch.tensor([[1.,0.],[0.,1.],[1.,0.]],requires_grad=True)
        visual=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
        old=torch.tensor([True,True,False])
        ce,hard,gap=old_boundary_losses(text,visual,visual,old,.65)
        self.assertAlmostEqual(gap[0].item(),0.)
        self.assertGreater(hard.item(),0.)
        (ce+5*hard).backward()
        self.assertTrue(torch.isfinite(text.grad).all())
        self.assertGreater(text.grad.abs().sum().item(),0.)
    def test_fusion_loo(self):
        x=torch.nn.functional.normalize(torch.tensor([[1.,.1],[1.,-.1],[.1,1.],[-.1,1.]]),dim=-1)
        y=torch.tensor([0,0,1,1])
        sums,counts=support_feature_moments(x,y,2)
        text=torch.tensor([[1.,.2],[.2,1.]],requires_grad=True)
        ce=linear_adapter_ce(x,y,text,visual_prototypes=sums,beta=.65,mode="fusion_ce",support_sums=sums,support_counts=counts)
        ce.backward()
        self.assertTrue(torch.isfinite(text.grad).all())
if __name__=="__main__":
    unittest.main()
