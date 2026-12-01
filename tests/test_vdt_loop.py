import unittest
import torch
from models.vdt_loop import LoopTextAdapter, pack_description_bank

class TestM1Loop(unittest.TestCase):
    def test_padding_norm_and_frozen_output(self):
        torch.manual_seed(1)
        net=LoopTextAdapter(16,8,2,4,dropout=0.)
        x=torch.randn(5,16)
        bank,mask,ids=pack_description_bank(x,torch.tensor([0,0,1,1,1]))
        net.eval()
        out=net(bank,mask)
        bank2=bank.clone()
        bank2[~mask]=100.
        torch.testing.assert_close(out,net(bank2,mask),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(out.norm(dim=-1),torch.ones(2))
        net.requires_grad_(False)
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        self.assertEqual(ids.tolist(),[0,1])

if __name__=="__main__":
    unittest.main()
