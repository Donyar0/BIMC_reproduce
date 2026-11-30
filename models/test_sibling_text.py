import unittest
import torch
from models.sibling_text import SiblingText,neighbors,sibling_loss,unit

class TestSibling(unittest.TestCase):
    def test_neighbors_and_residual(self):
        a=unit(torch.randn(5,16))
        idx=neighbors(a,3)
        self.assertEqual(idx.shape,(5,3))
        self.assertFalse((idx==torch.arange(5)[:,None]).any())
        m=SiblingText(16,True,.2)
        t=m(a,a,3)
        self.assertTrue(torch.allclose(t,a,atol=1e-6))
        loss=sibling_loss(t,unit(torch.randn_like(a)),idx)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(m.net[-1].weight.grad)

if __name__=='__main__':
    unittest.main()
