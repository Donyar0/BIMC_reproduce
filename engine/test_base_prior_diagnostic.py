import unittest
import numpy as np
import torch
from engine.base_prior_diagnostic import select_indices, fused_proto, bias_stats

class BasePriorTests(unittest.TestCase):
    def test_matched_sampling(self):
        labels=np.repeat(np.arange(10),12)
        a=select_indices(labels,[1,2,3],5,1)
        b=select_indices(labels,[2],5,1)
        np.testing.assert_array_equal(a[labels[a]==2],b)
        self.assertEqual(len(set(b)),5)
        self.assertEqual(len(select_indices(labels,[2],-1,1)),12)
    def test_original_formula(self):
        t,d,v=[torch.nn.functional.normalize(torch.randn(5,8),dim=-1) for _ in range(3)]
        expected=torch.nn.functional.normalize(.65*(.5*t+.5*d)+.35*v,dim=-1)
        torch.testing.assert_close(fused_proto(t,d,v,.65,.5),expected)
    def test_bias(self):
        labels=torch.tensor([0,1,2,3])
        pred=torch.tensor([0,2,0,3])
        b=bias_stats(pred,labels,2,2)
        self.assertEqual(b['novel_to_base_pct'],50.)
        self.assertEqual(b['base_to_novel_pct'],50.)

if __name__=='__main__':
    unittest.main()
