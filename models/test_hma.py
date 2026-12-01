import unittest
import torch
from models.hma import support_views, augmented_support_features

class HMATest(unittest.TestCase):
    def test_counts_and_rng(self):
        x=torch.randn(2,3,224,224)
        for mode,n in [('full',20),('light',8)]:
            before=torch.random.get_rng_state().clone()
            views=list(support_views(x,mode,seed=4))
            self.assertEqual(len(views),n-1)
            self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
            self.assertTrue(all(v.shape==x.shape and torch.isfinite(v).all() for v in views))
            self.assertTrue(torch.equal(views[(n//2)-1],x.flip(-1)))
    def test_feature_aggregation(self):
        x=torch.randn(2,3,32,32)
        def encoder(z):
            return z.mean((-1,-2))
        original=torch.nn.functional.normalize(encoder(x),dim=-1)
        got,n=augmented_support_features(encoder,x,original,'light',7)
        expected=torch.stack([original]+[torch.nn.functional.normalize(encoder(v),dim=-1)
                                        for v in support_views(x,'light',7)]).mean(0)
        self.assertEqual(n,8)
        torch.testing.assert_close(got,expected)
        self.assertEqual(got.shape,original.shape)

if __name__=='__main__':
    unittest.main()
