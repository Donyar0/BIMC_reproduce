import unittest
import torch
from models.tpb import fit_tpb

class TestTPB(unittest.TestCase):
    def test_no_boost_repeat_and_fixed_old(self):
        z=torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]])
        y=torch.tensor([0,0,1,1])
        anchors=torch.tensor([[.2,.8],[.8,.2]])
        pools=[torch.tensor([[1.,0.]]),torch.tensor([[0.,1.]])]
        old=anchors[:0]
        p,_=fit_tpb(z,y,anchors,pools,old,rounds=1,boost=False)
        q,_=fit_tpb(z,y,anchors,pools,old,rounds=3,boost=False)
        self.assertTrue(torch.allclose(p,q))
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(q.shape,anchors.shape)
        fixed=torch.tensor([[1.,0.]])
        before=fixed.clone()
        fit_tpb(z,y,anchors[1:],pools[1:],fixed,rounds=2)
        self.assertTrue(torch.equal(fixed,before))

if __name__=='__main__':
    unittest.main()
