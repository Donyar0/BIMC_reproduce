import copy
import unittest
import torch
import torch.nn.functional as F
from single_flow.distribution_flow import (
    DistributionFlow, base_scale, episode, train_flow, generate, fit_linear)


class DistributionFlowTests(unittest.TestCase):
    def test_training_generation_and_adapter(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        groups = [F.normalize(torch.randn(12,8)+i,dim=-1) for i in range(2)]
        texts = F.normalize(torch.randn(2,8),dim=-1)
        scale = float(base_scale(groups))
        model = DistributionFlow(8,16,2)
        args = dict(shot=5,epochs=1,iterations=2,batch=4,lr=.001,seed=2,device='cpu')
        train_flow(model,groups,texts,scale,**args)
        self.assertTrue(torch.equal(model.adapter,torch.zeros(8)))
        original = {k:v.clone() for k,v in model.state_dict().items()}
        adapted = copy.deepcopy(model)
        train_flow(adapted,[g[:5] for g in groups],texts,scale,**args,incremental=True)
        for k,v in adapted.state_dict().items():
            if k!='adapter':
                torch.testing.assert_close(v,original[k],rtol=0,atol=0)
        self.assertFalse(torch.equal(adapted.adapter,original['adapter']))
        noise=torch.randn(10,8)
        mu=groups[0][:5].mean(0)
        raw=generate(model,mu,texts[0],scale,noise,4)
        guided=generate(model,mu,texts[0],scale,noise,4,prototypes=texts,
                        label=0,guidance=.1,start=.5)
        self.assertEqual(raw.shape,(10,8))
        self.assertTrue(torch.isfinite(guided).all())
        torch.testing.assert_close(guided.norm(dim=-1),torch.ones(10))
        self.assertFalse(torch.equal(raw,guided))
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v,original[k],rtol=0,atol=0)
        self.assertEqual(fit_linear([raw,guided],2,1,'cpu').shape,(2,8))

    def test_episode_no_overlap(self):
        # Each sample is a basis vector; target coordinates cannot overlap support.
        x=torch.eye(8)
        mu,_,target=episode([x],x[:1],5,16,torch.Generator().manual_seed(0),'cpu')
        self.assertEqual(int((mu[0]>0).sum()),5)
        self.assertTrue(((mu*target).sum(-1)==0).all())


if __name__=='__main__':
    unittest.main()
