import unittest
import torch
import torch.nn.functional as F
from single_flow.global_adapter import FeatureAdapter,train_adapter
from single_flow.loop_classifier import train_r1
from single_flow.classification import make_state,bimc_scores,loop_scores
from types import SimpleNamespace as NS
from single_flow.recurrent_flow import make_flow_episode,train_flow,RecurrentFlow,MODES
from single_flow.loop_classifier import initial_weights


class ThreeModuleTests(unittest.TestCase):
    def test_pipeline(self):
        torch.manual_seed(1)
        groups=[F.normalize(torch.randn(24,16),dim=-1) for _ in range(6)]
        text=F.normalize(torch.randn(6,16),dim=-1)
        torch.testing.assert_close(FeatureAdapter(16,32)(groups[0]),groups[0])
        a,_=train_adapter(groups,text,epochs=1,iterations=2,hidden=32,strength=.2,
            lr=.001,seed=1,device='cpu',way=6,shot=5,queries=4,virtual_count=4)
        g=[a(x) for x in groups]
        model,_=train_r1(g,text,epochs=1,iterations=2,hidden=32,shot=5,queries=4,
                         old_support=12,device='cpu',min_classes=6)
        cfg=NS(TRAINER=NS(BiMC=NS(GAMMA_BASE=1.,GAMMA_INC=5.,VISION_CALIBRATION=True,
                   TAU=16,LAMBDA_I=.1)),DATASET=NS(BETA=.5,ENSEMBLE_ALPHA=.5))
        state={}
        make_state(g[:4],0,cfg,state)
        make_state([x[:5] for x in g[4:]],1,cfg,state)
        q=torch.cat(g)
        p,_=bimc_scores(q,state,text,text,torch.arange(6),4,cfg,'cpu')
        l,_=loop_scores(q,state,text,model,4,4,1,'cpu')
        self.assertEqual(p.shape,l.shape)
        self.assertTrue(torch.isfinite((p+l.softmax(-1))/2).all())

    def test_recurrent_flow(self):
        torch.manual_seed(3)
        groups=[F.normalize(torch.randn(24,16),dim=-1) for _ in range(6)]
        text=F.normalize(torch.randn(6,16),dim=-1)
        ep=make_flow_episode(groups,text,torch.Generator().manual_seed(2),
            shot=5,queries=4,old_support=12,min_classes=6)
        v,t,n,b,c,d,q,y,rich=ep
        self.assertEqual(q.shape,(24,16))
        self.assertEqual(rich.shape,v.shape)
        p0=initial_weights(v,t,n)
        for mode in MODES:
            model,hist=train_flow(groups,text,mode=mode,epochs=1,iterations=2,
                hidden=32,shot=5,queries=4,old_support=12,min_classes=6,device='cpu')
            path=model(v,t,n,b,c,d,initial=p0)
            self.assertEqual(len(path),1 if mode=='F2' else 4)
            self.assertTrue(torch.isfinite(path[-1]).all())
            torch.testing.assert_close(path[-1].norm(dim=-1),torch.ones(6))
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            self.assertEqual(len(hist),1)
            perm=torch.randperm(6)
            out=model(v[perm],t[perm],n[perm],b[perm],c[perm],d[perm],initial=p0[perm])[-1]
            torch.testing.assert_close(out,path[-1][perm],atol=1e-5,rtol=1e-5)

    def test_euler_constant_velocity(self):
        model=RecurrentFlow(16,32,4,4,'F4')
        v=F.normalize(torch.randn(3,16),dim=-1)
        t=F.normalize(torch.randn(3,16),dim=-1)
        n=torch.full((3,),5)
        b=torch.zeros(3,dtype=torch.bool)
        d=torch.zeros(3)
        p0=initial_weights(v,t,n)
        p1=F.normalize(torch.randn_like(p0),dim=-1)
        model.velocity=lambda x,time,*cond: p1-p0
        torch.testing.assert_close(model(v,t,n,b,~b,d,initial=p0)[-1],p1)


if __name__=='__main__':
    unittest.main()
