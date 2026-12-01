import unittest
import torch
from models.vdt_crossmodal import CrossModalLoop, draw_episode, class_pools, fit_crossmodal
from models.vdt_objective import linear_adapter_ce, support_feature_moments
from types import SimpleNamespace
from torch.nn import functional as F
from unittest.mock import patch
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

    def test_full_loo_matches_explicit_reference(self):
        torch.manual_seed(9)
        x=F.normalize(torch.randn(3,8,16),dim=-1)
        labels=torch.arange(3).repeat_interleave(8)
        sums,counts=support_feature_moments(x.flatten(0,1),labels,3)
        v=F.normalize(sums,dim=-1)
        t=F.normalize(torch.randn(3,16),dim=-1).requires_grad_()
        si,qi=draw_episode(class_pools(labels,torch.arange(3)),5,2,torch.Generator().manual_seed(9))
        self.assertFalse(bool(torch.isin(si,qi).any()))
        query=x.flatten(0,1)[qi].flatten(0,1)
        y=labels[qi].flatten()
        beta=.3
        loss=linear_adapter_ce(query,y,t,v,beta,mode="fusion_ce",support_sums=sums,support_counts=counts)
        rows=[]
        for z,c in zip(query,y):
            loo=v.clone()
            loo[c]=F.normalize(sums[c]-z,dim=0)
            w=F.normalize(beta*t+(1-beta)*loo,dim=-1)
            rows.append(100*(z@w.T))
        ref=F.cross_entropy(torch.stack(rows),y)
        torch.testing.assert_close(loss,ref,rtol=1e-5,atol=1e-5)
        loss.backward()
        self.assertTrue(torch.isfinite(t.grad).all())

    def test_full_loo_fit_uses_full_moments(self):
        torch.manual_seed(11)
        x=F.normalize(torch.randn(3,9,16),dim=-1)
        labels=torch.arange(3).repeat_interleave(9)
        state=dict(images_features=x.flatten(0,1),images_targets=labels,
            image_proto=F.normalize(x.mean(1),dim=-1),
            vdt_features=torch.randn(12,16),
            vdt_targets=torch.arange(3).repeat_interleave(4))
        c=SimpleNamespace(M1_FUSION_VISUAL="full_loo",M1_EPISODES=2,
            VDT_EPOCHS=1,M1_SUPPORT=3,M1_BASE_SUPPORT=5,M1_QUERY=2,
            VDT_LR=1e-4,VDT_WEIGHT_DECAY=1e-4)
        model=CrossModalLoop(16,8,2,1,dropout=0.,mode="cross")
        before=model.cross_up.weight.detach().clone()
        with patch("models.vdt_crossmodal.linear_adapter_ce",wraps=linear_adapter_ce) as objective:
            # Engine invokes training from a no_grad context.
            with torch.no_grad():
                fit_crossmodal(model,state,c,.3,1)
            self.assertEqual(objective.call_count,2)
            for call in objective.call_args_list:
                self.assertEqual(call.kwargs["mode"],"fusion_ce")
                self.assertEqual(call.kwargs["support_counts"].tolist(),[9,9,9])
                torch.testing.assert_close(call.kwargs["visual_prototypes"],state["image_proto"])
        self.assertFalse(torch.equal(before,model.cross_up.weight))
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

if __name__=="__main__":
    unittest.main()
