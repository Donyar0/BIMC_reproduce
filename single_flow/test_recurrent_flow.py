import unittest
import torch
from single_flow.fm import DeepFlowMatchingNet
from single_flow.text_distribution_flow import load_model, METHOD, DIRECTION
from single_flow.flow_utils import transport

class RecurrentTests(unittest.TestCase):
    def test_shared_equivalence(self):
        torch.manual_seed(5)
        net=DeepFlowMatchingNet(16,16,16,4,shared=True)
        for p in net.parameters():
            torch.nn.init.normal_(p,std=.05)
        x=torch.randn(5,16);t=torch.rand(5,1)
        y=net.time_embed(t);h=net.input_proj(x)
        for _ in range(4):
            h=net.res_blocks[0](h,y)
        expected=net.final_layer(h,y)
        calls=[]
        hook=net.res_blocks[0].adaLN_modulation.register_forward_hook(lambda *args:calls.append(1))
        actual=net(x,t);hook.remove()
        self.assertEqual(len(calls),1)
        torch.testing.assert_close(actual,expected)
        actual.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(len(net.res_blocks),1)
    def test_checkpoint_and_transport(self):
        for shared in (False,True):
            arch=dict(in_channels=16,model_channels=16,out_channels=16,num_res_blocks=4)
            if shared: arch['shared']=True
            net=DeepFlowMatchingNet(**arch)
            ckpt=dict(architecture=arch,state_dict=net.state_dict(),method=METHOD,flow_direction=DIRECTION)
            loaded=load_model(ckpt,'cpu')
            x=torch.randn(5,16)
            for reverse in (False,True):
                self.assertTrue(torch.isfinite(transport(loaded,x,8,reverse=reverse)).all())
if __name__=='__main__': unittest.main()
