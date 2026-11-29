import unittest
from unittest.mock import patch
import torch
from single_flow.fm import DeepFlowMatchingNet
from single_flow.s1_flow import fit
from single_flow.unified_flow import build_bank, classify_bidirectional, load_model

class LoopTests(unittest.TestCase):
    def test_shared_depth(self):
        a = DeepFlowMatchingNet(3, 8, 3, 8)
        b = DeepFlowMatchingNet(3, 8, 3, 8, shared_resblock=True)
        self.assertEqual(len(a.res_blocks), 8)
        self.assertEqual(len(b.res_blocks), 1)
        calls = []
        handle = b.res_blocks[0].register_forward_hook(lambda *args: calls.append(1))
        b(torch.ones(2,3), torch.zeros(2,1)).sum().backward()
        handle.remove()
        self.assertEqual(len(calls), 8)
        self.assertLess(sum(p.numel() for p in b.parameters()), sum(p.numel() for p in a.parameters()))

    def test_direction(self):
        image = torch.tensor([[1.,0.]])
        text = torch.tensor([[0.,1.]])
        class Velocity:
            flow_direction = 'visual_to_text'
            def eval(self): return self
            def __call__(self, x, t): return (text-image).expand_as(x)
        model = Velocity()
        memory = dict(class_ids=[0], text=text, real=image, encoder_id='test')
        with patch('single_flow.unified_flow.load_model', return_value=model):
            bank = build_bank(dict(encoder_id='test', direction='visual_to_text'), memory,
                              steps=8, num_base=1, beta_base=1, beta_inc=1, device='cpu')
        torch.testing.assert_close(bank['generated'], image)
        _, scores = classify_bidirectional(model, image, bank, alpha=1, gamma=0)
        torch.testing.assert_close(scores, torch.ones(1,1))

    def test_train_reload(self):
        eye = torch.eye(3)
        cache = dict(stage='base', split='train', encoder_id='test', class_ids=[0,1,2],
                     text_prototypes=eye.roll(1,1), visual_prototypes=eye,
                     image_features=eye, image_labels=torch.arange(3))
        for shared in (False, True):
            ck = fit(cache, epochs=1, batch_size=3, blocks=8, hidden=8, target='sample',
                     direction='visual_to_text', shared_resblock=shared)
            self.assertEqual(ck['direction'], 'visual_to_text')
            self.assertEqual(load_model(ck, 'cpu').shared_resblock, shared)

if __name__ == '__main__':
    unittest.main()
