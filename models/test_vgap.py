"""Small synthetic checks; run python -m unittest models.test_vgap."""
import unittest
import torch
from torch import nn
from models.vgap import ClassVGAP


class FakeCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding=nn.Embedding(100,16)
        self.positional_embedding=nn.Parameter(torch.randn(8,16))
        self.visual=nn.Module()
        self.visual.conv1=nn.Conv2d(3,24,2)
        self.transformer=nn.Module()
        self.transformer.resblocks=nn.ModuleList([nn.Identity() for _ in range(12)])
        self.ln_final=nn.LayerNorm(16)
        self.text_projection=nn.Parameter(torch.randn(16,12))

    @property
    def dtype(self):
        return self.token_embedding.weight.dtype


class TestVGAP(unittest.TestCase):
    def test_shapes_and_gradient(self):
        clip=FakeCLIP().requires_grad_(False)
        tokens=torch.tensor([[1,2,3,4,5,6,99,0],[1,2,3,4,5,7,99,0]])
        model=ClassVGAP(clip,prototypes=14)
        patches=[torch.randn(2,20,24) for _ in range(3)]
        p=model.pool_images(patches)
        self.assertEqual(p[0].shape,(2,14,24))
        t=model(clip,tokens,p)
        self.assertEqual(t.shape,(2,12))
        self.assertTrue(torch.allclose(t.norm(dim=-1),torch.ones(2),atol=1e-6))
        t[:,0].sum().backward()
        self.assertTrue(all(x.grad is not None for x in model.pool.parameters()))
        self.assertTrue(all(x.grad is None for x in clip.parameters()))

    def test_zero_injection(self):
        clip=FakeCLIP().requires_grad_(False)
        tokens=torch.tensor([[1,2,3,4,5,6,99,0]])
        prompt=ClassVGAP(clip,mode='prompt')
        vgap=ClassVGAP(clip,gamma=0.)
        p=vgap.pool_images([torch.randn(1,20,24) for _ in range(3)])
        self.assertTrue(torch.allclose(prompt(clip,tokens),vgap(clip,tokens,p),atol=1e-6))


if __name__=='__main__':
    unittest.main()
