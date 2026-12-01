"""HMA-inspired support-only visual prototype augmentation for BiMC.

Reference: https://github.com/ww36user/MPA/blob/main/test.py
Unlike MPA, pool normalized D-dimensional features instead of concatenating
original/flip embeddings (2D) and fitting an episodic classifier.
"""
import torch
import torch.nn.functional as F
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF


def support_views(images, mode='full', seed=1):
    """Yield extra normalized views; input is the original CLIP-normalized batch.

    Full: 20 total incl. original; light: 8 total incl. original.
    No random state leaks to the original experiment or support sampling.
    """
    if mode not in ('full', 'light'):
        raise ValueError('Unknown HMA view mode')
    mean = images.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    std = images.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    pixels = (images.float() * std.float() + mean.float()).clamp(0., 1.)
    height, width = pixels.shape[-2:]
    # 3 crop scales in both modes; full adds five rotations and color jitter.
    crop_sizes = [max(1, round(min(height, width) * k / 224)) for k in (170, 200, 120)]
    jitter = ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2)

    def normalize(view):
        return ((view - mean.float()) / std.float()).to(images.dtype)

    # CPU RNG only: torchvision samples ColorJitter parameters on CPU.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        for flip in (False, True):
            base = pixels.flip(-1) if flip else pixels
            if flip:
                # Exact horizontal flip of already normalized original.
                yield images.flip(-1)
            for crop in crop_sizes:
                view = TF.center_crop(base, [crop, crop])
                view = TF.resize(view, [height, width], interpolation=InterpolationMode.BICUBIC,
                                 antialias=True).clamp(0., 1.)
                yield normalize(view)
            if mode == 'full':
                for angle in (45, 90, 180, 270, 315):
                    yield normalize(TF.rotate(base, angle, interpolation=InterpolationMode.NEAREST))
                # Color perturbation must operate in RGB, not normalized coordinates.
                yield normalize(torch.stack([jitter(img) for img in base]))


@torch.no_grad()
def augmented_support_features(encoder, images, original, mode='full', seed=1):
    """One mean per original support image, preserving equal weight per shot."""
    total = original.float()
    count = 1
    for view in support_views(images, mode, seed):
        feature = F.normalize(encoder(view), dim=-1)
        total = total + feature.float()
        count += 1
    # Do not normalize each image mean: class mean equals mean across all views.
    return total / count, count
