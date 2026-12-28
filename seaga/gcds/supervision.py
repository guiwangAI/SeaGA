"""Geometric Consistency-Guided Depth Supervision during Gaussian optimization."""

import torch
from torch.nn import functional as F

from seaga.io import load_tensor


def depth_targets(scene, *, pinned=False):
    """Prepare inverse depth and confidence for each training camera.

    SaltPond streams pinned CPU targets. The other training loop keeps the
    same tensors resident on the GPU.
    """
    calibrated = load_tensor(scene.paths.calibrated(scene.phase))
    if sorted(calibrated) != sorted(scene.tr):
        raise ValueError(f'Depth targets differ from the training split of {scene.name}')
    tables = {}
    for view, (target, _, trust, _) in calibrated.items():
        weight = trust + (1 - trust) * target.clamp(0, 1)
        pair = torch.stack([target, weight])
        tables[view] = pair.pin_memory() if pinned else pair.cuda()
    return tables


def depth_loss(rendered, supervision, unit):
    """Weighted absolute error on the calibrated inverse-depth grid."""
    target, confidence = supervision
    pred = F.interpolate(rendered[None], target.shape, mode='bilinear', align_corners=False)[0, 0] * unit
    return ((pred - target).abs() * confidence).mean()
