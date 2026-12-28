import torch
from torch.nn import functional as F


def pool(v, k):
    return F.interpolate(F.avg_pool2d(v, k, k, ceil_mode=True)[None], v.shape[-2:], mode='bilinear', align_corners=False)[0]


def bands(x):
    fine = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    mid = pool(x, 8)
    broad = pool(x, 32)
    return torch.stack([x - fine, fine - mid, mid - broad, broad])


def make(x, r, pred):
    return torch.cat([bands(pred - x), bands(r)], 0)
