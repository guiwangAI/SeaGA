"""Train-side block depth consensus. Each vote is backprojected through both block cameras."""

import torch
from torch.nn import functional as F

from seaga.data.scene import Data
from seaga.io import load_tensor, save_tensor


def imggrid(h, w):
    u = (torch.arange(w, device='cuda') + .5) * 2 / w - 1
    v = (torch.arange(h, device='cuda') + .5) * 2 / h - 1
    y, x = torch.meshgrid(v, u, indexing='ij')
    return torch.stack([x, y, torch.ones_like(x)], -1)


@torch.no_grad()
def consensus(d):
    """Score stereo estimates by the pixel error after a round trip to each neighbor."""
    h, w = d.g['height'], d.g['width']
    unit = d.g['depth_scale']
    K = d.meta['K']
    H, W = d.meta['hw']
    xy = torch.tensor([2 * K[0][0] / W, 2 * K[1][1] / H, 1], device='cuda')
    rays = imggrid(h, w) / xy
    maps = {}
    blocks = {}
    for v in d.tr:
        pkg = load_tensor(d.paths.stereo(d.phase) / (v + '.pt'))
        assert v not in pkg['neighbors'] and set(pkg['neighbors']) <= set(d.tr)
        blocks[v] = pkg['neighbors']
        maps[v] = F.interpolate(pkg['disp'][None].cuda().float(), (h, w), mode='area')[0, 0]
    out = {}
    for v in d.tr:
        R, t, C = d.camera(v)
        z = maps[v]
        support = []
        for n in blocks[v]:
            S, u, D = d.camera(n)
            A, B = [torch.as_tensor(a, device='cuda', dtype=torch.float32) for a in (S @ R.T, S @ (C - D) / unit)]
            # Project the reference ray into the neighbor and sample its inverse depth.
            p = rays @ A.T + z[:, :, None] * B
            uv = p[:, :, :2] / p[:, :, 2:].clamp_min(1e-6) * xy[:2]
            q = F.grid_sample(maps[n][None, None], uv[None], align_corners=False)[0, 0]
            # Reproject that sample into the reference camera and measure pixel drift.
            x = (p / p[:, :, 2:].clamp_min(1e-6) - q[:, :, None] * B) @ A
            back = x[:, :, :2] / x[:, :, 2:].clamp_min(1e-6) * xy[:2]
            err = (back - rays[:, :, :2] * xy[:2]) * xy.new_tensor([w / 2, h / 2])
            ok = (uv.abs().amax(-1) <= 1) & (x[:, :, 2] > 0) & (p[:, :, 2] > 0) & (q > 0)
            support.append(ok / (1 + err.square().sum(-1)))
        confidence = torch.stack(support).mean(0)
        out[v] = torch.stack([z, confidence.square()])
    return out


def save_depth(name, phase):
    d = Data(name, phase)
    dest = d.paths.support(phase)
    dest.parent.mkdir(parents=True, exist_ok=True)
    t = consensus(d)
    print(name, len(t), t[d.tr[0]].shape, [round(float(x), 4) for x in torch.stack(list(t.values())).mean((0, 2, 3))])
    save_tensor({v: z.cpu() for v, z in t.items()}, dest)
