"""SeaGA coarse-to-fine stereo on training photographs only.
Uses the 384-pixel block graph, a twofold finer depth search
and one refinement step per subsequent image octave.
"""

import numpy as np
import torch
import torch.nn.functional as F

eps = torch.finfo(torch.float32).eps


def box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def resize(x, hw):
    return F.interpolate(x, size=hw, mode='bilinear', align_corners=False)


class LocalBlock:
    def __init__(self, d, v):
        graph = d.g
        self.hw = h, w = d.meta['hw']
        K = np.array(d.meta['K'])
        self.fx, self.fy = 2 * K[0, 0] / w, 2 * K[1, 1] / h
        R, t, C = d.camera(v)
        self.unit = graph['depth_scale']
        cams = {n: d.camera(n) for n in d.tr}

        def dist(n):
            S, u, P = cams[n]
            delta = (P - C) / self.unit
            return np.linalg.norm(delta) + np.linalg.norm(delta + S[2] - R[2])
        # The virtual block takes the same number of supporting views as a training block.
        blocks = {b['name']: b for b in graph['blocks']}
        order = sorted(d.tr, key=dist)
        self.names = order[:1 + len(blocks[order[0]]['sources'])]
        assert v not in self.names
        images = []
        transforms = []
        ranges = []
        for n in self.names:
            images.append(d.support(n))
            S, u, P = cams[n]
            U = S @ R.T
            transforms.append(np.column_stack((U, (u - U @ t) / self.unit)))
            ranges.append(np.array(blocks[n]['depth_range']) / self.unit)
        self.src = torch.stack(images)
        self.M = self.src.new_tensor(np.stack(transforms))
        self.dist = self.src.new_tensor([dist(n) for n in self.names])
        self.start, self.end = 1. / np.max(ranges), 1. / np.min(ranges)
        self.memory = {}
        self.coarse = (graph['height'], graph['width'])
        self.planes = graph['planes']

    def rays(self, h, w):
        if (h, w) not in self.memory:
            x = ((torch.arange(w, device='cuda') + .5) * 2 / w - 1) / self.fx
            y = ((torch.arange(h, device='cuda') + .5) * 2 / h - 1) / self.fy
            v, u = torch.meshgrid(y, x, indexing='ij')
            ray = torch.stack([u, v, torch.ones_like(v)], 2)
            self.memory[h, w] = torch.einsum('sij,hwj->sihw', self.M[:, :, :3], ray), ray.norm(dim=2)
        return self.memory[h, w]

    def warp(self, im, inv):
        n, h, w = inv.shape
        r, _ = self.rays(h, w)
        x, y, z = r.unbind(1)
        a, b, c = self.M[:, :, 3].unbind(1)
        den = z[:, None] + c[:, None, None, None] * inv
        iz = den.clamp_min(eps).reciprocal()
        u = (x[:, None] + a[:, None, None, None] * inv) * self.fx * iz
        v = (y[:, None] + b[:, None, None, None] * inv) * self.fy * iz
        live = (den > 0) & (u.abs() <= 1) & (v.abs() <= 1)
        grid = torch.stack((u, v), dim=-1).flatten(1, 2)
        yy = F.grid_sample(im, grid, padding_mode='border', align_corners=False)
        return yy.view(len(im), -1, n, h, w), live

    def refine(self, desc, z, step, k):
        left, mid, right = [self.cost(desc, (z + i * step).clamp(self.start, self.end), k)
                        for i in [-1, 0, 1]]
        curv = left + right - 2 * mid
        offset = torch.where(curv > 0, (left - right) / (2 * curv), torch.sign(left - right))
        return (z + step * offset.nan_to_num().clamp(-1, 1)).clamp(self.start, self.end), mid


def texture_descriptor(x, k):
    # Split texture and low frequency color. Normalize both with measured contrast.
    l = x.mean(1, keepdim=True)
    a = l - box(l, k)
    rms = box(a.square(), k)
    h = a / (rms + eps).sqrt()
    b = (l - l.mean((-1, -2), keepdim=True)) / (l.var((-1, -2), keepdim=True) + eps).sqrt()
    return torch.cat([h, b], 1)


class Guided(LocalBlock):
    def __init__(self, d, v, x):
        super().__init__(d, v)
        self.ref = x[None]

    def cost(self, p, z, k):
        y, live = self.warp(p[:-1], z)
        mask = live[:, None].float()
        mu = (y * mask).sum(0) / mask.sum(0).clamp_min(1)
        ref = p[-1, :, None]
        # Expected absolute errors in normalized descriptor space.
        err = ((y - ref).abs() + (y - mu).abs()).mean(1)
        err = box(err * live, k) / box(live.float(), k).clamp_min(eps)
        err = err.masked_fill(~live, torch.inf)
        # Require a majority of block members to agree when available.
        count = live.sum(0)
        idx = (count // 2).clamp_min(1)
        med = err.sort(0).values.gather(0, idx[None])[0]
        return med.masked_fill(count < 2, torch.inf)

    def depth(self):
        h, w = self.coarse
        H, W = self.hw
        data = torch.cat([self.src, self.ref], 0)
        # Start at the next finer octave; take one plane per coarse disparity unit.
        w = min(2 * w, W)
        h = round(H * w / W)
        k = 2 * round(w / self.coarse[1]) + 1
        p = texture_descriptor(F.interpolate(data, (h, w), mode='area'), k)
        lin = torch.linspace(self.start, self.end, self.planes * 2, device='cuda')
        step = lin[1] - lin[0]
        best = p.new_full((h, w), torch.inf)
        z = best.clone().fill_(self.start)
        for group in lin.split(6):
            cost = self.cost(p, group[:, None, None].expand(-1, h, w), k)
            mins, idx = cost.min(0)
            z = torch.where(mins < best, group[idx], z)
            best = best.minimum(mins)
        z, err = self.refine(p, z[None], step, k)
        while w < W:
            nw = min(w * 2, W)
            step = step * w / nw
            w = nw
            h = round(H * w / W)
            k = 2 * round(w / self.coarse[1]) + 1
            p = texture_descriptor(F.interpolate(data, (h, w), mode='area') if w < W else data, k)
            z = resize(z[None], (h, w))[0]
            offsets = torch.arange(-2, 3, device=z.device)[:, None, None]
            cand = (z + offsets * step).clamp(self.start, self.end)
            cost = torch.cat([self.cost(p, b, k) for b in cand.split(1)])
            z = cand.gather(0, cost.argmin(0, keepdim=True))
            z, err = self.refine(p, z, step, k)
        return z, err.nan_to_num(posinf=1)
