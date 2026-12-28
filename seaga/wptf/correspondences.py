"""Water-only radiometric constraint over real training-block correspondences."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def sample(im, uv):
    return F.grid_sample(im[None], uv[None, None], mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T


def path_length(uv, z, tan, unit):
    return z * torch.sqrt(1 + (uv * tan).square().sum(1, keepdim=True)) / unit


def terms(field, dist):
    b, a, s = field.chunk(3, -1)
    return -a * dist, -b * torch.expm1(-s * dist)


def residual(x, y, fi, fj, di, dj):
    # Orthogonal distance to the 1-D colour line after profiling out radiance.
    # Subtracting a common log attenuation leaves the normalised residual unchanged.
    li, si = terms(fi, di)
    lj, sj = terms(fj, dj)
    peak = torch.maximum(li, lj).detach()
    ti, tj = (li - peak).exp(), (lj - peak).exp()
    return ((x - si) * tj - (y - sj) * ti) * torch.rsqrt(ti.square() + tj.square())


class LinkSet:
    def __init__(self, d, views, images):
        assert list(d.tr) == list(d.g['train'])
        assert set(views) == set(images) == set(d.tr)
        assert set(d.tr).isdisjoint(set(d.held) | set(d.meta['test']))
        self.link = {v: [] for v in d.tr}
        w, h = d.g['width'], d.g['height']
        unit = d.g['depth_scale']
        small = {v: F.interpolate(im[None], (h, w), mode='area')[0] for v, im in images.items()}
        dev = small[d.tr[0]].device
        tan = {v: torch.tensor([math.tan(c.FoVx / 2), math.tan(c.FoVy / 2)], device=dev) for v, c in views.items()}
        checks = []
        with np.load(d.cache / 'graph.npz') as tab:
            for block in d.g['blocks']:
                v = block['name']
                for edge in block['edges']:
                    n = edge['to']
                    assert n != v and n in d.tr and n in block['sources']
                    p = torch.as_tensor(tab[edge['key']], device=dev, dtype=torch.float32)
                    assert p.shape[1] == 7
                    u, t = ((p[:, :4] + .5) * 2 / p.new_tensor([w, h, w, h]) - 1).chunk(2, 1)
                    a = path_length(u, p[:, 4:5], tan[v], unit)
                    b = path_length(t, p[:, 5:6], tan[n], unit)
                    x, y = sample(small[v], u), sample(small[n], t)
                    q = p[:, 6:]
                    gap = (a - b).abs() / (a + b).clamp_min(1.e-8)
                    # Estimate leverage from relative range change, independent of learnt transmission.
                    g = gap * q
                    checks.append(torch.stack([q.mean(), gap.mean(), g.sum(), (x - y).abs().mean()]))
                    self.link[v].append((n, u, t, a, b, x, y, g / g.sum().clamp_min(1.e-8), q / q.sum().clamp_min(1.e-8)))
        assert all(self.link.values())
        z = torch.stack(checks)
        assert torch.isfinite(z).all() and z[:, 2].min() > 0
        self.stats = {'edge_count': len(checks), 'mean_confidence_gap_mass_rgb': z.mean(0).tolist(),
                    'pairs': sum(len(e[1]) for row in self.link.values() for e in row)}
