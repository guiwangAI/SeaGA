"""Refit the eight existing frequency gains on train-side, out-of-view projections.
Only the train-side 7k models are used. No test pose, photo or result is read.
"""

import argparse
import json
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim

from seaga.data.scene import Data
from seaga.evaluation.timing import clear
from seaga.io import js
from seaga.paths import RESPONSE, SCENES, home
from seaga.rendering.cache import Fast


@torch.no_grad()
def features(tag, policy, n):
    d = Data(n, 'dev')
    p = d.paths.model('dev')
    cfg = js(p / 'model.json')
    assert cfg['field'] == tag
    info = js(d.paths.surface('dev') / 'fit.json')
    assert info['inputs'] == d.tr and not set(d.held) & set(d.tr + d.meta['test'])
    net = Fast(p)
    net.bank.policy = policy
    for v in d.held:
        pose = d.camera(v)
        net.bank.select(pose)
        cam = net.camera(*pose[:2])
        x, z = net.prepare(cam, pose)
        obj = net.response
        net.response = None
        y = net.blend(x, z, pose)
        net.response = obj
        direct = net.blend(x, z, pose)
        t = net.projector
        ref = (t.u[0, :, :, 3:6].permute(2, 0, 1).float() * t.net.sd[0, 3:6] + t.net.mean[0, 3:6])
        fine = torch.stack((y - x, ref))
        box = F.avg_pool2d(fine, 3, 1, 1, count_include_pad=False)

        def up(v):
            return F.interpolate(v.permute(3, 0, 1, 2), x.shape[-2:], mode='bilinear', align_corners=False)
        mid, low = map(up, net.temp)
        matrix = torch.stack([fine - box, box - mid, mid - low, low], 1).flatten(0, 1)
        weights = x.new_tensor(net.coef)
        approx = (x + (weights[:, None, None, None] * matrix).sum(0)).clamp(0, 1)
        err = (approx - direct).abs()
        assert err.max() < .0001, (float(err.max()), n, v)
        # Uniform spatial samples, assigned in a regular grid, no test image scoring.
        h, w = x.shape[-2:]
        size = 192
        rows = []
        for r in np.linspace(0, h - size, 3).round().astype(int):
            for c in np.linspace(0, w - size, 4).round().astype(int):
                rows.append((int(r), int(c)))
        a = torch.cat([x[None], matrix, d.rgb(v)[None]])
        crops = torch.stack([a[:, :, r:r + size, c:c + size] for r, c in rows])
        yield v, crops.half().cpu(), net.coef.copy()


def main(name):
    feature, policy, head = "basis", "center", "original"
    pretrained = "pareto" if name == "perceptual" else None
    start = time.monotonic()
    data = []
    p = home(SCENES[0]) / RESPONSE / name
    p.mkdir(parents=True, exist_ok=True)
    assert not (p / 'response.json').exists()
    for n in SCENES:
        clear()
        for v, ft, seed in features(feature, policy, n):
            data.append((n, v, ft))
        print('features', n, len(data), time.monotonic() - start, flush=True)
    assert len(data) == 37
    w = torch.tensor(seed, device='cuda', requires_grad=True)
    lp = LPIPS('vgg').cuda().eval().requires_grad_(False)
    history = []

    def measure():
        values, grads = [], []
        for n, v, ft in data:
            x = ft.cuda().float()
            y = x[:, -1]
            pred = (x[:, 0] + torch.einsum('bfchw,f->bchw', x[:, 1:-1], w)).clamp(0, 1)
            losses = [(pred - y).square().mean().log(), (1 - ssim(pred, y)).log(), lp(2 * pred - 1, 2 * y - 1).mean().log()]
            values.append(torch.stack(losses).detach())
            grads.append(torch.stack([torch.autograd.grad(z, w, retain_graph=j < 2)[0] for j, z in enumerate(losses)]))

        def aggregate(xs):
            return np.stack([torch.stack([v for v, (k, _, _) in zip(xs, data) if k == n]).mean(0).cpu().numpy() for n in SCENES])

        def group(x):
            return np.stack((x[:4].mean(0), x[-1])).reshape((-1,) + x.shape[2:])
        return group(aggregate(values)), group(aggregate(grads))

    # Use a common descent direction of the six dataset objectives.
    # Work in log-error units. The minimum-norm convex combination solves
    # the multi-objective steepest descent subproblem for first-order updates.
    def direction(J):
        # Only six rows. Enumerate the 63 nonempty faces of the simplex.
        A = J.astype(np.float64)
        best = None
        for mask in range(1, 64):
            V = A[[i for i in range(6) if mask & (1 << i)]]
            K = V @ V.T
            m = len(K)
            Q = np.ones((m + 1, m + 1))
            Q[:m, :m] = K
            Q[m, m] = 0
            coeff = np.linalg.lstsq(Q, np.r_[np.zeros(m), 1.], rcond=None)[0][:m]
            if np.min(coeff) < -1e-10:
                continue
            d = -coeff @ V
            if best is None or d @ d < best @ best:
                best = d
        return best

    def setw(t):
        with torch.no_grad():
            w.copy_(torch.as_tensor(t))
    old, j = measure()
    ref = old.copy()
    if pretrained:
        src = js(home(SCENES[0]) / RESPONSE / pretrained / 'response.json')
        assert src['policy'] == policy and src['head'] == head
        seed = np.array(src['weights'])
        setw(seed)
        old, j = measure()
    t = seed.astype(np.float64)
    scale = 1.

    def record():
        history.append(dict(weights=t.tolist(), delta=(old - ref).tolist(), errors=old.tolist()))
        print('accepted', np.round(t, 5), np.round(old - ref, 5), time.monotonic() - start, flush=True)
    record()
    # The search retains results only when every development metric improves.
    for i in range(12):
        if pretrained:
            # Minimize perceptual error with constraints on the other training
            # losses. Linear projection on all six constraints in log-error units.
            norm = j.astype(float)
            proposal = -scale * norm[[2, 5]].mean(0)
            bounds = ref.astype(float) - old
            bounds[[2, 5]] = 0.
            for _ in range(12):
                for normal, bound in zip(norm, bounds):
                    violation = normal @ proposal - bound
                    if violation > 0:
                        proposal -= violation * normal / max(1e-12, normal @ normal)
            d = proposal / scale
        else:
            d = direction(j)
        trial = t + scale * d
        setw(trial)
        val, J = measure()
        if (np.all(val <= old) if not pretrained else np.all(val <= ref) and np.all(val[[2, 5]] <= old[[2, 5]])):
            t, old, j = trial, val, J
            record()
            scale *= 2
        else:
            scale /= 2
    cfg = dict(weights=t.tolist(), policy=policy, head=head, feature=feature, history=history, parent=pretrained,
             inputs=[(n, v) for n, v, _ in data], seconds=time.monotonic() - start)
    dst = p / 'response.json'
    dst.write_text(json.dumps(cfg, indent=2))
    alt = home('saltpond') / RESPONSE / name
    alt.mkdir(exist_ok=True, parents=True)
    if alt.resolve() != p.resolve():
        shutil.copy2(dst, alt / 'response.json')
    print('done', name, len(history), cfg['seconds'], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pass_name", choices=("pareto", "perceptual"))
    main(parser.parse_args().pass_name)
