"""Fit the calibration head on 32 views, then the deployment head on all 37."""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim

from seaga.io import js, load_tensor, sha
from seaga.paths import SCENES as NAMES, SHARED, home, paths_for
from seaga.training.medium import sync

HEADS = {'dev': 'balanced', 'final': 'compact'}
EPOCHS = 8


def samples():
    for n in NAMES:
        folder = paths_for(n).features
        raw = paths_for(n).prepared / 'split.json'
        split = js(raw)
        views = split['train'][3::8]
        assert views == js(folder / 'info.json')['views']
        assert not set(split['test']) & set(split['train'])
        for i, v in enumerate(views):
            t = load_tensor(folder / (v + '.pt'))
            assert t['name'] == v and t['split'] == sha(raw)
            assert sorted(t['train'] + views) == sorted(split['train'])
            yield n, v, t['raw'].cuda(), i == 0


class Router(nn.Module):
    """Predict a three-channel correction and a scalar gate over the source detail."""

    def __init__(self, kind):
        super().__init__()
        depth = {'balanced': 4, 'compact': 2}[kind]
        self.register_buffer('mean', torch.zeros(1, 32, 1, 1))
        self.register_buffer('sd', torch.ones(1, 32, 1, 1))
        self.register_buffer('delta', torch.ones(1, 3, 1, 1))
        dims = [32] + [16] * depth + [4]
        layers = []
        for i, j in zip(dims, dims[1:]):
            layers.append(nn.Conv2d(i, j, 3, padding=1))
            if j != 4:
                layers.append(nn.SiLU())
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.c = nn.Sequential(*layers)

    @torch.no_grad()
    def setup(self, rows):
        stats = []
        for t in rows:
            t = t[None].float()
            a = t[:, :32]
            err = t[:, 32:] - a[:, :3]
            stats.append(torch.cat([u.mean((2, 3), keepdim=True) for u in (a, a.square(), err.square())], 1))
        m, s, q = torch.stack(stats).mean(0).split([32, 32, 3], 1)
        self.mean.copy_(m)
        self.sd.copy_((s - m * m).clamp_min(torch.finfo(m.dtype).eps).sqrt())
        self.delta.copy_(q.sqrt())

    def forward(self, v):
        u = (v[:, :32] - self.mean) / self.sd
        with torch.autocast('cuda', dtype=torch.float16):
            r = self.c(u.contiguous(memory_format=torch.channels_last)).float()
        detail = r[:, 3:4].sigmoid() * v[:, 3:6]
        return (v[:, :3] + detail + r[:, :3] * self.delta).clamp(0, 1)


def objective(p, y, lp, kind):

    def logloss(x):
        return x.clamp_min(1e-7).log().mean()

    loss = logloss((p - y).square().mean((1, 2, 3))) + logloss(1 - ssim(p, y, size_average=False))
    for k in (2, 4):
        loss = loss + logloss(1 - ssim(F.avg_pool2d(p, k), F.avg_pool2d(y, k), size_average=False))
    loss = loss + logloss(lp(2 * p - 1, 2 * y - 1).mean())
    if kind == 'balanced':
        loss = loss + logloss(lp(F.avg_pool2d(2 * p - 1, 2), F.avg_pool2d(2 * y - 1, 2)).mean())
    return loss


def augment(batch):
    """Shift the base toward cleaner low frequencies, preserving observed source radiances."""
    x = batch[:, :3]
    low = F.avg_pool2d(batch[:, 32:] - x, 32, 32, ceil_mode=True, count_include_pad=False)
    shift = F.interpolate(low, x.shape[-2:], mode='bilinear', align_corners=False)
    updated = (x + shift * torch.rand((len(x), 1, 1, 1), device=x.device)).clamp(0, 1)
    adj = updated - x
    res = batch[:, 9:24].unflatten(1, (5, 3))
    res.sub_((res.abs().sum(2, keepdim=True) > 0) * adj[:, None])
    batch[:, 6:9].add_(adj - F.avg_pool2d(adj, 3, 1, 1, count_include_pad=False))
    for j in (3, 29):
        vec = batch[:, j:j + 3]
        vec.sub_((vec.abs().sum(1, keepdim=True) > 0) * adj)
    x.copy_(updated)


def fit(phase):
    kind = HEADS[phase]
    seed = 0
    torch.manual_seed(seed)
    rng = random.Random(seed)
    start = sync()
    head_dir = SHARED / 'heads' / phase / kind
    path = home(NAMES[0]) / head_dir
    path.mkdir(parents=True, exist_ok=True)
    assert not (path / 'weights.pt').exists()
    data, held, train = [], [], []
    k = 112
    pools = [[], []]
    for n, v, t, valid in samples():
        if phase == 'dev' and valid:
            held.append((n, v, t))
            continue
        h, w = t.shape[1:]
        train.append((n, v))
        pool = pools[int(n == 'saltpond')]
        for y in range(0, h, k):
            for x in range(0, w, k):
                pool.append((len(data), min(y, h - k), min(x, w - k)))
        data.append(t)
    assert len(data) == (32 if phase == 'dev' else 37)
    net = Router(kind).cuda().to(memory_format=torch.channels_last)
    net.setup(data)
    response = js(Path(__file__).with_name('initial_response.json'))['weights']
    (path / 'response.json').write_text(json.dumps(dict(weights=response), indent=2))
    lp = LPIPS('vgg').cuda().eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=.001, fused=True)
    print(kind, phase, list(map(len, pools)), round(sync() - start, 2), flush=True)
    begin = sync()
    history = []
    for epoch in range(EPOCHS):
        # Equal sampling weight for the two datasets.
        crops = [rng.choice(pools[i % 2]) for i in range(sum(map(len, pools)))]
        rng.shuffle(crops)
        losses = []
        net.train()
        for group in opt.param_groups:
            group['lr'] = .001 * (1 + math.cos(epoch * math.pi / EPOCHS)) / 2
        for i in range(0, len(crops), 8):
            batch = torch.stack([data[j][:, y:y + k, x:x + k] for j, y, x in crops[i:i + 8]]).float()
            if rng.random() < .5:
                batch = batch.flip(2)
            if rng.random() < .5:
                batch = batch.flip(3)
            if rng.random() < .5:
                batch = batch.transpose(2, 3)
            opt.zero_grad(set_to_none=True)
            augment(batch)
            pred = net(batch[:, :32])
            loss = objective(pred, batch[:, 32:], lp, kind)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        net.eval()
        scores = []
        with torch.no_grad():
            for _, _, t in held:
                t = t.float()[None]
                p = net(t[:, :32])
                y = t[:, 32:]
                scores.append([float(-10 * (p - y).square().mean().log10()), float(ssim(p, y)),
                               float(lp(p * 2 - 1, y * 2 - 1).mean())])
        row = dict(epoch=epoch + 1, loss=float(torch.stack(losses).mean()), seconds=sync() - begin, validation=scores)
        assert np.isfinite(row['loss'])
        history.append(row)
        print(kind, epoch + 1, round(row['loss'], 5), round(row['seconds'], 1),
              np.round(np.mean(scores[:4], 0), 5) if scores else '-',
              np.round(scores[-1], 5) if scores else '-', flush=True)
        if epoch == EPOCHS - 1:
            torch.save(dict(kind=kind, model=net.state_dict()), path / 'weights.pt')
        record = dict(kind=kind, phase=phase, seed=seed, epochs=EPOCHS, train=train,
                      validation=[x[:2] for x in held], history=history,
                      peak=torch.cuda.max_memory_allocated() / 2**20, total_seconds=sync() - start,
                      params=sum(p.numel() for p in net.parameters()))
        (path / 'training.json').write_text(json.dumps(record, indent=2))

    target = home('saltpond') / head_dir
    if target.resolve() != path.resolve():
        target.mkdir(exist_ok=True, parents=True)
        for f in ('weights.pt', 'training.json', 'response.json'):
            shutil.copy2(path / f, target / f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=tuple(HEADS))
    fit(parser.parse_args().phase)
