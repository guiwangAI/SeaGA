"""Per-source monocular prior. Calibration uses the selected block partition only."""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from seaga.data.scene import Data
from seaga.io import load_tensor, save_tensor, sha


def fit(x, y, w):
    """Robustly fit the scale and shift of monocular inverse depth to stereo."""
    a = x.double().view(-1)
    b = y.double().view(-1)
    full = w.double().view(-1) * ((b > .05) & (b < 6)).double()
    current = full.clone()
    for _ in range(6):
        m = current / current.sum().clamp_min(1e-7)
        u = (m * a).sum()
        v = (m * b).sum()
        scale = ((m * (a - u) * (b - v)).sum() / (m * (a - u).square()).sum().clamp_min(1e-8)).clamp_min(0)
        shift = v - u * scale
        residual = (scale * a + shift - b).abs()
        error = residual[full >= full.mean()].median().clamp_min(1e-4)
        current = full / (1 + (residual / error)**2)
    return float(scale), float(shift), float(error)


def align(d):
    """Blend stereo and the aligned prior using the confidence of each pixel."""
    path = d.paths.support(d.phase)
    t = load_tensor(path)
    out = d.paths.calibrated(d.phase)
    result = {}
    for v in d.tr:
        u = load_tensor(d.paths.monocular / (v + '.pt'))
        assert u['sha'] == d.meta['image_hashes'][v]
        y, c = t[v].cuda()
        x = F.interpolate(u['mono'].float().cuda()[None, None], y.shape, mode='area')[0, 0]
        a, b, e = fit(x, y, c)
        q = (a * x + b).clamp(min=0)
        err = (y - q).abs()
        trust = c / (1 + (err / (3 * e))**2)
        target = trust * y + (1 - trust) * q
        result[v] = torch.stack((target, c, trust, q)).cpu()
    info = {v: [float(i) for i in r.mean((1, 2))] for v, r in result.items()}
    print(d.phase, d.name, 'prior', np.array(list(info.values())).mean(0).round(4))
    save_tensor(result, out)


@torch.no_grad()
def make(names):
    # Load the external network only when monocular inference is requested.
    checkout = Path(os.environ['DEPTH_ANYTHING_V2']).resolve()
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    from depth_anything_v2.dpt import DepthAnythingV2

    cv2.setNumThreads(1)
    model = DepthAnythingV2(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024])
    ckpt = checkout / 'checkpoints/depth_anything_v2_vitl.pth'
    model.load_state_dict(load_tensor(ckpt))
    model.cuda().eval()
    for n in names:
        t = time.perf_counter()
        d = Data(n, 'final')
        folder = d.paths.monocular
        folder.mkdir(exist_ok=True, parents=True)
        for j, v in enumerate(d.tr):
            dst = folder / (v + '.pt')
            if dst.exists():
                continue
            raw = d.raw / 'images' / v
            assert v not in d.meta['test'] and d.meta['image_hashes'][v] == sha(raw)
            image, _ = model.image2tensor(cv2.imread(str(raw)), 518)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(torch.cat((image, image.flip(-1))))
            z = (out[0].float() + out[1].float().flip(-1)) / 2
            assert torch.isfinite(z).all()
            save_tensor(dict(sha=d.meta['image_hashes'][v], mono=z.half().cpu()), dst)
            if j % 20 == 0:
                print(n, v, j, round(time.perf_counter() - t, 2))
        for ph in ['dev', 'final']:
            align(Data(n, ph))
        (folder / 'time.json').write_text(json.dumps(dict(seconds=time.perf_counter() - t, depth_model=sha(ckpt), names=d.tr)))
        print('done', n, round(time.perf_counter() - t, 2))
