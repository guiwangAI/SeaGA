"""Offline fitting of camera-local surface patches, shared residual bases and range indices."""

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from seaga.io import js, sha, load_tensor as read, save_tensor as save
from seaga.native import load_library
from seaga.paths import paths_for
from seaga.wptf.weights import table


def palette(x, k):
    # Fit scalar factors of a scene-dependent product quantizer.
    x = x.contiguous().cpu().numpy().ravel()
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return torch.full((k,), lo, device='cuda')
    bins = np.linspace(lo, hi, 16385)
    counts, _ = np.histogram(x, bins)
    v = (bins[1:] + bins[:-1]) * .5
    c = np.cumsum(counts**(1 / 3))
    centers = np.interp((np.arange(k) + .5) * c[-1] / k, c, v)
    for _ in range(20):
        ids = np.searchsorted((centers[:-1] + centers[1:]) * .5, v)
        pop = np.bincount(ids, weights=counts, minlength=k)
        total = np.bincount(ids, weights=counts * v, minlength=k)
        new = np.where(pop > 0, total / np.maximum(pop, 1), centers)
        if np.array_equal(new, centers):
            break
        centers = new
    return torch.from_numpy(centers.astype('f')).cuda()


@torch.no_grad()
def fit(n, phase):
    """Fit and quantize surface residuals using only the active training cameras."""
    stream = centered = phase == "final"
    tag = "stream" if stream else "basis"
    sharp = 1.0 if stream else 0.0
    fusion = 0.2
    gradient = True
    root = paths_for(n).surface(phase)
    root.mkdir(exist_ok=True, parents=True)
    if (root / 'fit.json').exists():
        info = js(root / 'fit.json')
        assert info['sharp'] == sharp and info['fusion'] == fusion and info.get('gradient', False) == gradient
        assert info.get('centered', False) == centered and info.get('stream', False) == stream
        return
    tic = time.monotonic()
    from seaga.wptf.features import bank_path
    from seaga.data.scene import Data
    d = Data(n, phase)
    data = read(bank_path(d))
    poses, centers = (data[a].numpy() for a in ('poses', 'centers'))
    assert data['names'] == d.tr and set(d.tr).isdisjoint(d.held + d.meta['test'])
    H, W = data['hw']
    h, w = H // 4, W // 4
    unit = d.g['depth_scale']
    N = len(d.tr)
    assert abs(float(data['unit']) / unit - 1) < 1e-5, 'Use a fresh SeaGA surface cache'
    cal = read(d.paths.calibrated(phase))
    assert set(cal) == set(d.tr)
    params = np.stack([table(poses, centers, unit, R, C, i)[0] for i, (R, C) in enumerate(zip(poses, centers))])
    photos = data.pop('images').contiguous()
    depth = data.pop('inv').contiguous()
    if stream:
        cpu_rgb, cpu_inv = photos.pin_memory(), depth.pin_memory()
        photos = torch.empty_like(cpu_rgb[:6], device='cuda')
        depth = torch.empty_like(cpu_inv[:6], device='cuda')
    else:
        photos = photos.cuda()
        depth = depth.cuda()
    extent = 6 if stream else N
    assert photos.dtype == torch.uint8 and photos.shape == (extent, H, W, 4)
    assert depth.dtype == torch.float16 and depth.shape == (extent, H, W)
    fx, fy = float(data['fx']), float(data['fy'])
    solver = load_library('fit').solve
    solver.argtypes = [ct.c_int] * 2 + [ct.c_float] * 2 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_float] * 2 + [ct.c_void_p]
    solver.restype = ct.c_int
    fitted = torch.empty((4, H, W), device='cuda')
    torch.cuda.synchronize()
    start = time.monotonic()

    def solve(i):
        j, tab = i, params
        if stream:
            j = 0
            tab = params[i:i + 1].copy()
            ids = [i] + tab[0, :, 12].astype(int).tolist()
            assert len(set(ids)) == 6
            tab[0, :, 12] = np.arange(1, 6)
            for slot, source in enumerate(ids):
                photos[slot].copy_(cpu_rgb[source], non_blocking=True)
                depth[slot].copy_(cpu_inv[source], non_blocking=True)
        rc = solver(W, H, fx, fy, j, photos.data_ptr(), depth.data_ptr(), tab.ctypes.data, sharp, fusion, fitted.data_ptr())
        if rc:
            raise RuntimeError(rc)
        a = fitted[:3]
        # Screened gradient-domain fit. Preserve local slopes under misregistration.
        # A 3x3 screen is the support of the subsequent structure decoder.
        reference = photos[j, :, :, :3].permute(2, 0, 1).float() / 255.
        shift = F.avg_pool2d(a - reference, 3, 1, 1, count_include_pad=False)
        if centered:
            # A separate water-path estimator handles broad changes. Do not
            # bake the same chromatic offset twice into overlapping charts.
            low = F.avg_pool2d(shift, 32, 32, ceil_mode=True, count_include_pad=False)
            shift -= F.interpolate(low[None], (H, W), mode='bilinear', align_corners=False)[0]
        a = (reference + shift).clamp(0, 1)
        coarse = F.interpolate(a[None], (h, w), mode='area')
        residual = a - F.interpolate(coarse, (H, W), mode='bilinear', align_corners=False)[0]
        r, g, b = residual.unbind(0)
        y = (r + 2 * g + b) * .25
        return coarse, torch.stack([y, (r - b) * .5, g - y])
    learn = torch.cat([solve(i)[1].flatten(1)[:, ::max(1, (H * W * N) // 1200000)].clone() for i in range(N)], 1)
    assert torch.isfinite(learn).all()
    centers3 = [palette(x, k) for x, k in zip(learn, [256, 16, 16])]
    bins = [((c[1:] + c[:-1]) * .5).contiguous() for c in centers3]
    ids = torch.arange(65536, device='cuda')
    y, a, b = [f[x] for f, x in zip(centers3, [ids & 255, (ids >> 8) & 15, ids >> 12])]
    codebook = torch.stack([y - b + a, y + b, y - b - a, y * 0], 1).float().contiguous()
    nword = H * W + h * w * 4
    pages = torch.empty((N, nword), dtype=torch.int32)
    stats = []
    for i, v in enumerate(d.tr):
        basecolor, high = solve(i)
        yi, u, vv = [torch.bucketize(x, cut, out_int32=True) for x, cut in zip(high, bins)]
        code = yi | (u << 8) | (vv << 12)
        packed = (code << 16) | (depth[0 if stream else i].view(torch.int16).int() & 65535)
        q = F.interpolate(cal[v][None, :1].cuda() / unit, (h, w), mode='bilinear', align_corners=False)
        # Coarse surface basis and smooth extrapolation; no separate border photo bank.
        block = torch.cat((basecolor, q), 1)[0].permute(1, 2, 0).contiguous().half()
        smooth = F.avg_pool2d(basecolor, 9, 1, 4, count_include_pad=False)
        border = torch.cat((smooth, q), 1)[0].permute(1, 2, 0).contiguous().half()
        page = torch.cat((packed.flatten(), block.view(torch.int32).flatten(), border.view(torch.int32).flatten()))
        pages[i].copy_(page.cpu())
        stats.append(float(fitted[3].mean()))
        if (i + 1) % 32 == 0:
            print(n, i + 1, N, time.monotonic() - start, flush=True)
    assert min(stats) > 0 and all(np.isfinite(stats))
    torch.cuda.synchronize()
    stop = time.monotonic()
    state = dict(poses=data['poses'].clone(), centers=data['centers'].clone(), fx=fx, fy=fy, unit=float(unit), hw=[int(H), int(W)],
        codebook=codebook.cpu(), pages=pages, format='range_pq', schema=1)
    save(state, root / 'field.pt')
    info = dict(scene=n, tag=tag, phase=phase, split=sha(d.raw / 'split.json'), inputs=d.tr, setup_s=start - tic, solve_s=stop - start,
        save_s=time.monotonic() - stop, pages=N, bytes=(root / 'field.pt').stat().st_size, peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        fusion=fusion, sharp=sharp, gradient=gradient, centered=centered, stream=stream, crossview_fraction=np.mean(stats), source=sha(Path(__file__)))
    (root / 'fit.json').write_text(json.dumps(info, indent=2))
    print('fitted', n, tag, N, info['solve_s'], info['bytes'], info['crossview_fraction'], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "final"))
    parser.add_argument("scene")
    opt = parser.parse_args()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fit(opt.scene, opt.phase)
