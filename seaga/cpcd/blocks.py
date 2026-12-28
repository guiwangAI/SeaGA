"""Covisibility-Guided Point Cloud Densification (CPCD) from overlapping training views."""

import json
import time

import cv2
import numpy as np

from utils import read_write_model as rw

from seaga.io import sha as digest


def gray(im):
    # Locally normalize contrast to reduce sensitivity to changes in underwater lighting.
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    box = lambda x: cv2.boxFilter(x, -1, (9, 9))
    mu = box(y)
    return np.clip((y - mu) / np.sqrt(np.maximum(box(y * y) - mu * mu, 0) + .00008), -2.5, 2.5)


def relative(a, b):
    R = b['R'] @ a['R'].T
    return R, b['t'] - R @ a['t']


def sweep(a, sources, K, planes):
    """Match local contrast across source views on a discrete depth grid."""
    """Trim the least consistent view per depth hypothesis, then test peak uniqueness."""
    h, w = a['gray'].shape
    lo, hi = a['range']
    invs = np.linspace(1 / hi, 1 / lo, planes, dtype=np.float32)
    costs = np.empty((planes, h, w), np.float32)
    transforms = [relative(a, b) for b in sources]
    invK = np.linalg.inv(K)
    for k, d in enumerate(invs):
        errors = []
        for b, (R, t) in zip(sources, transforms):
            M = R.copy()
            M[:, 2] += t * d
            H = K @ M @ invK
            other = cv2.warpPerspective(b['gray'], H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=20)
            err = cv2.boxFilter(np.minimum(abs(a['gray'] - other), 2.), -1, (5, 5))
            errors.append(err)
        costs[k] = (sum(errors) - np.maximum.reduce(errors)) / (len(errors) - 1)
    ids = costs.argmin(0)
    yy, xx = np.indices(ids.shape)
    best = costs[ids, yy, xx]
    left = costs[np.maximum(ids - 1, 0), yy, xx]
    right = costs[np.minimum(ids + 1, planes - 1), yy, xx]
    offset = np.clip(.5 * (left - right) / np.maximum(left + right - 2 * best, 1e-6), -.5, .5)
    inv = invs[ids] + (invs[1] - invs[0]) * offset
    for k in range(-2, 3):
        costs[np.clip(ids + k, 0, planes - 1), yy, xx] = 10.
    gap = np.maximum(costs.min(0) - best, 0)
    tex = cv2.boxFilter(a['gray']**2, -1, (5, 5))
    conf = np.clip(gap / (best + .07), 0, 1) * np.clip(1 - best / 1.1, 0, 1) * np.clip(tex / .18, 0, 1)
    conf[(ids == 0) | (ids == planes - 1)] = 0
    return 1 / inv, conf


def project(points, b, K):
    p = points @ b['R'].T + b['t']
    uv = p @ K.T
    return (uv[:, :2] / np.maximum(uv[:, 2:], 1e-7)).astype(np.float32), p[:, 2]


def unproject(uv, z, a, K):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    return (rays * z[:, None] - a['t']) @ a['R']


def links(a, b, K):
    """Keep surface matches with small round-trip pixel and relative-depth errors."""
    y, x = np.where(a['conf'] > .045)
    uv = np.stack([x, y], 1).astype(np.float32)
    p = unproject(uv, a['z'][y, x], a, K)
    xy, z = project(p, b, K)
    h, w = a['z'].shape
    ix, iy = np.rint(xy).astype(int).T
    inside = (ix >= 1) & (ix < w - 1) & (iy >= 1) & (iy < h - 1) & (z > 0)
    ix, iy = ix.clip(0, w - 1), iy.clip(0, h - 1)
    other = b['z'][iy, ix]
    back = unproject(xy, other, b, K)
    repro, _ = project(back, a, K)
    px = np.linalg.norm(repro - uv, axis=1)
    rel = abs(other - z) / np.maximum(z, 1e-6)
    keep = inside & (b['conf'][iy, ix] > .045) & (px < 1.25) & (rel < .035)
    score = np.sqrt(a['conf'][y, x] * b['conf'][iy, ix]) * np.exp(-px * .7 - 20 * rel)
    # Coordinates, expected depths in the two camera frames, reciprocal quality.
    return np.c_[uv, xy, a['z'][y, x], z, score][keep].astype(np.float32)


def build(scene, root, dev=False, width=384, planes=96):
    """Rank covisible views, backproject confident pixels and deduplicate 3D seeds."""
    start = time.monotonic()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(128)
    meta = json.loads((scene / 'split.json').read_text())
    tr = meta['train'].copy()
    val = tr[3::8] if dev else []
    tr = [n for n in tr if n not in val]
    assert not set(tr) & set(meta['test'] + val)
    sparse = scene / 'sparse' / '0'
    ims = {im.name: im for im in rw.read_images_binary(sparse / 'images.bin').values()}
    pts = rw.read_points3D_binary(sparse / 'points3D.bin')
    train_ids = {ims[n].id for n in tr}
    usable = {i for i, p in pts.items() if len(train_ids.intersection(p.image_ids)) >= 2}
    H, W = meta['hw']
    w = width
    h = round(H * w / W)
    K = np.array(meta['K'])
    K[0, 0] *= w / W
    K[1, 1] *= h / H
    K[:2, 2] = [(w - 1) * .5, (h - 1) * .5]
    views = []
    for n in tr:
        im = ims[n]
        ids = set(im.point3D_ids) & usable
        R = im.qvec2rotmat()
        depth = (np.stack([pts[i].xyz for i in ids]) @ R.T + im.tvec)[:, 2]
        lo, med, hi = np.percentile(depth, [.5, 50, 99.5])
        rgb = cv2.resize(cv2.imread(str(scene / 'images' / n)), (w, h), interpolation=cv2.INTER_AREA)
        rgb = rgb[:, :, ::-1].astype(np.float32) / 255.
        views.append(dict(name=n, ids=ids, R=R, t=im.tvec, center=-R.T @ im.tvec, med=med,
                          range=(lo * .86, hi * 1.25), rgb=rgb, gray=gray(rgb)))
    for a in views:

        def score(j):
            b = views[j]
            overlap = len(a['ids'] & b['ids']) / np.sqrt(len(a['ids']) * len(b['ids']))
            parallax = np.linalg.norm(a['center'] - b['center']) / a['med']
            return overlap * min(1., parallax / .07) * min(1., .2 / max(parallax, 1.e-6))

        a['neighbors'] = sorted(range(len(tr)), key=score, reverse=True)[:4]
        assert all(score(j) > 0 for j in a['neighbors'])
        a['z'], a['conf'] = sweep(a, [views[j] for j in a['neighbors']], K, planes)
    data = {}
    blocks = []
    seeds = []
    for i, a in enumerate(views):
        entries = []
        votes = np.zeros((h, w), np.float32)
        for j in a['neighbors']:
            pair = links(a, views[j], K)
            if len(pair) < 64:
                continue
            x, y = pair[:, :2].astype(int).T
            votes[y, x] += pair[:, -1]
            key = 'e%d_%d' % (i, j)
            data[key] = pair[rng.choice(len(pair), min(4096, len(pair)), replace=False)]
            entries.append(dict(key=key, to=tr[j], count=len(pair)))
        # Use local confidence for seed selection. Reciprocal votes form the support map.
        y, x = np.where(a['conf'] > .22)
        if len(x):
            pick = rng.choice(len(x), min(6500, len(x)), replace=False, p=a['conf'][y, x] / a['conf'][y, x].sum(dtype=np.float64))
            y, x = y[pick], x[pick]
            pts3 = unproject(np.c_[x, y], a['z'][y, x], a, K)
            seeds.append(np.c_[pts3, a['rgb'][y, x], a['conf'][y, x]])
        data['surface%d' % i] = np.stack([a['z'], np.clip(votes / .6, 0, 1)]).astype(np.float32)
        blocks.append(dict(name=a['name'], sources=[tr[j] for j in a['neighbors']], edges=entries,
                           depth_range=list(a['range']), coverage=float((votes > 0).mean())))
    if any(not b['edges'] for b in blocks):
        raise ValueError('isolated block: insufficient reciprocal support')
    pool = np.vstack(seeds)
    scale = float(np.median([a['med'] for a in views]))
    # Sorting before voxel selection retains the highest-confidence seed in each cell.
    order = np.argsort(-pool[:, 6])
    _, ix = np.unique(np.floor(pool[order, :3] / (scale / w * .80)), axis=0, return_index=True)
    data['seeds'] = pool[order[ix], :6].astype(np.float32)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / 'graph.npz', **data)
    report = dict(scene=scene.name, stage='dev' if dev else 'final', train=tr, validation=val,
                test=meta['test'], split_sha256=digest(scene / 'split.json'), width=w, height=h, planes=planes,
                blocks=blocks, n_seeds=len(ix), depth_scale=scale, seconds=time.monotonic() - start)
    (root / 'graph.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(scene.name, len(ix), round(np.mean([b['coverage'] for b in blocks]), 3), round(report['seconds'], 1), flush=True)
