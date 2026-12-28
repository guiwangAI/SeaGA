"""Train auxiliary geometry for all scenes or final geometry for SeaThru."""

import argparse
import copy
import random

import numpy as np
import torch
from fused_ssim import fused_ssim
from torch.nn import functional as F

from utils.loss_utils import ssim

from seaga.cpcd.initialization import init_cloud
from seaga.data.camera import cam
from seaga.data.scene import Data
from seaga.gcds.supervision import depth_loss, depth_targets
from seaga.io import sha
from seaga.paths import SCENES, steps_for
from seaga.training.medium import KIND, Medium, config, store_cloud, sync


@torch.no_grad()
def dev(d, g, model):
    assert d.dev
    rows = []
    for v in d.held:
        x = model(cam(d, v), g)[0].clamp(0, 1)
        y = d.rgb(v)
        rows.append([float(-10 * (x - y).square().mean().log10()), float(ssim(x, y))])
    return np.mean(rows, 0).tolist()


def run(n, phase):
    total = steps_for(n, phase)
    rng = random.Random(0)
    torch.manual_seed(0)
    d = Data(n, phase)
    assert d.tr == d.g['train'] and not set(d.tr).intersection(d.meta['test'])
    # The 7k auxiliary model uses the first part of the full 30k schedule.
    cfg = config()
    p = np.stack([d.camera(v)[2] for v in d.tr])
    extent = 1.1 * np.linalg.norm(p - p.mean(0), axis=1).max()
    g = init_cloud(d, extent)
    g.training_setup(cfg)
    g.optimizer = torch.optim.Adam(g.optimizer.param_groups, lr=0, eps=1e-15, fused=True)
    model = Medium(d, KIND).cuda()
    water = torch.optim.Adam(model.parameters(), lr=cfg.feature_lr, fused=True)

    tables = depth_targets(d)
    views = {v: cam(d, v) for v in d.tr}
    data = {v: d.support(v).contiguous() for v in d.tr}
    info = dict(kind=KIND, train=d.tr, split=sha(d.raw / 'split.json'), seed=0, history=[])
    views_to_draw = []
    start = sync()
    print(n, phase, KIND, total, len(g.get_xyz))
    for it in range(1, total + 1):
        g.update_learning_rate(it)
        if not views_to_draw:
            views_to_draw = d.tr.copy()
            rng.shuffle(views_to_draw)
        v = views_to_draw.pop()
        c = copy.copy(views[v])
        y = data[v]
        factor = 4 if it <= cfg.opacity_reset_interval else 2 if it <= 2 * cfg.opacity_reset_interval else 1
        if factor > 1:
            c.image_height, c.image_width = c.image_height // factor, c.image_width // factor
            y = F.avg_pool2d(y, factor)
        if it == cfg.densify_until_iter:
            for group in water.param_groups:
                group['lr'] = cfg.feature_lr / 10

        x, z, xy, radii = model(c, g)
        x = x.clamp(0, 1)
        wt = 1. / (x.detach().mean(0) + .01)
        l1 = ((x - y).abs() * (wt / wt.mean())).mean()
        ss = 1 - fused_ssim(x[None], y[None])
        dep = depth_loss(z, tables[v], model.unit)
        loss = (1 - cfg.lambda_dssim) * l1 + cfg.lambda_dssim * ss
        loss = loss + cfg.lambda_dssim * (1 - it / cfg.iterations) * dep
        loss.backward()
        with torch.no_grad():
            if it < cfg.densify_until_iter:
                mask = radii > 0
                g.max_radii2D[mask] = torch.maximum(g.max_radii2D[mask], radii[mask].float())
                g.add_densification_stats(xy, mask)
                if it > cfg.densify_from_iter and it % cfg.densification_interval == 0:
                    threshold = 20 if it > cfg.opacity_reset_interval else None
                    g.densify_and_prune(cfg.densify_grad_threshold, .005, extent, threshold, radii)
                if it % cfg.opacity_reset_interval == 0:
                    g.reset_opacity()
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)
            water.step()
            water.zero_grad(set_to_none=True)
            if it % 500 == 0 or it == total:
                assert torch.isfinite(loss)
                row = [it, len(g.get_xyz), round(sync() - start, 2), *[round(float(a), 6) for a in (l1, ss, dep)]]
                if d.dev and (it % 3000 == 2500 or it == total):
                    row += dev(d, g, model)
                print(row, flush=True)
                info['history'].append(row)
    info['seconds'] = sync() - start
    store_cloud(d, g, model, total, info)
    print('done', n)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'final'))
    parser.add_argument('scene', choices=SCENES)
    args = parser.parse_args()
    if args.scene == 'saltpond' and args.phase == 'final':
        parser.error('Use python -m seaga train saltpond for the final SaltPond geometry.')
    run(args.scene, args.phase)
