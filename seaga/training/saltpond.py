"""Main streamed SaltPond geometry training. Run via python -m seaga train saltpond."""

import argparse
import fcntl
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from fused_ssim import fused_ssim
from torch.nn import functional as F

from seaga.cpcd.initialization import init_cloud
from seaga.data.camera import cam
from seaga.data.scene import Data
from seaga.gcds.supervision import depth_loss, depth_targets
from seaga.io import sha
from seaga.paths import paths_for, steps_for
from seaga.training.medium import KIND, Medium, config, sync

TAG = 'tile'
STEPS = steps_for('saltpond', 'final')


def schedule():
    """Rescale relative phase boundaries for the 20k SaltPond run."""
    cfg = config()
    original = cfg.iterations
    for key in ('position_lr_max_steps', 'opacity_reset_interval',
                'densification_interval', 'densify_from_iter', 'densify_until_iter'):
        setattr(cfg, key, max(1, round(getattr(cfg, key) * STEPS / original)))
    cfg.iterations = STEPS
    return cfg


@torch.no_grad()
def save_compatible(g, path):
    # The PLY loader instantiates GaussianModel(3). Stream its expected zero SH
    # columns on CPU without storing them in CUDA memory or in Adam state.
    names = (['x', 'y', 'z', 'nx', 'ny', 'nz'] + ['f_dc_' + str(i) for i in range(3)]
             + ['f_rest_' + str(i) for i in range(45)] + ['opacity']
             + ['scale_' + str(i) for i in range(3)] + ['rot_' + str(i) for i in range(4)])
    n = len(g.get_xyz)
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
    header += ['property float ' + col for col in names] + ['end_header', '']
    with path.open('wb') as stream:
        stream.write(('\n'.join(header)).encode('ascii'))
        for i in range(0, n, 65536):
            s = slice(i, i + 65536)
            t = torch.cat((g._xyz[s], g._features_dc[s, 0], g._opacity[s],
                           g._scaling[s], g._rotation[s]), dim=1).cpu().numpy()
            if not np.isfinite(t).all():
                raise ValueError('Non-finite Gaussian parameter')
            data = np.zeros((len(t), len(names)), dtype='<f4')
            data[:, :3], data[:, 6:9], data[:, 54:] = t[:, :3], t[:, 3:6], t[:, 6:]
            data.tofile(stream)


@torch.no_grad()
def target_u8(d, v):
    assert v in d.tr
    file = d.raw / 'images' / v
    assert sha(file) == d.meta['image_hashes'][v]
    with Image.open(file) as f:
        x = np.asarray(f).copy()
    assert x.dtype == np.uint8 and x.shape == (*d.meta['hw'], 3)
    return torch.from_numpy(x).permute(2, 0, 1).contiguous()


class TrainWater(Medium):
    """The tile rasterizer, fused water kernel and static features share one camera."""

    def __init__(self, d):
        from seaga.training.water_ops import residual
        from seaga.native.tile_rasterizer import GaussianRasterizer, GaussianRasterizationSettings

        super().__init__(d, KIND)
        self.settings_type = GaussianRasterizationSettings
        self.rasterizer_type = GaussianRasterizer
        self.fast = residual

    def water_features(self, c):
        if not hasattr(c, 'water_features'):
            c.water_features = super().water_features(c)
        return c.water_features

    def colors(self, c, g, field):
        return self.fast(c, g, field, self.unit)


def run():
    name, phase, total = 'saltpond', 'final', STEPS
    folder = paths_for(name).geometry(phase)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'model.json').exists():
            raise FileExistsError(folder)
        train(name, phase, total, folder)


def train(name, phase, total, folder):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    begin = sync()
    torch.manual_seed(0)
    rng = random.Random(0)
    d = Data(name, phase)
    cfg = schedule()
    assert d.g['train'] == d.tr and not set(d.tr) & set(d.meta['test'] + d.held)
    p = np.stack([d.camera(v)[2] for v in d.tr])
    extent = 1.1 * np.linalg.norm(p - p.mean(0), axis=1).max()
    g = init_cloud(d, extent, storage_degree=0)
    assert g._features_rest.shape[1] == 0
    g.training_setup(cfg)
    g.optimizer = torch.optim.Adam(g.optimizer.param_groups, lr=0, eps=1.e-15, fused=True)
    model = TrainWater(d).cuda()
    water = torch.optim.Adam(model.parameters(), lr=cfg.feature_lr, fused=True)

    # The pinned CPU targets remain immutable while the next view is in flight.
    tables = depth_targets(d, pinned=True)
    targets = {v: target_u8(d, v).pin_memory() for v in d.tr}
    views = {v: cam(d, v) for v in d.tr}
    for c in views.values():
        c.camera_center = c.camera_center.contiguous()
    info = dict(
        kind=KIND, tag=TAG, train=d.tr, split=sha(d.raw / 'split.json'),
        seed=0, history=[], step_config=vars(cfg), fused=True, stream=True, tiles=True,
        source=sha(Path(__file__)), degree=0,
        gpu=torch.cuda.get_device_name(), resolution=d.meta['hw'],
        supervision_MiB=sum(x.numel() * x.element_size() for t in (targets, tables) for x in t.values()) / 2**20,
    )
    remaining = []
    source_order = []
    for _ in range(total):
        if not remaining:
            remaining = d.tr.copy()
            rng.shuffle(remaining)
        source_order.append(remaining.pop())
    copy_stream = torch.cuda.Stream()

    def fetch(i):
        key = source_order[i]
        with torch.cuda.stream(copy_stream):
            return tuple(arr[key].cuda(non_blocking=True) for arr in (targets, tables))

    next_pair = fetch(0)
    start = sync()
    info['setup_s'] = start - begin
    print('start', name, phase, total, len(g.get_xyz), 'setup_s', round(info['setup_s'], 2), flush=True)
    for it in range(1, total + 1):
        g.update_learning_rate(it)
        v = source_order[it - 1]
        source, supervision = next_pair
        current = torch.cuda.current_stream()
        current.wait_stream(copy_stream)
        source.record_stream(current)
        supervision.record_stream(current)
        if it < total:
            next_pair = fetch(it)
        c = views[v]
        factor = 4 if it <= cfg.opacity_reset_interval else 2 if it <= 2 * cfg.opacity_reset_interval else 1
        c.image_height, c.image_width = [j // factor for j in d.meta['hw']]
        y = source.float().div_(255.)
        if factor > 1:
            y = F.avg_pool2d(y, factor)
        if it == cfg.densify_until_iter:
            for group in water.param_groups:
                group['lr'] = cfg.feature_lr / 10

        x, z, xy, radii = model(c, g)
        x = x.clamp(0, 1)
        wt = 1. / (x.detach().mean(0) + .01)
        l1 = ((x - y).abs() * (wt / wt.mean())).mean()
        ss = 1 - fused_ssim(x[None], y[None])
        dep = depth_loss(z, supervision, model.unit)
        loss = (1 - cfg.lambda_dssim) * l1 + cfg.lambda_dssim * ss + cfg.lambda_dssim * (1 - it / cfg.iterations) * dep
        loss.backward()
        with torch.no_grad():
            if it < cfg.densify_until_iter:
                # Avoid repeated boolean advanced indexing and its CUDA synchronizations.
                valid = radii > 0
                g.max_radii2D.copy_(torch.maximum(g.max_radii2D, radii.float()))
                delta = torch.linalg.vector_norm(xy.grad[:, :2], dim=1)
                g.xyz_gradient_accum[:, 0].add_(torch.where(valid, delta, 0.))
                g.denom[:, 0].add_(valid)
                if it > cfg.densify_from_iter and it % cfg.densification_interval == 0:
                    limit = 20 if it > cfg.opacity_reset_interval else None
                    g.densify_and_prune(cfg.densify_grad_threshold, .005, extent, limit, radii)
                if it % cfg.opacity_reset_interval == 0:
                    g.reset_opacity()
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)
            water.step()
            water.zero_grad(set_to_none=True)
            if it % 500 == 0 or it == total:
                assert torch.isfinite(loss)
                row = [it, len(g.get_xyz), round(sync() - start, 2), *[round(float(t), 6) for t in (l1, ss, dep)]]
                info['history'].append(row)
                print(row, flush=True)

    stop = sync()
    info.update(points=len(g.get_xyz), iteration=total, seconds=stop - start,
                peak=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)
    save_compatible(g, folder / 'point_cloud.ply')
    torch.save(model.state_dict(), folder / 'water.pt')
    (folder / 'unit.json').write_text(json.dumps(dict(unit=d.g['depth_scale'])))
    info.update(save_s=sync() - stop, wall_s=sync() - begin)
    (folder / 'model.tmp').write_text(json.dumps(info, indent=2))
    (folder / 'model.tmp').replace(folder / 'model.json')
    print('done', folder, info['seconds'], info['peak'], flush=True)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
