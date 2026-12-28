"""Evaluate SeaGA and save predictions or time 20 rendering passes.

Use python -m seaga eval or python -m seaga time to select the correct work directories.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from seaga.io import sha
from seaga.paths import SCENES, TAG, paths_for

LOOPS = 20
LABELS = ['PSNR', 'SSIM', 'VGG_normalized', 'Alex_normalized', 'VGG_legacy']


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.part')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    try:
        os.link(tmp, path)  # Publish atomically, never replace a previous run.
    finally:
        tmp.unlink()


def bundle(folder):
    paths = sorted(p for p in folder.rglob('*') if p.is_file())
    check(paths, 'empty deployment ' + str(folder))
    hashes = {str(p.relative_to(folder)): sha(p) for p in paths}
    uid = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return dict(bundle_sha=uid, files=hashes, deploy_bytes=sum(p.stat().st_size for p in paths))


class TestScene:
    """Use COLMAP poses and the frozen split directly, without a train-side depth graph."""

    def __init__(self, n):
        from utils import read_write_model as rw
        self.name = n
        self.raw = paths_for(n).prepared
        self.meta = read(self.raw / 'split.json')
        self.split = sha(self.raw / 'split.json')
        self.held = self.meta['test']
        train = self.meta['train']
        check(self.held and len(set(train + self.held)) == len(train + self.held), 'split overlap')
        poses = self.raw / 'sparse/0/images.bin'
        expected = self.meta.get('colmap_sha256', {}).get('images.bin')
        if expected:
            check(sha(poses) == expected, 'COLMAP hash')
        self.cams = {c.name: c for c in rw.read_images_binary(poses).values() if c.name in self.held}
        check(set(self.cams) == set(self.held), 'missing held-out pose')

    def camera(self, v):
        from seaga.data.scene import Data
        return Data.camera(self, v)

    def truth(self, v):
        from seaga.data.scene import Data
        check(v in self.held and Path(v).name == v, 'forbidden reference')
        return Data.rgb(self, v)


def quality(d, folder, stamp):
    from seaga.rendering.renderer import load
    from seaga.evaluation.metrics import keys, scores
    from lpipsPyTorch.modules.lpips import LPIPS
    import torch
    check(keys == LABELS, 'metric implementation changed')
    net = load(folder)
    vgg, alex = [LPIPS(k).cuda().eval() for k in ['vgg', 'alex']]
    dst = paths_for(d.name).metrics
    dst.mkdir(parents=True, exist_ok=True)
    rows, diagnostics = {}, {}
    for v in d.held:
        pred = net.draw(*d.camera(v)[:2])
        check(pred.is_cuda and pred.dtype == torch.float32 and pred.is_contiguous(), (v, pred.dtype, pred.stride()))
        check(list(pred.shape) == [3, *d.meta['hw']] and torch.isfinite(pred).all(), v)
        lo, hi = float(pred.min()), float(pred.max())
        check(lo >= -1e-5 and hi <= 1.00001, ('invalid RGB', v, lo, hi))
        truth = d.truth(v)
        check(pred.shape == truth.shape, 'evaluation resolution')
        rows[v] = scores(pred, truth, vgg, alex)
        check(np.isfinite(rows[v]).all(), (v, rows[v]))
        diagnostics[v] = dict(min=lo, max=hi, mae=float((pred - truth).abs().mean()))
        torch.save(pred.detach().cpu(), dst / (v + '.pt'))
        del pred, truth
    arr = np.asarray(list(rows.values()))
    rec = dict(name=d.name, kind=TAG, split=d.split, labels=keys, hw=d.meta['hw'], views=rows,
               mean=arr.mean(0).tolist(), diagnostics=diagnostics, saved=True, **stamp)
    save(dst / 'metrics.json', rec)
    print('quality', TAG, d.name, np.round(rec['mean'][:3], 7), flush=True)


def processes():
    # Find this CUDA process by UUID, even if CUDA and nvidia-smi disagree on ordinals.
    try:
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader,nounits'], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        if os.name != 'nt':
            raise
        return None, None
    rows = [tuple(x.strip() for x in s.split(',')) for s in raw.splitlines() if ',' in s]
    devices = {u for u, pid in rows if pid == str(os.getpid())}
    if not devices and os.name == 'nt':
        # Some Windows drivers omit the process table. Sharing is unknown.
        return None, None
    uid, = devices
    return uid, sorted(int(pid) for u, pid in rows if u == uid and pid.isdigit() and int(pid) != os.getpid())


def timing(d, folder, stamp):
    import torch
    from seaga.data.camera import cam
    from seaga.evaluation.timing import clear, clock
    from seaga.rendering.renderer import load

    path = paths_for(d.name).timing / 'timing.json'
    if path.exists():
        old = read(path)
        check(old['split'] == d.split and old['loops'] == LOOPS, path)
        check(old['bundle_sha'] == stamp['bundle_sha'], path)
        print('existing', path, flush=True)
        return
    cams = {v: (cam(d, v), d.camera(v)) for v in d.held}
    clear()
    uid, before = processes()
    net = load(folder)
    row = clock(lambda _, pose: net.draw(*pose[:2]), cams, LOOPS)
    row.update(stamp)
    del net
    post_uid, after = processes()
    if uid is not None and post_uid is not None:
        check(uid == post_uid, 'CUDA device mismatch')
    shared = bool(before or after) if before is not None and after is not None else None
    vals = np.asarray(list(row['ms'].values()))
    check(vals.shape == (len(d.held), LOOPS) and np.isfinite(vals).all() and vals.min() > 0, TAG)
    row.update(name=d.name, method=TAG, loops=LOOPS, p95=float(np.percentile(vals, 95)),
               fps=1000. / row['median_ms'], split=d.split, hw=d.meta['hw'], shared=shared,
               gpu=os.getenv('CUDA_VISIBLE_DEVICES', '0'), uuid=uid or post_uid, device=torch.cuda.get_device_name(),
               pids_before=before, pids_after=after, pid=os.getpid())
    save(path, row)
    print('time', TAG, d.name, round(row['median_ms'], 4), 'ms', round(row['peak_MiB'], 1),
          'MiB', 'shared', row['shared'], flush=True)
    clear()


def evaluate(name, mode):
    d = TestScene(name)
    folder = paths_for(name).model()
    model = read(folder / 'model.json')
    check(model['schema'] == 1 and model['split'] == d.split,
          f'{name}: use the original prepared split.json for this deployment')
    stamp = bundle(folder)
    if mode == 'time':
        timing(d, folder, stamp)
        return
    metrics = paths_for(name).metrics / 'metrics.json'
    if metrics.exists():
        old = read(metrics)
        check(old['split'] == d.split and old['bundle_sha'] == stamp['bundle_sha'],
              f'{name}: scores belong to a different model or split. Use a fresh work directory.')
        check(old['saved'] and list(old['views']) == d.held and
              all((metrics.parent / (v + '.pt')).is_file() for v in d.held),
              f'{name}: incomplete predictions. Use a fresh work directory.')
        print('existing', metrics, flush=True)
    else:
        quality(d, folder, stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('quality', 'time'))
    parser.add_argument('scenes', nargs='+', choices=SCENES)
    args = parser.parse_args()
    import torch
    with torch.no_grad():
        for name in args.scenes:
            evaluate(name, args.mode)


if __name__ == '__main__':
    main()
