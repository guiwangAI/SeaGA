"""Verify SeaGA predictions using only the deployment and camera poses.

An isolated child renders fresh predictions before the parent compares them
against saved tensors. The audit covers Python file events only.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = {'cloud.pt', 'field.pt', 'water.pt', 'head.pt', 'response.json', 'model.json'}
# Per-view tolerances for normalized RGB, independent of scene or tag.
MAE_LIMIT, ABS_LIMIT = 1e-4, 2e-2


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def validate_pose(p):
    check(set(p) == {'R', 't'}, 'expected only R,t')
    R, t = np.asarray(p['R'], dtype=float), np.asarray(p['t'], dtype=float)
    check(R.shape == (3, 3) and t.shape == (3,), 'invalid pose dimensions')
    check(np.isfinite(t).all() and np.isfinite(R).all(), 'invalid pose values')
    check(np.allclose(R @ R.T, np.eye(3), atol=1e-6, rtol=0) and np.linalg.det(R) > 0,
          'invalid camera rotation')
    return R, t


def midpoint(views):
    # Interpolate two adjacent world-to-camera poses. The SO(3) polar mean is
    # the shortest-arc midpoint. Interpolate camera centers in world space.
    check(len(views) >= 2, 'two poses required')
    i = (len(views) - 2) // 2
    R, t = validate_pose(views[i])
    S, u = validate_pose(views[i + 1])
    U, s, Vt = np.linalg.svd(R + S)
    check(s.min() > 1e-8, 'ambiguous half-turn between poses')
    U[:, -1] *= np.sign(np.linalg.det(U @ Vt))
    A = U @ Vt
    center = -(R.T @ t + S.T @ u) / 2
    p = {'R': A.tolist(), 't': (-A @ center).tolist()}
    validate_pose(p)
    return i, p


class Audit:
    """Fail on any forbidden attempt, including those caught inside a library."""

    def __init__(self, folder, poses, code, libraries):
        self.inputs = {folder / f for f in MODEL} | {poses}
        self.code = code
        self.libraries = libraries
        self.outputs = set()
        self.cwd = Path.cwd()
        self.reads, self.sources, self.denied = set(), set(), []

    def deny(self, event, name):
        msg = f'{event}: {name}'
        self.denied.append(msg)
        raise PermissionError('standalone renderer refused ' + msg)

    def __call__(self, event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.exec', 'socket.connect'):
            self.deny(event, args[0])
        if event not in ('open', 'ctypes.dlopen', 'os.listdir', 'os.scandir'):
            return
        f = args[0]
        if f is None and event == 'ctypes.dlopen':
            return
        if isinstance(f, int):
            self.deny(event, f)
        p = Path(os.fsdecode(f) if f is not None else '.').resolve()
        if event == 'open':
            _, mode, flags = args
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                if p in self.outputs and flags & os.O_WRONLY and flags & os.O_EXCL:
                    return
                self.deny(event, p)
            if p in self.inputs:
                self.reads.add(p.name)
                return
        project = any(r == p or r in p.parents for r in self.code)
        library = any(r == p or r in p.parents for r in self.libraries)
        if event in ('os.listdir', 'os.scandir'):
            if p == HERE.parents[1] or project or library or p == self.cwd or self.cwd in p.parents:
                return
        elif (project or library) and p.suffix.lower() in {'.py', '.pyc', '.so', '.pyd', '.dll'}:
            if project:
                self.sources.add(str(p))
            return
        self.deny(event, p)


def render_child(folder, poses):
    # Initialize the Python/CUDA environment before loading any project code.
    import torch
    import torchvision  # initialize dependencies before starting the file audit
    import cv2  # load optional image codecs before the audit
    torch.cuda.init()
    check(not any(Path.cwd().iterdir()), 'worker requires an empty directory')
    project = HERE.parents[1]
    code = {project / 'seaga', project / 'third_party'}
    libraries = {Path(p).resolve() for p in sys.path if p and Path(p).is_dir()
                 and (Path(p).name in ('site-packages', 'dist-packages', 'lib-dynload', 'DLLs')
                      or Path(p).resolve() == Path(os.__file__).resolve().parent)}
    hook = Audit(folder, poses, code, libraries)
    sys.addaudithook(hook)
    sys.path.insert(0, str(project))
    from seaga.rendering.renderer import load

    views = json.loads(poses.read_text(encoding='utf8'))
    i, novel = midpoint(views)
    with torch.no_grad():
        net = load(folder)
        for j, p in enumerate([*views, novel]):
            x = net.draw(*validate_pose(p))
            check(x.is_cuda and x.dtype == torch.float32 and list(x.shape) == [3, *net.bank.hw], j)
            a = x.contiguous().cpu().numpy()
            check(a.min() >= -1e-5 and a.max() <= 1.00001, ('invalid RGB', j))
            dst = Path.cwd() / f'{j}.f32'
            hook.outputs.add(dst)
            with dst.open('xb') as f:
                f.write(memoryview(a).cast('B'))
            del x, a

    check(hook.reads == MODEL | {'poses.json'}, ('incomplete input audit', hook.reads))
    check(not hook.denied, hook.denied)
    audit = dict(scope='Python audit events during project import, model load and rendering',
                 empty_cwd=True, reads=sorted(hook.reads), denied=hook.denied,
                 sources=sorted(hook.sources), device=torch.cuda.get_device_name(),
                 frames=len(views), midpoint_index=i, midpoint=novel)
    dst = Path.cwd() / 'audit.json'
    hook.outputs.add(dst)
    with dst.open('x', encoding='utf8') as f:
        json.dump(audit, f, allow_nan=False)


def model_stamp(folder):
    check(folder.resolve() == folder and {p.name for p in folder.iterdir()} == MODEL, folder)
    check(all((folder / f).is_file() and not (folder / f).is_symlink() for f in MODEL), folder)
    return bench.bundle(folder)


def prediction(scores, v):
    check(v and Path(v).name == v and v not in ('.', '..'), v)
    p = scores / (v + '.pt')
    check(p.resolve() == p and p.is_file(), f'missing regular prediction {p}, run python -m seaga eval in a fresh work directory')
    return p


def publish(path, obj):
    if path.exists():
        check(not path.is_symlink() and bench.read(path) == obj, f'conflicting artifact {path}')
    else:
        bench.save(path, obj)


def prepare(name, tag, folder, scores, dst):
    data = bench.TestScene(name)
    rec = bench.read(scores / 'metrics.json')
    stamp = model_stamp(folder)
    model = bench.read(folder / 'model.json')
    check(model['schema'] == 1 and model['split'] == rec['split'] == data.split, 'split or model schema')
    check(rec['name'] == name and rec['kind'] == tag and rec['hw'] == data.meta['hw'], 'score identity')
    check(all(rec[k] == v for k, v in stamp.items()), 'deployment differs from scored model')
    check(rec['saved'], 'run python -m seaga eval in a fresh work directory')
    check(list(rec['views']) == data.held and len(data.held) >= 2, 'held-out order or count')
    poses, refs = [], {}
    for v in data.held:
        R, t, _ = data.camera(v)
        p = {'R': R.tolist(), 't': t.tolist()}
        validate_pose(p)
        poses.append(p)
        refs[v] = bench.sha(prediction(scores, v))
    # Only the numerical extrinsics go into the worker. No names or image data.
    publish(dst / 'poses.json', poses)
    meta = dict(name=name, kind=tag, split=data.split, hw=rec['hw'], predictions=refs,
                metrics_sha=bench.sha(scores / 'metrics.json'), poses_sha=bench.sha(dst / 'poses.json'), **stamp)
    publish(dst / 'references.json', meta)
    print('prepared', name, tag, len(poses), dst, flush=True)


def compare(work, scores, meta):
    # This process has no renderer. Only now may the saved predictions be read.
    import torch
    shape = (3, *meta['hw'])
    details = {}
    for j, (v, expected) in enumerate(meta['predictions'].items()):
        ref = prediction(scores, v)
        check(bench.sha(ref) == expected, f'prediction hash mismatch {v}')
        y = torch.load(ref, map_location='cpu', weights_only=True)
        check(y.dtype == torch.float32 and tuple(y.shape) == shape, v)
        y = y.contiguous().numpy()
        check(y.min() >= -1e-5 and y.max() <= 1.00001, v)
        x = np.fromfile(work / f'{j}.f32', dtype=np.float32).reshape(shape)
        err = np.abs(y - x)
        mae, peak = float(err.mean(dtype=np.float64)), float(err.max())
        details[v] = dict(mae=mae, max_abs=peak,
                          prediction_sha=expected, rgb_sha=hashlib.sha256(x).hexdigest(),
                          reference_rgb_sha=hashlib.sha256(y).hexdigest(),
                          ok=mae <= MAE_LIMIT and peak <= ABS_LIMIT)
    preview = np.fromfile(work / f'{len(details)}.f32', dtype=np.float32).reshape(shape)
    check(preview.min() >= -1e-5 and preview.max() <= 1.00001, 'invalid preview')
    return details, preview


def verify(name, tag, folder, scores, dst):
    from PIL import Image
    poses = dst / 'poses.json'
    meta = bench.read(dst / 'references.json')
    stamp = model_stamp(folder)
    check(meta['name'] == name and meta['kind'] == tag and len(meta['predictions']) >= 2, 'reference identity')
    check(all(meta[k] == v for k, v in stamp.items()), 'model changed after prepare')
    check(poses.resolve() == poses and meta['poses_sha'] == bench.sha(poses), 'pose file changed')
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        work = Path(tmp)
        cmd = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '_render', str(folder), str(poses)]
        subprocess.run(cmd, cwd=work, check=True)
        audit = bench.read(work / 'audit.json')
        check(audit['frames'] == len(meta['predictions']) and not audit['denied'], audit)
        check(set(audit['reads']) == MODEL | {'poses.json'}, 'unexpected input list')
        check(meta['metrics_sha'] == bench.sha(scores / 'metrics.json'), 'score changed')
        rec = bench.read(scores / 'metrics.json')
        check(list(rec['views']) == list(meta['predictions']) and rec['split'] == meta['split']
              and rec['bundle_sha'] == stamp['bundle_sha'] and rec['hw'] == meta['hw'], 'reference mismatch')
        rows, rgb = compare(work, scores, meta)
        tmp_png = work / 'preview.png'
        Image.fromarray(np.rint(rgb.transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)).save(tmp_png)
        preview = dst / 'preview.png'
        if preview.exists():
            check(bench.sha(preview) == bench.sha(tmp_png), f'conflicting preview {preview}')
        else:
            os.link(tmp_png, preview)

    exact = sum(v['rgb_sha'] == v['reference_rgb_sha'] for v in rows.values())
    i = audit['midpoint_index']
    report = dict(name=name, kind=tag, ok=all(v['ok'] for v in rows.values()), split=meta['split'],
                  hw=meta['hw'], poses_sha=meta['poses_sha'], metrics_sha=meta['metrics_sha'],
                  mae_limit=MAE_LIMIT, max_abs_limit=ABS_LIMIT,
                  max_mae=max(v['mae'] for v in rows.values()), max_abs=max(v['max_abs'] for v in rows.values()),
                  exact_views=exact, count=len(rows), views=rows, audit=audit,
                  preview_pair=list(rows)[i:i + 2], preview_sha=bench.sha(preview), **stamp)
    publish(dst / 'verify.json', report)
    print('verified', tag, name, 'ok', report['ok'], 'exact', exact, '/', len(rows),
          'max_mae', report['max_mae'], 'max_abs', report['max_abs'], dst, flush=True)
    check(report['ok'], f'render mismatch; see {dst}/verify.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'verify'))
    p.add_argument('scenes', nargs='+', choices=bench.SCENES)
    a = p.parse_args()
    for name in a.scenes:
        paths = paths_for(name)
        folder, scores, dst = paths.model(), paths.metrics, paths.verification
        check(dst.resolve() == dst, 'symlink in standalone output path')
        (prepare if a.mode == 'prepare' else verify)(name, bench.TAG, folder, scores, dst)


if __name__ == '__main__' and sys.argv[1:2] == ['_render']:
    render_child(Path(sys.argv[2]), Path(sys.argv[3]))
else:
    from seaga.paths import paths_for
    from seaga.evaluation import benchmark as bench
    if __name__ == '__main__':
        main()
