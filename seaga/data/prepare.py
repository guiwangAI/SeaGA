"""Prepare camera splits, CPCD seeds, GCDS targets and the WPTF camera bank."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from seaga.io import js as read_json, load_tensor, save_tensor as save_pt, sha as digest
from seaga.paths import PHASES, SCENES, paths_for

STAGES = ('prepare', 'blocks', 'mvs', 'bank', 'consistency', 'prior')


def layout(name, phase):
    paths = paths_for(name)
    return paths.prepared, paths.graph(phase)


def create_ply(sparse):
    """Preserve COLMAP's point order, RGB and float32 coordinates, with zero normals."""
    from utils import read_write_model as rw
    import numpy as np
    dst = sparse / 'points3D.ply'
    if dst.is_file():
        return
    points = rw.read_points3D_binary(sparse / 'points3D.bin')
    if not points:
        raise ValueError(f'No triangulated points in {sparse}')
    xyz = ('x', 'y', 'z', 'nx', 'ny', 'nz')
    rgb = ('red', 'green', 'blue')
    records = np.zeros(len(points), dtype=[(k, '<f4') for k in xyz] +
                       [(k, 'u1') for k in rgb])
    for i, p in enumerate(points.values()):
        records[i] = (*p.xyz, 0., 0., 0., *p.rgb)
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(points)}']
    header += ['property float ' + k for k in xyz] + ['property uchar ' + k for k in rgb]
    tmp = dst.with_suffix('.ply.part')
    with tmp.open('wb') as f:
        f.write('\n'.join(header + ['end_header', '']).encode('ascii'))
        records.tofile(f)
    tmp.replace(dst)


def prepare_scene(name, args):
    root = paths_for(name).prepared
    split = root / 'split.json'
    if not split.is_file():
        if name == 'saltpond':
            if not args.salt_raw:
                raise FileNotFoundError(f'Missing {split}. Supply --salt-raw with rgb/ and sparse/0/.')
            from seaga.data.saltpond import prepare_salt
            prepare_salt(args.salt_raw, root)
        else:
            if not args.sea_raw:
                raise FileNotFoundError(f'Missing {split}. Supply --sea-raw with named scene directories.')
            from seaga.data.seathru import prepare
            prepare(args.sea_raw / name, root)
    meta = read_json(split)
    if meta['scene'] != name or set(meta['train']) & set(meta['test']):
        raise ValueError(f'Invalid scene or split in {split}')
    for file, sha in meta.get('colmap_sha256', {}).items():
        if digest(root / 'sparse/0' / file) != sha:
            raise ValueError(f'COLMAP model differs from {split}')
    for v in meta['train']:
        if digest(root / 'images' / v) != meta['image_hashes'][v]:
            raise ValueError(f'Training image differs from {split}: {v}')
    create_ply(root / 'sparse/0')
    print('prepared', name, len(meta['train']), 'training views', flush=True)


def build_blocks(name, phase):
    from seaga.cpcd.blocks import build
    root, dest = layout(name, phase)
    info = dest / 'graph.json'
    if not info.is_file() or not (dest / 'graph.npz').is_file():
        build(root, dest, dev=(phase == 'dev'), width=384, planes=96)
    graph = read_json(info)
    if (graph['split_sha256'] != digest(root / 'split.json') or graph['stage'] != phase
            or graph['width'] != 384 or graph['planes'] != 96):
        raise ValueError(f'Incompatible block cache {dest}. Choose a fresh output directory.')
    print('blocks', name, phase, graph['n_seeds'], 'seeds', flush=True)


def build_mvs(name, phase):
    from copy import copy
    from seaga.data.scene import Data
    from seaga.gcds.stereo import Guided
    import torch
    d = Data(name, phase)
    out = d.paths.stereo(phase)
    with torch.no_grad():
        for i, view in enumerate(d.tr):
            dst = out / (view + '.pt')
            if dst.is_file():
                continue
            torch.cuda.synchronize()
            begin = perf_counter()
            src = copy(d)
            src.tr = [v for v in d.tr if v != view]
            block = Guided(src, view, d.support(view))
            if view in block.names or not set(block.names) <= set(src.tr):
                raise ValueError(f'Invalid stereo support for {view}')
            z, err = block.depth()
            if list(z.shape) != [1, *d.meta['hw']] or not torch.isfinite(z).all():
                raise ValueError(f'Invalid stereo output for {view}')
            disp = z.half().cpu()
            torch.cuda.synchronize()
            save_pt(dict(disp=disp, neighbors=block.names, seconds=perf_counter() - begin), dst)
            del z, err, block, disp
            print('stereo', name, phase, i + 1, len(d.tr), view, flush=True)


def build_bank(name):
    """Store the exact training-camera inputs required by surface fitting on the CPU."""
    import torch
    from seaga.data.scene import Data
    from PIL import Image
    import numpy as np
    d = Data(name, 'final')
    out = d.paths.bank('final')
    if out.is_file():
        return
    h, w = d.meta['hw']
    k = d.meta['K']
    unit = d.g['depth_scale']
    photos = torch.zeros((len(d.tr), h, w, 4), dtype=torch.uint8)
    inv = torch.empty((len(d.tr), h, w), dtype=torch.float16)
    for i, v in enumerate(d.tr):
        row = load_tensor(d.paths.stereo('final') / (v + '.pt'))
        if v in row['neighbors'] or not set(row['neighbors']) <= set(d.tr):
            raise ValueError(f'Invalid stereo neighbors for {v}')
        inv[i].copy_((row['disp'][0].float() / unit).half())
        with Image.open(d.raw / 'images' / v) as im:
            photos[i, :, :, :3].copy_(torch.from_numpy(np.array(im)))
    cameras = [d.camera(v) for v in d.tr]
    bank = dict(hw=[h, w], fx=2 * k[0][0] / w, fy=2 * k[1][1] / h, unit=unit,
                names=list(d.tr), poses=torch.tensor(np.stack([a[0] for a in cameras])),
                centers=torch.tensor(np.stack([a[2] for a in cameras])),
                images=photos, inv=inv)
    save_pt(bank, out)
    print('bank', out, flush=True)


def build_support(name):
    from seaga.gcds.consistency import save_depth
    for phase in PHASES:
        if not paths_for(name).support(phase).is_file():
            save_depth(name, phase)


def build_prior(name):
    if all(paths_for(name).calibrated(ph).is_file() for ph in PHASES):
        return
    directory = os.environ.get('DEPTH_ANYTHING_V2')
    if not directory or not (Path(directory) / 'checkpoints/depth_anything_v2_vitl.pth').is_file():
        raise FileNotFoundError('Set DEPTH_ANYTHING_V2 to the Depth-Anything-V2 checkout '
                                'containing checkpoints/depth_anything_v2_vitl.pth')
    from seaga.gcds.depth_prior import make
    make([name])


def run(name, args):
    prepare_scene(name, args)
    if args.through == 'prepare':
        return
    for phase in PHASES:
        build_blocks(name, phase)
    if args.through == 'blocks':
        return
    for phase in PHASES:
        build_mvs(name, phase)
    if args.through == 'mvs':
        return
    build_bank(name)
    if args.through == 'bank':
        return
    build_support(name)
    if args.through == 'consistency':
        return
    build_prior(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scenes', nargs='+', choices=SCENES, help='Scene directory names, e.g. Curasao Panama or saltpond')
    ap.add_argument('--sea-raw', type=Path, help='SeaThru root containing <scene>/images_wb and sparse/0')
    ap.add_argument('--salt-raw', type=Path, help='SaltPond root containing rgb and sparse/0')
    ap.add_argument('--through', choices=STAGES, default='prior', help='Stop after this stage')
    args = ap.parse_args()
    if any(name != 'saltpond' for name in args.scenes):
        import cv2
        cv2.setNumThreads(4)
    for name in args.scenes:
        run(name, args)
        print('finished', name, args.through, flush=True)


if __name__ == '__main__':
    main()
