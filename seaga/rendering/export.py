"""Build one auxiliary calibration model or one six-file SeaGA deployment."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from seaga.io import js, save_tensor as save, sha
from seaga.paths import DEV_HEAD, FINAL_HEAD, SCENES, TAG, RESPONSE, home, steps_for


def link_field(source, target, expected_bytes):
    """Reuse a partial export only when it already links to the current field."""
    if source.stat().st_size != expected_bytes or expected_bytes <= 0:
        raise ValueError(f'Incomplete fitted field: {source}')
    if target.is_symlink() or (target.exists() and not target.samefile(source)):
        raise FileExistsError(f'Stale field in {target.parent}. Use a fresh work directory.')
    if not target.exists():
        os.link(source, target)


def export(phase, scene):
    import torch
    from scene.gaussian_model import GaussianModel
    from utils.sh_utils import SH2RGB
    from seaga.data.scene import Data
    from seaga.wptf.features import source

    root = home(scene)
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    final = phase == 'final'
    tag = TAG if final else 'basis'
    field = 'stream' if final else 'basis'
    tile = final and scene == 'saltpond'
    steps = steps_for(scene, phase)
    d = Data(scene, phase)
    dst = d.paths.model(phase)
    if (dst / 'model.json').exists():
        raise FileExistsError(dst)
    folder = d.paths.surface(phase)
    info = js(folder / 'fit.json')
    split = sha(d.raw / 'split.json')
    if (info['inputs'] != d.tr or info['split'] != split or info['scene'] != scene
            or info['tag'] != field or info['phase'] != phase):
        raise ValueError(f'Fitted field differs from the requested scene or split: {folder}')

    src = source(d)
    cfg = js(src / 'model.json')
    if (cfg['train'] != d.tr or cfg['split'] != split or cfg['iteration'] != steps
            or cfg['degree'] != 0 or js(src / 'unit.json')['unit'] != d.g['depth_scale']):
        raise ValueError(f'Incompatible geometry: {src}')
    diagnostic = js(d.paths.diagnostics / 'trust.json')
    if diagnostic['scene'] != scene or diagnostic['split'] != split:
        raise ValueError(f'Incompatible water calibration for {scene}')
    coef = js(root / DEV_HEAD / 'detail.json')['weights']
    out = dict(schema=1, trust=diagnostic['trust'], cloud='tile' if tile else 'original',
               steps=steps, field=field, head='original', split=split, points=cfg['points'])
    response = dict(weights=coef)
    if final:
        calibrated = js(root / RESPONSE / 'perceptual/response.json')
        if calibrated['policy'] != 'center' or calibrated['head'] != 'original':
            raise ValueError('Unexpected calibration policy or head')
        response = dict(weights=calibrated['weights'], sparse=coef)
        out.update(raster='warp', response='perceptual', cache=True, policy='sampling')

    dst.mkdir(exist_ok=True, parents=True)
    link_field(folder / 'field.pt', dst / 'field.pt', info['bytes'])
    cloud = GaussianModel(3)
    cloud.load_ply(str(src / 'point_cloud.ply'))
    attrs = dict(get_xyz=cloud.get_xyz.cpu(), get_opacity=cloud.get_opacity.cpu(),
                 cov=cloud.get_covariance().cpu(), rgb=SH2RGB(cloud._features_dc[:, 0]).cpu())
    save({k: x.contiguous().clone() for k, x in attrs.items()}, dst / 'cloud.pt')
    shutil.copyfile(src / 'water.pt', dst / 'water.pt')
    shutil.copyfile(root / FINAL_HEAD / 'weights.pt', dst / 'head.pt')
    (dst / 'response.json').write_text(json.dumps(response), encoding='utf8')
    torch.cuda.synchronize()
    # The launcher uses model.json as the completion marker.
    marker = dst / 'model.tmp'
    marker.write_text(json.dumps(out, indent=2), encoding='utf8')
    marker.replace(dst / 'model.json')
    record = dict(export_s=time.monotonic() - begin, peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                  config=out, source=sha(Path(__file__)))
    target = root / 'cache/exports' / phase / scene
    target.mkdir(exist_ok=True, parents=True)
    (target / 'info.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print(scene, tag, out['points'], 'export', record['export_s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'final'))
    parser.add_argument('scene', choices=SCENES)
    args = parser.parse_args()
    import torch
    with torch.no_grad():
        export(args.phase, args.scene)


if __name__ == '__main__':
    main()
