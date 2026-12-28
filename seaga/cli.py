"""SeaGA: Geometry-Aware Gaussian Splatting for Underwater Reconstruction and Rendering"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


from seaga.paths import (
    CLOUD, DEFAULT_OUTPUT, DEV_HEAD, FINAL_HEAD, MODEL, PHASES, RESPONSE,
    ROOT, SCENES, ScenePaths, steps_for,
)

COMMANDS = {
    'all': 'Prepare both datasets, fit shared parameters, train, export and evaluate',
    'prepare': 'Build camera splits, block graphs and aligned depth maps',
    'shared': 'Fit the shared head and frequency response using all five training splits',
    'train': 'Train geometry, fit surfaces and export one model per scene',
    'eval': 'Score held-out views and save floating-point predictions',
    'time': 'Time 20 passes over the test cameras after warm-up',
    'verify': 'Compare independent renders against predictions saved by eval',
    'render': 'Render one camera pose from an existing six-file deployment',
}


def format_command(cmd):
    return subprocess.list2cmdline(cmd) if os.name == 'nt' else shlex.join(cmd)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='python -m seaga', description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Directory for prepared data, caches, models and evaluation (default: outputs/)')
    parser.add_argument('--sea-work', type=Path, help='Override the output root for SeaThru-NeRF')
    parser.add_argument('--salt-work', type=Path, help='Override the output root for SaltPond')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print all planned commands without loading data or launching jobs')
    subs = parser.add_subparsers(dest='action', required=True)
    for name, desc in COMMANDS.items():
        sub = subs.add_parser(name, help=desc, description=desc)
        if name in ('prepare', 'all'):
            sub.add_argument('--sea-raw', type=Path, help='Root with the four SeaThru scenes')
            sub.add_argument('--salt-raw', type=Path, help='SaltPond root with rgb/ and sparse/0/')
        if name == 'render':
            sub.add_argument('model', type=Path, help='Deployed scene directory')
            sub.add_argument('pose', type=Path, help='JSON with world-to-camera R and t')
            sub.add_argument('image', type=Path, help='Output image, e.g. image.png')
        elif name not in ('shared', 'all'):
            sub.add_argument('scenes', nargs='*', help='Default: ' + ' '.join(SCENES))
    args = parser.parse_args(argv)
    args.scenes = tuple(dict.fromkeys(getattr(args, 'scenes', None) or SCENES))
    if set(args.scenes) - set(SCENES):
        parser.error('Available scenes: ' + ', '.join(SCENES))
    return args


def require(paths, hint):
    """Reject incomplete caches before starting a dependent GPU process."""
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty file: {path}. {hint}')
        if path.suffix == '.json':
            try:
                json.loads(path.read_text(encoding='utf8'))
            except ValueError as exc:
                raise ValueError(f'Invalid JSON: {path}. {hint}') from exc


def check_deployment(folder, scene):
    """Validate the model settings when reusing a final run."""
    require((folder / f for f in MODEL), 'Restore the deployment or use a fresh output directory.')
    manifest = json.loads((folder / 'model.json').read_text(encoding='utf8'))
    salt = scene == 'saltpond'
    expected = dict(schema=1, field='stream', head='original', raster='warp',
                    response='perceptual', policy='sampling', cache=True,
                    steps=steps_for(scene, 'final'), cloud='tile' if salt else 'original')
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Unexpected SeaGA configuration for {scene} at {folder}. Use a fresh output directory.')
    response = json.loads((folder / 'response.json').read_text(encoding='utf8'))
    if not isinstance(response, dict) or any(
        not isinstance(response.get(k), list) or len(response[k]) != 8 for k in ('weights', 'sparse')
    ):
        raise ValueError(f'Incomplete frequency calibration at {folder}.')


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.sea = (args.sea_work or args.output).resolve()
        self.salt = (args.salt_work or args.output).resolve()
        self.roots = tuple(dict.fromkeys((self.sea, self.salt)))
        self.env = dict(os.environ, SEAGA_SEA_OUTPUT=str(self.sea), SEAGA_SALT_OUTPUT=str(self.salt))
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            self.env.setdefault(key, '2')
        if self.env.get('DEPTH_ANYTHING_V2'):
            self.env['DEPTH_ANYTHING_V2'] = str(Path(self.env['DEPTH_ANYTHING_V2']).resolve())

    def paths(self, scene):
        return ScenePaths(self.salt if scene == 'saltpond' else self.sea, scene)

    def run(self, module, *params, outputs=()):
        entry = ROOT.joinpath(*module.split('.')).with_suffix('.py')
        if not entry.is_file():
            raise ValueError(f'Missing SeaGA module: {entry}')
        cmd = [sys.executable, '-u', '-m', module, *map(str, params)]
        if self.args.dry_run:
            print(format_command(cmd))
            return
        # A marker alone cannot prove that a model or a shared copy is complete.
        if outputs and outputs[0].exists():
            require(outputs, 'Incomplete cached stage. Restore its files or use a fresh output directory.')
            print('Reusing', outputs[0], flush=True)
            return
        print('>', format_command(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=self.env, check=True)
        require(outputs, f'Check the output of {module}.')

    def prepare(self):
        jobs = []
        for scene in self.args.scenes:
            salt = scene == 'saltpond'
            raw = self.args.salt_raw if salt else self.args.sea_raw
            flag = '--salt-raw' if salt else '--sea-raw'
            paths = self.paths(scene)
            split = paths.prepared / 'split.json'
            if not self.args.dry_run and not split.is_file():
                if raw is None:
                    raise ValueError(f'{scene} needs {flag} or a prepared split at {split}')
                source = raw if salt else raw / scene
                images = source / ('rgb' if salt else 'images_wb')
                if not images.is_dir() or not any(images.glob('*.png')):
                    raise ValueError(f'Missing PNG images in {images}')
                require((source / 'sparse/0' / f for f in ('cameras.bin', 'images.bin', 'points3D.bin')),
                        f'Check {flag} and the COLMAP reconstruction.')
            if not self.args.dry_run and any(
                not paths.calibrated(phase).is_file() for phase in PHASES
            ):
                checkout = self.env.get('DEPTH_ANYTHING_V2')
                if not checkout:
                    raise ValueError('Set DEPTH_ANYTHING_V2 to the Depth Anything V2 source directory.')
                require((Path(checkout) / f for f in ('depth_anything_v2/dpt.py',
                         'checkpoints/depth_anything_v2_vitl.pth')), 'Check DEPTH_ANYTHING_V2.')
            opts = [flag, raw.resolve()] if raw else []
            jobs.append((scene, opts))
        for scene, opts in jobs:
            self.run('seaga.data.prepare', scene, *opts)

    def geometry(self, scene, phase):
        folder = self.paths(scene).geometry(phase)
        outputs = [folder / name for name in CLOUD]
        if phase == 'final' and scene == 'saltpond':
            self.run('seaga.training.saltpond', outputs=outputs)
        else:
            self.run('seaga.training.geometry', phase, scene, outputs=outputs)

    def fit_and_export(self, scene, phase):
        paths = self.paths(scene)
        field = paths.surface(phase)
        self.run('seaga.wptf.surfaces', phase, scene,
                 outputs=[field / 'fit.json', field / 'field.pt'])
        self.run('seaga.rendering.export', phase, scene,
                 outputs=[paths.model(phase) / name for name in MODEL])

    def shared(self):
        """Fit the shared texture head and frequency response on training views."""
        for scene in SCENES:
            paths = self.paths(scene)
            self.geometry(scene, 'dev')
            self.run('seaga.wptf.water_path', scene, outputs=[paths.diagnostics / 'trust.json'])
            self.run('seaga.wptf.features', scene, outputs=[paths.features / 'info.json'])
        for phase, folder in (('dev', DEV_HEAD), ('final', FINAL_HEAD)):
            outputs = [root / folder / f for root in self.roots
                       for f in ('weights.pt', 'training.json', 'response.json')]
            self.run('seaga.wptf.train_head', phase, outputs=outputs)
            if phase == 'dev':
                self.run('seaga.wptf.calibrate_head',
                         outputs=[root / folder / 'detail.json' for root in self.roots])
        for scene in SCENES:
            self.fit_and_export(scene, 'dev')
        for stage in ('pareto', 'perceptual'):
            self.run('seaga.wptf.calibrate_response', stage,
                     outputs=[root / RESPONSE / stage / 'response.json' for root in self.roots])

    def train(self):
        for scene in self.args.scenes:
            paths = self.paths(scene)
            dest = paths.model()
            if not self.args.dry_run:
                if (dest / 'model.json').exists():
                    check_deployment(dest, scene)
                    print('Already deployed', dest, flush=True)
                    continue
                require([paths.root / FINAL_HEAD / 'weights.pt', paths.root / DEV_HEAD / 'detail.json',
                         paths.diagnostics / 'trust.json', paths.root / RESPONSE / 'perceptual/response.json'],
                        'Run the shared stage first.')
            self.geometry(scene, 'final')
            self.fit_and_export(scene, 'final')
            if not self.args.dry_run:
                check_deployment(dest, scene)

    def render(self):
        model, pose, image = (p.resolve() for p in (self.args.model, self.args.pose, self.args.image))
        if not self.args.dry_run:
            require([*(model / f for f in MODEL), pose], 'Check the deployment directory and pose file.')
            obj = json.loads(pose.read_text(encoding='utf8'))
            if not isinstance(obj, dict) or not {'R', 't'} <= obj.keys():
                raise ValueError('Camera JSON must contain R and t.')
            if image == pose or image in {model / f for f in MODEL}:
                raise ValueError('Choose an output path that does not overwrite an input file.')
            image.parent.mkdir(parents=True, exist_ok=True)
        self.run('seaga.rendering.render', model, pose, image)

    def execute(self):
        action = self.args.action
        if action == 'render':
            self.render()
            return
        if action in ('prepare', 'all'):
            self.prepare()
        if action in ('shared', 'all'):
            self.shared()
        if action in ('train', 'all'):
            self.train()
        if action in ('eval', 'time', 'verify') and not self.args.dry_run:
            for scene in self.args.scenes:
                folder = self.paths(scene).model()
                check_deployment(folder, scene)
        if action in ('eval', 'all', 'time'):
            kind = 'time' if action == 'time' else 'quality'
            self.run('seaga.evaluation.benchmark', kind, *self.args.scenes)
        if action == 'verify':
            for mode in ('prepare', 'verify'):
                self.run('seaga.evaluation.verify', mode, *self.args.scenes)


def main(argv=None):
    try:
        Pipeline(parse_args(argv)).execute()
    except (ValueError, OSError) as exc:
        sys.exit(f'SeaGA: {exc}')
    except subprocess.CalledProcessError as exc:
        sys.exit(f'SeaGA: stage failed ({exc.returncode}): {format_command(exc.cmd)}')
