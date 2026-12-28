"""Check or build SeaGA on Linux and native Windows x64."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import build_surface
from build_warp import patch_warp
from native_build import NATIVE, ROOT, architecture, compile_shared, library_path
from seaga.io import exclusive_lock
from seaga.native import load_library

EXT = ROOT / 'third_party' / 'extensions'
EXTENSIONS = {
    'simple-knn': 'from simple_knn._C import distCUDA2',
    'fused-ssim': 'from fused_ssim import fused_ssim',
    'diff-gaussian-rasterization': (
        'from diff_gaussian_rasterization import GaussianRasterizationSettings as S, GaussianRasterizer; '
        'assert "antialiasing" in S._fields'
    ),
}

# Keep each kernel's original floating-point and language options.
KERNELS = {
    'field': ('field.cu', 'confidence', ['-std=c++14', '--fmad=false']),
    'rim': ('border.cu', 'extend', ['-std=c++14', '--use_fast_math']),
    'project': ('project.cu', 'project', ['--use_fast_math']),
    'mix': ('mix.cu', 'decode_texture', ['--use_fast_math']),
    'water': ('water.cu', 'radiometric', ['--use_fast_math']),
    'fit': ('fit.cu', 'solve', ['--use_fast_math']),
    'lookup': ('lookup.cu', 'project', ['--use_fast_math']),
    'resident': ('resident.cu', 'project', ['--use_fast_math']),
    'train_field': ('train_field.cu', 'train_field_view', []),
}


def python(*args, **kwargs):
    return subprocess.run([sys.executable, '-B', *args], cwd=ROOT, check=True, **kwargs)


def check_sources():
    required = [NATIVE / src for src, _, _ in KERNELS.values()]
    required += [NATIVE / 'response.cu', ROOT / 'seaga/training/water_ops.py']
    for ext in EXTENSIONS:
        required.extend([EXT / ext / 'setup.py', EXT / ext / 'ext.cpp'])
    required.extend(EXT / path for path in (
        'simple-knn/simple_knn.cu', 'simple-knn/simple_knn.h',
        'simple-knn/spatial.cu', 'simple-knn/spatial.h',
        'fused-ssim/ssim.cu', 'fused-ssim/ssim.h', 'fused-ssim/fused_ssim/__init__.py',
        'diff-gaussian-rasterization/rasterize_points.cu',
        'diff-gaussian-rasterization/rasterize_points.h',
        'diff-gaussian-rasterization/third_party/glm/glm/glm.hpp',
        'diff-gaussian-rasterization/LICENSE.md',
    ))
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f'Missing source file: {path}')
    python('scripts/build_training.py', '--check')
    build_surface.build('surface', check=True)
    build_surface.build('raster_warp', patch_warp, check=True)


def check_python():
    for directory in ('seaga', 'scripts', 'third_party'):
        for path in (ROOT / directory).rglob('*.py'):
            if not {'build', 'tile_rasterizer'}.intersection(path.relative_to(ROOT).parts):
                compile(path.read_bytes(), str(path), 'exec')
    initial = json.loads((ROOT / 'seaga/wptf/initial_response.json').read_text(encoding='utf8'))
    if len(initial['weights']) != 8:
        raise ValueError('Expected eight calibration coefficients.')
    python('-m', 'seaga', '--dry-run', 'all', stdout=subprocess.DEVNULL)
    with TemporaryDirectory() as tmp:
        lock = Path(tmp) / 'training.lock'
        with exclusive_lock(lock):
            try:
                with exclusive_lock(lock):
                    raise RuntimeError('A second writer acquired the training lock.')
            except (BlockingIOError, PermissionError):
                pass
        with exclusive_lock(lock):
            pass


def ensure_extensions(install):
    python('-c', 'import torch; assert torch.version.cuda, "A CUDA build of PyTorch is required"')
    for name, probe in EXTENSIONS.items():
        cmd = ['-c', 'import torch; ' + probe]
        try:
            python(*cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            if not install:
                raise SystemExit(f'Missing or incompatible {name}. Run python scripts/build.py --extensions.')
            python('-m', 'pip', 'install', '--disable-pip-version-check', '--no-index',
                   '--no-deps', '--no-build-isolation', str(EXT / name))
            python(*cmd)
        print('Available:', name)


def build_native():
    for name, patch in [('surface', None), ('raster_warp', patch_warp)]:
        if not available(name):
            build_surface.build(name, patch)
    for name, (src, symbol, flags) in KERNELS.items():
        if not available(name):
            compile_shared(name, [NATIVE / src], [symbol], flags)
    if not (NATIVE / 'tile_rasterizer').is_dir():
        python('scripts/build_training.py')

    import torch  # Load PyTorch's dependent libraries before the Python extension.
    from seaga.native import tile_rasterizer
    assert hasattr(tile_rasterizer._C, 'rasterize_gaussians_backward')
    exports = {name: (symbol,) for name, (_, symbol, _) in KERNELS.items()}
    for name, symbols in {**exports, **build_surface.EXPORTS}.items():
        library = load_library(name)
        for symbol in symbols:
            getattr(library, symbol)
    print('SeaGA native extensions loaded and symbols checked.')


def available(name):
    path = library_path(name)
    if path.is_file() and path.stat().st_size:
        print('Available:', path)
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extensions', '--install-extensions', action='store_true',
                        help='Install missing bundled PyTorch extensions offline')
    parser.add_argument('--check', action='store_true', help='Check sources and patches without CUDA')
    args = parser.parse_args()
    arch = architecture()
    os.environ['TORCH_CUDA_ARCH_LIST'] = f'{arch[:-1]}.{arch[-1]}'
    check_sources()
    if args.check:
        check_python()
        print('Source checks passed. Compilation and GPU execution were skipped.')
        return
    if not shutil.which('nvcc'):
        raise SystemExit('CUDA Toolkit required. Add nvcc to PATH.')
    if os.name == 'nt':
        if not shutil.which('cl'):
            raise SystemExit('Run from an x64 Native Tools Command Prompt with cl.exe on PATH.')
        os.environ.setdefault('DISTUTILS_USE_SDK', '1')
    ensure_extensions(args.extensions)
    build_native()


if __name__ == '__main__':
    main()
