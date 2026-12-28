"""Shared nvcc configuration for SeaGA's C entry points."""
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seaga.native import library_path
from seaga.paths import NATIVE


def architecture():
    arch = os.environ.get('CUDA_ARCH') or '86'
    if not re.fullmatch(r'[1-9][0-9]{1,2}', arch):
        raise SystemExit('CUDA_ARCH must be a numeric compute capability, e.g. 86, 89 or 90.')
    return arch


def nvcc_command(output, sources, symbols, flags):
    cmd = ['nvcc', '--shared', '-O3', f'-arch=sm_{architecture()}']
    if os.name == 'nt':
        # MSVC does not export extern "C" functions automatically.
        cmd.extend(['-DNOMINMAX', '-Xcompiler=/utf-8'])
        cmd.extend(f'-Xlinker=/EXPORT:{symbol}' for symbol in symbols)
    else:
        cmd.extend(['-Xcompiler', '-fPIC'])
    return [*cmd, *flags, *map(str, sources), '-o', output.name]


def compile_shared(name, sources, symbols, flags):
    output = library_path(name)
    # Keep the Windows linker side files outside the source tree.
    with TemporaryDirectory(dir=NATIVE) as tmp:
        subprocess.run(nvcc_command(output, sources, symbols, flags), cwd=tmp, check=True)
        (Path(tmp) / output.name).replace(output)
    print('Compiled', output)
