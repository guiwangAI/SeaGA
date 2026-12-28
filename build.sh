#!/usr/bin/env bash
# SeaGA, Linux + CUDA. The default target is RTX A6000 (sm_86).
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=${PYTHON:-python}
install=0
check=0
for arg in "$@"; do
    case "$arg" in
        --extensions|--install-extensions) install=1 ;;
        --check) check=1 ;;
        -h|--help)
            echo "Usage: [CUDA_ARCH=86] bash build.sh [--extensions] [--check]"
            echo "  --extensions   Also install missing bundled PyTorch extensions (offline)"
            echo "  --check        Check sources and all three rasterizer patches on CPU"
            exit 0 ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

# Use one compute capability for PyTorch extensions and direct nvcc builds.
export CUDA_ARCH=${CUDA_ARCH:-86}
if [[ ! "$CUDA_ARCH" =~ ^[1-9][0-9]{1,2}$ ]]; then
    echo "CUDA_ARCH must be a numeric compute capability, e.g. 86, 89 or 90." >&2
    exit 2
fi
export TORCH_CUDA_ARCH_LIST="${CUDA_ARCH%?}.${CUDA_ARCH: -1}"

ext=third_party/extensions
kernels=seaga/native
require_file() {
    if [[ ! -s "$1" ]]; then
        echo "Missing source file: $1" >&2
        exit 1
    fi
}
for f in "$ext"/{simple-knn,fused-ssim,diff-gaussian-rasterization}/{setup.py,ext.cpp} \
         "$ext/simple-knn"/{simple_knn,spatial}.{cu,h} \
         "$ext/fused-ssim"/{ssim.cu,ssim.h,fused_ssim/__init__.py} \
         "$ext/diff-gaussian-rasterization"/{rasterize_points.cu,rasterize_points.h} \
         "$ext/diff-gaussian-rasterization"/{third_party/glm/glm/glm.hpp,LICENSE.md} \
         scripts/build_training.py seaga/training/water_ops.py \
         "$kernels/response.cu" "$kernels/lookup.cu"; do
    require_file "$f"
done
"$py" -B scripts/build_training.py --check

# CUDAExtension depends on the active PyTorch build. Do not resolve packages
# online, or silently replace a working extension on a repeat invocation.
if (( ! check )); then
    "$py" -c 'import torch; assert torch.version.cuda, "A CUDA build of PyTorch is required"'
    extension() {
        local src=$1 probe=$2
        if "$py" -c "import torch; $probe" >/dev/null 2>&1; then
            echo "Available: $src"
        elif (( install )); then
            "$py" -m pip install --disable-pip-version-check --no-index \
                --no-deps --no-build-isolation "./$ext/$src"
            "$py" -c "import torch; $probe"
        else
            echo "Missing or incompatible $src. Use bash build.sh --extensions" >&2
            exit 1
        fi
    }
    extension simple-knn 'from simple_knn._C import distCUDA2'
    extension fused-ssim 'from fused_ssim import fused_ssim'
    extension diff-gaussian-rasterization \
        'from diff_gaussian_rasterization import GaussianRasterizationSettings as S, GaussianRasterizer; assert "antialiasing" in S._fields'
fi

# Preserve the math flags of the training and inference builds.
outputs=()
native() {
    local input="$1" output="$kernels/$2" symbol=$3
    shift 3
    require_file "$input"
    outputs+=("$output:$symbol")
    if (( check )); then
        if [[ "$input" == *.py ]]; then
            "$py" -B "$input" --check
        fi
        return 0
    fi
    if [[ -s "$output" ]]; then
        echo "Available: $output"
    elif [[ "$input" == *.py ]]; then
        "$py" -B "$input"
    else
        nvcc -shared -Xcompiler -fPIC -O3 "-arch=sm_${CUDA_ARCH}" "$@" "$input" -o "$output"
    fi
}

native scripts/build_surface.py surface.so paint,emission
native "$kernels/field.cu" field.so confidence -std=c++14 --fmad=false
native "$kernels/border.cu" rim.so extend -std=c++14 --use_fast_math
native "$kernels/project.cu" project.so project --use_fast_math
native "$kernels/mix.cu" mix.so decode_texture --use_fast_math
native "$kernels/water.cu" water.so radiometric --use_fast_math
native "$kernels/fit.cu" fit.so solve --use_fast_math
native "$kernels/lookup.cu" lookup.so project --use_fast_math
native "$kernels/resident.cu" resident.so project --use_fast_math
native "$kernels/train_field.cu" train_field.so train_field_view
native scripts/build_warp.py raster_warp.so paint

if (( check )); then
    "$py" -B - <<'PYTHON'
import json
from pathlib import Path
sources = [p for root in ("seaga", "scripts", "third_party", "tests") for p in Path(root).rglob("*.py")]
for path in sources:
    if not {"build", "tile_rasterizer"}.intersection(path.parts):
        compile(path.read_bytes(), str(path), "exec")
initial = json.loads(Path("seaga/wptf/initial_response.json").read_text())
if len(initial["weights"]) != 8:
    raise ValueError("Expected eight calibration coefficients.")
print("Python syntax and initial response checked.")
PYTHON
    "$py" -B -m seaga --dry-run all >/dev/null
    "$py" -B -m unittest discover -s tests
    echo "Source checks passed. Compilation and GPU execution were skipped."
    exit 0
fi
if [[ ! -d "$kernels/tile_rasterizer" ]]; then
    "$py" scripts/build_training.py
fi
"$py" - "${outputs[@]}" <<'PY'
import ctypes
import sys
from pathlib import Path
import torch
from seaga.native import tile_rasterizer
assert hasattr(tile_rasterizer._C, "rasterize_gaussians_backward")
for entry in sys.argv[1:]:
    name, symbols = entry.split(":", 1)
    library = ctypes.CDLL(str(Path(name).resolve()))
    for symbol in symbols.split(","):
        getattr(library, symbol)
print("SeaGA native extensions loaded and symbols checked.")
PY
