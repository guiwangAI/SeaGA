"""Build the local tile rasterizer in a temporary copy of the 3DGS sources.

Run with the training environment's Python and CUDA toolkit. The generated
package is deliberately never overwritten. --check only tests the source edits.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'seaga' / 'native'
CODE = ROOT / 'third_party'
PACKAGE = 'tile_rasterizer'
ORIGINAL = 'diff_gaussian_rasterization'

# For positive definite conics, the minimum on a tile is at the origin
# (if inside), or on a nearest horizontal/vertical edge. Check continuous
# pixel-center bounds; the alpha support is a superset of all accepted pixels.
# Keep ill-conditioned conics and roundoff-borderline pairs conservatively.
TILE = r"""
struct TileSupport {
    float4 c;
    float limit, ax, by;
    bool regular;
    __device__ __forceinline__ TileSupport(float4 shape) : c(shape) {
        regular = c.x > 0.f && c.z > 0.f && c.w >= 0.f &&
                  __fmul_rn(c.x,c.z) > __fmul_rn(1.00001f,__fmul_rn(c.y,c.y));
        limit = __fadd_rn(2.f * __logf(c.w * 255.f), 1e-3f);
        ax = -c.y / c.x;
        by = -c.y / c.z;
    }
    __device__ __forceinline__ float quadratic(float x, float y) const {
        return __fmaf_rn(2.f * __fmul_rn(c.y,x), y,
                         __fmaf_rn(__fmul_rn(c.x,x), x, __fmul_rn(__fmul_rn(c.z,y),y)));
    }
    __device__ __forceinline__ bool hits(int x, int y, float2 p) const {
        if (!regular) return true;
        if (c.w < 1.f / 255.f) return false;
        float xmin = x * BLOCK_X - p.x, xmax = x * BLOCK_X + BLOCK_X - 1 - p.x;
        float ymin = y * BLOCK_Y - p.y, ymax = y * BLOCK_Y + BLOCK_Y - 1 - p.y;
        float u = fmaxf(xmin, fminf(xmax, 0.f));
        float v = fmaxf(ymin, fminf(ymax, 0.f));
        float a = fmaxf(xmin, fminf(xmax, ax*v));
        float b = fmaxf(ymin, fminf(ymax, by*u));
        float q = fminf(quadratic(u,b), quadratic(a,v));
        float guard = 64.f * 1.1920929e-7f * fabsf(c.y) * fmaxf(fabsf(u*b),fabsf(a*v));
        return !(q > __fadd_rn(limit,guard));
    }
};
"""

COUNT = """TileSupport tileSupport(conic_opacity[idx]);
    unsigned tileHits = 0;
    for (int j = rect_min.y; j < rect_max.y; ++j)
        for (int i = rect_min.x; i < rect_max.x; ++i)
            tileHits += tileSupport.hits(i,j,point_image);
    // Preserve the stock radii, including visible but transparent points.
    tiles_touched[idx] = tileHits;"""

REDUCE = r"""
__device__ __forceinline__ unsigned warpMaxContributors(unsigned n) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu,n);
#else
    #pragma unroll
    for (int d=16; d; d>>=1)
        n = max(n, __shfl_xor_sync(0xffffffffu,n,d));
    return n;
#endif
}
"""

# n_contrib is one-based and relative to range.x. Each warp reads all
# partial maxima after one barrier, so the new range is block-uniform.
SHORTEN = """
    static_assert(BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024, "full warps required");
    __shared__ unsigned warpLast[NUM_WARPS];
    unsigned threadId = block.thread_rank(), laneId = threadId & 31u;
    const unsigned last_contributor = inside ? n_contrib[pix_id] : 0u;
    unsigned localMax = warpMaxContributors(last_contributor);
    if (!laneId) warpLast[threadId / 32] = localMax;
    block.sync();
    unsigned usedContributors = warpMaxContributors(laneId < NUM_WARPS ? warpLast[laneId] : 0u);
    if (!usedContributors) return;
    range.y = range.x + usedContributors;"""


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Unexpected reference source, expected one match for {before!r}')
    return text.replace(before, after)


def patched_sources(src):
    root = src / 'cuda_rasterizer'
    f = (root/'forward.cu').read_text(encoding='utf8')
    b = (root/'backward.cu').read_text(encoding='utf8')
    h = (root/'rasterizer_impl.cu').read_text(encoding='utf8')
    for s in (f,b):
        if 'if (alpha < 1.0f / 255.0f)' not in s:
            raise ValueError('Expected the 3DGS 1/255 alpha threshold')
    if 'n_contrib[pix_id] = last_contributor;' not in f:
        raise ValueError('Unexpected n_contrib semantics')
    f = replace(f, 'tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);', COUNT)
    h = replace(h, 'int* radii,\n\tdim3 grid)', 'int* radii,\n\tconst float4* tileConics, dim3 grid)')
    h = replace(h, 'binningState.point_list_unsorted,\n\t\tradii,',
                'binningState.point_list_unsorted,\n\t\tradii, geomState.conic_opacity,')
    rect = 'getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);'
    h = replace(h, rect, rect + """
        const unsigned offsetEnd = offsets[idx];
        if (off == offsetEnd) return;
        const bool allTiles = offsetEnd - off == (rect_max.x-rect_min.x)*(rect_max.y-rect_min.y);
        TileSupport tileSupport(tileConics[idx]);""")
    h = replace(h, 'uint64_t key = y * grid.x + x;', """
                if (!allTiles && !tileSupport.hits(x,y,points_xy[idx])) continue;
                if (off >= offsetEnd) __trap();
                uint64_t key = y * grid.x + x;""")
    end_loop = 'off++;\n\t\t\t}\n\t\t}'
    h = replace(h, end_loop, end_loop + '\n        if (off != offsetEnd) __trap();')
    b = replace(b, 'const int last_contributor = inside ? n_contrib[pix_id] : 0;', '')
    rg = 'uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];'
    b = replace(b, 'const ' + rg, rg + SHORTEN)
    b = replace(b, '#include "auxiliary.h"', '#include "auxiliary.h"\n' + REDUCE)
    setup = (src/'setup.py').read_text(encoding='utf8').replace(ORIGINAL, PACKAGE)
    setup = replace(setup, PACKAGE+'._C"', PACKAGE+'._C_tiles"')
    if os.name != 'nt':
        setup = replace(setup, "'build_ext': BuildExtension", "'build_ext': BuildExtension.with_options(use_ninja=False)")
    wrapper = (src/ORIGINAL/'__init__.py').read_text(encoding='utf8')
    wrapper = replace(wrapper, 'from . import _C', 'from . import _C_tiles as _C')
    return {'cuda_rasterizer/forward.cu': f, 'cuda_rasterizer/backward.cu': b,
            'cuda_rasterizer/rasterizer_impl.cu': h,
            'cuda_rasterizer/auxiliary.h': (root/'auxiliary.h').read_text(encoding='utf8')+'\n'+TILE,
            'setup.py': setup, PACKAGE+'/__init__.py': wrapper}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    paths = [args.source] if args.source else [
        CODE/'extensions/diff-gaussian-rasterization']
    src = next((p.resolve() for p in paths if (p/'setup.py').is_file()), None)
    if src is None:
        raise FileNotFoundError(f'No rasterizer found in {paths}, use --source')
    patch = patched_sources(src)
    print('Reference source and patch checks passed:', src, flush=True)
    if args.check:
        return
    dst = NATIVE/PACKAGE
    if os.path.lexists(dst):
        raise FileExistsError(f'Refusing to replace {dst}')
    glm = src/'third_party/glm'
    if not (glm/'glm/glm.hpp').is_file():
        raise FileNotFoundError(glm/'glm/glm.hpp')
    with tempfile.TemporaryDirectory(prefix='tmp_tiles_',dir=NATIVE) as tmp:
        stage = Path(tmp)
        (stage/PACKAGE).mkdir()
        for rel in ('ext.cpp','rasterize_points.cu','rasterize_points.h'):
            shutil.copy2(src/rel,stage/rel)
        shutil.copytree(src/'cuda_rasterizer',stage/'cuda_rasterizer')
        (stage/'third_party').mkdir()
        shutil.copytree(glm, stage/'third_party/glm')
        for rel, data in patch.items():
            (stage/rel).write_text(data, encoding='utf8')
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=stage,check=True)
        subprocess.run([sys.executable,'-B','-c',
                        'import torch, tile_rasterizer as t; print(t._C.__file__); '
                        'assert hasattr(t._C,"rasterize_gaussians_backward")'],
                       cwd=stage, check=True)
        shutil.copy2(src/'LICENSE.md',stage/PACKAGE/'LICENSE.md')
        if os.path.lexists(dst):
            raise FileExistsError(f'Refusing to replace {dst}')
        (stage/PACKAGE).rename(dst)
    print('Built',dst)


if __name__ == '__main__':
    main()
