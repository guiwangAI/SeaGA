"""Build SeaGA inference rasterizers from a temporary copy of the reference sources."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'seaga' / 'native'
SRC = ROOT / 'third_party' / 'extensions' / 'diff-gaussian-rasterization'

TILE_TEST = r"""
// Outside the conic's alpha support no pixel can pass the stock alpha threshold.
// Minimize the quadratic along the closest vertical and horizontal edges.
__device__ __forceinline__ bool touched(int x,int y,float2 p,float4 c){
    const float xmin=x*BLOCK_X-p.x,xmax=xmin+BLOCK_X-1;
    const float ymin=y*BLOCK_Y-p.y,ymax=ymin+BLOCK_Y-1;
    float u=fmaxf(xmin,fminf(xmax,0.f)),v=fmaxf(ymin,fminf(ymax,0.f));
    float b=fmaxf(ymin,fminf(ymax,-c.y*u/c.z));
    float a=fmaxf(xmin,fminf(xmax,-c.y*v/c.x));
    float d1=c.x*u*u+c.z*b*b+2.f*c.y*u*b;
    float d2=c.x*a*a+c.z*v*v+2.f*c.y*a*v;
    float value=fminf(d1,d2);
    // A cancellation error is proportional to the magnitude of the mixed term.
    float guard=64.f*1.1920929e-7f*fabsf(c.y)*fmaxf(fabsf(u*b),fabsf(a*v));
    return !(value>2.0f*__logf(c.w*255.f)+1e-3f+guard);
}
"""

RENDER = r"""
extern "C" int paint(int n,int w,int h,float fx,float fy,const float *bg,const float* xyz,const float* sh,
 const float* opacity,const float* cov,const float* view,const float* projection,const float* center,
 float *rgb,float *depth,char** pool,size_t* capacities){
    auto get=[&](int i,size_t sz){
        if(sz>capacities[i]){capacities[i]=sz;throw (i+1);}
        return pool[i];
    };
    try{
        CudaRasterizer::Rasterizer::forward([&](size_t sz){return get(0,sz);},
            [&](size_t sz){return get(1,sz);},[&](size_t sz){return get(2,sz);},
            n,0,1,bg,w,h,xyz,nullptr,sh,opacity,nullptr,1.f,nullptr,cov,view,projection,center,fx,fy,false,rgb,depth,false,nullptr,false);
    }catch(int i){return i;}catch(...){return -1;}
    return cudaPeekAtLastError()==cudaSuccess?0:-1;
}

#include <cuda_runtime.h>
#include <cmath>
__device__ __forceinline__ float sample_plane(const float* p, int n, int stride, float a, float b){
    auto q=p+n;
    float u=q[0]+(q[1]-q[0])*a;
    float v=q[stride]+(q[stride+1]-q[stride])*a;
    return u+(v-u)*b;
}
__global__ void colour(int n, float tx, float ty, float unit, const float* points, const float* c,
       const float* view,const float* src,const float* fld,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float a=points[3*i]-c[0],b=points[3*i+1]-c[1],e=points[3*i+2]-c[2];
    float r=sqrtf(a*a+b*b+e*e)/unit;
    float x=a*view[0]+b*view[4]+e*view[8];
    float y=a*view[1]+b*view[5]+e*view[9];
    float z=fmaxf(1e-6f,a*view[2]+b*view[6]+e*view[10]);
    float u=fmaxf(0.f,fminf(31.f,(x/(tx*z)+1.f)*16.f-.5f));
    float v=fmaxf(0.f,fminf(23.f,(y/(ty*z)+1.f)*12.f-.5f));
    int X=min((int)u,30),Y=min((int)v,22);
    float vals[9];
    #pragma unroll
    for(int k=0;k<9;k++) vals[k]=sample_plane(fld+768*k,X+32*Y,32,u-X,v-Y);
    #pragma unroll
    for(int k=0;k<3;k++) out[i*3+k]=src[i*3+k]*expf(-r*vals[3+k])-vals[k]*expf(-r*vals[6+k]);
}
extern "C" int emission(int n,float tx,float ty,float unit,const float* points,const float* center,
     const float* view,const float* xyzcolor,const float* field,float* out){
    colour<<<(n+127)/128,128>>>(n,tx,ty,unit,points,center,view,xyzcolor,field,out);
    return (int)cudaGetLastError();
}

"""


def patch_surface(temp):
    orig = SRC / 'cuda_rasterizer'
    for name in ('config.h', 'auxiliary.h', 'rasterizer.h', 'rasterizer_impl.h', 'forward.h', 'backward.h'):
        shutil.copy2(orig / name, temp / name)
    forward = (orig / 'forward.cu').read_text()
    host, marker, _ = (orig / 'rasterizer_impl.cu').read_text().partition(
        'void CudaRasterizer::Rasterizer::backward')
    if not marker:
        raise ValueError('Unexpected 3DGS rasterizer implementation')
    # Both translation units must use the same tile predicate.
    header = temp / 'auxiliary.h'
    header.write_text(header.read_text() + '\n' + TILE_TEST)
    # Update both allocation and emission in lock-step.
    old='tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);'
    assert old in forward
    forward=forward.replace(old,"""unsigned hits=0;
    float4 shape=conic_opacity[idx];
    for(int j=rect_min.y;j<rect_max.y;++j)
        for(int i=rect_min.x;i<rect_max.x;++i) hits+=touched(i,j,point_image,shape);
    tiles_touched[idx]=hits;""")
    forward=forward.replace('__shared__ int collected_id[BLOCK_SIZE];','__shared__ float4 values[BLOCK_SIZE];')
    forward=forward.replace('collected_id[block.thread_rank()] = coll_id;',"""
    values[block.thread_rank()]=make_float4(features[3*coll_id],features[3*coll_id+1],features[3*coll_id+2],1.f/depths[coll_id]);""")
    forward=forward.replace('features[collected_id[j] * CHANNELS + ch]','reinterpret_cast<float*>(&values[j])[ch]').replace('(1 / depths[collected_id[j]])','values[j].w')
    assert 'collected_id' not in forward
    host=host.replace('int* radii,\n\tdim3 grid)','int* radii,\n\tconst float4* conics, dim3 grid)')
    host=host.replace('uint64_t key = y * grid.x + x;', 'if(!touched(x,y,points_xy[idx],conics[idx]))continue;\n                uint64_t key = y * grid.x + x;')
    host=host.replace('binningState.point_list_unsorted,\n\t\tradii,','binningState.point_list_unsorted,\n\t\tradii, geomState.conic_opacity,')
    assert 'conics' in host and 'geomState.conic_opacity,\n\t\ttile_grid)' in host
    host=host.replace('uint32_t off = (idx == 0)', 'uint32_t endOffset=offsets[idx]; uint32_t off = (idx == 0)').replace('uint64_t key = y * grid.x + x;', 'if(off>=endOffset)continue; uint64_t key = y * grid.x + x;')
    if 'endOffset=offsets[idx]' not in host or 'values[j].w' not in forward:
        raise ValueError('Failed to patch tile offsets or depth reads')
    return forward, host + RENDER


def build(output, extra_patch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate generated sources without nvcc')
    args = parser.parse_args()
    arch = os.environ.get('CUDA_ARCH', '86')
    if not (arch.isascii() and arch.isdigit() and 2 <= len(arch) <= 3 and arch[0] != '0'):
        parser.error('Expected a numeric CUDA_ARCH, e.g. 86, 89 or 90')
    with TemporaryDirectory(prefix='seaga_raster_') as directory:
        temp = Path(directory)
        forward, host = patch_surface(temp)
        if extra_patch is not None:
            forward, host = extra_patch(forward, host)
        (temp / 'forward.cu').write_text(forward)
        (temp / 'render.cu').write_text(host)
        if args.check:
            print(f'Inference source and patch checks passed: {output.name}')
            return
        subprocess.run([
            'nvcc', '-O3', f'-arch=sm_{arch}', '--shared', '-Xcompiler', '-fPIC', '-std=c++14',
            '-I', str(SRC / 'third_party/glm'), str(temp / 'forward.cu'), str(temp / 'render.cu'),
            '-o', str(output),
        ], check=True)
    print('Compiled', output)


if __name__ == '__main__':
    build(NATIVE / 'surface.so')
