"""Build the SeaGA warp rasterizer on top of the shared inference patches."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'seaga' / 'native'
from build_surface import build


def patch_warp(forward, host):
    # The packed model supplies all covariances externally. Reuse the otherwise
    # idle 6P floats for up to P large-splat IDs prefixed by a single counter.
    forward=forward.replace("unsigned hits=0;",r"""
    if ((rect_max.x-rect_min.x)*(rect_max.y-rect_min.y)>32u){
        unsigned* queue=(unsigned*)cov3Ds;
        unsigned slot=atomicAdd(queue,1u);
        queue[1+slot]=idx;
        return;
    }
    unsigned hits=0;""")
    assert 'queue[1+slot]' in forward and 'cov3Ds' in forward
    init='// Run preprocessing per-Gaussian'
    host=host.replace(init,r"""
    if (!cov3D_precomp || P==0) throw -1;
    unsigned* largeQueue=reinterpret_cast<unsigned*>(geomState.cov3D);
    CHECK_CUDA(cudaMemset(largeQueue,0,sizeof(unsigned)),debug)
    """+init)
    split='getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);'
    host=host.replace(split,split+r"""
        if ((rect_max.x-rect_min.x)*(rect_max.y-rect_min.y)>32u)return;""")
    warpcode=r"""
// The same predicate defines count and emission. Each warp enumerates tile
// positions in row-major order, leaving Gaussian order and depth keys intact.
template <bool write>
__global__ void rasterizeWide(const unsigned* queue, const float2* pos,const float4* conic,
    const int* radii,dim3 grid,unsigned* touched_count,const unsigned* prefix,
    const float* z,unsigned long long* keys,unsigned* items){
    unsigned lane=threadIdx.x&31u, first=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    unsigned n=queue[0];
    for(unsigned q=first;q<n;q+=gridDim.x*(blockDim.x>>5)){
        unsigned idx=queue[1+q];
        uint2 lo,hi;
        float2 p=pos[idx];
        getRect(p,radii[idx],lo,hi,grid);
        unsigned w=hi.x-lo.x,count=(hi.y-lo.y)*w;
        float4 shape=conic[idx];
        unsigned off=0;
        if(write && idx>0)off=prefix[idx-1];
        for(unsigned t=0;t<count;t+=32){
            unsigned k=t+lane;
            int a=lo.x+k%w, b=lo.y+k/w;
            bool hit=k<count && touched(a,b,p,shape);
            unsigned keep=__ballot_sync(0xffffffffu,hit);
            if(write && hit){
                unsigned place=off+__popc(keep&((1u<<lane)-1u));
                keys[place]=((unsigned long long)(b*grid.x+a)<<32)|__float_as_uint(z[idx]);
                items[place]=idx;
            }
            off+=__popc(keep);
        }
        if(!write && lane==0)touched_count[idx]=off;
    }
}
"""
    marker='void duplicateWithKeys('
    a=host.rindex('__global__',0,host.index(marker))
    host=host[:a]+warpcode+'\n'+host[a:]
    scan='// Compute prefix sum over full list'
    host=host.replace(scan,r"""
    rasterizeWide<false><<<1024,128>>>(largeQueue,geomState.means2D,geomState.conic_opacity,radii,tile_grid,
         geomState.tiles_touched,nullptr,nullptr,nullptr,nullptr);
    """+scan)
    sort='int bit = getHigherMsb'
    host=host.replace(sort,r"""
    rasterizeWide<true><<<1024,128>>>(largeQueue,geomState.means2D,geomState.conic_opacity,radii,tile_grid,
         nullptr,geomState.point_offsets,geomState.depths,
         (unsigned long long*)binningState.point_list_keys_unsorted,binningState.point_list_unsorted);
    """+sort)
    for expected in ['rasterizeWide<true>','rasterizeWide<false>','cudaMemset(largeQueue','>32u)return;']:
        assert expected in host
    return forward, host


if __name__ == '__main__':
    build(NATIVE / 'raster_warp.so', patch_warp)
