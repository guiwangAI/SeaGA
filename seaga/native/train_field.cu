// Training medium for a DC-only cloud with detached coordinates.
// nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86 train_field.cu -o train_field.so
#include <cuda_runtime.h>
namespace {
constexpr int height=24, width=32, hw=width*height;
constexpr float c0=0.28209479177387814f;
__device__ __forceinline__ float read_field(const float* t, int i, float x, float y) {
    float value = t[i]*((1.f-x)*(1.f-y));
    value += t[i+1]*(x*(1.f-y));
    value += t[i+width]*((1.f-x)*y);
    value += t[i+width+1]*(x*y);
    return value;
}
__device__ __forceinline__ void add_field(float* t, int i, float x, float y, float grad) {
    atomicAdd(t+i,(1.f-x)*(1.f-y)*grad);
    atomicAdd(t+i+1,x*(1.f-y)*grad);
    atomicAdd(t+i+width,(1.f-x)*y*grad);
    atomicAdd(t+i+width+1,x*y*grad);
}
template<bool Backward>
__global__ void evaluate(int n,float tx,float ty,float unit,const float* xyz,
                         const float* dc,const float* view,const float* center,
                         const float* grid,const float* grad,float* result,float* dg) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if (Backward && grad[3*i]==0.f && grad[3*i+1]==0.f && grad[3*i+2]==0.f) {
        result[3*i]=0.f; result[3*i+1]=0.f; result[3*i+2]=0.f;
        return;
    }
    float x=xyz[3*i]-center[0], y=xyz[3*i+1]-center[1], z=xyz[3*i+2]-center[2];
    // view contains camera-frame points from the world-to-camera transform.
    float X=view[3*i], Y=view[3*i+1], Z=fmaxf(1.e-6f,view[3*i+2]);
    float d=sqrtf(x*x+y*y+z*z)/unit;
    // Bilinear padding_mode='border', align_corners=False.
    float u=fminf(width-1.f,fmaxf(0.f,((1.f+__fdiv_rn(X,__fmul_rn(Z,tx)))*width-1.f)*.5f));
    float v=fminf(height-1.f,fmaxf(0.f,((1.f+__fdiv_rn(Y,__fmul_rn(Z,ty)))*height-1.f)*.5f));
    int a=min((int)u,width-2), b=min((int)v,height-2);
    u-=a;v-=b;
    #pragma unroll
    for (int ch=0;ch<3;ch++) {
        int p=3*i+ch, j=ch*hw+b*width+a;
        float B=read_field(grid,j,u,v);
        float T=expf(-d*read_field(grid,j+3*hw,u,v));
        float S=expf(-d*read_field(grid,j+6*hw,u,v));
        float J=__fmul_rn(c0,dc[p])+.5f;
        if (Backward) {
            float g=grad[p];
            result[p]=(g*T)*c0;
            add_field(dg,j,u,v,-g*S);
            add_field(dg,j+3*hw,u,v,-((g*J)*T)*d);
            add_field(dg,j+6*hw,u,v,((g*B)*S)*d);
        } else {
            result[p]=__fmul_rn(J,T)-__fmul_rn(B,S);
        }
    }
}
}
extern "C" int train_field_view(cudaStream_t stream,int n,float tx,float ty,float unit,
    const float* xyz,const float* dc,const float* view,const float* center,
    const float* grid,const float* grad,float* result,float* dg) {
    if (!n) return 0;
    if (grad) evaluate<true><<<(n+255)/256,256,0,stream>>>
        (n,tx,ty,unit,xyz,dc,view,center,grid,grad,result,dg);
    else evaluate<false><<<(n+255)/256,256,0,stream>>>
        (n,tx,ty,unit,xyz,dc,view,center,grid,nullptr,result,nullptr);
    return (int)cudaGetLastError();
}
