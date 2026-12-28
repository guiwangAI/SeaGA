#include <cuda_runtime.h>
#include <cuda_fp16.h>
struct Coeff {float a[8];};
__device__ inline float2 dif(int i,int c,int size,const float *x,const float *y,const half *u,const float *mean,const float *sd){
    return make_float2(y[i+c*size]-x[i+c*size],__half2float(u[32*i+3+c])*sd[3+c]+mean[3+c]);
}
__device__ inline float2 add(float2 a,float2 b){
    return make_float2(a.x+b.x,a.y+b.y);
}
__device__ inline float2 mul(float2 a,float b){
    return make_float2(a.x*b,a.y*b);
}
__global__ void down8(int h,int w,const float *x,const float *y,const half *u,const float *mean,const float *sd,float2 *small){
    int i=blockIdx.x*8+threadIdx.x,j=blockIdx.y*8+threadIdx.y;
    int k=threadIdx.x+8*threadIdx.y;
    __shared__ float2 part[3][64];
    #pragma unroll
    for(int c=0;c<3;c++)part[c][k]=(i<w && j<h)?dif(j*w+i,c,w*h,x,y,u,mean,sd):make_float2(0,0);
    __syncthreads();
    #pragma unroll
    for(int stride=32;stride;stride/=2){
        if(k<stride){
            #pragma unroll
            for(int c=0;c<3;c++)part[c][k]=add(part[c][k],part[c][k+stride]);
        }
        __syncthreads();
    }
    if(k<3){
        int count=min(8,w-int(blockIdx.x)*8)*min(8,h-int(blockIdx.y)*8);
        small[(k*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]=mul(part[k][0],1.f/count);
    }
}
__global__ void down32(int h,int w,const float2 *small,float2 *out){
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    int W=(w+31)/32,H=(h+31)/32;
    if(n>=3*W*H)return;
    int c=n/(W*H),a=n%W,b=n/W%H;
    float2 sum=make_float2(0,0);
    for(int j=b*4;j<(b+1)*4 && j*8<h;++j)for(int i=a*4;i<(a+1)*4 && i*8<w;++i){
        int count=min(8,w-8*i)*min(8,h-8*j);
        sum=add(sum,mul(small[(c*((h+7)/8)+j)*((w+7)/8)+i],count));
    }
    out[n]=mul(sum,1.f/(min(w-a*32,32)*min(h-b*32,32)));
}
__device__ inline float2 lerp2(float2 a,float2 b,float r){return add(mul(a,1.f-r),mul(b,r));}
__device__ inline float2 sample_map(float x,float y,int h,int w,int c,const float2 *m){
    x=fmaxf(0.f,fminf(x*w-.5f,w-1.f));y=fmaxf(0.f,fminf(y*h-.5f,h-1.f));
    int a=min((int)x,w-2),b=min((int)y,h-2);
    m+=w*(c*h+b)+a;
    return lerp2(lerp2(m[0],m[1],x-a),lerp2(m[w],m[w+1],x-a),y-b);
}
__global__ void synthesise(int h,int w,const float *x,const float *y,const half *u,const float *mean,const float *sd,
                           const float2 *mid,const float2 *coarse,Coeff p,float* out){
    int I=blockIdx.x*16,J=blockIdx.y*16;
    __shared__ float2 tile[3][18*18];
    for(int l=threadIdx.y*16+threadIdx.x;l<18*18;l+=256){
        int i=I+l%18-1,j=J+l/18-1;
        #pragma unroll
        for(int c=0;c<3;c++)tile[c][l]=((unsigned)i<w && (unsigned)j<h)?dif(j*w+i,c,w*h,x,y,u,mean,sd):make_float2(0,0);
    }
    __syncthreads();
    int a=I+threadIdx.x,b=J+threadIdx.y;
    if(a>=w||b>=h)return;
    int q=threadIdx.x+1+(threadIdx.y+1)*18;
    float fx=(a+.5f)/w,fy=(b+.5f)/h;
    #pragma unroll
    for(int c=0;c<3;c++){
        int idx=c*h*w+b*w+a;
        float2 v=tile[c][q],f=make_float2(0,0);
        #pragma unroll
        for(int i=-1;i<=1;i++){
            #pragma unroll
            for(int j=-1;j<=1;j++)f=add(f,tile[c][q+i+j*18]);
        }
        f=mul(f,1.f/((3-(a==0 || a==w-1))*(3-(b==0 || b==h-1))));
        float2 m=sample_map(fx,fy,(h+7)/8,(w+7)/8,c,mid);
        float2 g=sample_map(fx,fy,(h+31)/32,(w+31)/32,c,coarse);
        float z=(v.x-f.x)*p.a[0]+(f.x-m.x)*p.a[1]+(m.x-g.x)*p.a[2]+g.x*p.a[3]
               +(v.y-f.y)*p.a[4]+(f.y-m.y)*p.a[5]+(m.y-g.y)*p.a[6]+g.y*p.a[7];
        out[idx]=fminf(1.f,fmaxf(0.f,x[idx]+z));
    }
}
extern "C" int reconstruct(int h,int w,const float *x,const float *y,const half *u,const float *mean,const float *sd,
             float2 *mid,float2 *coarse,const Coeff *p,float *out){
    down8<<<dim3((w+7)/8,(h+7)/8),dim3(8,8)>>>(h,w,x,y,u,mean,sd,mid);
    down32<<<(3*((w+31)/32)*((h+31)/32)+127)/128,128>>>(h,w,mid,coarse);
    synthesise<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(h,w,x,y,u,mean,sd,mid,coarse,*p,out);
    return int(cudaGetLastError());
}
