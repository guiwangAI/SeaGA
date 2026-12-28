// Pose-dependent confidence from the five training fields, one CTA per view.
#include <cuda_runtime.h>
struct View {float transform[12];float index,weight;};
struct Region {View cam[5];};
__global__ void query(const float *sources,Region region,float* target){
    constexpr int stride=256;
    constexpr int len=24*32*9;
    __shared__ float mean[len],err[stride],var[stride];
    const int i=threadIdx.x;
    float w[5],total=0.f;
    #pragma unroll
    for(int k=0;k<5;k++)total+=region.cam[k].weight;
    #pragma unroll
    for(int k=0;k<5;k++)w[k]=region.cam[k].weight/total;
    float a=0.f,b=0.f;
    #pragma unroll 1
    for(int j=i;j<len;j+=stride){
        float f[5],m=0.f;
        #pragma unroll
        for(int k=0;k<5;k++){
            f[k]=sources[len*(int)region.cam[k].index+j];
            m+=w[k]*f[k];
        }
        mean[j]=m;
        float d=target[j]-m;
        a+=d*d;
        #pragma unroll
        for(int k=0;k<5;k++){
            float e=f[k]-m;
            b+=w[k]*(e*e);
        }
    }
    err[i]=a;
    var[i]=b;
    __syncthreads();
    for(int j=stride/2;j;j>>=1){
        if(i<j){err[i]+=err[i+j];var[i]+=var[i+j];}
        __syncthreads();
    }
    float r=var[0]/fmaxf(1e-10f,err[0]);
    if(r<1.f){
        #pragma unroll 1
        for(int j=i;j<len;j+=stride)target[j]=mean[j]+r*(target[j]-mean[j]);
    }
}
extern "C" int confidence(const float* sources,const Region* params,float* target){
    query<<<1,256>>>(sources,*params,target);
    return (int)cudaGetLastError();
}
