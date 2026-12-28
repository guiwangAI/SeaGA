// Channels-last FP16, output a single planar RGB frame.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
__global__ void mix(int n,int dim,int ch,const float* x,const half* u,const half* raw,
          const float* bias,const float* sd,const float* sigma,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const half *a=raw+i*ch,*s=u+i*dim;
    float w[5]={};
    if(ch==8){
        float m=0.f;
        #pragma unroll
        for(int j=0;j<5;j++)m=fmaxf(m,__half2float(a[j+3]));
        float den=expf(-m);
        #pragma unroll
        for(int j=0;j<5;j++){
            w[j]=expf(__half2float(a[j+3])-m);
            den+=w[j];
        }
        #pragma unroll
        for(int j=0;j<5;j++)w[j]/=den;
    }else w[0]=1.f/(1.f+expf(-__half2float(a[3])));
    #pragma unroll
    for(int c=0;c<3;c++){
        float z=x[c*n+i]+__half2float(a[c])*sigma[c];
        if(ch==8){
            #pragma unroll
            for(int j=0;j<5;j++){
                int t=9+3*j+c;
                z+=w[j]*(__half2float(s[t])*sd[t]+bias[t]);
            }
        }else z+=w[0]*(__half2float(s[3+c])*sd[3+c]+bias[3+c]);
        out[c*n+i]=fminf(1.f,fmaxf(0.f,z));
    }
}
extern "C" int decode_texture(cudaStream_t stream,int n,int d,int ch,const float* x,const half* u,
        const half* raw,const float* bias,const float* sd,const float* sigma,float* out){
    mix<<<(n+255)/256,256,0,stream>>>(n,d,ch,x,u,raw,bias,sd,sigma,out);
    return (int)cudaGetLastError();
}
