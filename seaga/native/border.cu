// Complete rays beyond the observed frusta using a coarse, source-only boundary atlas.
#include <cuda_runtime.h>
struct Xform { float m[12]; float id,weight; };
struct Table { Xform s[5]; };
__device__ __forceinline__ float blend(float a,float b,float t){return fmaf(t,b-a,a);}
__device__ __forceinline__ float4 linear4(float4 a,float4 b,float t){
    return make_float4(blend(a.x,b.x,t),blend(a.y,b.y,t),blend(a.z,b.z,t),blend(a.w,b.w,t));
}
__device__ __forceinline__ float4 lookup(const float4 *src,float x,float y,int w,int h){
    float a=fmaxf(0.f,fminf((x+1.f)*w*.5f-.5f,w-1.f)),b=fmaxf(0.f,fminf((y+1.f)*h*.5f-.5f,h-1.f));
    int i=min((int)a,w-2),j=min((int)b,h-2);
    const float4 *q=src+i+j*w;
    return linear4(linear4(q[0],q[1],a-i),linear4(q[w],q[w+1],a-i),b-j);
}
__global__ void project_rim(const float4 *atlas,Table cam,int h,int w,int H,int W,
                    float fx,float fy,float start,float4 *result){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=h*w)return;
    float u=((idx%w+.5f)*2.f/w-1.f)/fx, v=((idx/w+.5f)*2.f/h-1.f)/fy;
    float gap=1e9f,weight=0,r=0,g=0,b=0;
    #pragma unroll 1
    for(int k=0;k<5;k++){
        const float *m=cam.s[k].m;
        float A=m[0]*u+m[1]*v+m[2],B=m[4]*u+m[5]*v+m[6],C=m[8]*u+m[9]*v+m[10];
        const float4 *base=atlas+((int)cam.s[k].id)*w*h;
        float q=start,x=0,y=0;
        float4 z;
        #pragma unroll
        for(int j=0;j<4;j++){
            float d=1.f/fmaxf(1e-3f,C+m[11]*q);
            x=fx*(A+m[3]*q)*d;
            y=fy*(B+m[7]*q)*d;
            z=lookup(base,x,y,w,h);
            q=z.w*C/fmaxf(.01f,1.f-z.w*m[11]);
        }
        float dx=fmaxf(0.f,fabsf(x)-1.f)*W*.5f,dy=fmaxf(0.f,fabsf(y)-1.f)*H*.5f;
        float e=sqrtf(dx*dx+dy*dy);
        if(e==0.f){result[idx]=make_float4(0,0,0,0);return;}
        float a=cam.s[k].weight/((e+4.f)*(e+4.f));
        gap=fminf(gap,e);weight+=a;r+=a*z.x;g+=a*z.y;b+=a*z.z;
    }
    float f=gap/(gap+4.f),s=f/fmaxf(weight,1e-8f);
    result[idx]=make_float4(s*r,s*g,s*b,f);
}
__global__ void apply_rim(int h,int w,int H,int W,const float4 *correction,float *rgb){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=H*W)return;
    float u=(i%W+.5f)*2.f/W-1.f,v=(i/W+.5f)*2.f/H-1.f;
    float4 q=lookup(correction,u,v,w,h);
    if(q.w==0.f)return;
    #pragma unroll
    for(int k=0;k<3;k++){
        int off=i+k*H*W;
        rgb[off]=fminf(1.f,fmaxf(0.f,rgb[off]*(1.f-q.w)+((float*)&q)[k]));
    }
}
extern "C" int extend(int H,int W,float fx,float fy,float q,const float4* atlas,
                     const Table* params,float4* tmp,float *rgb){
    int h=H/4,w=W/4;
    project_rim<<<(h*w+127)/128,128>>>(atlas,*params,h,w,H,W,fx,fy,q,tmp);
    apply_rim<<<(H*W+255)/256,256>>>(h,w,H,W,tmp,rgb);
    return (int)cudaGetLastError();
}
