// Offline robust colour fitting on depth surfaces. RGB inputs are only used here.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
using uchar = unsigned char;
struct View {float m[12];float id,w;};
struct Neighbors {View v[5];};
__device__ __forceinline__ float lerp(float a,float b,float t){return fmaf(t,b-a,a);}
__device__ __forceinline__ float tri(const uchar4* p,int j,int w,float x,float y){
    const unsigned char *s=(const unsigned char*)p+j;
    return lerp(lerp(s[0],s[4],x),lerp(s[4*w],s[4*w+4],x),y);
}
__global__ void estimate(int w,int h,float fx,float fy,int k,const uchar4* photos,const half* depths,
        Neighbors nbr,float deconv,float fusion,float *fit){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=w*h;
    if(i>=n)return;
    int row=i/w,col=i%w,j=k*n+i;
    float u=((col+.5f)*2.f/w-1.f)/fx,v=((row+.5f)*2.f/h-1.f)/fy;
    float q=__half2float(depths[j]);
    float y[3],d[3]={},mu[3]={},var=0,den=1.f;
    #pragma unroll
    for(int t=0;t<3;t++){
        y[t]=((const uchar*)photos)[4*j+t];
        #pragma unroll
        for(int a=0;a<4;a++){
            int px=a==0?max(0,col-1):a==1?min(w-1,col+1):col;
            int py=a==2?max(0,row-1):a==3?min(h-1,row+1):row;
            float r=((const uchar*)photos)[4*(k*n+py*w+px)+t]-y[t];
            var+=r*r;mu[t]+=r;
        }
    }
    var=var/12.f+1.f;
    // Cross-view least squares with a robust colour term and geometric consistency.
    #pragma unroll 1
    for(int a=0;a<5;a++){
        const float* m=nbr.v[a].m;
        float X=m[0]*u+m[1]*v+m[2]+m[3]*q;
        float Y=m[4]*u+m[5]*v+m[6]+m[7]*q;
        float Z=m[8]*u+m[9]*v+m[10]+m[11]*q;
        float xn=fx*X/Z,yn=fy*Y/Z;
        if(Z<=0 || q<=0 || fabsf(xn)>1.f || fabsf(yn)>1.f)continue;
        float sx=fminf(w-1.f,fmaxf(0.f,.5f*w*(1+xn)-.5f)),sy=fminf(h-1.f,fmaxf(0.f,.5f*h*(1+yn)-.5f));
        int ix=min((int)sx,w-2),iy=min((int)sy,h-2);
        sx-=ix;sy-=iy;
        int off=int(nbr.v[a].id)*n+iy*w+ix;
        const half* p=depths+off;
        float z=lerp(lerp(__half2float(p[0]),__half2float(p[1]),sx),
                     lerp(__half2float(p[w]),__half2float(p[w+1]),sx),sy);
        float wgt=1.f-z*m[11];
        if(z<=0 || wgt<=0)continue;
        float dq=(z*Z-q)/wgt;
        float z2=Z+m[11]*dq;
        if(z2<=0)continue;
        float ex=.5f*w*(fx*(X+m[3]*dq)/z2-xn),ey=.5f*h*(fy*(Y+m[7]*dq)/z2-yn);
        float colerr=0,err[3];
        #pragma unroll
        for(int t=0;t<3;t++){
            err[t]=tri(photos+off,t,w,sx,sy)-y[t];
            colerr+=err[t]*err[t];
        }
        float weight=fusion/(1.f+ex*ex+ey*ey+colerr/(3.f*var));
        den+=weight;
        #pragma unroll
        for(int t=0;t<3;t++)d[t]+=weight*err[t];
    }
    #pragma unroll
    for(int t=0;t<3;t++){
        float est=y[t]+d[t]/den-deconv*mu[t]/12.f;
        fit[t*n+i]=fminf(1.f,fmaxf(0.f,est*(1.f/255.f)));
    }
    fit[3*n+i]=1.f-1.f/den;
}
extern "C" int solve(int w,int h,float fx,float fy,int k,const uchar4* photos,const half* depths,
                     Neighbors* transforms,float deconv,float fusion,float* fitted){
    estimate<<<(w*h+255)/256,256>>>(w,h,fx,fy,k,photos,depths,transforms[k],deconv,fusion,fitted);
    return (int)cudaGetLastError();
}
