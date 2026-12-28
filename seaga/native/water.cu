// Correct the coarse residual before frequency synthesis.
#include "response.cu"
struct Transform {float m[12];float id,wt;};
struct Views {Transform s[5];};
__device__ inline float sample_field(const float* f,int c,float u,float v) {
    float x=fmaxf(0.f,fminf(31.f,(u+1)*16-.5f));
    float y=fmaxf(0.f,fminf(23.f,(v+1)*12-.5f));
    int a=min(30,int(x)),b=min(22,int(y));
    f+=c*768+a+32*b;
    x-=a;y-=b;
    return (1-y)*((1-x)*f[0]+x*f[1])+y*((1-x)*f[32]+x*f[33]);
}
__device__ inline float2 optical(const float* f,int c,float u,float v,float d){
    float b=sample_field(f,c,u,v);
    float a=sample_field(f,c+3,u,v);
    float s=sample_field(f,c+6,u,v);
    return make_float2(-a*d,b*(1.f-expf(-s*d)));
}
__global__ void correct(int w,int h,float fx,float fy,float unit,float trust,const float *x,const float *inv,
        const float *target,const float *src,Views cam,float2 *broad,float *record){
    int col=blockIdx.x*32,row=blockIdx.y*32;
    int W=min(w-col,32),H=min(h-row,32),i=threadIdx.x;
    int j=blockIdx.y*gridDim.x+blockIdx.x,n=gridDim.x*gridDim.y;
    __shared__ float sum[4][128];
    float tmp[4]={0,0,0,0};
    #pragma unroll
    for(int l=i;l<1024;l+=128){
        int a=col+l%32,b=row+l/32;
        if(a<w && b<h){
            int k=b*w+a;
            for(int c=0;c<3;c++)tmp[c]+=x[k+c*w*h];
            tmp[3]+=inv[k];
        }
    }
    for(int c=0;c<4;c++)sum[c][i]=tmp[c];
    __syncthreads();
    for(int step=64;step>0;step/=2){
        if(i<step)for(int c=0;c<4;c++)sum[c][i]+=sum[c][i+step];
        __syncthreads();
    }
    // 5 cameras and 3 channels, one thread per combination.
    __shared__ float offsets[15],weights[5];
    if(i<15){
        int p=i/3,c=i%3;
        float q=sum[3][0]/(W*H);
        float u=(col*2.f+W)/w-1.f,v=(row*2.f+H)/h-1.f;
        float a=u/fx,b=v/fy;
        const float* m=cam.s[p].m;
        float X=m[0]*a+m[1]*b+m[2]+m[3]*q;
        float Y=m[4]*a+m[5]*b+m[6]+m[7]*q;
        float Z=m[8]*a+m[9]*b+m[10]+m[11]*q;
        float U=fx*X/Z,V=fy*Y/Z;
        bool ok=q>0 && Z>0 && fabsf(U)<=1 && fabsf(V)<=1;
        float wt=ok?cam.s[p].wt:0.f;
        if(c==0)weights[p]=wt;
        offsets[i]=0;
        if(ok){
            float d=fmaxf(q*unit,1e-8f);
            float2 f=optical(target,c,u,v,sqrtf(a*a+b*b+1)/d);
            float2 g=optical(src+int(cam.s[p].id)*6912,c,U,V,sqrtf(X*X+Y*Y+Z*Z)/d);
            float peak=fmaxf(f.x,g.x),ti=expf(f.x-peak),tj=expf(g.x-peak);
            float val=sum[c][0]/(W*H),r=broad[c*n+j].y;
            float est=(ti*(val-f.y)+tj*(val+r-g.y))/(ti*ti+tj*tj);
            offsets[i]=wt*(g.y-f.y+(tj-ti)*est);
        }
    }
    __syncthreads();
    if(i==0){
        float den=0,num=0,norm=0,d[3]={0,0,0};
        for(int k=0;k<5;k++){
            den+=weights[k];
            for(int c=0;c<3;c++)d[c]+=offsets[k*3+c];
        }
        for(int c=0;c<3;c++){
            d[c]/=fmaxf(den,1.e-20f);
            num+=d[c]*broad[c*n+j].y;
            norm+=d[c]*d[c];
        }
        float gain=fminf(1.f,fmaxf(0.f,num/fmaxf(norm,1.e-20f)));
        for(int c=0;c<3;c++){
            broad[c*n+j].y-=trust*gain*d[c];
            if(record)record[c*n+j]=gain*d[c];
        }
    }
}
extern "C" int radiometric(int h,int w,const float *x,const float *y,const half *u,const float *mean,const float *sd,
        float2 *mid,float2 *coarse,const Coeff *p,float *out,float fx,float fy,float unit,float trust,const float *z,
        const float *target,const float *src,const Views *cam,float *record){
    down8<<<dim3((w+7)/8,(h+7)/8),dim3(8,8)>>>(h,w,x,y,u,mean,sd,mid);
    down32<<<(3*((w+31)/32)*((h+31)/32)+127)/128,128>>>(h,w,mid,coarse);
    correct<<<dim3((w+31)/32,(h+31)/32),128>>>(w,h,fx,fy,unit,trust,x,z,target,src,*cam,coarse,record);
    synthesise<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(h,w,x,y,u,mean,sd,mid,coarse,*p,out);
    return int(cudaGetLastError());
}
