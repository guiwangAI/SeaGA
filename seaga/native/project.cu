// Read five prepacked train-side texture planes in a single pass. No depth search.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
struct Xform { float m[12]; float id; float weight; };
struct Table { Xform s[5]; };
__device__ __forceinline__ float lerp(float a,float b,float t){return fmaf(t,b-a,a);}
__device__ __forceinline__ float interp(float a,float b,float c,float d,float u,float v){
    return lerp(lerp(a,b,u),lerp(c,d,u),v)*(1.f/255.f);
}
__global__ void gather_views(int w,int h,float fx,float fy,const float *image,const float *disp,
        const uchar4 *bank,const half *inv,Table mat,const float *bias,const float *scale,half *out){
    int idx=blockDim.x*blockIdx.x+threadIdx.x;
    int np=w*h;
    if(idx>=np)return;
    int col=idx%w,row=idx/w;
    float u=((col+.5f)*2.f/w-1.f)/fx, v=((row+.5f)*2.f/h-1.f)/fy;
    float q=disp[idx];
    float x[3],s[3]={0,0,0},t[32];
    #pragma unroll
    for(int j=0;j<3;j++){
        const float *p=image+j*np;
        t[j]=x[j]=fminf(1.f,fmaxf(0.f,p[idx]));
        float sum=0; int cnt=0;
        #pragma unroll
        for(int y=-1;y<=1;y++){
            #pragma unroll
            for(int a=-1;a<=1;a++){
                if(unsigned(row+y)<h && unsigned(col+a)<w){
                    sum+=fminf(1.f,fmaxf(0.f,p[idx+y*w+a]));cnt++;
                }
            }
        }
        t[6+j]=x[j]-sum/cnt;
    }
    // Use the same normalized query ray. Two fixed-point iterations in the 5 source depth planes.
    float own[5];
    #pragma unroll 1
    for(int pass=0;pass<2;pass++){
        float votes[5];
        #pragma unroll
        for(int k=0;k<5;k++){
            const float *m=mat.s[k].m;
            float X=m[0]*u+m[1]*v+m[2]+m[3]*q;
            float Y=m[4]*u+m[5]*v+m[6]+m[7]*q;
            float Z0=m[8]*u+m[9]*v+m[10];
            float Z=Z0+m[11]*q;
            float xn=fx*X/Z,yn=fy*Y/Z;
            float upd=q;
            if(pass)own[k]=0.f;
            if(Z>0 && fabsf(xn)<=1.f && fabsf(yn)<=1.f){
                float px=fminf(w-1.f,fmaxf(0.f,(1.f+xn)*.5f*w-.5f));
                float py=fminf(h-1.f,fmaxf(0.f,(1.f+yn)*.5f*h-.5f));
                int ix=min((int)px,w-2),iy=min((int)py,h-2);
                float a=px-ix,b=py-iy;
                const half *p=inv+((int)mat.s[k].id)*np+iy*w+ix;
                float z=lerp(lerp(__half2float(p[0]),__half2float(p[1]),a),
                    lerp(__half2float(p[w]),__half2float(p[w+1]),a),b);
                float qq=z*Z0/fmaxf(1.1920929e-7f,1.f-z*m[11]);
                if(qq>0 && isfinite(qq)){upd=qq;if(pass)own[k]=qq;}
            }
            votes[k]=upd;
        }
        #define SORT(A,B) {float l=fminf(votes[A],votes[B]);votes[B]=fmaxf(votes[A],votes[B]);votes[A]=l;}
        SORT(0,1);SORT(3,4);SORT(0,3);SORT(1,4);SORT(1,2);SORT(2,3);SORT(1,2);
        #undef SORT
        q=votes[2];
    }
    // Candidate consensus and the reference ray are in the same camera coordinates.
    float den=0,wsum=0,sd=0,sd2=0,weighted[3]={},moment[3]={};
    float range=sqrtf(1.f+u*u+v*v);
    #pragma unroll
    for(int k=0;k<5;k++){
        const float *m=mat.s[k].m;
        float X=m[0]*u+m[1]*v+m[2]+m[3]*q;
        float Y=m[4]*u+m[5]*v+m[6]+m[7]*q;
        float Z=m[8]*u+m[9]*v+m[10]+m[11]*q;
        float xn=fx*X/Z,yn=fy*Y/Z;
        float dx[3]={0,0,0}; t[24+k]=0;
        if(Z>0 && fabsf(xn)<=1.f && fabsf(yn)<=1.f){
            float px=fminf(w-1.f,fmaxf(0.f,(1.f+xn)*.5f*w-.5f));
            float py=fminf(h-1.f,fmaxf(0.f,(1.f+yn)*.5f*h-.5f));
            int ix=min((int)px,w-2),iy=min((int)py,h-2);
            float a=px-ix,b=py-iy;
            const uchar4 *p=bank+((int)mat.s[k].id)*np+iy*w+ix;
            uchar4 A=p[0],B=p[1],C=p[w],D=p[w+1];
            dx[0]=interp(A.x,B.x,C.x,D.x,a,b)-x[0];
            dx[1]=interp(A.y,B.y,C.y,D.y,a,b)-x[1];
            dx[2]=interp(A.z,B.z,C.z,D.z,a,b)-x[2];
            float alpha=mat.s[k].weight;
            // Source-pixel shift if this neighbour's own depth replaced the consensus.
            float dq=own[k]-q, zo=Z+dq*m[11];
            float ex=.5f*w*(fx*(X+dq*m[3])/zo-xn);
            float ey=.5f*h*(fy*(Y+dq*m[7])/zo-yn);
            float a0=(own[k]>0.f && zo>0.f)?1.f/(1.f+ex*ex+ey*ey):0.f;
            t[24+k]=a0;
            float l=sqrtf(X*X+Y*Y+Z*Z);
            float gap=(l-range)/(l+range);
            float wt=alpha*a0;
            wsum+=wt;sd+=wt*gap;sd2+=wt*gap*gap;
            #pragma unroll
            for(int j=0;j<3;j++){weighted[j]+=wt*dx[j];moment[j]+=wt*gap*dx[j];}
            den+=alpha;
            #pragma unroll
            for(int j=0;j<3;j++)s[j]+=alpha*dx[j];
        }
        #pragma unroll
        for(int j=0;j<3;j++)t[9+3*k+j]=dx[j];
    }
    #pragma unroll
    for(int j=0;j<3;j++)t[3+j]=s[j]/fmaxf(den,1.1920929e-7f);
    #pragma unroll
    for(int j=0;j<3;j++){
        // Regularised intercept of colour against water-path mismatch. Subtract
        // mean_gap * cov(gap,colour) / E[gap^2]; falls back to a weighted mean.
        float mu=weighted[j]/fmaxf(1.1920929e-7f,wsum);
        t[29+j]=mu-(moment[j]-sd*mu)*(sd/fmaxf(sd2,1.e-12f))/fmaxf(wsum,1.1920929e-7f);
    }
    #pragma unroll
    for(int i=0;i<4;i++){
        union { uint4 vec; unsigned short vals[8]; } chunk;
        #pragma unroll
        for(int j=0;j<8;j++){
            int k=i*8+j;
            chunk.vals[j]=__half_as_ushort(__float2half_rn((t[k]-bias[k])*scale[k]));
        }
        ((uint4*)out)[4*idx+i]=chunk.vec;
    }
}
extern "C" int project(cudaStream_t stream,int w,int h,float fx,float fy,const float *image,const float *disp,
        const uchar4 *bank,const half *inv,const Table *params,const float *bias,const float *scale,half *out){
    gather_views<<<(w*h+127)/128,128,0,stream>>>(w,h,fx,fy,image,disp,bank,inv,*params,bias,scale,out);
    return (int)cudaGetLastError();
}
