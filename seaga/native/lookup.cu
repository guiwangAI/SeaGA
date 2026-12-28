// Gather only trained multiview surface coefficients, never source RGB. Low word: depth. High word: basis ID.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
struct Xform { float m[12]; float id; float weight; };
struct Table { Xform s[5]; };
#ifdef PHYSICAL_SLOT
#define CHART(k) int(mat.s[k].id)
#else
#define CHART(k) (k)
#endif
__device__ __forceinline__ float lerp(float a,float b,float t){return fmaf(t,b-a,a);}

__device__ __forceinline__ float rangeAt(unsigned t){return __half2float(__ushort_as_half((unsigned short)t));}
__device__ __forceinline__ float4 mix(float4 a,float4 b,float t){
    return make_float4(lerp(a.x,b.x,t),lerp(a.y,b.y,t),lerp(a.z,b.z,t),lerp(a.w,b.w,t));
}
__device__ __forceinline__ float4 sample(const float4 *b,float u,float v,int h,int w){
    float x=fminf(w-1.f,fmaxf(0.f,(u+1.f)*.5f*w-.5f));
    float y=fminf(h-1.f,fmaxf(0.f,(v+1.f)*.5f*h-.5f));
    int i=min(int(x),w-2),j=min(int(y),h-2);
    x-=i;y-=j;
    b+=j*w+i;
    return mix(mix(b[0],b[1],x),mix(b[w],b[w+1],x),y);
}
__global__ void gather_views(int w,int h,float fx,float fy,const float *image,const float *disp,
        const unsigned *samples,const float4 *patch,const float4 *dictionary,Table mat,const float *bias,const float *scale,half *out){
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
                const unsigned *p=samples+CHART(k)*np+iy*w+ix;
                float z=lerp(lerp(rangeAt(p[0]),rangeAt(p[1]),a),
                    lerp(rangeAt(p[w]),rangeAt(p[w+1]),a),b);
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
            const unsigned* p=samples+CHART(k)*np+iy*w+ix;
            float4 f=mix(mix(dictionary[p[0]>>16],dictionary[p[1]>>16],a),
                         mix(dictionary[p[w]>>16],dictionary[p[w+1]>>16],a),b);
            int mw=w/4,mh=h/4;
            float4 g=sample(patch+CHART(k)*mw*mh,xn,yn,mh,mw);
            dx[0]=g.x+f.x-x[0];
            dx[1]=g.y+f.y-x[1];
            dx[2]=g.z+f.z-x[2];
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
            #ifdef RELIABLE_CHARTS
            // Geometric mean of geometry-adjusted and unadjusted pose confidence.
            alpha*=sqrtf(1.f+a0);
            #endif
            #ifdef VISIBLE_CHARTS
            // Equal prior mass for the pose-only and depth-consistent evidence.
            alpha*=1.f+a0;
            #endif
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
        const unsigned *samples,const float4 *patch,const float4 *dictionary,const Table *params,const float *bias,const float *scale,half *out){
    gather_views<<<(w*h+127)/128,128,0,stream>>>(w,h,fx,fy,image,disp,samples,patch,dictionary,*params,bias,scale,out);
    return (int)cudaGetLastError();
}
