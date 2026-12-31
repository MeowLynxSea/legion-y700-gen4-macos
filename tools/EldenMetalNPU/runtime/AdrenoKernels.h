// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// One source for the stage executor and the numerical qualification probe.
// Storage precision is specialized at library creation. All accumulators,
// including the 16 or 36 planes of the Winograd product, are float.
namespace elden::gpu {
static NSString *const kernels=@R"metal(
#include <metal_stdlib>
using namespace metal;
struct Shape { uint m,n,k,flags; float epsilon; uint first,count,pitch; };

// One logical wave per group. With strided channels, eight neighbouring
// positions share a wave and adjacent lanes read adjacent elements. The
// butterfly never crosses a position. No private arrays or TG barriers.
inline float fold(float v,uint width,uint step,bool maximum) {
    for (uint mask=width/2;mask>=step;mask>>=1) {
        float other=simd_shuffle_xor(v,ushort(mask));
        v=maximum ? max(v,other) : v+other;
    }
    return v;
}
template<bool soft>
inline void reduceRow(constant Shape &p,device const REAL *x,device const REAL *scale,
                      device const REAL *bias,device REAL *y,uint2 block,uint lane,uint width) {
    uint step=p.n>=8 ? 8 : 1;
    uint col=block.x*step+lane%step;
    uint base=block.y*p.k*p.n+col;
    uint start=lane/step, stride=width/step;
    bool active=col<p.n;
    float v=soft ? -INFINITY : 0.0f;
    if (active && (soft || !(p.flags&4))) for (uint i=start;i<p.k;i+=stride) {
        float a=float(x[base+i*p.n]);
        v=soft ? max(v,a) : v+a;
    }
    float center=fold(v,width,step,soft);
    if (!soft) center/=float(p.k);
    float sum=0;
    if (active) for (uint i=start;i<p.k;i+=stride) {
        float d=float(x[base+i*p.n])-center;
        sum+=soft ? exp(d) : d*d;
    }
    sum=fold(sum,width,step,false);
    float factor=soft ? 1.0f/sum : rsqrt(sum/float(p.k)+p.epsilon);
    if (active) for (uint i=start;i<p.k;i+=stride) {
        uint pos=base+i*p.n;
        float d=float(x[pos])-center;
        float out=(soft ? exp(d) : d)*factor;
        if (!soft && (p.flags&1)) out*=float(scale[i]);
        if (!soft && (p.flags&2)) out+=float(bias[i]);
        y[pos]=REAL(out);
    }
}
#define ROW(NAME,SOFT) \
kernel void NAME(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]], \
                 device const REAL *g [[buffer(2)]],device const REAL *b [[buffer(3)]], \
                 device REAL *y [[buffer(4)]],uint2 block [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
    reduceRow<SOFT>(p,x,g,b,y,block,lane,32); \
}
ROW(normalize,false)
ROW(softmax,true)

// Flags select sum, mean, maximum, row-wise dot and matrix-vector.
kernel void foldRows(constant Shape &p [[buffer(0)]],device const REAL *a [[buffer(1)]],
                     device const REAL *b [[buffer(2)]],device REAL *out [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    bool maximum=p.flags==2;
    float sum=maximum ? -INFINITY : 0;
    uint base=row*p.k;
    for (uint i=lane;i<p.k;i+=32) {
        float x=float(a[base+i]);
        if (p.flags>=3) x*=float(b[p.flags==3 ? base+i : i]);
        sum=maximum ? max(sum,x) : sum+x;
    }
    sum=fold(sum,32,1,maximum);
    if (!lane) out[row]=REAL(p.flags==1 ? sum/float(p.k) : sum);
}

// Large non-contiguous reductions have very few independent rows. Split
// the reduction axis into stripes, keeping adjacent columns in adjacent
// lanes. Each lane reads its 16 values once and emits FP32 statistics.
kernel void columnPartials(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                           device float2 *stats [[buffer(2)]],uint3 id [[thread_position_in_grid]]) {
    if (id.x>=p.n) return;
    x+=(id.z*p.k+id.y*16)*p.n+id.x;
    float v[16];
    float center=p.first ? -INFINITY : 0.0f;
    #pragma clang loop unroll(full)
    for (uint j=0;j<16;j++) {
        v[j]=float(x[j*p.n]);
        center=p.first ? max(center,v[j]) : center+v[j];
    }
    if (!p.first) center*=1.0f/16;
    float sum=0;
    #pragma clang loop unroll(full)
    for (uint j=0;j<16;j++) {
        float d=v[j]-center;
        sum+=p.first ? exp(d) : d*d;
    }
    stats[(id.z*p.count+id.y)*p.n+id.x]=float2(center,sum);
}
kernel void columnMerge(constant Shape &p [[buffer(0)]],device const float2 *stats [[buffer(1)]],
                        device float2 *rows [[buffer(2)]],uint2 id [[thread_position_in_grid]]) {
    if (id.x>=p.n) return;
    stats+=id.y*p.count*p.n+id.x;
    float center=p.first ? -INFINITY : 0.0f;
    for (uint j=0;j<p.count;j++) {
        float v=stats[j*p.n].x;
        center=p.first ? max(center,v) : center+v;
    }
    if (!p.first) center/=float(p.count);
    float sum=0;
    for (uint j=0;j<p.count;j++) {
        float2 v=stats[j*p.n];
        float d=v.x-center;
        sum+=p.first ? v.y*exp(d) : v.y+16*d*d;
    }
    rows[id.y*p.n+id.x]=float2(center,p.first ? 1.0f/sum : rsqrt(sum/float(p.k)+p.epsilon));
}
kernel void columnApply(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                        device const float2 *rows [[buffer(2)]],device REAL *y [[buffer(3)]],
                        device const REAL *scale [[buffer(4)]],device const REAL *bias [[buffer(5)]],
                        uint3 id [[thread_position_in_grid]]) {
    if (id.x>=p.n) return;
    float2 v=rows[id.z*p.n+id.x];
    uint base=(id.z*p.k+id.y*4)*p.n+id.x;
    #pragma clang loop unroll(full)
    for (uint j=0;j<4;j++) {
        uint i=base+j*p.n;
        float d=float(x[i])-v.x;
        float value=(p.first ? exp(d) : d)*v.y;
        if (p.flags&1) value*=float(scale[id.y*4+j]);
        if (p.flags&2) value+=float(bias[id.y*4+j]);
        y[i]=REAL(value);
    }
}

// For a very long contiguous row, one wave would serialize the entire
// image. Split the row, merge only float2 statistics, then fan out again.
// Each partial is (mean, centered squared sum) or (max, shifted exp sum).
kernel void partials(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                     device float2 *stats [[buffer(2)]],uint2 block [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    uint lo=block.x*p.first,hi=min(lo+p.first,p.k);
    x+=p.k*block.y;
    float v=p.flags ? -INFINITY : 0;
    for (uint i=lo+lane;i<hi;i+=32) v=p.flags ? max(v,float(x[i])) : v+float(x[i]);
    v=fold(v,32,1,p.flags);
    if (!p.flags) v/=float(hi-lo);
    float sum=0;
    for (uint i=lo+lane;i<hi;i+=32) {
        float d=float(x[i])-v;
        sum+=p.flags ? exp(d) : d*d;
    }
    sum=fold(sum,32,1,false);
    if (!lane) stats[block.y*p.count+block.x]=float2(v,sum);
}
kernel void mergeRows(constant Shape &p [[buffer(0)]],device const float2 *stats [[buffer(1)]],
                      device float2 *rows [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    stats+=row*p.count;
    float v=p.flags ? -INFINITY : 0;
    for (uint i=lane;i<p.count;i+=32) {
        float n=float(min(p.first,p.k-i*p.first));
        v=p.flags ? max(v,stats[i].x) : v+n*stats[i].x;
    }
    v=fold(v,32,1,p.flags);
    if (!p.flags) v/=float(p.k);
    float sum=0;
    for (uint i=lane;i<p.count;i+=32) {
        float n=float(min(p.first,p.k-i*p.first)),d=stats[i].x-v;
        sum+=p.flags ? stats[i].y*exp(d) : stats[i].y+n*d*d;
    }
    sum=fold(sum,32,1,false);
    if (!lane) rows[row]=float2(v,p.flags ? 1.0f/sum : rsqrt(sum/float(p.k)+p.epsilon));
}
kernel void applyRows(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                      device const float2 *rows [[buffer(2)]],device REAL *y [[buffer(3)]],
                      uint2 block [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    float2 v=rows[block.y];
    uint lo=block.x*p.first,hi=min(lo+p.first,p.k);
    for (uint i=lo+lane;i<hi;i+=64) {
        uint j=block.y*p.k+i;
        float d=float(x[j])-v.x;
        y[j]=REAL((p.flags ? exp(d) : d)*v.y);
    }
}

#ifdef COMPENSATE_HALF
// A half product is exact in float. TwoSum recovers the low part lost
// at each addition. Do not feed that correction back into the high part:
// the latter must still propagate a lone infinity as infinity.
inline void accumulateProduct(float x,float4 y,thread float4 &hi,thread float4 &lo) {
    float4 term=x*y, sum=hi+term;
    float4 v=sum-hi;
    lo+=(hi-(sum-v))+(term-v);
    hi=sum;
}
inline float4 corrected(float4 hi,float4 lo) {
    // Avoid a double rounding at a half midpoint. If the float sum is
    // inexact and even, take the adjacent odd float toward the residual.
    float4 sum=hi+lo, v=sum-hi;
    float4 err=(hi-(sum-v))+(lo-v);
    uint4 bits=as_type<uint4>(sum);
    uint4 delta=select(uint4(-1),uint4(1),(sum<0)==(err<0));
    uint4 odd=select(bits,bits+delta,((bits&1u)==0u)&(err!=0));
    return select(hi,as_type<float4>(odd),isfinite(hi));
}
#endif

// Each lane owns 4x4 results. A full 64x64 tile doubles reuse per
// K-slab over 32x32 with the same register block per lane.
// K-major scratch on B lets both NN and NT use the same inner loop.
template<bool full,uint tile,bool biased>
inline void multiply(constant Shape &p,device const REAL *a,device const REAL *b,
                     device REAL *out,device const REAL *bias,uint3 block,uint t,
                     threadgroup REAL *left,threadgroup REAL *right) {
    typedef vec<REAL,4> V4;
    constexpr uint step=tile/4,pack=128/tile;
    typedef vec<REAL,pack> Load;
    uint r=block.y*tile,c=block.x*tile,row=t/step,col=(t%step)*4;
    const bool tn=full && p.flags==2;
    a+=block.z*p.pitch*(tn ? p.k : p.m);
    b+=block.z*(tn ? p.k : p.pitch)*p.n;
    out+=block.z*p.m*p.n;
    float4 s0=0,s1=0,s2=0,s3=0;
#ifdef COMPENSATE_HALF
    float4 e0=0,e1=0,e2=0,e3=0;
#endif
    for (uint base=0;base<p.k;base+=8) {
        if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            // Exactly one contiguous vector per thread per operand.
            uint i=t*pack,line=i/8,d=base+i%8;
            if (tn) {
                Load av=*((device const Load *)(a+(base+i/tile)*p.pitch+r+i%tile));
                for (uint j=0;j<pack;j++) left[((i%tile)+j)*8+i/tile]=av[j];
            } else {
                *((threadgroup Load *)(left+i))=*((device const Load *)(a+(r+line)*p.pitch+d));
            }
            if (p.flags==1) {
                Load bv=*((device const Load *)(b+(c+line)*p.pitch+d));
                for (uint j=0;j<pack;j++) right[((i%8)+j)*tile+line]=bv[j];
            } else {
                *((threadgroup Load *)(right+i))=*((device const Load *)(b+(base+i/tile)*p.n+c+i%tile));
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint j=0;j<pack;j++) {
                uint i=t+step*step*j, line=i/8, d=base+i%8;
                left[i]=(r+line<p.m && d<p.k) ? a[(r+line)*p.pitch+d] : REAL(0);
                if (p.flags) {
                    right[(i%8)*tile+line]=(c+line<p.n && d<p.k) ? b[(c+line)*p.pitch+d] : REAL(0);
                } else {
                    uint k=base+i/tile,n=c+i%tile;
                    right[i]=(n<p.n && k<p.k) ? b[k*p.n+n] : REAL(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll_count(2)
        for (uint k=0;k<8;k++) {
            uint i=k*tile+col;
            float4 v=float4(right[i],right[i+1],right[i+2],right[i+3]);
#ifdef COMPENSATE_HALF
            accumulateProduct(float(left[row*8+k]),v,s0,e0);
            accumulateProduct(float(left[(row+step)*8+k]),v,s1,e1);
            accumulateProduct(float(left[(row+2*step)*8+k]),v,s2,e2);
            accumulateProduct(float(left[(row+3*step)*8+k]),v,s3,e3);
#else
            s0=fma(float(left[row*8+k]),v,s0);
            s1=fma(float(left[(row+1*step)*8+k]),v,s1);
            s2=fma(float(left[(row+2*step)*8+k]),v,s2);
            s3=fma(float(left[(row+3*step)*8+k]),v,s3);
#endif
        }
    }
#ifdef COMPENSATE_HALF
    s0=corrected(s0,e0); s1=corrected(s1,e1);
    s2=corrected(s2,e2); s3=corrected(s3,e3);
#endif
    if (biased && p.first==1) {
        uint y=r+row;
        if (y<p.m) s0+=float(bias[y]);
        if (y+step<p.m) s1+=float(bias[y+step]);
        if (y+2*step<p.m) s2+=float(bias[y+2*step]);
        if (y+3*step<p.m) s3+=float(bias[y+3*step]);
    } else if (biased && p.first==2) {
        float4 offset=0;
        for (uint j=0;j<4;j++) if (c+col+j<p.n) offset[j]=float(bias[c+col+j]);
        s0+=offset; s1+=offset; s2+=offset; s3+=offset;
    }
    if (full) {
        device REAL *v=out+(r+row)*p.n+c+col;
        *((device V4 *)v)=V4(s0);
        *((device V4 *)(v+1*step*p.n))=V4(s1);
        *((device V4 *)(v+2*step*p.n))=V4(s2);
        *((device V4 *)(v+3*step*p.n))=V4(s3);
        return;
    }
    #pragma clang loop unroll(full)
    for (uint j=0;j<4;j++) if (c+col+j<p.n) {
        uint y=r+row, x=c+col+j;
        if (y<p.m) out[y*p.n+x]=REAL(s0[j]);
        if (y+1*step<p.m) out[(y+1*step)*p.n+x]=REAL(s1[j]);
        if (y+2*step<p.m) out[(y+2*step)*p.n+x]=REAL(s2[j]);
        if (y+3*step<p.m) out[(y+3*step)*p.n+x]=REAL(s3[j]);
    }
}

#define GEMM(NAME,FULL,TILE,BIASED) \
kernel void NAME(constant Shape &p [[buffer(0)]],device const REAL *a [[buffer(1)]], \
                 device const REAL *b [[buffer(2)]],device REAL *out [[buffer(3)]], \
                 device const REAL *bias [[buffer(4)]],uint3 block [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) { \
    alignas(16) threadgroup REAL left[8*TILE],right[8*TILE]; \
    multiply<FULL,TILE,BIASED>(p,a,b,out,bias,block,t,left,right); \
}
// Specialize the epilogue so ordinary products pay no bias loads or branches.
GEMM(product,false,32,false)
GEMM(alignedProduct,true,32,false)
GEMM(wideProduct,true,64,false)
GEMM(projection,false,32,true)
GEMM(alignedProjection,true,32,true)
GEMM(wideProjection,true,64,true)

// F(2x2,3x3) with NCHW input and OIHW filters. One work item per
// (channel,tile). Planes have packed strides even in the last band.
// Shape m,n,k,flags = output channels, width, input channels, height.
inline float4 filterTile(float a,float b,float c) {
    return float4(a,(a+b+c)*0.5f,(a-b+c)*0.5f,c);
}
inline float4 inputTile(float4 x) { return float4(x.x-x.z,x.y+x.z,x.z-x.y,x.y-x.w); }
inline float2 resultTile(float4 x) { return float2(x.x+x.y+x.z,x.y-x.z-x.w); }
kernel void filters(constant Shape &p [[buffer(0)]],device const REAL *w [[buffer(1)]],
                    device float *u [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint pitch=p.m*p.k;
    if (i>=pitch) return;
    w+=9*i;
    float4 a=filterTile(w[0],w[1],w[2]),b=filterTile(w[3],w[4],w[5]),c=filterTile(w[6],w[7],w[8]);
    for (uint j=0;j<4;j++) {
        float4 v=filterTile(a[j],b[j],c[j]);
        for (uint l=0;l<4;l++) u[(4*l+j)*pitch+i]=v[l];
    }
}
inline uint3 tile(constant Shape &p,uint i) {
    uint tw=(p.n+1)/2,th=(p.flags+1)/2;
    return uint3(2*(i%tw),2*((i/tw)%th),i/(tw*th));
}
kernel void transform(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                      device float *v [[buffer(2)]],uint2 id [[thread_position_in_grid]]) {
    if (id.x>=p.count) return;
    uint3 pos=tile(p,p.first+id.x);
    x+=(pos.z*p.k+id.y)*p.n*p.flags;
    float4 rows[4];
    #pragma clang loop unroll(full)
    for (uint y=0;y<4;y++) {
        float4 d=0;
        uint r=pos.y+y-1;
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;j++) {
            uint c=pos.x+j-1;
            if (c<p.n && r<p.flags) d[j]=float(x[r*p.n+c]);
        }
        rows[y]=inputTile(d);
    }
    #pragma clang loop unroll(full)
    for (uint j=0;j<4;j++) {
        float4 d=inputTile(float4(rows[0][j],rows[1][j],rows[2][j],rows[3][j]));
        for (uint y=0;y<4;y++) v[((4*y+j)*p.k+id.y)*p.count+id.x]=d[y];
    }
}
kernel void inverse(constant Shape &p [[buffer(0)]],device const float *z [[buffer(1)]],
                    device const REAL *bias [[buffer(2)]],device REAL *out [[buffer(3)]],
                    uint2 id [[thread_position_in_grid]]) {
    if (id.x>=p.count) return;
    uint3 pos=tile(p,p.first+id.x);
    out+=(pos.z*p.m+id.y)*p.n*p.flags;
    float2 rows[4];
    #pragma clang loop unroll(full)
    for (uint y=0;y<4;y++) {
        float4 v;
        for (uint j=0;j<4;j++) v[j]=z[((4*y+j)*p.m+id.y)*p.count+id.x];
        rows[y]=resultTile(v);
    }
    float b=bias[id.y];
    #pragma clang loop unroll(full)
    for (uint j=0;j<2;j++) if (pos.x+j<p.n) {
        float2 v=resultTile(float4(rows[0][j],rows[1][j],rows[2][j],rows[3][j]))+b;
        out[pos.y*p.n+pos.x+j]=REAL(v.x);
        if (pos.y+1<p.flags) out[(pos.y+1)*p.n+pos.x+j]=REAL(v.y);
    }
}

// F(4x4,3x3), Lavin & Gray, CVPR 2016. All intermediate
// transforms and all 36 products use FP32. Only complete output tiles.
struct Six {float a,b,c,d,e,f;};
inline Six filter4(float a,float b,float c) {
    float u=a+c,v=a+4*c;
    return {a*.25f,-(u+b)/6,(b-u)/6,(v+2*b)/24,(v-2*b)/24,c};
}
inline Six input4(float a,float b,float c,float d,float e,float f) {
    float u=e-4*c,v=d-4*b,w=e-c,t=2*(d-b);
    return {4*a-5*c+e,u+v,u-v,w+t,w-t,4*b-5*d+f};
}
inline float4 result4(float a,float b,float c,float d,float e,float f) {
    float u=b+c,v=b-c,w=d+e,t=d-e;
    return float4(a+u+w,v+2*t,u+4*w,v+8*t+f);
}
inline void writeSix(device float *v,uint pitch,Six s) {
    v[0]=s.a; v[pitch]=s.b; v[2*pitch]=s.c;
    v[3*pitch]=s.d; v[4*pitch]=s.e; v[5*pitch]=s.f;
}
kernel void filters4(constant Shape &p [[buffer(0)]],device const REAL *w [[buffer(1)]],
                     device float *u [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint pitch=p.m*p.k;
    if (i>=pitch) return;
    w+=9*i;
    Six a=filter4(w[0],w[1],w[2]),b=filter4(w[3],w[4],w[5]),c=filter4(w[6],w[7],w[8]);
    u+=i;
    writeSix(u,6*pitch,filter4(a.a,b.a,c.a));
    writeSix(u+pitch,6*pitch,filter4(a.b,b.b,c.b));
    writeSix(u+2*pitch,6*pitch,filter4(a.c,b.c,c.c));
    writeSix(u+3*pitch,6*pitch,filter4(a.d,b.d,c.d));
    writeSix(u+4*pitch,6*pitch,filter4(a.e,b.e,c.e));
    writeSix(u+5*pitch,6*pitch,filter4(a.f,b.f,c.f));
}
inline uint3 tile4(constant Shape &p,uint i) {
    uint tw=p.n/4,th=p.flags/4;
    return uint3(4*(i%tw),4*((i/tw)%th),i/(tw*th));
}
kernel void transform4(constant Shape &p [[buffer(0)]],device const REAL *x [[buffer(1)]],
                       device float *v [[buffer(2)]],uint2 id [[thread_position_in_grid]]) {
    if (id.x>=p.count) return;
    uint3 pos=tile4(p,p.first+id.x);
    x+=(pos.z*p.k+id.y)*p.n*p.flags;
    Six s[6];
    #pragma clang loop unroll(full)
    for (uint i=0;i<6;i++) {
        uint r=pos.y+i-1;
        float a=0,f=0;
        float4 mid=0;
        if (r<p.flags) {
            device const REAL *row=x+r*p.n+pos.x;
            if (pos.x) a=float(row[-1]);
            mid=float4(row[0],row[1],row[2],row[3]);
            if (pos.x+4<p.n) f=float(row[4]);
        }
        s[i]=input4(a,mid.x,mid.y,mid.z,mid.w,f);
    }
    uint pitch=p.k*p.count;
    v+=id.y*p.count+id.x;
    #define COLUMN(J,F) writeSix(v+J*pitch,6*pitch,input4(s[0].F,s[1].F,s[2].F,s[3].F,s[4].F,s[5].F))
    COLUMN(0,a); COLUMN(1,b); COLUMN(2,c); COLUMN(3,d); COLUMN(4,e); COLUMN(5,f);
    #undef COLUMN
}
kernel void inverse4(constant Shape &p [[buffer(0)]],device const float *z [[buffer(1)]],
                     device const REAL *bias [[buffer(2)]],device REAL *out [[buffer(3)]],
                     uint2 id [[thread_position_in_grid]]) {
    if (id.x>=p.count) return;
    uint3 pos=tile4(p,p.first+id.x);
    out+=((pos.z*p.m+id.y)*p.flags+pos.y)*p.n+pos.x;
    uint pitch=p.m*p.count;
    z+=id.y*p.count+id.x;
    float4 rows[6];
    #pragma clang loop unroll(full)
    for (uint y=0;y<6;y++) {
        device const float *r=z+6*y*pitch;
        rows[y]=result4(r[0],r[pitch],r[2*pitch],r[3*pitch],r[4*pitch],r[5*pitch]);
    }
    float4 u=rows[1]+rows[2],v=rows[1]-rows[2],w=rows[3]+rows[4],t=rows[3]-rows[4];
    float b=bias[id.y];
    float4 top=rows[0]+u+w+b,upper=v+2*t+b,lower=u+4*w+b,bottom=v+8*t+rows[5]+b;
    // Application views are only guaranteed scalar alignment.
    #pragma clang loop unroll(full)
    for (uint j=0;j<4;j++) {
        out[j]=REAL(top[j]); out[p.n+j]=REAL(upper[j]);
        out[2*p.n+j]=REAL(lower[j]); out[3*p.n+j]=REAL(bottom[j]);
    }
}
)metal";
}
