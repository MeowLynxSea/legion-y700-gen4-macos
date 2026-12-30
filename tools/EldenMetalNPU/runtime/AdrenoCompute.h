// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <mutex>
#include "AdrenoKernels.h"
#include "ComputeContract.h"

namespace elden::gpu {
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
struct Shape {
    uint32_t m,n,k,flags;
    float epsilon=0;
    uint32_t first=0,count=0;
};

// One device, two storage types. Never compile in the command submission
// loop after warm-up. A failed pipeline leaves the original graph usable.
class Pipelines {
    id<MTLLibrary> libs[2]{};
    NSMutableDictionary<NSString *,id<MTLComputePipelineState>> *pipes=[NSMutableDictionary new];
    std::mutex lock;
public:
    id<MTLDevice> metal;
    explicit Pipelines(id<MTLDevice> device):metal(device) {}
    Pipeline pipeline(NSString *name,bool fp16) {
        std::lock_guard guard(lock);
        NSString *key=fp16 ? [@"half_" stringByAppendingString:name] : name;
        if (pipes[key]) return pipes[key];
        NSError *err=nil;
        auto &lib=libs[fp16];
        if (!lib) {
            auto opts=[MTLCompileOptions new];
            opts.mathMode=MTLMathModeSafe;
            NSString *type=fp16 ? @"#define REAL half\n" : @"#define REAL float\n";
            lib=[metal newLibraryWithSource:[type stringByAppendingString:kernels] options:opts error:&err];
        }
        auto fn=[lib newFunctionWithName:name];
        Pipeline p=fn ? [metal newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (p) pipes[key]=p;
        else fprintf(stderr,"ADRENO pipeline=%s failure=%s\n",key.UTF8String,err.localizedDescription.UTF8String);
        return p;
    }
};

struct Device : Pipelines {
    Device():Pipelines(MTLCreateSystemDefaultDevice()) {}
    id<MTLCommandQueue> queue=[metal newCommandQueue];
};

static inline NSUInteger roundUp(NSUInteger n,NSUInteger block) {return (n+block-1)/block;}
// The system encoder and standalone qualification executor must agree on
// every tile, tail and intermediate size. Backend owns storage and ordering.
template<class Backend,class Resource>
struct Operations {
    using Buffer=Resource;
    Buffer allocate(NSUInteger n,MTLResourceOptions mode) {
        return static_cast<Backend *>(this)->allocate(n,mode);
    }
    bool encode(NSString *name,bool fp16,Shape p,MTLSize grid,NSUInteger threads,
                std::initializer_list<Buffer> args) {
        return static_cast<Backend *>(this)->encode(name,fp16,p,grid,threads,args);
    }
    bool run(native::Op op,bool fp16,const native::Plan &d,Buffer a,Buffer b,Buffer c,Buffer y) {
        using native::Op;
        if (op==Op::Spatial) return winograd(fp16,{d.z,d.x,d.k,d.y},1,a,b,c,y);
        if (op==Op::NN || op==Op::NT) {
            return product(fp16,{d.y,d.x,d.k,unsigned(op==Op::NT),0,d.bias},a,b,y,d.z,c);
        }
        if (op==Op::Layer || op==Op::Softmax || op==Op::RMS) {
            unsigned flags=(b ? 1u : 0u) | (c ? 2u : 0u) | (op==Op::RMS ? 4u : 0u);
            Shape shape{d.strided ? d.y : d.x,d.strided ? d.x : 1,d.k,flags,d.epsilon};
            return reduce(fp16,op==Op::Softmax,shape,a,b,c,y);
        }
        if (op<Op::Sum || op>Op::Gemv || !a || !y || y==a || y==b) return false;
        size_t unit=fp16 ? 2 : 4;
        if (!d.x || !d.k || a.length/unit/d.x<d.k || y.length/unit<d.x ||
            (op==Op::Dot && b.length/unit/d.x<d.k) || (op==Op::Gemv && b.length/unit<d.k)) return false;
        unsigned flags=unsigned(op)-unsigned(Op::Sum);
        return encode(@"foldRows",fp16,{d.x,1,d.k,flags},MTLSizeMake(d.x,1,1),32,{a,b ? b : a,y});
    }
    bool product(bool fp16,Shape p,Buffer a,Buffer b,Buffer y,unsigned batches=1,Buffer bias={}) {
        if (!p.m || !p.n || !p.k || !a || !b || !y || y==a || y==b || !batches) return false;
        size_t unit=fp16 ? 2 : 4;
        if (p.first && (!bias || bias==y || p.first>2 || bias.length/unit<(p.first==1 ? p.m : p.n))) return false;
        if (a.length/unit/batches/p.m<p.k || b.length/unit/batches/p.k<p.n ||
            y.length/unit/batches/p.m<p.n) return false;
        bool aligned=!(p.m%32 || p.n%32 || p.k%8);
        if (aligned && !(p.m%64 || p.n%64) &&
            encode(p.first ? @"wideProjection" : @"wideProduct",fp16,p,
                   MTLSizeMake(p.n/64,p.m/64,batches),256,{a,b,y,bias ? bias : a})) return true;
        NSString *name=aligned ? (p.first ? @"alignedProjection" : @"alignedProduct") :
                                 (p.first ? @"projection" : @"product");
        return encode(name,fp16,p,
            MTLSizeMake(roundUp(p.n,32),roundUp(p.m,32),batches),64,{a,b,y,bias ? bias : a});
    }
    bool reduce(bool fp16,bool soft,Shape p,Buffer x,Buffer g,Buffer b,Buffer y) {
        if (!p.m || !p.n || !p.k || !x || !y || y==x || y==g || y==b) return false;
        size_t unit=fp16 ? 2 : 4;
        if (x.length/unit/p.m/p.n<p.k || y.length/unit/p.m/p.n<p.k ||
            ((p.flags&1) && g.length/unit<p.k) || ((p.flags&2) && b.length/unit<p.k)) return false;
        if (p.k>4096 && p.n==1 && !p.flags) {
            p.first=512;
            p.count=uint32_t(roundUp(p.k,p.first));
            if (p.count>65535 || p.m>65535) return false;
            p.flags=soft;
            auto stats=allocate(8ull*p.m*p.count,MTLResourceStorageModePrivate);
            auto rows=allocate(8ull*p.m,MTLResourceStorageModePrivate);
            auto grid=MTLSizeMake(p.count,p.m,1);
            return stats && rows && encode(@"partials",fp16,p,grid,32,{x,stats}) &&
                   encode(@"mergeRows",fp16,p,MTLSizeMake(p.m,1,1),32,{stats,rows}) &&
                   encode(@"applyRows",fp16,p,grid,64,{x,rows,y});
        }
        return encode(soft ? @"softmax" : @"normalize",fp16,p,
            MTLSizeMake(roundUp(p.n,p.n>=8 ? 8 : 1),p.m,1),32,{x,g ? g : x,b ? b : x,y});
    }
    // Scratch depends on the band size, not image area. Separate tracked
    // encoders order all consumers before the next band reuses storage.
    bool winograd(bool fp16,Shape p,unsigned batch,Buffer x,Buffer w,Buffer b,Buffer y,
                  size_t workspace=64u<<20) {
        if (!p.m || !p.n || !p.k || !p.flags || !batch || !y || y==x || y==w || y==b) return false;
        size_t unit=fp16 ? 2 : 4;
        if (x.length/unit/batch/p.n/p.flags<p.k || y.length/unit/batch/p.n/p.flags<p.m ||
            w.length/unit/9/p.k<p.m || b.length/unit<p.m) return false;
        const size_t planes=size_t(p.m)*p.k;
        const size_t tiles=roundUp(p.n,2)*roundUp(p.flags,2)*batch;
        if (!planes || planes>(128u<<20)/64 || !tiles || tiles>UINT32_MAX) return false;
        const size_t limit=std::min<size_t>(8192,workspace/(64*(p.m+p.k)));
        const size_t band=std::min(tiles,limit>=64 ? limit/64*64 : limit);
        if (!band || roundUp(tiles,band)>512) return false;
        auto u=allocate(64*planes,MTLResourceStorageModePrivate);
        auto v=allocate(64*band*p.k,MTLResourceStorageModePrivate);
        auto z=allocate(64*band*p.m,MTLResourceStorageModePrivate);
        if (!u || !v || !z || !encode(@"filters",fp16,p,MTLSizeMake(roundUp(planes,64),1,1),64,{w,u})) return false;
        for (size_t pos=0;pos<tiles;pos+=band) {
            p.first=uint32_t(pos);
            p.count=uint32_t(std::min(tiles-pos,band));
            const auto groups=roundUp(p.count,64);
            if (!encode(@"transform",fp16,p,MTLSizeMake(groups,p.k,1),64,{x,v}) ||
                !product(false,{p.m,p.count,p.k,0},u,v,z,16) ||
                !encode(@"inverse",fp16,p,MTLSizeMake(groups,p.m,1),64,{z,b,y})) return false;
        }
        return true;
    }
};

struct Batch : Operations<Batch,Buffer> {
    Device &device;
    id<MTLCommandBuffer> cmd;
    NSUInteger remaining;
    explicit Batch(Device &d,NSUInteger budget):device(d),cmd([d.queue commandBuffer]),remaining(budget) {}
    Buffer allocate(NSUInteger bytes,MTLResourceOptions mode=MTLResourceStorageModeShared) {
        if (!bytes || bytes>remaining || bytes>device.metal.maxBufferLength) return nil;
        remaining-=bytes;
        return [device.metal newBufferWithLength:bytes options:mode];
    }
    bool encode(NSString *name,bool fp16,Shape p,MTLSize grid,NSUInteger threads,
                std::initializer_list<Buffer> buffers) {
        if (!cmd || !grid.width || !grid.height || !grid.depth ||
            std::max({grid.width,grid.height,grid.depth})>65535) return false;
        auto pipe=device.pipeline(name,fp16);
        if (!pipe || threads>pipe.maxTotalThreadsPerThreadgroup ||
            pipe.staticThreadgroupMemoryLength>device.metal.maxThreadgroupMemoryLength ||
            (threads==32 && pipe.threadExecutionWidth<32)) return false;
        for (auto b:buffers) if (!b) return false;
        auto e=[cmd computeCommandEncoder];
        if (!e) return false;
        [e setComputePipelineState:pipe];
        [e setBytes:&p length:sizeof p atIndex:0];
        NSUInteger slot=1;
        for (auto b:buffers) [e setBuffer:b offset:0 atIndex:slot++];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [e endEncoding];
        return true;
    }
    bool finish() {
        if (!cmd) return false;
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status==MTLCommandBufferStatusCompleted;
    }
};
} // namespace elden::gpu
