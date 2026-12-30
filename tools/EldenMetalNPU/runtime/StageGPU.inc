// SPDX-License-Identifier: BSD-2-Clause-Patent
// Optional execution of verified, immutable stage packages. Output memory
// always belongs to this submission. No application buffer is overwritten.
#include "AdrenoCompute.h"
#include <cmath>
#include <unistd.h>

namespace elden::gpu {
using Dims=NSArray<NSNumber *> *;
static size_t volume(Dims shape) {
    if (![shape isKindOfClass:NSArray.class] || !shape.count || shape.count>5) return 0;
    size_t n=1;
    for (NSNumber *d in shape) {
        if (![d isKindOfClass:NSNumber.class] || d.longLongValue<=0 ||
            d.doubleValue!=d.unsignedLongLongValue || d.unsignedLongLongValue>(1u<<28)/n) return 0;
        n*=d.unsignedLongLongValue;
    }
    return n;
}
static Dims packed(Dims shape) {
    NSMutableArray *strides=[NSMutableArray array];
    size_t n=1;
    for (NSNumber *d in shape.reverseObjectEnumerator) {
        [strides insertObject:@(n) atIndex:0];
        n*=d.unsignedIntegerValue;
    }
    return strides;
}
static bool supported(MLMultiArrayConstraint *t) {
    return (t.dataType==MLMultiArrayDataTypeFloat16 || t.dataType==MLMultiArrayDataTypeFloat32) && volume(t.shape);
}

struct Prediction {
    Batch batch;
    MLModelDescription *model;
    id<MLFeatureProvider> args;
    NSDictionary *blobs;
    NSData *mapping;
    NSMutableDictionary *outputs=[NSMutableDictionary dictionary];
    NSMutableDictionary<NSString *,id<MTLBuffer>> *inputs=[NSMutableDictionary dictionary];
    size_t copied=0;

    Buffer read(NSString *key,Dims shape,MLMultiArrayDataType type) {
        if (![key isKindOfClass:NSString.class] || !volume(shape)) return nil;
        const size_t unit=type==MLMultiArrayDataTypeFloat16 ? 2 : 4;
        const size_t bytes=volume(shape)*unit;
        auto dev=batch.device.metal;
        NSArray *blob=blobs[key];
        MLMultiArray *owner=nil;
        const void *ptr=nullptr;
        if (blob) {
            if (![blob isKindOfClass:NSArray.class] || blob.count!=3 || ![blob[1] isEqual:shape] ||
                ![blob[0] isEqual:@(unit/2)] || ![blob[2] isKindOfClass:NSNumber.class] ||
                model.inputDescriptionsByName[key]) return nil;
            size_t offset=[blob[2] unsignedIntegerValue];
            if (offset%64 || offset>mapping.length || mapping.length-offset<64 ||
                bytes>mapping.length-offset-64) return nil;
            ptr=static_cast<const uint8_t *>(mapping.bytes)+offset;
            struct {uint32_t magic,kind;uint64_t bytes,start;} h{};
            memcpy(&h,ptr,sizeof h);
            if (h.magic!=0xDEADBEEF || h.kind!=unit/2 || h.bytes!=bytes || h.start!=offset+64) return nil;
            ptr=static_cast<const uint8_t *>(ptr)+64;
        } else {
            auto spec=model.inputDescriptionsByName[key].multiArrayConstraint;
            owner=[args featureValueForName:key].multiArrayValue;
            if (spec.dataType!=type || ![spec.shape isEqual:shape] || owner.dataType!=type ||
                ![owner.shape isEqual:shape] || ![owner.strides isEqual:packed(shape)] ||
                size_t(owner.count)!=volume(shape)) return nil;
            ptr=owner.dataPointer;
        }
        if (!ptr || bytes>dev.maxBufferLength) return nil;
        if (inputs[key]) return inputs[key];
        if (bytes>batch.remaining) return nil;
        batch.remaining-=bytes;
        Buffer b=nil;
        // Never round outside an allocation. Read-only file mappings are
        // copied, not imported into a GPU address space as writable pages.
        if (owner && !((uintptr_t(ptr)|bytes)%getpagesize())) {
            b=[dev newBufferWithBytesNoCopy:owner.dataPointer length:bytes options:MTLResourceStorageModeShared
                  deallocator:^(void *,NSUInteger){(void)owner;}];
        }
        if (!b) {
            b=[dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
            copied+=bytes;
        }
        if (b) inputs[key]=b;
        return b;
    }

    bool encode(NSDictionary *job) {
        if (![job isKindOfClass:NSDictionary.class]) return false;
        NSString *kind=job[@"op"], *name=job[@"out"], *src=job[@"x"];
        if (![kind isKindOfClass:NSString.class] || ![name isKindOfClass:NSString.class] ||
            ![src isKindOfClass:NSString.class] || outputs[name] || blobs[name] ||
            model.inputDescriptionsByName[name]) return false;
        auto in=model.inputDescriptionsByName[src].multiArrayConstraint;
        auto out=model.outputDescriptionsByName[name].multiArrayConstraint;
        if (!supported(in) || !supported(out) || in.dataType!=out.dataType) return false;
        Dims a=in.shape,d=out.shape;
        auto type=in.dataType;
        bool half=type==MLMultiArrayDataTypeFloat16;
        auto x=read(src,a,type);
        auto y=batch.allocate(volume(d)*(half ? 2 : 4));
        if (!x || !y || !y.contents) return false;
        if ([kind isEqual:@"matmul"]) {
            if (a.count<2 || d.count!=a.count ||
                CFGetTypeID((__bridge CFTypeRef)(job[@"transpose"] ?: @0))!=CFBooleanGetTypeID()) return false;
            bool t=[job[@"transpose"] boolValue];
            unsigned batches=1;
            NSMutableArray *rhs=[NSMutableArray array];
            for (size_t i=0;i<a.count-1;i++) {
                if (![a[i] isEqual:d[i]]) return false;
                if (i+2<a.count) {
                    batches*=a[i].unsignedIntValue;
                    [rhs addObject:a[i]];
                }
            }
            NSNumber *n=d.lastObject,*k=a.lastObject;
            [rhs addObjectsFromArray:t ? @[n,k] : @[k,n]];
            auto w=read(job[@"y"],rhs,type);
            Shape p={a[a.count-2].unsignedIntValue,n.unsignedIntValue,k.unsignedIntValue,t};
            if (!w || !batch.product(half,p,x,w,y,batches)) return false;
        } else if ([kind isEqual:@"conv"]) {
            if (a.count!=4 || d.count!=4 || ![d isEqual:@[a[0],d[1],a[2],a[3]]]) return false;
            auto w=read(job[@"weight"],@[d[1],a[1],@3,@3],type);
            auto b=read(job[@"bias"],@[d[1]],type);
            Shape p={d[1].unsignedIntValue,a[3].unsignedIntValue,a[1].unsignedIntValue,a[2].unsignedIntValue};
            if (!w || !b || !batch.winograd(half,p,a[0].unsignedIntValue,x,w,b,y)) return false;
        } else {
            if (![a isEqual:d]) return false;
            bool soft=[kind isEqual:@"softmax"];
            Shape p={1,1,1,0};
            if ([kind isEqual:@"instance_norm"]) {
                if (a.count!=4 || job[@"gamma"] || job[@"beta"]) return false;
                p.m=a[0].unsignedIntValue*a[1].unsignedIntValue;
                p.k=a[2].unsignedIntValue*a[3].unsignedIntValue;
            } else {
                NSNumber *axis=job[@"axis"];
                if ((!soft && ![kind isEqual:@"layer_norm"]) || ![axis isKindOfClass:NSNumber.class] ||
                    axis.unsignedIntegerValue>=a.count) return false;
                for (size_t i=0;i<a.count;i++) {
                    auto &size=i<axis.unsignedIntegerValue ? p.m : i==axis.unsignedIntegerValue ? p.k : p.n;
                    size*=a[i].unsignedIntValue;
                }
            }
            if (!soft) {
                NSNumber *eps=job[@"epsilon"];
                if (![eps isKindOfClass:NSNumber.class] || !std::isfinite(eps.floatValue) || eps.floatValue<=0) return false;
                p.epsilon=eps.floatValue;
            }
            auto g=read(job[@"gamma"],@[@(p.k)],type),b=read(job[@"beta"],@[@(p.k)],type);
            if ((job[@"gamma"] && !g) || (job[@"beta"] && !b)) return false;
            p.flags=(g ? 1 : 0)|(b ? 2 : 0);
            if (!batch.reduce(half,soft,p,x,g,b,y)) return false;
        }
        MLMultiArray *data=[[MLMultiArray alloc] initWithDataPointer:y.contents shape:d dataType:type
            strides:packed(d) deallocator:^(void *){(void)y;} error:nil];
        if (!data) return false;
        outputs[name]=data;
        return true;
    }
};

static id<MLFeatureProvider> predict(NSDictionary *plan,NSURL *url,MLModelDescription *model,
                                     id<MLFeatureProvider> input) {
    auto start=Clock::now();
    NSArray *jobs=plan[@"jobs"];
    NSDictionary *blobs=plan[@"blobs"];
    if (![jobs isKindOfClass:NSArray.class] || !jobs.count || jobs.count>32 ||
        jobs.count!=model.outputDescriptionsByName.count || ![blobs isKindOfClass:NSDictionary.class]) return nil;
    static Device device;
    NSUInteger cap=MIN(1536*MiB,NSProcessInfo.processInfo.physicalMemory/6);
    NSUInteger used=MAX(gpuWired(),device.metal.currentAllocatedSize);
    NSUInteger limit=NSProcessInfo.processInfo.physicalMemory/2;
    if (used>=limit || !device.queue) return nil;
    NSData *data=nil;
    if (blobs.count) {
        data=[NSData dataWithContentsOfURL:[url URLByAppendingPathComponent:@"weights/weight.bin"]
                                 options:NSDataReadingMappedAlways error:nil];
        if (!data) return nil;
    }
    Prediction run{Batch(device,MIN(cap,limit-used)),model,input,blobs,data};
    for (NSDictionary *job in jobs) if (!run.encode(job)) return nil;
    auto encoded=Clock::now();
    if (!run.batch.finish()) return nil;
    auto complete=Clock::now();
    auto result=[[MLDictionaryFeatureProvider alloc] initWithDictionary:run.outputs error:nil];
    if (result) fprintf(stderr,"ADRENO %.12s op=%s jobs=%zu copied=%zu prepare_us=%lld submit_wait_us=%lld us=%lld\n",url.lastPathComponent.UTF8String,
        [jobs[0][@"op"] UTF8String],size_t(jobs.count),run.copied,us(start,encoded),us(encoded,complete),us(start,Clock::now()));
    return result;
}
} // namespace elden::gpu
