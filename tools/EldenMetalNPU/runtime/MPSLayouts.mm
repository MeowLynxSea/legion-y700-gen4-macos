// SPDX-License-Identifier: BSD-2-Clause-Patent
// Public MPS entry points. Exact dyadic inputs distinguish incorrect
// translations and addressing from legitimate FP16 rounding differences.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <atomic>
#include <memory>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>

static int value(unsigned row,unsigned col,unsigned seed) {
    unsigned x=(row+seed)*0x7f4a7c15u+(col+3)*0x91e10da5u;
    return int(((x^(x>>16))*0x85ebca6bu)>>30)-1;
}

template<class Scalar>
static bool check(id<MTLDevice> gpu,id<MTLCommandQueue> queue,unsigned m,unsigned n,unsigned k,
                  bool ta,bool tb,bool scale) {
    auto matrix=[&](unsigned rows,unsigned cols) {
        NSUInteger stride=((cols+31)/16)*16*sizeof(Scalar);
        auto d=[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:stride
               dataType:sizeof(Scalar)==2 ? MPSDataTypeFloat16 : MPSDataTypeFloat32];
        auto buffer=[gpu newBufferWithLength:rows*stride options:MTLResourceStorageModeShared];
        if (!buffer) return (MPSMatrix *)nil;
        memset(buffer.contents,0x55,buffer.length);
        return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:d];
    };
    auto a=matrix(ta?k:m,ta?m:k),b=matrix(tb?n:k,tb?k:n),c=matrix(m,n);
    if (!a || !b || !c) return false;
    auto at=[](MPSMatrix *x,unsigned row,unsigned col) -> Scalar& {
        return static_cast<Scalar *>(x.data.contents)[row*x.rowBytes/sizeof(Scalar)+col];
    };
    for (unsigned i=0;i<m;i++) for (unsigned l=0;l<k;l++)
        at(a,ta?l:i,ta?i:l)=value(i,l,11)/8.f;
    for (unsigned l=0;l<k;l++) for (unsigned j=0;j<n;j++)
        at(b,tb?j:l,tb?l:j)=value(l,j,23)/8.f;
    for (unsigned i=0;i<m;i++) for (unsigned j=0;j<n;j++) at(c,i,j)=value(i,j,47)/8.f;
    auto op=[[MPSMatrixMultiplication alloc] initWithDevice:gpu transposeLeft:ta transposeRight:tb
             resultRows:m resultColumns:n interiorColumns:k alpha:scale ? .5 : 1. beta:scale ? -.5 : 0.];
    auto cb=[queue commandBuffer];
    if (!op || !cb) return false;
    [op encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
    // Nonzero beta makes replay observable even when it writes the same span.
    auto completed=std::make_shared<std::atomic<unsigned>>(0);
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { ++*completed; }];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted || *completed!=1) return false;
    unsigned bad=0;
    for (unsigned i=0;i<m;i++) for (unsigned j=0;j<n;j++) {
        int total=0;
        for (unsigned l=0;l<k;l++) total+=value(i,l,11)*value(l,j,23);
        float want=scale ? (total-8*value(i,j,47))/128.f : total/64.f;
        if (float(at(c,i,j))!=want) ++bad;
    }
    auto bytes=static_cast<const unsigned char *>(c.data.contents);
    for (unsigned i=0;i<m;i++) for (size_t j=n*sizeof(Scalar);j<c.rowBytes;j++)
        if (bytes[i*c.rowBytes+j]!=0x55) ++bad;
    printf("MPS fp%zu %ux%ux%u transpose=%d%d scaled=%d completed=1 bad=%u\n",8*sizeof(Scalar),m,n,k,ta,tb,scale,bad);
    return !bad;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        auto gpu=MTLCreateSystemDefaultDevice();
        auto queue=[gpu newCommandQueue];
        if (!queue || !MPSSupportsMTLDevice(gpu)) return 2;
        bool family=[gpu supportsFamily:MTLGPUFamilyApple7];
        printf("MPS Apple7=%d maxThreads=%lu\n",family,(unsigned long)gpu.maxThreadsPerThreadgroup.width);
        if (argc==2 && family!=(std::atoi(argv[1])!=0)) return 3;
        bool valid=true;
        for (int i=0;i<8;i++) @autoreleasepool {
            valid &= check<__fp16>(gpu,queue,131,195,97,i&1,i&2,i&4);
            valid &= check<float>(gpu,queue,67,101,129,i&1,i&2,i&4);
        }
        return valid ? 0 : 4;
    }
}
