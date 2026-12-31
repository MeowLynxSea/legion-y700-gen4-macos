// SPDX-License-Identifier: BSD-2-Clause-Patent
// Rebind and mutate real Metal buffers after a successful first grid.
// Run on an Apple7 device. Use the isolated profile to inspect route counts.
#import <Metal/Metal.h>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#ifdef ELDEN_GPU_PROFILE
#include "test_compute_plugin.h"
#endif

int main() {
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        auto queue=[device newCommandQueue];
        assert(queue && [device supportsFamily:MTLGPUFamilyApple7]);
        constexpr unsigned n=64;
        auto make=[&] {
            auto b=[device newBufferWithLength:(n*n+1)*2 options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto a=make(),b=make(),out=make();
        using Half=_Float16;
        auto left=static_cast<Half *>(a.contents),right=static_cast<Half *>(b.contents);
        auto y=static_cast<Half *>(out.contents);
        auto callbacks=std::make_shared<std::atomic<unsigned>>(0);
        unsigned submitted=0;
        for (bool strict:{false,true}) {
            auto options=[MTLCompileOptions new];
            options.mathMode=strict ? MTLMathModeSafe : MTLMathModeFast;
            // In-place addition is deliberately outside the overwrite-only
            // contract. A second dispatch would count the product twice.
            NSString *source=@"#include <metal_stdlib>\nusing namespace metal;\n"
                "struct Shape {uint rows,cols,k;};\n"
                "kernel void multiply(device const half *a [[buffer(5)]], device const half *b [[buffer(3)]],"
                "device half *o [[buffer(2)]], constant Shape &d [[buffer(7)]],uint3 g [[thread_position_in_grid]]) {"
                "if(g.x>=d.cols||g.y>=d.rows)return; float s=0;"
                "for(uint i=0;i<d.k;i++) s+=float(a[g.y*d.k+i])*float(b[i*d.cols+g.x]);"
                "o[g.y*d.cols+g.x]";
            source=[source stringByAppendingString:strict ? @"+=half(s);}" : @"=half(s);}"];
            NSError *error=nil;
            auto library=[device newLibraryWithSource:source options:options error:&error];
#ifdef ELDEN_GPU_PROFILE
            auto pipe=testPipeline(device,library,strict);
#else
            auto pipe=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"multiply"] error:&error];
#endif
            if (error) fprintf(stderr,"pipeline failed: %s\n",error.localizedDescription.UTF8String);
            assert(pipe && !error);
            for (unsigned f=0;f<5;f++) @autoreleasepool {
                unsigned d=f==3 ? 37 : n;
                unsigned shape[]={d,d,d};
                for (unsigned i=0;i<d*d;i++) {
                    left[i]=Half(1+(i/d+f)%3);
                    right[i]=Half(1+(i%d+2*f)%5);
                }
                if (strict && f==2) {
                    left[0]=Half(NAN);
                    left[d]=Half(INFINITY);
                    left[2*d]=Half(-INFINITY);
                }
                for (unsigned i=0;i<=n*n;i++) y[i]=7;
                auto command=[queue commandBuffer];
                auto encoder=[command computeCommandEncoder];
                [encoder setComputePipelineState:pipe];
                [encoder setBuffer:a offset:0 atIndex:5];
                [encoder setBuffer:b offset:0 atIndex:3];
                [encoder setBuffer:out offset:0 atIndex:2];
                [encoder setBytes:shape length:sizeof shape atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake((d+7)/8,(d+7)/8,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
                [encoder endEncoding];
                [command addCompletedHandler:^(id<MTLCommandBuffer>){ ++*callbacks; }];
                [command commit];
                [command waitUntilCompleted];
                ++submitted;
                assert(command.status==MTLCommandBufferStatusCompleted && *callbacks==submitted);
                assert([device supportsFamily:MTLGPUFamilyApple7]);
                for (unsigned i=0;i<d*d;i++) {
                    float expected=(strict ? 7 : 0)+d*float(left[i/d*d])*float(right[i%d]);
                    assert(std::isnan(expected) ? std::isnan(float(y[i])) : expected==float(y[i]));
                }
                for (unsigned i=d*d;i<=n*n;i++) assert(y[i]==7);
            }
        }
        printf("PASS Apple7=1 submitted=%u callbacks=%u\n",submitted,callbacks->load());
    }
}
