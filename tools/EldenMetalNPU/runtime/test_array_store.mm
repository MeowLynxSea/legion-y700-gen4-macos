// SPDX-License-Identifier: BSD-2-Clause-Patent
// Exercise the actual Metal writeback kernel with synthetic FP16 panel
// data. This checks memory bounds and witnesses, not DSP execution.
#import <Metal/Metal.h>
#include "../native/ProbeABI.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

int main(int argc,char **argv) {
    @autoreleasepool {
        if (argc!=2) return 1;
        NSError *error=nil;
        NSString *source=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
        auto device=MTLCreateSystemDefaultDevice();
        auto lib=source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        auto pipe=lib ? [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"store_panel"] error:&error] : nil;
        if (!pipe || pipe.threadExecutionWidth<32) {NSLog(@"%@",error);return 2;}
        auto queue=[device newCommandQueue];
        constexpr unsigned m=1152,k=1280,base=640,n=469,overlap=64;
        auto buffer=[&](unsigned bytes){return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
        auto x=buffer(2*(base+n)*k),w=buffer(2*m*k),y=buffer(2*(base+n+1)*m);
        auto panels=buffer(2*4194304),stats=buffer(16*n);
        auto *out=(__fp16 *)y.contents;
        for (unsigned i=0;i<(base+n)*k;i++) ((__fp16 *)x.contents)[i]=0.25f;
        for (unsigned i=0;i<m*k;i++) ((__fp16 *)w.contents)[i]=0.125f;
        for (unsigned i=0;i<(base+n+1)*m;i++) out[i]=i<(base+overlap)*m ? 40 : -1;
        for (unsigned start:{0u,1024u}) {
            unsigned width=start ? m-start : 1024,nt=width/32;
            unsigned limits[]={n,m,k,start,overlap,2,3,0,2,32,nt,0};
            auto *p=(__fp16 *)panels.contents+1572864;
            for (unsigned r=0;r<n;r++) for (unsigned c=0;c<width;c++) {
                unsigned slot=eldenTileIndex(r,c,nt);
                p[slot]=32;
                p[2097152+slot]=8;
            }
            auto run=[&]{
                auto cb=[queue commandBuffer];
                auto enc=[cb computeCommandEncoder];
                [enc setComputePipelineState:pipe];
                [enc setBytes:limits length:sizeof limits atIndex:0];
                [enc setBuffer:panels offset:0 atIndex:1];
                [enc setBuffer:y offset:2*base*m atIndex:2];
                [enc setBuffer:stats offset:0 atIndex:3];
                [enc setBuffer:x offset:2*base*k atIndex:4];
                [enc setBuffer:w offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status==MTLCommandBufferStatusCompleted);
            };
            auto *rows=(float *)stats.contents;
            run();
            for (unsigned r=0;r<n;r++) {
                assert(!rows[4*r+1] && !rows[4*r+2] && !rows[4*r+3]);
                if (r<overlap) assert(rows[4*r]>0);
            }
            // Deliberately corrupt the witness. Its GPU value must survive
            // so that the caller can reject the candidate and replay.
            p[eldenTileIndex(5,11,nt)]=31;
            run();
            assert(rows[5*4+1]==1 && rows[5*4+2]==1);
        }
        for (unsigned i=0;i<(base+n+1)*m;i++)
            assert(out[i]==(i<(base+n)*m ? 40 : -1));
        puts("PASS FP16 Metal row tail, two depth/column panels, corruption and guard row");
    }
}
