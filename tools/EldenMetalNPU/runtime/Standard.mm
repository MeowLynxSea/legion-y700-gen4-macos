// SPDX-License-Identifier: BSD-2-Clause-Patent
// Uses only public framework entry points. No device selection for Core ML,
// no custom layer and no direct connection to the matrix service.
#import <CoreML/CoreML.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "MatrixFrame.h"

static int mps(const char *mode,unsigned n,unsigned count,bool burst,bool changing) {
    auto gpu=MTLCreateSystemDefaultDevice();
    if(!gpu || !MPSSupportsMTLDevice(gpu)) return 13;
    auto queue=[gpu newCommandQueue];
    unsigned rows=!strcmp(mode,"rect") ? n/2 : n;
    float alpha=!strcmp(mode,"alpha") ? .5f : 1.f;
    auto op=[[MPSMatrixMultiplication alloc] initWithDevice:gpu transposeLeft:NO transposeRight:NO
             resultRows:rows resultColumns:n interiorColumns:n alpha:alpha beta:0];
    auto mat=[&](unsigned h) {
        auto desc=[MPSMatrixDescriptor matrixDescriptorWithRows:h columns:n rowBytes:n*2 dataType:MPSDataTypeFloat16];
        auto buf=[gpu newBufferWithLength:2*h*n options:MTLResourceStorageModeShared];
        return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
    };
    if (burst) {
        if (!queue || !op || n!=1024 || count>24 || (strcmp(mode,"mps") && strcmp(mode,"rect"))) return 14;
        // Pre-allocate separate outputs so no CPU reference work or fill
        // between operations can turn a sustained load into isolated bursts.
        auto left=[NSMutableArray<MPSMatrix *> array],right=[NSMutableArray<MPSMatrix *> array];
        auto out=[NSMutableArray<MPSMatrix *> array];
        std::vector<Clock::time_point> begins(count),ends(count);
        std::vector<Frame> frames;
        for (unsigned f=0;f<count;++f) {
            auto a=mat(rows),b=mat(n),c=mat(rows);
            if (!a || !b || !c) return 14;
            Frame frame{n,rows,changing ? f*4 : f,false,false,false,alpha};
            frame.fill((Half *)a.data.contents,true);
            frame.fill((Half *)b.data.contents,false);
            memset(c.data.contents,0x55,2*rows*n);
            [left addObject:a];[right addObject:b];[out addObject:c];
            frames.push_back(frame);
        }
        for (unsigned i=0;i<count;++i) @autoreleasepool {
            begins[i]=Clock::now();
            auto cmd=[queue commandBuffer];
            [op encodeToCommandBuffer:cmd leftMatrix:left[i] rightMatrix:right[i] resultMatrix:out[i]];
            [cmd commit];
            [cmd waitUntilCompleted];
            ends[i]=Clock::now();
            if (cmd.status!=MTLCommandBufferStatusCompleted) return 15;
        }
        for (unsigned i=0;i<count;++i)
            if (!frames[i].check(mode,(Half *)out[i].data.contents,n,1,begins[i],ends[i])) return 16;
        return 0;
    }
    auto left=mat(rows),right=mat(n),result=mat(rows);
    if (!queue || !op || !left || !right || !result) return 14;
    for(unsigned f=0;f<count;++f) @autoreleasepool {
        Frame frame{n,rows,f,!strcmp(mode,"outside"),!strcmp(mode,"dense"),!strcmp(mode,"real"),alpha};
        frame.fill((Half *)left.data.contents,true);
        frame.fill((Half *)right.data.contents,false);
        memset(result.data.contents,0x55,2*rows*n);
        auto start=Clock::now();
        auto cmd=[queue commandBuffer];
        [op encodeToCommandBuffer:cmd leftMatrix:left rightMatrix:right resultMatrix:result];
        if (!strcmp(mode,"two"))
            [op encodeToCommandBuffer:cmd leftMatrix:left rightMatrix:right resultMatrix:result];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return 15;
        if(!frame.check(mode,(Half *)result.data.contents,n,1,start)) return 16;
    }
    return 0;
}

static int ml(const char *mode,unsigned n,unsigned count) {
    NSError *err=nil;
    bool rect=!strcmp(mode,"ml-rect");
    unsigned rows=rect ? n/2 : n;
    auto url=[NSURL fileURLWithPath:[NSString stringWithFormat:@"%@%u.mlpackage",rect?@"r":@"f",n]];
    auto file=[MLModel compileModelAtURL:url error:&err];
    if (!file) {printf("compile %s\n",err.localizedDescription.UTF8String);return 21;}
    @try {
        auto cfg=[MLModelConfiguration new];
        if (!strcmp(mode,"cpu")) cfg.computeUnits=MLComputeUnitsCPUOnly;
        auto model=[MLModel modelWithContentsOfURL:file configuration:cfg error:&err];
        if(!model) {printf("load %s\n",err.localizedDescription.UTF8String);return 22;}
        for(unsigned f=0;f<count;++f) @autoreleasepool {
            Frame frame{n,rows,f,false,!strcmp(mode,"ml-dense"),!strcmp(mode,"ml-real"),1.f};
            auto d=[NSMutableDictionary dictionary];
            for(NSString *key in @[@"left",@"right"]) {
                unsigned h=[key isEqual:@"left"] ? rows : n;
                auto v=[[MLMultiArray alloc] initWithShape:@[@(h),@(n)] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                if (!v || v.strides[0].unsignedLongValue!=n || v.strides[1].unsignedLongValue!=1) return 23;
                frame.fill((Half *)v.dataPointer,[key isEqual:@"left"]);
                d[key]=[MLFeatureValue featureValueWithMultiArray:v];
            }
            auto features=[[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&err];
            auto start=Clock::now();
            auto prediction=[model predictionFromFeatures:features error:&err];
            auto z=[prediction featureValueForName:@"product"].multiArrayValue;
            if(!z || z.dataType!=MLMultiArrayDataTypeFloat16 || ![z.shape isEqual:@[@(rows),@(n)]]) {
                printf("prediction %s\n",err.localizedDescription.UTF8String);
                return 24;
            }
            if(!frame.check(mode,(Half *)z.dataPointer,z.strides[0].unsignedLongValue,
                            z.strides[1].unsignedLongValue,start)) return 25;
        }
    } @finally {[[NSFileManager defaultManager] removeItemAtURL:file error:nil];}
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        const bool changing=argc==5 && !strcmp(argv[4],"--changing");
        const bool burst=changing || (argc==5 && !strcmp(argv[4],"--burst"));
        if(argc!=4 && !burst) return 64;
        if(burst && strcmp(argv[1],"mps") && strcmp(argv[1],"rect")) return 64;
        unsigned n=atoi(argv[2]),count=atoi(argv[3]);
        if((n!=1024 && n!=1536 && n!=2048) || !count || count>64) return 64;
        for(auto mode:{"ml","ml-rect","ml-dense","ml-real","cpu"})
            if (!strcmp(argv[1],mode)) return ml(mode,n,count);
        for(auto mode:{"mps","rect","dense","real","alpha","two","outside"})
            if (!strcmp(argv[1],mode)) return mps(mode,n,count,burst,changing);
        return 64;
    }
}
