// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Standalone arm64e test process only. Compile the synthetic probe's entire
// single-function AIR library with the paired plug-in. Hand its unmodified
// output to the isolated driver's ordinary pipeline initializer. The system
// compiler and cache remain in use for all instrumentation kernels.
#import <Metal/Metal.h>
#include "shader_abi.h"
#include "ComputeContract.h"
#include <cassert>
#include <cstdio>
#include <cstring>

@interface NSObject (EldenComputeTest)
- (dispatch_data_t)bitcodeData;
- (instancetype)initWithCompilerOutput:(dispatch_data_t)output;
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLComputePipelineDescriptor *)descriptor
                        kernel:(id)kernel error:(NSString **)error;
@end

extern "C" {
void *MTLCompilerCreate(const void *,size_t);
void MTLCompilerDelete(void *);
void MTLCompilerReleaseReply(void *);
int MTLCompilerBuildRequestWithSerializedBitcode(void *,const void *,size_t,uint32_t,const void *,size_t,
    const void **,size_t *,const void **,size_t *,const void **,size_t *,const char **);
}

static id<MTLComputePipelineState> testPipeline(id<MTLDevice> device,id<MTLLibrary> library,bool strict) {
    using namespace elden::native;
    auto variant=NSClassFromString(@"ExperimentAdrenoFunctionVariant");
    auto pipeline=NSClassFromString(@"ExperimentAdrenoComputePipeline");
    assert(variant && pipeline && [device isKindOfClass:NSClassFromString(@"ExperimentAdrenoDevice")]);
    assert(library.functionNames.count==1);
    auto desc=[MTLComputePipelineDescriptor new];
    desc.computeFunction=[library newFunctionWithName:library.functionNames.firstObject];
    assert(desc.computeFunction && !desc.supportIndirectCommandBuffers && desc.maxCallStackDepth<=1);
    NSData *data=(NSData *)[(id)library bitcodeData];
    auto bytes=static_cast<const uint8_t *>(data.bytes);
    auto word=[&](size_t i){uint32_t v;memcpy(&v,bytes+i,4);return v;};
    shader::CompileKey key{};
    key.stage=shader::Stage::Compute;
    dispatch_data_t output=nil;
    for (size_t i=0;i+20<=data.length;i++) {
        if (word(i)!=0x0b17c0de) continue;
        size_t offset=word(i+8),length=word(i+12);
        assert(!output && offset>=20 && offset<=data.length-i && length && length<=data.length-i-offset);
        auto plugin=MTLCompilerCreate(&shader::chipID,sizeof shader::chipID);
        assert(plugin);
        const void *binary,*stats,*time;
        size_t n,s,t;
        const char *error=nullptr;
        if (MTLCompilerBuildRequestWithSerializedBitcode(plugin,&key,sizeof key,0,bytes+i+offset,length,
                                                          &binary,&n,&stats,&s,&time,&t,&error)) {
            fprintf(stderr,"compute compile failed: %s\n",error);
            abort();
        }
        shader::CompiledStage stage;
        assert(n>=sizeof stage);
        memcpy(&stage,binary,sizeof stage);
        size_t end=sizeof stage;
        for (auto size:stage.codeBytes) end+=size;
        assert(n==end+sizeof(ProfileInfo)+(strict ? 0 : sizeof(Contract)));
        ProfileInfo info;
        memcpy(&info,static_cast<const char *>(binary)+n-sizeof info,sizeof info);
        assert(info.tag==ProfileInfo::signature);
        Contract contract;
        if (!strict) {
            memcpy(&contract,static_cast<const char *>(binary)+end,sizeof contract);
            assert(contract.tag==signature && contract.op==Op::NN && contract.unit==2);
        }
        fprintf(stderr,"PROOF strict=%u op=%u gates=%u\n",unsigned(strict),unsigned(contract.op),info.gates);
        output=dispatch_data_create(binary,n,nil,DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        MTLCompilerReleaseReply(plugin);
        MTLCompilerDelete(plugin);
        i+=offset+length-1;
    }
    assert(output);
    id compiled=[[variant alloc] initWithCompilerOutput:output];
    NSString *problem=nil;
    id result=[[pipeline alloc] initWithDevice:device descriptor:desc kernel:compiled error:&problem];
    if (!result) fprintf(stderr,"compute pipeline failed: %s\n",problem.UTF8String);
    return result;
}
