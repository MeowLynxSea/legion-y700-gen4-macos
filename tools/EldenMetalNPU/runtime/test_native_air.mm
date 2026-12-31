// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host only. Feed the real plug-in serialized AIR from our test library.
// The driver itself never uses bitcodeData or reads application source.
#import <Metal/Metal.h>
#include "shader_abi.h"
#include "ComputeContract.h"
#include "AdrenoCompute.h"
#include <cassert>
#include <random>

@interface NSObject (TestAIR)
- (dispatch_data_t)bitcodeData;
@end

extern "C" {
void *MTLCompilerCreate(const void *,size_t);
void MTLCompilerDelete(void *);
void MTLCompilerReleaseReply(void *);
int MTLCompilerBuildRequestWithSerializedBitcode(void *,const void *,size_t,uint32_t,const void *,size_t,
    const void **,size_t *,const void **,size_t *,const void **,size_t *,const char **);
}
using namespace elden::native;
struct Test {
    elden::gpu::Device gpu;
    id<MTLDevice> device=gpu.metal;
    void *plugin=MTLCompilerCreate(&shader::chipID,sizeof shader::chipID);
    unsigned accepted=0,rejected=0;
    ~Test() {MTLCompilerDelete(plugin);}
    Contract compile(const void *bc,size_t size,bool indirect) {
        shader::CompileKey key{};
        key.stage=shader::Stage::Compute;
        key.takesCommands=indirect;
        const void *binary,*stats,*time;
        size_t n,s,t;
        const char *error=nullptr;
        if (MTLCompilerBuildRequestWithSerializedBitcode(plugin,&key,sizeof key,0,bc,size,&binary,&n,
                                                        &stats,&s,&time,&t,&error)) {
            fprintf(stderr,"TurnipMetal compile failed: %s\n",error);
            abort();
        }
        shader::CompiledStage stage;
        assert(n>=sizeof stage);
        memcpy(&stage,binary,sizeof stage);
        size_t end=sizeof stage;
        for (auto bytes:stage.codeBytes) end+=bytes;
#ifdef ELDEN_GPU_PROFILE
        ProfileInfo info;
        assert(n>=end+sizeof info);
        n-=sizeof info;
        memcpy(&info,static_cast<const char *>(binary)+n,sizeof info);
        assert(info.tag==ProfileInfo::signature && info.instructions && info.blocks);
        assert(!indirect || (info.gates&1));
        if (n!=end) assert(!info.gates);
#endif
        Contract c;
        if (n!=end) {
            assert(n==end+sizeof c);
            memcpy(&c,static_cast<const char *>(binary)+end,sizeof c);
            assert(c.tag==signature && c.op!=Op::None && c.y<31);
            assert(!stage.arguments.buffersApart && !stage.arguments.threadgroupBuffers);
            assert(stage.arguments.writtenBuffers==(1u<<c.y));
        }
        MTLCompilerReleaseReply(plugin);
        return c;
    }
    // Exercise the accepted binding contract against the original shader on
    // the host GPU. This tests the mapping, without emulating Adreno timing.
    void compare(id<MTLLibrary> lib,const Contract &c) {
        struct {uint32_t rows,cols,k;float eps;uint32_t channels;} params{7,13,37,.001f,5};
        bool matrices=c.op==Op::NN || c.op==Op::NT;
        uint32_t extent[]={params.cols,matrices || c.strided || c.op==Op::Spatial ? params.rows : 1u,
                           c.op==Op::Spatial ? params.channels : c.matrix&4 ? 3u : 1u};
        for (unsigned i=0;i<3;i++) extent[i]+=unsigned((c.guards>>i)&1);
        Constants fields;
        fields.remember(7,100,&params,sizeof params);
        Plan plan;
        assert(resolve(c,extent,[&](unsigned s,unsigned off,uint32_t &v){
            return fields.read(s,100,sizeof params,off,v);
        },plan));
        auto make=[&](uint64_t elements) {
            return [device newBufferWithLength:elements*c.unit options:MTLResourceStorageModeShared];
        };
        elden::gpu::Buffer resources[4]={};
        unsigned slots[]={c.a,c.b,c.c,c.y};
        std::mt19937 gen{1919};
        std::uniform_real_distribution<float> random(-.4f,.4f);
        auto fn=[lib newFunctionWithName:lib.functionNames.firstObject];
        NSError *err=nil;
        auto pipe=[device newComputePipelineStateWithFunction:fn error:&err];
        assert(pipe);
        auto cmd=[gpu.queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBytes:&params length:sizeof params atIndex:7];
        for (unsigned i=0;i<4;i++) if (slots[i]!=absent) {
            auto data=resources[i]=make(plan.elements[i]);
            assert(data);
            for (size_t j=0;j<plan.elements[i];j++) {
                if (c.unit==2) static_cast<_Float16 *>(data.contents)[j]=random(gen);
                else static_cast<float *>(data.contents)[j]=random(gen);
            }
            [e setBuffer:data offset:0 atIndex:slots[i]];
        }
        [e dispatchThreads:MTLSizeMake(extent[0],extent[1],extent[2]) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        [e endEncoding];
        [cmd commit];
        auto out=make(plan.elements[3]);
        elden::gpu::Batch batch(gpu,1u<<20);
        assert(batch.run(c.op,c.unit==2,plan,resources[0],resources[1],resources[2],out));
        assert(batch.finish());
        [cmd waitUntilCompleted];
        assert(cmd.status==MTLCommandBufferStatusCompleted);
        if (matrices) {
            // Real compiler contract and GPU snapshots, synthetic timing win.
            // Neither a valid plan nor a profitable probe proves future inputs.
            Decision decision;
            decision.plan=plan;
            decision.matrix=true;
            assert(!decision.begin(false) && decision.begin(true));
            const uint64_t ticks[]={1,101,110,160};
            auto winner=selectCandidate(resources[3].contents,out.contents,nullptr,c.unit,plan.elements[3],ticks);
            assert(winner && !decision.finish(winner,Tile::Automatic) && decision.state==-1);
        }
        if (!agrees(resources[3].contents,out.contents,c.unit,plan.elements[3])) {
            fprintf(stderr,"mismatch op=%u unit=%u strided=%u matrix=%u\n",unsigned(c.op),c.unit,c.strided,c.matrix);
            abort();
        }
    }
    Contract check(NSString *source,Op expected,bool safe=false,bool indirect=false,unsigned count=1) {
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.mathMode=safe ? MTLMathModeSafe : MTLMathModeFast;
        NSError *err=nil;
        id lib=[device newLibraryWithSource:source options:options error:&err];
        if (!lib) { NSLog(@"%@",err); abort(); }
        NSData *data=(NSData *)[lib bitcodeData];
        auto bytes=static_cast<const uint8_t *>(data.bytes);
        auto word=[&](size_t i){uint32_t v;memcpy(&v,bytes+i,4);return v;};
        Contract got;
        unsigned functions=0;
        for (size_t i=0;i+20<=data.length;i++) {
            if (word(i)!=0x0b17c0de) continue;
            size_t start=i+word(i+8),length=word(i+12);
            assert(length && start+length<=data.length);
            got=compile(bytes+start,length,indirect);
            if (got.op!=expected) {
                fprintf(stderr,"expected=%u actual=%u source=%s\n",unsigned(expected),unsigned(got.op),source.UTF8String);
                abort();
            }
            if (expected==Op::None) ++rejected;
            else ++accepted;
            i=start+length-1;
            ++functions;
        }
        assert(functions==count);
        if (got.op!=Op::None) compare(lib,got);
        return got;
    }
};
int main() {
    @autoreleasepool {
        Test t;
        NSString *header=@"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Shape { uint rows,cols,k; float eps; uint channels; };\n"
            "kernel void probe(device const REAL *a [[buffer(5)]], device const REAL *b [[buffer(3)]],"
            "device const REAL *h [[buffer(8)]], device REAL *o [[buffer(2)]],"
            "constant Shape &d [[buffer(7)]],uint3 g [[thread_position_in_grid]]) {\n";
        for (NSString *type in @[@"#define REAL half\n",@"#define REAL float\n"]) {
            auto kernel=[&](NSString *body) {
                return [NSString stringWithFormat:@"%@%@%@\n}",type,header,body];
            };
            auto matrix=[&](NSString *term,NSString *dest=@"s") {
                return kernel([NSString stringWithFormat:
                    @"if(g.x>=d.cols||g.y>=d.rows)return; float s=0;"
                     "for(uint i=0;i<d.k;i++) s+=float(a[g.y*d.k+i])*float(b[%@]);"
                     "o[g.y*d.cols+g.x]=REAL(%@);",term,dest]);
            };
            auto nn=matrix(@"i*d.cols+g.x");
            auto c=t.check(nn,Op::NN);
            assert(c.a==5 && c.b==3 && c.y==2 && c.depth.source==7 && c.depth.value==8 && c.guards==3);
            t.check(matrix(@"g.x*d.k+i"),Op::NT);
            auto bare=[nn stringByReplacingOccurrencesOfString:@"if(g.x>=d.cols||g.y>=d.rows)return;" withString:@""];
            auto pitch=t.check(bare,Op::NN);
            assert(!pitch.guards && pitch.axes[0].source==7 && pitch.axes[0].value==4);
            assert(t.check(matrix(@"i*d.cols+g.x",@"s+float(h[g.y])"),Op::NN).matrix==1);
            t.check([nn stringByReplacingOccurrencesOfString:@"probe" withString:@"renamed"],Op::NN);
            t.check(nn,Op::None,true);
            t.check(nn,Op::None,false,true);
            t.check(matrix(@"i*d.cols+g.x",@"max(0.f,s)"),Op::None);
            t.check(matrix(@"i*d.cols+g.x+1"),Op::None);
            t.check(matrix(@"i*d.cols+g.x",@"s*2"),Op::None);
            t.check([nn stringByReplacingOccurrencesOfString:@"i=0" withString:@"i=1"],Op::None);
            t.check([nn stringByReplacingOccurrencesOfString:@"s+=" withString:@"s-="],Op::None);
            t.check([nn stringByReplacingOccurrencesOfString:@"o[g.y" withString:@"o[0]=REAL(1);o[g.y"],Op::None);
            auto batch=kernel(@"if(g.x>=d.cols||g.y>=d.rows)return; float v=0;"
                "for(uint i=0;i<d.k;i++) v+=float(a[(g.z*d.rows+g.y)*d.k+i])*float(b[(g.z*d.cols+g.x)*d.k+i]);"
                "o[(g.z*d.rows+g.y)*d.cols+g.x]=REAL(v);");
            assert(t.check(batch,Op::NT).matrix==4);
            auto row=[&](NSString *body) {
                return kernel([@"uint r=g.x; uint p=r*d.k;" stringByAppendingString:body]);
            };
            NSString *sum=@"float s=0;for(uint i=0;i<d.k;i++)s+=float(a[p+i]);";
            t.check(row([sum stringByAppendingString:@"o[r]=REAL(s);"]),Op::Sum);
            t.check(row([sum stringByAppendingString:@"o[r]=REAL(s/d.k);"]),Op::Mean);
            t.check(row(@"float s=-INFINITY;for(uint i=0;i<d.k;i++)s=max(s,float(a[p+i]));o[r]=REAL(s);"),Op::Maximum);
            t.check(row(@"float s=0;for(uint i=0;i<d.k;i++)s+=float(a[p+i])*float(b[i]);o[r]=REAL(s);"),Op::Gemv);
            t.check(row(@"float s=0;for(uint i=0;i<d.k;i++)s+=float(a[p+i])*float(b[p+i]);o[r]=REAL(s);"),Op::Dot);
            auto soft=row(@"float m=-INFINITY;for(uint i=0;i<d.k;i++)m=max(m,float(a[p+i]));"
                "float s=0;for(uint i=0;i<d.k;i++)s+=exp(float(a[p+i])-m);"
                "for(uint i=0;i<d.k;i++)o[p+i]=REAL(exp(float(a[p+i])-m)/s);");
            t.check(soft,Op::Softmax);
            auto channels=[soft stringByReplacingOccurrencesOfString:@"p+i" withString:@"(g.y*d.k+i)*d.cols+g.x"];
            assert(t.check(channels,Op::Softmax).strided);
            t.check([channels stringByReplacingOccurrencesOfString:@"o[(g.y*d.k+i)*d.cols+g.x]"
                                                      withString:@"o[p+i]"],Op::None);
            t.check([soft stringByReplacingOccurrencesOfString:@"/s)" withString:@"/(s+d.eps))"],Op::None);
            t.check(row(@"float s=0; for(uint i=0;i<d.k;i++){float v=float(a[p+i]);s+=v*v;}"
                "float inv=rsqrt(s/d.k+d.eps);for(uint i=0;i<d.k;i++)o[p+i]=REAL(float(a[p+i])*inv*float(b[i]));"),Op::RMS);
            t.check(row([sum stringByAppendingString:@"float m=s/d.k;float q=0;"
                "for(uint i=0;i<d.k;i++){float v=float(a[p+i])-m;q+=v*v;}float inv=rsqrt(q/d.k+d.eps);"
                "for(uint i=0;i<d.k;i++)o[p+i]=REAL((float(a[p+i])-m)*inv);"]),Op::Layer);
            auto spatial=kernel(@"if(g.x>=d.cols||g.y>=d.rows||g.z>=d.channels)return;"
                "float v=float(h[g.z]);for(uint q=0;q<d.k;q++)for(uint i=0;i<3;i++)for(uint j=0;j<3;j++){"
                "uint x=g.x+j-1,y=g.y+i-1;if(x<d.cols&&y<d.rows)"
                "v+=float(a[(q*d.rows+y)*d.cols+x])*float(b[((g.z*d.k+q)*3+i)*3+j]);}"
                "o[(g.z*d.rows+g.y)*d.cols+g.x]=REAL(v);");
            t.check(spatial,Op::Spatial);
            t.check([spatial stringByReplacingOccurrencesOfString:@"g.x+j-1" withString:@"g.x+j"],Op::None);
            t.check(elden::gpu::librarySource([type containsString:@"half"]),Op::None,true,false,21);
        }
        printf("AIR accepted=%u rejected=%u (including native kernels)\n",t.accepted,t.rejected);
    }
}
