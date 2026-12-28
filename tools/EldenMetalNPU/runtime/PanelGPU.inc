// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "Dma.h"

// A process-local Metal arena in the system driver. The isolated direct
// test can instead map the kernel lease into both IOMMUs.
namespace elden::compute {
static NSString *panelSource=@R"msl(
#include <metal_stdlib>
using namespace metal;
struct Limits { uint n,m,k,first,gpu,scalar,kind,offset,parts,kt,nt,xt; };
struct Block { half scale; char q[32]; };
kernel void prepare_panel(constant Limits &s [[buffer(0)]],
                          device const half *w [[buffer(1)]],
                          device const half *x [[buffer(2)]],
                          device half *panel [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    uint j=i/1024, r=i%1024/64*2+i%2, c=i%64/2;
    half value=0;
    if (i<s.xt*1024) {
        uint row=j/s.kt*32+r,k=j%s.kt*32+c+s.offset;
        if (row<s.n && k<s.k) {
            uint ix=row*s.k+k;
            value=s.scalar==2 ? x[ix] : half(((device const float *)x)[ix]);
        }
    } else {
        j-=s.xt;
        uint col=s.first+j/s.kt*32+c, k=j%s.kt*32+r+s.offset;
        if (col<s.m && k<s.k) {
            if (s.kind) value=w[col*s.k+k];
            else {
                device const Block &b=((device const Block *)w)[(col*s.k+k)/32];
                value=b.scale*half(b.q[k%32]);
            }
        }
    }
    panel[i+(i<s.xt*1024 ? 0 : 524288-s.xt*1024)]=value;
}
// One SIMD group per row. Only the checked prefix contributes to
// the error norm. Every candidate component is checked for NaN/Inf.
// The output stays inside this submission until the guard passes.
kernel void store_panel(constant Limits &s [[buffer(0)]],device const half *panel [[buffer(1)]],
                        device float *y [[buffer(2)]],device float4 *rowStats [[buffer(3)]],
                        device const half *x [[buffer(4)]],device const half *w [[buffer(5)]],
                        uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if (r>=s.n) return;
    float error=0,norm=0,peak=0;
    uint bad=0;
    for (uint c=lane;c<1024 && c+s.first<s.m;c+=32) {
        uint slot=(r/32*s.nt+c/32)*1024+(r&30)*32+(c&31)*2+(r&1);
        float value=0;
        for (uint part=0;part<s.parts;part++) {
            half h=panel[part*2097152+1572864+slot];
            bad|=uint((as_type<ushort>(h)&0x7c00)==0x7c00);
            value+=float(h);
        }
        uint ix=r*s.m+s.first+c;
        if (s.kind==3 ? r<s.gpu : s.first+c<s.gpu) {
            float ref=s.kind>=2 ? float(((device half *)y)[ix]) : y[ix];
            float delta=abs(value-ref);
            bad|=uint((as_type<uint>(ref)&0x7f800000)==0x7f800000);
            error+=delta*delta;
            norm+=ref*ref;
            peak=max(peak,delta);
            // The prefix is an independent witness only for whole jobs.
            // On failure executeRing replays the entire original dispatch.
            if (s.first || s.kind==3) continue;
        }
        if (s.kind>=2) {
            // A sum of finite partials can overflow the final FP16 cast.
            half rounded=half(value);
            bad|=uint((as_type<ushort>(rounded)&0x7c00)==0x7c00);
            ((device half *)y)[ix]=rounded;
        } else y[ix]=value;
    }
    // A second check outside the common prefix, including later panels
    // which have no overlap at all. Load the original dense operands
    // directly, independently of the packing and DSP tile addresses.
    threadgroup float reference[64];
    uint c0=max(s.first,s.gpu);
    if (!r && s.kind && s.scalar==2 && s.n>=8 && c0+8<=s.m) {
        simdgroup_float8x8 check=make_filled_simdgroup_matrix<float,8,8>(0);
        for (uint k=0;k<s.k;k+=8) {
            simdgroup_half8x8 a,b;
            simdgroup_load(a,x+(s.n-8)*s.k+k,s.k);
            simdgroup_load(b,w+c0*s.k+k,s.k,ulong2(0),true);
            simdgroup_multiply_accumulate(check,a,b,check);
        }
        simdgroup_store(check,reference,8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index=lane;index<64;index+=32) {
            uint row=s.n-8+index/8,col=c0-s.first+index%8;
            uint slot=(row/32*s.nt+col/32)*1024+(row&30)*32+(col&31)*2+(row&1);
            float v=0;
            for (uint part=0;part<s.parts;part++) v+=float(panel[part*2097152+1572864+slot]);
            float ref=reference[index],delta=abs(ref-v);
            bad|=uint((as_type<uint>(ref)&0x7f800000)==0x7f800000);
            norm+=ref*ref; error+=delta*delta; peak=max(peak,delta);
        }
    }
    float4 stats=float4(simd_sum(norm),simd_sum(error),simd_max(peak),simd_sum(float(bad)));
    if (!lane) rowStats[r]=stats;
}
)msl";

#ifdef ELDEN_NPU_RELEASE
static NSString *vectorSource=@R"msl(
#include <metal_stdlib>
using namespace metal;
struct V { uint rows,depth,first,count,hmx,check; };
struct Q { half scale; packed_char4 v[8]; };
kernel void stripe_q8(constant V &s [[buffer(0)]],device const Q *weights [[buffer(1)]],
                      device const float *input [[buffer(2)]],device uint *data [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    // All 32 lanes of an activation block share one power-of-two
    // scale. The three balanced base-256 digits fit signed bytes.
    if (i<s.depth) {
        float v=input[i];
        uint e=simd_max((as_type<uint>(v)>>23)&255u);
        float step=as_type<float>((max(e,22u)-21u)<<23);
        int q=e==255 ? 0 : int(rint(v/step));
        int mid=(q+128)>>8,hi=(mid+128)>>8;
        uint b=(i/32)*32;
        device uchar *digits=(device uchar *)(data+b);
        digits[i%32]=uchar(q&255);
        digits[i%32+32]=uchar(mid&255);
        digits[i%32+64]=uchar(hi&255);
        if (!(i%32)) data[b+24]=e==255 ? 0x7fc00000u : as_type<uint>(step);
    }
    if (i>=s.count*(s.depth/32)) return;
    uint lane=i%32,block=(i/32)%(s.depth/32),r=i/s.depth*32+lane+s.first;
    device const Q &q=weights[r*(s.depth/32)+block];
    uint dst=262144+(i/32)*288+lane;
    for (uint j=0;j<8;j++) data[dst+j*32]=as_type<uint>(char4(q.v[j]));
    data[dst+256]=as_type<uint>(float(q.scale));
}
kernel void join_q8(constant V &s [[buffer(0)]],device const uint *data [[buffer(1)]],
                    device float *out [[buffer(2)]],device float *checked [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i>=s.count) return;
    float value=0;
    if (s.hmx) value=float(((device const half *)data)[(i/32)*1024+(i%32)*2]);
    else for (uint b=0;b<s.depth/32;b++) {
        uint block=(i/32)*(s.depth/32)+b;
        uint j=786432+block*96+i%32;
        float dot=(float(as_type<int>(data[j+64]))*256.f+float(as_type<int>(data[j+32])))*256.f+
                  float(as_type<int>(data[j]));
        float scale=as_type<float>(data[b*32+24])*as_type<float>(data[262144+block*288+256+i%32]);
        value+=dot*scale;
    }
    if (s.check || i<32) checked[i]=value;
    else out[s.first+i]=value;
}
)msl";

#endif
struct Conversion {
#ifdef ELDEN_NPU_RELEASE
    AdrenoComputePipeline *stripe=nil,*join=nil;
#endif
    AdrenoDevice *device=nil;
    id<MTLBuffer> packet=nil;
    AdrenoComputePipeline *pack=nil,*store=nil;
    explicit Conversion(AdrenoDevice *d):device(d) {
        auto &io=elden::queueSession();
#ifdef ELDEN_NPU_RELEASE
        if (io.arena.create()) {
            packet=[d newBufferWithBytesNoCopy:io.arena.bytes length:ELDEN_QBYTES
                    options:MTLResourceStorageModeShared deallocator:nil];
            io.shared=packet && packet.contents==io.arena.bytes;
        }
        if (!io.shared) {
            packet=nil;
            io.arena.clear();
            // Fail back to the original grid. Never stage a second payload.
            return;
        }
        if (!packet || !packet.contents) return;
        io.base=static_cast<uint8_t *>(packet.contents);
        io.owner=getpid();
        io.queued=true;
#else
        if (!io.open()) return;
        auto data=reinterpret_cast<void *>(io.address);
        packet=[d newBufferWithBytesNoCopy:data length:io.length options:MTLResourceStorageModeShared deallocator:nil];
        if (!packet || packet.contents!=data) return;
#endif
        NSError *error=nil;
        auto lib=[d newLibraryWithSource:panelSource options:nil error:&error];
        auto build=[&](NSString *name) -> AdrenoComputePipeline * {
            auto f=[lib newFunctionWithName:name];
            return f ? (AdrenoComputePipeline *)[d newComputePipelineStateWithFunction:f error:nil] : nil;
        };
        pack=build(@"prepare_panel");
        store=build(@"store_panel");
#ifdef ELDEN_NPU_RELEASE
        lib=[d newLibraryWithSource:vectorSource options:nil error:&error];
        if (lib) {
            stripe=build(@"stripe_q8");
            join=build(@"join_q8");
        }
#endif
        if constexpr (traceQueue) fprintf(stderr,"DMA Metal ready=%u pack=%u store=%u %.200s\n",!!packet,!!pack,!!store,error.localizedDescription.UTF8String?:"");
    }
};
static Conversion &conversion(AdrenoDevice *device) {
    static Conversion session(device);
    return session;
}
static void prepareConversion(Recording &rec,Segment &s,const StageArguments &original,
                              bool vectorTest=false,unsigned arrayPackets=0) {
    if (!elden::dmaRequested() || (!elden::ringRequested() && s.product.depth>tile)) return;
    auto &transfer=conversion(rec.device);
    if (rec.device!=transfer.device || !transfer.pack || !transfer.store || transfer.store.threadExecutionWidth<32) return;
    auto &p=s.product;
    const bool queue=elden::queueSession().queued;
    unsigned count=1;
    if (queue) {
        count=vectorTest ? (p.columns+tile-1)/tile :
              p.halfOutput ? arrayPackets : s.balance->partition(p);
        if (!count) return;
        if (p.halfOutput) {
            // Complete columns of the selected rows, with an independent witness.
            if (p.first || count!=Balance::chunks(p)*((p.columns+tile-1)/tile)) return;
        } else if (!vectorTest && !s.balance->whole(p,count)) s.balance->trim(p,count);
        s.packets=count;
    }
    // A command per phase, not per slot, for a tall dense grid. Slots
    // are overwritten only after the previous store barrier. The complete
    // per-band error record stays live until the host checks the last fence.
    const unsigned records=count*p.bands;
    s.conversion=rec.upkeep.allocate(records*(32+p.rows*16));
    const uint64_t stats=s.conversion.address+32*records;
    auto gpu=rec.device->_gpu;
    auto begin=[&]() -> VkCommandBuffer {
        auto cb=adreno::begin(gpu,VK_COMMAND_BUFFER_LEVEL_PRIMARY,nullptr);
        if (!cb) {rec.failWithoutMemoryFor(@"DMA conversion");return cb;}
        rec.upkeep.retain(cb);
        return cb;
    };
    auto finish=[&](VkCommandBuffer cb) {
        if (cb && vkEndCommandBuffer(cb)!=VK_SUCCESS) rec.failWithoutMemoryFor(@"DMA commands");
    };
    if (p.bands>1) {
        for (unsigned b=0;b<p.bands;b++) {
            s.prepares[b]=begin();
            s.stores[b]=begin();
            s.checks[b]=begin();
            if (!s.prepares[b] || !s.stores[b] || !s.checks[b]) {s.packets=0;return;}
        }
    }
    for (unsigned slot=0;slot<count;slot++) {
        const unsigned parts=Balance::chunks(p);
        unsigned first=p.first+slot/parts*tile, offset=slot%parts*tile;
        unsigned kt=queue ? std::min(tile,p.depth-offset)/32 : 32;
        unsigned nt=queue ? (std::min(tile,p.columns-first)+31)/32 : 32;
        unsigned mt=queue ? (p.rows+31)/32 : 16;
        const bool repeat=queue && p.bands==1 && parts==1 && slot!=0 && !elden::repack();
        s.geometry[slot]=eldenTilePlan(mt,nt,kt) | (repeat ? ELDEN_QREUSE : 0);
        auto encode=[&](bool write,bool skipX=false,bool skipW=false,
                        VkCommandBuffer target=nullptr,unsigned band=0,bool check=false) {
            const unsigned recordIndex=band*count+slot;
            const unsigned xt=skipX ? 0 : mt*kt;
            const unsigned witness=check ? p.rows : band ? 0u : p.gpuColumns;
            const uint32_t limits[]={p.rows,p.columns,p.depth,first,witness,p.scalar,
                                     p.splitRows() ? 3u : p.halfOutput ? 2u : unsigned(p.format),offset,parts,kt,nt,xt};
            auto config=rec.upkeep.copy(limits,sizeof limits);
            auto pipe=write ? transfer.store : transfer.pack;
            auto cb=target ? target : begin();
            if (!cb) return cb;
            StageArguments args=original;
            // The canonical arguments start at rowBase. Derive both the
            // pack address and the independent witness from this band.
            const auto &x=original.buffer(2),&y=original.buffer(3);
            const uint64_t dx=2ull*band*p.rows*p.depth,dy=2ull*band*p.rows*p.columns;
            if (!write && band) args.setAddress(x.address()+dx,x.bytes()-dx,2);
            args.setAddress(config.address,sizeof limits,0);
            unsigned base=write ? slot-slot%parts : slot;
            args.setAddress(transfer.packet.gpuAddress+base*ELDEN_DMA_BYTES,
                            ELDEN_DMA_BYTES*(write ? parts : 1),write ? 1 : 3);
            if (write) {
                args.setAddress(y.address()+dy,y.bytes()-dy,2);
                args.setAddress(stats+recordIndex*p.rows*16,p.rows*16,3);
                args.setAddress(x.address()+dx,x.bytes()-dx,4);
                args.setAddress(original.buffer(1).address(),original.buffer(1).bytes(),5);
            }
            shader::Grid grid{};
            uint32_t shared[shader::imageblockMemory+1]={};
            const StageArguments::Rest kernel={.grid=&grid,.threadgroup=shared};
            uint64_t table=args.write(rec.upkeep,pipe->_kernel,kernel);
            vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe->_pipeline);
            vkCmdPushConstants(cb,gpu->layout,VK_SHADER_STAGE_ALL,shader::recordAddressOffset(shader::Stage::Compute),sizeof table,&table);
            adreno::Dispatch d{};
            d.threadgroups[0]=write ? p.rows : (xt+(skipW ? 0 : nt*kt))*8;
            d.threadgroups[1]=d.threadgroups[2]=1;
            d.threadsPerThreadgroup[0]=write ? 32 : 128;
            d.threadsPerThreadgroup[1]=d.threadsPerThreadgroup[2]=1;
            d.threadgroupBytes=(pipe->_threadgroupBytes+15)&~15u;
            uint64_t addr=s.conversion.address+32*recordIndex+(write ? 16 : 0);
            adreno::writeTimestamp(cb,addr,false);
            adreno::dispatch(cb,d);
            adreno::writeTimestamp(cb,addr+8,true);
            Barrier all;
            all.add(everyUnit,everyUnit);
            record(cb,all);
            if (!target) finish(cb);
            return cb;
        };
        if (p.bands>1) {
            for (unsigned b=0;b<p.bands;b++) {
                // The DSP reads weights and writes only the disjoint output
                // panel. Keep each packed weight for this dispatch alone.
                encode(false,false,b!=0,s.prepares[b],b);
                if ((slot+1)%parts==0) {
                    encode(true,false,false,s.stores[b],b);
                    encode(true,false,false,s.checks[b],b,true);
                }
            }
        } else if (queue) {
            s.prepares[slot]=encode(false,repeat);
            if (!slot && parts==1 && !vectorTest && !elden::repack()) {
                if (s.adjacent) s.reuseX=encode(false,true);
                if (p.w && count<=2) s.reuseW=encode(false,false,true);
            }
            if (!vectorTest && (slot+1)%parts==0) s.stores[slot]=encode(true);
        } else {
            s.pack=encode(false);
            s.store=encode(true);
        }
    }
    if (p.bands>1) for (unsigned b=0;b<p.bands;b++) {
        finish(s.prepares[b]);finish(s.stores[b]);finish(s.checks[b]);
    }
}
} // namespace elden::compute
#include "BatchGPU.inc"
#ifdef ELDEN_NPU_RELEASE
#include "VectorGPU.inc"
#endif
