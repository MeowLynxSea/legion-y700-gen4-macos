// SPDX-License-Identifier: BSD-2-Clause-Patent
// Direct compute dispatch. No graph import, staging of application data,
// second command queue, or CPU wait for GPU completion.
#include "AdrenoCompute.h"
#include <atomic>
#include <memory>

namespace elden::native {
struct Decision {
    Plan plan;
#ifdef ELDEN_GPU_PROFILE
    uint64_t qualification=0;
#endif
    std::atomic<int> state{0}; // 0 untested, 1 pending, 2 faster, -1 declined
    Tile tile=Tile::Automatic; // Published once by the transition to state 2.
    bool matches(const Plan &p) const {
        return plan.x==p.x && plan.y==p.y && plan.z==p.z && plan.k==p.k && plan.epsilon==p.epsilon &&
               plan.pitch==p.pitch && plan.transposeLeft==p.transposeLeft;
    }
};
// An encoded command buffer can be discarded without ever reaching
// Recording::finish. Release its pending decision on block destruction.
struct ProbeLifetime {
    std::shared_ptr<Decision> decision;
    explicit ProbeLifetime(const std::shared_ptr<Decision> &d):decision(d) {}
    ~ProbeLifetime() {
        int pending=1;
        decision->state.compare_exchange_strong(pending,0);
    }
};
struct Cache {
    gpu::Pipelines pipelines;
    std::vector<std::shared_ptr<Decision>> decisions;
    explicit Cache(AdrenoDevice *device):pipelines(device) {}
};

struct Encoder : gpu::Operations<Encoder,View> {
    static constexpr unsigned maxBuffers=5; // input, row stats, output, scale, bias
    struct Job {
        AdrenoComputePipeline *pipeline;
        adreno::Dispatch dispatch;
        gpu::Shape shape;
        View buffers[maxBuffers];
        unsigned count;
        uint64_t table=0;
    };
    Recording &rec;
    gpu::Pipelines &pipes;
    NSMutableArray *resources=nil;
    std::vector<Job> jobs;
    size_t bytes=0;
    Encoder(Recording &r,gpu::Pipelines &p):rec(r),pipes(p) {}

    View allocate(NSUInteger n,MTLResourceOptions options) {
        constexpr size_t limit=224u<<20;
        if (!n || n>limit-rec.nativeBytes-bytes || n>rec.device.maxBufferLength) return {};
        auto *b=(AdrenoBuffer *)[rec.device newBufferWithLength:n options:options];
        if (!b || !b->_address || b->_length<n) return {};
        if (!resources) resources=[NSMutableArray new];
        [resources addObject:b];
        bytes+=n;
        return {b->_address,n,options==MTLResourceStorageModeShared ? uintptr_t(b.contents) : 0};
    }
    bool encode(NSString *name,bool fp16,gpu::Shape shape,MTLSize gridSize,NSUInteger threads,
                std::initializer_list<View> buffers) {
        if (!gridSize.width || !gridSize.height || !gridSize.depth ||
            std::max({gridSize.width,gridSize.height,gridSize.depth})>65535 || buffers.size()>maxBuffers) return false;
        auto *p=(AdrenoComputePipeline *)pipes.pipeline(name,fp16);
        if (!p || ![p takesThreadgroup:MTLSizeMake(threads,1,1)] ||
            p.staticThreadgroupMemoryLength>rec.device.maxThreadgroupMemoryLength ||
            (threads==32 && p.threadExecutionWidth<32)) return false;
        Job j{p,{},shape,{},0};
        for (View b:buffers) {
            if (!b) return false;
            j.buffers[j.count++]=b;
        }
        j.dispatch={{uint32_t(threads),1,1},{uint32_t(gridSize.width),uint32_t(gridSize.height),uint32_t(gridSize.depth)},
                    {},0,(p->_threadgroupBytes+15)&~15u};
        jobs.push_back(j);
        return true;
    }
    // A fallback allocation in the driver's ordinary Upkeep marks the
    // whole recording out of memory. Keep optional argument storage separate
    // so a failed candidate can be abandoned before recording any commands.
    bool prepare(unsigned clockCount,Slice &clocks) {
        if (!rec.nativeArguments) {
            rec.nativeArguments=std::make_unique<Upkeep>();
            rec.nativeArguments->begin(rec.device);
        }
        auto &pool=*rec.nativeArguments;
        if (pool.lacksMemory()) return false;
        if (clockCount) {
            clocks=pool.allocate(clockCount*sizeof(uint64_t));
            memset(clocks.contents,0,clockCount*sizeof(uint64_t));
        }
        for (auto &j:jobs) {
            StageArguments args{};
            auto data=pool.copy(&j.shape,sizeof j.shape);
            args.setAddress(data.address,sizeof j.shape,0);
            for (unsigned i=0;i<j.count;i++) args.setAddress(j.buffers[i].address,j.buffers[i].length,i+1);
            shader::Grid dimensions{};
            uint32_t places[shader::imageblockMemory+1]={};
            j.table=args.write(pool,j.pipeline->_kernel,{.grid=&dimensions,.threadgroup=places});
            if (!j.table) return false;
        }
        return !pool.lacksMemory();
    }
    void emit(VkCommandBuffer cmd) {
        if (resources) rec.upkeep.retain(resources);
        rec.nativeBytes+=bytes;
        bool first=true;
        for (auto &j:jobs) {
            if (!first) {
                Barrier barrier;
                barrier.add(bit(UnitCompute),bit(UnitCompute));
                record(cmd,barrier);
            }
            first=false;
            auto *p=j.pipeline;
            rec.upkeep.retain(p);
            uint64_t table=j.table;
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p->_pipeline);
            vkCmdPushConstants(cmd,rec.device->_gpu->layout,VK_SHADER_STAGE_ALL,
                               shader::recordAddressOffset(shader::Stage::Compute),sizeof table,&table);
            adreno::dispatch(cmd,j.dispatch);
        }
    }
};

static bool dispatch(Recording &rec,AdrenoComputePipeline *pipeline,const StageArguments &args,
                     const Constants &constants,const adreno::Dispatch &job,
                     uint64_t *qualification=nullptr) {
    auto c=pipeline->_nativeContract;
    Plan p;
    bool tiled=false;
#ifdef ELDEN_GPU_PROFILE
    if (qualification && c.op==Op::None) {
        const auto &g=job.threadgroups,&t=job.threadsPerThreadgroup;
        if (job.threadsPerGrid[0] || t[0]!=128 || t[1]!=1 || t[2]!=1 ||
            !interleavedProduct(args.shape,g[0],g[1],g[2],p)) return false;
        tiled=true;
        c={};
        c.op=p.transposeLeft ? Op::NN : Op::NT;c.a=28;c.b=29;c.y=2;c.unit=2;
    }
#else
    (void)qualification;
#endif
    const auto &u=pipeline->_kernel.arguments;
    if (c.y>=literal || u.writtenBuffers!=(1u<<c.y) || u.buffersApart || (tiled ? u.threadgroupBuffers!=3 : u.threadgroupBuffers!=0) ||
        u.samplers || u.textures[0] || u.textures[1]) return false;
    uint32_t extent[3];
    for (unsigned i=0;i<3;i++) {
        uint64_t n=job.threadsPerGrid[0] ? job.threadsPerGrid[i] :
            uint64_t(job.threadgroups[i])*job.threadsPerThreadgroup[i];
        if (!n || n>UINT32_MAX) return false;
        extent[i]=uint32_t(n);
    }
    uint32_t seen=0;
    auto read=[&](unsigned s,unsigned offset,uint32_t &value) {
        if (!(u.buffers&(1u<<s))) return false;
        seen|=1u<<s;
        const auto &b=args.buffer(s);
        return !b.memory && !b.offset && !b.stride && constants.read(s,b.start,b.length,offset,value);
    };
    if (tiled) seen=(1u<<23)|(1u<<26);
    else if (!resolve(c,extent,read,p)) return false;
    View v[4];
    unsigned slots[]={c.a,c.b,c.c,c.y};
    for (unsigned i=0;i<4;i++) {
        unsigned s=slots[i];
        if (s==absent) continue;
        if (!(u.buffers&(1u<<s))) return false;
        seen|=1u<<s;
        const auto &b=args.buffer(s);
        auto *m=b.memory;
        if (!m || !m->_tracked || m->_sparse || m->_memoryless || m->_givenUp || m->_surface ||
            b.stride || !b.start || b.start<m->_allocation.address || b.offset>b.length) return false;
        const auto &a=m->_allocation;
        auto delta=b.start-a.address;
        auto bytes=p.elements[i]*c.unit;
        if (delta>a.bytes || b.length>a.bytes-delta || b.bytes()<bytes ||
            b.address()%c.unit || b.address()<b.start || b.address()>UINT64_MAX-bytes) return false;
        if (tiled) {
            bool dense=i==3 || (i==1 && p.transposeLeft);
            if (dense ? b.bytes()!=bytes : b.bytes()-bytes>=2ull*p.pitch) return false;
        }
        v[i]={b.address(),bytes,a.contents ? uintptr_t(a.contents)+delta+b.offset : 0};
        if ((c.op==Op::NN || c.op==Op::NT) && v[i].address%(4*c.unit)) return false;
        for (unsigned j=0;j<i;j++) if (v[i].overlaps(v[j])) return false;
    }
    const bool largeMatrix=matrixTrial(c.op,c.unit,p);
    if (seen!=u.buffers || v[3].length>((largeMatrix ? 64u : 32u)<<20)) return false;
    std::shared_ptr<Cache> cache;
    std::shared_ptr<Decision> decision;
    @synchronized(pipeline) {
        if (!pipeline->_nativeCache) pipeline->_nativeCache=std::make_shared<Cache>(rec.device);
        cache=pipeline->_nativeCache;
        for (auto &d:cache->decisions) if (d->matches(p)) {decision=d;break;}
        if (!decision) {
            if (cache->decisions.size()>=8) return false;
            decision=std::make_shared<Decision>();
            decision->plan=p;
            cache->decisions.push_back(decision);
        }
    }
#ifdef ELDEN_GPU_PROFILE
    // One identifier per pipeline and layout. Jobs submitted before the
    // callback can match the proposal but must still execute the original.
    if (tiled) {
        static std::atomic<uint64_t> next{0};
        @synchronized(pipeline) {
            if (!decision->qualification) decision->qualification=next.fetch_add(1)+1;
            *qualification=decision->qualification;
        }
    }
#endif
    int state=decision->state.load();
    bool probe=state==0;
    if (probe) {
        if (rec.nativeChecks.size()>=4 || !decision->state.compare_exchange_strong(state,1)) return false;
    } else if (state!=2) return false;
    Encoder encoder(rec,cache->pipelines);
    View original=v[3],saved{};
    if (probe) {
        // Decline before the first allocation if the two complete snapshots
        // cannot coexist. Do not cache a temporary shortage as a rejection.
        constexpr size_t budget=224u<<20;
        if (rec.nativeBytes>budget || original.length>(budget-rec.nativeBytes)/2) {
            decision->state=0;
            return false;
        }
        saved=encoder.allocate(original.length,MTLResourceStorageModeShared);
        if (saved.host) v[3]=encoder.allocate(original.length,MTLResourceStorageModeShared);
        if (!saved.host || !v[3].host) {decision->state=0;return false;}
    }
    bool compare=probe && compareTiles(c.op,c.unit,p);
    Tile tile=probe && largeMatrix ? Tile::Block64 : decision->tile;
    auto encode=[&](Tile choice) {
        return encoder.run(c.op,c.unit==2,p,v[0],v[1],v[2],v[3],choice);
    };
    if (!encode(tile)) {
        if (!probe || !largeMatrix) {
            if (probe) decision->state=-1;
            return false;
        }
        // No wide pipeline. Qualify the smaller kernel on its own.
        compare=false;
        tile=Tile::Block32;
        if (!encode(tile)) {decision->state=-1;return false;}
    }
    Slice clocks{};
    if (!encoder.prepare(probe ? (compare ? 6 : 4) : 0,clocks)) {
        if (probe) decision->state=0;
        return false;
    }
    auto cmd=rec.commands();
#ifdef ELDEN_GPU_PROFILE
    // Surround the entire transaction, including the original and copies
    // on a probe. Only route 2 actually publishes an optimized output.
    auto end=rec.gpuProfile.before(rec.upkeep,cmd,pipeline,job,tiled ? args.shape : nullptr,
                                   probe ? 1 : 2,decision->qualification);
#endif
    if (!probe) {
        encoder.emit(cmd);
#ifdef ELDEN_GPU_PROFILE
        if (end) adreno::writeTimestamp(cmd,end,true);
        if (compute::sampleRate()) ++rec.gpuProfile.nativeUsed[unsigned(c.op)];
#endif
        return true;
    }
    // Charge the extra output to the primary encoder's recording budget.
    // If the optional pipeline or its arguments cannot be built, retain
    // the existing single-candidate qualification.
    Encoder alternate(rec,cache->pipelines);
    View second{};
    if (compare) {
        auto scratch=encoder.allocate(original.length,MTLResourceStorageModeShared);
        if (scratch.host && alternate.run(c.op,true,p,v[0],v[1],v[2],scratch,Tile::Block32) &&
            alternate.prepare(0,clocks)) second=scratch;
    }
    // The original writes the application's result on the qualification
    // dispatch. Snapshot before later commands can overwrite it. Time the
    // computations separately, excluding the qualification-only copy.
    Barrier all;
    all.add(everyUnit,everyUnit);
    record(cmd,all);
    adreno::writeTimestamp(cmd,clocks.address,true);
    adreno::dispatch(cmd,job);
    adreno::writeTimestamp(cmd,clocks.address+8,true);
    record(cmd,all);
    adreno::copy(cmd,original.address,saved.address,original.length);
    record(cmd,all);
    adreno::writeTimestamp(cmd,clocks.address+16,true);
    encoder.emit(cmd);
    adreno::writeTimestamp(cmd,clocks.address+24,true);
    record(cmd,all);
    if (second) {
        adreno::writeTimestamp(cmd,clocks.address+32,true);
        alternate.emit(cmd);
        adreno::writeTimestamp(cmd,clocks.address+40,true);
        record(cmd,all);
    }
#ifdef ELDEN_GPU_PROFILE
    if (end) adreno::writeTimestamp(cmd,end,true);
    if (compute::sampleRate()) ++rec.gpuProfile.nativeProbe[unsigned(c.op)];
#endif
    auto result=v[3];
    unsigned unit=c.unit;
    auto op=c.op;
    auto ticket=std::make_shared<ProbeLifetime>(decision);
    rec.nativeChecks.push_back(^(bool ok) {
        unsigned winner=ok ? selectCandidate(reinterpret_cast<const void *>(saved.host),
            reinterpret_cast<const void *>(result.host),reinterpret_cast<const void *>(second.host),
            unit,saved.length/unit,clocks.contents) : 0;
        Tile chosen=winner==2 ? Tile::Block32 : tile;
        if (winner) ticket->decision->tile=chosen;
        ticket->decision->state.store(winner ? 2 : -1);
#ifdef ELDEN_GPU_PROFILE
        if (compute::sampleRate()) {
            uint64_t ticks[6]={};
            if (ok) memcpy(ticks,clocks.contents,(second ? 6 : 4)*sizeof(uint64_t));
            unsigned width=!winner || chosen==Tile::Automatic ? 0 : chosen==Tile::Block32 ? 32 : 64;
            bool valid=winner || (ok && agrees(reinterpret_cast<const void *>(saved.host),
                                    reinterpret_cast<const void *>(result.host),unit,saved.length/unit));
            fprintf(stderr,"NATIVE op=%u size=%llu selected=%d ticks=%llu,%llu tile=%u alternate=%llu valid=%u qual=%llu\n",
                    unsigned(op),saved.length,int(winner!=0),ticks[1]-ticks[0],ticks[3]-ticks[2],
                    width,ticks[5]-ticks[4],unsigned(valid),ticket->decision->qualification);
        }
#else
        (void)op;
#endif
    });
    return true;
}
} // namespace elden::native
