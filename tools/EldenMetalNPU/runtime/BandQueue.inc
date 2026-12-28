// SPDX-License-Identifier: BSD-2-Clause-Patent
// Called with the producer guard held. Keep all dependencies local to
// the original dispatch. A later consumer cannot run until every band
// has a DSP receipt, its store fence and a passing GPU witness.
template<class Submit,class Channel>
bool executeBands(const Segment &s,adreno::Device *gpu,adreno::Queue *queue,Submit &submit,Channel &dma) {
    const auto &p=s.product;
    const unsigned n=s.packets,parts=Balance::chunks(p);
    const int state=s.balance->bandsQualified.load();
    if (state<0 || !p.halfOutput || p.rows!=height || p.bands<2 || p.bands>4 ||
        !n || n>4 || !parts || n!=parts*((p.columns+tile-1)/tile) ||
        !s.prefix || !s.commands || !s.conversion.contents || !s.stamps.contents) return false;
    const bool audit=!state || mode()==Mode::Audit;
    for (unsigned b=0;b<p.bands;b++)
        if (!s.prepares[b] || !(audit ? s.checks[b] : s.stores[b])) return false;
    const uint64_t first=dma.serial+1;
    if constexpr (traceQueue) {
        const auto cost=s.balance->readCosts();
        fprintf(stderr,"LOAD %u %u %u %u %u %u %u %u %u %u\n",p.rows*p.bands,p.columns,p.depth,
                unsigned(cost.gpu),unsigned(cost.packet),s.balance->occupancy.load(),
                s.balance->conversionUs.load(),s.balance->fenceUs.load(),p.gpuColumns,n*p.bands);
    }
    uint64_t last=0,service=0,v[16][ELDEN_QFIELDS]={};
    uint64_t start[16]={},stop[16]={};
    auto join=[&](uint64_t f) {
        return f && adreno::wait(gpu,queue,f,UINT64_MAX) && !adreno::lost(gpu) && !adreno::newestFault(queue);
    };
    auto abort=[&] {
#ifndef ELDEN_NPU_RELEASE
        disabled=true;
#endif
        if (last) (void)join(last);
        (void)dma.drain();
        if constexpr (traceQueue) fprintf(stderr,"QUEUE fallback at %llu\n",(unsigned long long)dma.serial);
        return false;
    };
    auto send=[&](VkCommandBuffer a,VkCommandBuffer b=nullptr) {
        const VkCommandBuffer commands[]={a,b};
        auto fence=submit(commands,b ? 2u : 1u,false);
        if (fence) last=fence;
        return fence;
    };
    for (unsigned b=0;b<p.bands;b++) {
#ifdef ELDEN_NPU_RELEASE
        if (!dma.begin(n)) return abort();
#endif
        if (!b) {
            const auto pack=send(s.prepares[0]);
            if (!pack || !send(audit ? s.commands : s.prefix) || !join(pack)) return abort();
        }
        for (unsigned j=0;j<n;j++) {
            start[b*n+j]=mach_absolute_time();
            if (!dma.post(j,s.geometry[j])) return abort();
        }
        for (unsigned j=0;j<n;j++) {
            const auto i=b*n+j;
            if (!dma.pop(v[i]) || v[i][0]!=first+i) return abort();
            stop[i]=mach_absolute_time();
            service+=v[i][5]+v[i][6]+v[i][7];
        }
        // Commit the store and the following input pack in one ordered
        // submission. Both reuse the same private per-lease DMA ranges.
        auto next=b+1<p.bands ? s.prepares[b+1] : nullptr;
        if (!send(audit ? s.checks[b] : s.stores[b],next) || !join(last)) return abort();
    }
    const auto done=mach_absolute_time();
    const auto *raw=static_cast<const uint8_t *>(s.conversion.contents);
    const unsigned records=p.bands*n;
    const auto *stats=raw+32*records;
    double rms=0,peak=0;
    bool valid=true;
    for (unsigned j=parts-1;j<records;j+=parts) {
        double norm=0,diff=0,maximum=0;
        for (unsigned i=0;i<p.rows;i++) {
            float row[4];
            memcpy(row,stats+16*(j*p.rows+i),sizeof row);
            valid&=row[3]==0 && std::isfinite(row[2]);
            norm+=row[0];diff+=row[1];maximum=std::max(maximum,double(row[2]));
        }
        // Validate every column panel separately. Later bands have no
        // overlapping prefix; their independent SIMD sample must pass.
        double rel=std::sqrt(diff/std::max(1e-30,norm));
        valid&=std::isfinite(rel) && std::isfinite(norm) && norm>0 && rel<=0.001 &&
            maximum<=0.002*std::sqrt(norm)+0.0001;
        rms=std::max(rms,rel);peak=std::max(peak,maximum);
    }
    if (!valid) s.balance->bandsQualified=-1;
    else if (audit) s.balance->bandsQualified=1;
    const uint64_t end=mach_absolute_time();
    uint64_t stamps[2]{},initial=0;
    memcpy(stamps,s.stamps.contents,sizeof stamps);
    memcpy(&initial,raw,sizeof initial);
    auto a=adreno::hostTime(gpu,stamps[0]),z=adreno::hostTime(gpu,stamps[1]);
    auto begin=adreno::hostTime(gpu,initial);
    const uint64_t elapsed=begin && begin<=a && a<z && z<=end ? micros(end-begin) : 0;
    const uint64_t prefix=z>a ? micros(z-a) : 0;
    if (valid && elapsed && mode()==Mode::Parallel)
        s.balance->observeBands(p,audit,n,prefix,service,elapsed);
    if constexpr (traceQueue) {
        uint64_t convert=0;
        for (unsigned i=0;i<records;i++) {
            uint64_t t[4]{};
            memcpy(t,raw+32*i,(i+1)%parts ? 16 : 32);
            for (auto &tick:t) if (tick) tick=micros(adreno::hostTime(gpu,tick));
            const auto pack=t[1]>=t[0] ? t[1]-t[0] : 0;
            const auto store=t[3]>=t[2] ? t[3]-t[2] : 0;
            convert+=pack+store;
            fprintf(stderr,"PHASE %llu %llu %llu %llu %llu\n",v[i][0],t[0],t[1],t[2],t[3]);
            fprintf(stderr,"SLOT %llu %u %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
                v[i][0],i%n,pack,store,micros(start[i]),micros(stop[i]),v[i][1],v[i][2],v[i][3],
                v[i][4],v[i][5],v[i][6],v[i][7],v[i][8],v[i][9],t[0]);
        }
        fprintf(stderr,"BANDS %llu bands=%u slots=%u gpu_rows=%u submits=%u prefix_us=%llu convert_us=%llu service_us=%llu total_us=%llu\n",
            first,p.bands,n,p.gpuRows(),p.bands+2,prefix,convert,service,elapsed);
        fprintf(stderr,"RING %llu %u %u %u %u %u %u %u %llu %llu %llu %llu %llu %llu %llu %.8g %.8g\n",
            first,records,p.bands*p.rows,p.columns,p.depth,p.gpuColumns,unsigned(audit),unsigned(valid),
            micros(a),micros(z),micros(stop[n-1]),micros(done),micros(end),micros(end-done),0ull,rms,peak);
        fprintf(stderr,"ALLOC %s\n",audit || !valid ? "gpu" : "split");
        fprintf(stderr,"TILES %llu 0",first);
        for (unsigned i=0;i<records;i++) fprintf(stderr," %u",s.geometry[i%n]);
        fprintf(stderr,"\n");
    }
    return audit || valid;
}
