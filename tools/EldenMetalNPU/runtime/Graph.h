// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <vector>

namespace elden::compute {
// Only coalesce commands that touch independent DMA slots. A store
// consumes all depth slices of a column panel. Never issue a partial
// batch if an allocation failed while recording its commands.
template<class Command> struct PanelCommands {
    Command items[4]{};
    unsigned count=0;
    template<class Get> bool collect(unsigned slots,unsigned depthSlices,Get get) {
        count=0;
        if (!slots || slots>4 || !depthSlices || slots%depthSlices) return false;
        for (unsigned j=depthSlices-1;j<slots;j+=depthSlices) {
            auto cb=get(j);
            if (!cb) return false;
            items[j/depthSlices]=cb;
        }
        count=slots/depthSlices;
        return true;
    }
};

// Tracked buffer ranges in the process address space. A read/read overlap is the only
// overlap that can cross a dispatch without creating a dependency.
struct AccessRegion {
    const void *base;
    uint64_t bytes;
    bool write;
};
struct GraphNode {
    std::vector<AccessRegion> regions;
    bool linked=false;
    // A measured projection may run entirely on the GPU
    // only if it fits behind an independent DSP wave. Charging the
    // full dispatch avoids treating a small verification grid as free.
    double gpuUs=0,slackUs=0;
    void measure(const Product &p,const Balance &balance,unsigned packets) {
        const auto costs=balance.readCosts();
        if (!packets || !costs.gpu || !costs.packet || !p.qualification ||
            p.qualification->load()<=0 || p.halfOutput) return;
        gpuUs=costs.duration(p,p.columns);
        // Only DSP service overlaps the prefix. Leave headroom and
        // exclude queue stalls, DMA packing and stores from the budget.
        slackUs=std::max(0.,0.8*packets*costs.packet-costs.duration(p,p.gpuColumns));
    }
    bool add(Span s,bool write) {
        if (!s.bytes || !s.covers(s.bytes)) return false;
        regions.push_back({s.base,s.bytes,write});
        return true;
    }
    bool depends(const GraphNode &other) const {
        for (const auto &a:regions)
            for (const auto &b:other.regions)
                if ((a.write || b.write) && !apart(a.base,a.bytes,b.base,b.bytes)) return true;
        return false;
    }
};

// A schedule for the entire visible submission. Opaque work, events,
// encoder boundaries and surfaces cut it into independent regions.
// Every GPU move remains after its last conflicting predecessor, even
// if that predecessor is replayed. Keep original order within a lane.
struct ComputeGraph {
    struct Entry {
        std::vector<size_t> gpu;
        bool sent=false,assigned=false;
        double remaining=0;
    };
    std::vector<Entry> entries;
    template<class Parts> explicit ComputeGraph(const Parts &parts) {
        bool active=false;
        for (const auto &part:parts) if (part.segment->packets) {active=true; break;}
        if (!active || mode()!=Mode::Parallel) return;
        entries.resize(parts.size());
        size_t first=0,prior=0;
        bool open=false;
        auto clean=[](const auto *s) {
            return s->commands && !s->call && s->waits.empty() && s->signals.empty() &&
                   !s->comparison.state && !s->batchReady;
        };
        for (size_t j=0;j<parts.size();++j) {
            const auto *s=parts[j].segment;
            if (s->graph.regions.empty()) continue;
            if (!clean(s)) {open=false;continue;}
            if (!open || !s->graph.linked || j!=prior+2 ||
                parts[prior].recording!=parts[j].recording || !clean(parts[j-1].segment)) {
                first=j;
                open=true;
            }
            prior=j;
            entries[j].remaining=s->graph.slackUs;
            if (j==first || (s->packets && !s->graph.gpuUs)) continue;
            // Walk the region back to the last true read/write edge.
            // Never cross an unexamined node on very large graphs.
            size_t best=j;
            for (size_t k=j;k>first && j-k<8192;) {
                k-=2;
                const auto *older=parts[k].segment;
                if (s->graph.depends(older->graph)) break;
                if (older->packets && !entries[k].assigned &&
                    (!s->packets || s->graph.gpuUs<=entries[k].remaining)) best=k;
            }
            if (best!=j) {
                entries[best].gpu.push_back(j);
                entries[j].assigned=true;
                // Unpriced ordinary work can overlap as before, but
                // consumes any remaining room for a whole projection.
                entries[best].remaining=s->packets ? entries[best].remaining-s->graph.gpuUs : 0;
            }
        }
    }
    bool sent(size_t p) const {return !entries.empty() && entries[p].sent;}
    bool hasWork(size_t p) const {return !entries.empty() && !entries[p].gpu.empty();}
};
} // namespace elden::compute
