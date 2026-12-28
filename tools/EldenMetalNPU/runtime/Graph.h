// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <vector>

namespace elden::compute {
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
        bool sent=false;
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
            if (j==first || s->packets) continue;
            // Walk the region back to the last true read/write edge.
            // Never cross an unexamined node on very large graphs.
            size_t best=j;
            for (size_t k=j;k>first && j-k<8192;) {
                k-=2;
                const auto *older=parts[k].segment;
                if (s->graph.depends(older->graph)) break;
                if (older->packets) best=k;
            }
            if (best!=j) entries[best].gpu.push_back(j);
        }
    }
    bool sent(size_t p) const {return !entries.empty() && entries[p].sent;}
    bool hasWork(size_t p) const {return !entries.empty() && !entries[p].gpu.empty();}
};
} // namespace elden::compute
