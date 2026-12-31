// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#if !defined(ELDEN_GPU_PROFILE) || !defined(ELDEN_ISOLATED_COMPARE)
#error "Allocation tracing is only for the isolated GPU profile"
#endif
#include "GpuAllocationProbe.h"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace elden::allocation {
inline bool enabled() {
    static const bool on = [] {
        const char *value = std::getenv("ELDEN_PROFILE_ALLOC");
        return value && !std::strcmp(value, "1");
    }();
    return on;
}
inline bool heapTables() {
    static const bool on = [] {
        const char *value = std::getenv("ELDEN_PROFILE_HEAP_TABLES");
        return value && !std::strcmp(value, "1");
    }();
    return on;
}
// Independent of tracing. The old native control still allows vector lowering.
inline bool originalGrid() {
    static const bool on = std::getenv("ELDEN_PROFILE_ORIGINAL") != nullptr;
    return on;
}

inline const char *stageName(GpuAllocationStage stage) {
    using S = GpuAllocationStage;
    switch (stage) {
    case S::Validate: return "validate";
    case S::Charge: return "charge";
    case S::Buffer: return "buffer_object";
    case S::Descriptor: return "descriptor";
    case S::Prepare: return "wire_prepare";
    case S::Spans: return "physical_spans";
    case S::Reserve: return "gpu_va";
    case S::VaCapacity: return "gpu_va_capacity";
    case S::VaGap: return "gpu_va_gap";
    case S::VaMetadata: return "gpu_va_metadata";
    case S::Map: return "smmu_map";
    case S::CpuMap: return "cpu_map";
    case S::Handle: return "handle";
    case S::TableGrowth: return "smmu_table_growth";
    case S::TableClose: return "table_close";
    case S::Done: return "done";
    default: return "unknown";
    }
}

struct Number {
    char value[24] = "unknown";
    explicit Number(uint64_t n) {
        if (n != UINT64_MAX) std::snprintf(value, sizeof value, "%llu", (unsigned long long)n);
    }
};

// Metal and BO creation are synchronous on this thread. Never join events
// by size alone or record an object, address, label or application data.
struct Request {
    inline static thread_local Request *active = nullptr;
    inline static std::atomic<uint64_t> serial{0};
    const char *kind;
    uint64_t bytes, alignment;
    Request *previous;
    GpuAllocationReply reply{};
    uint64_t boBytes = UINT64_MAX;
    bool called = false;

    Request(const char *type, uint64_t size, uint64_t align)
        : kind(type), bytes(size), alignment(align), previous(active) {
        if (enabled() || heapTables()) active = this;
    }
    ~Request() { if (enabled() || heapTables()) active = previous; }
    Request(const Request &) = delete;
    Request &operator=(const Request &) = delete;

    void finish(bool ok, const char *boundary, uint64_t limit,
                uint64_t rc = UINT64_MAX, const char *same = "unknown") const {
        if (!enabled()) return;
        const int saved = errno;
        const char *stage = ok ? "done" : boundary;
        if (!ok && called) {
            if (reply.status) {
                stage = reply.stage == GpuAllocationStage::Unknown ? "bo_create" : stageName(reply.stage);
                rc = uint32_t(reply.status);
            } else if (std::strcmp(boundary, "identity_or_lost")) {
                stage = "after_bo";
            }
        }
        std::fprintf(stderr, "GPUALLOC seq=%s kind=%s bytes=%s align=%s bo_bytes=%s recommended=%s budget=%s "
                     "available=%s wired=%s charge=%s ok=%u stage=%s rc=%s same_va=%s\n",
                     Number(serial.fetch_add(1, std::memory_order_relaxed) + 1).value,
                     kind, Number(bytes).value, Number(alignment).value, Number(boBytes).value,
                     Number(limit).value, Number(reply.budget).value, Number(reply.available).value, Number(reply.wired).value,
                     Number(reply.charged).value, unsigned(ok), stage, Number(ok ? 0 : rc).value, same);
        errno = saved;
    }
};
} // namespace elden::allocation
