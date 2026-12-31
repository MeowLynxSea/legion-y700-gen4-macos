// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "AllocationProfile.h"
#include "backend/kernel.h"
#include <mutex>
#include <unistd.h>

namespace elden::allocation {
// A GiB of leaf translations can need a full 2 MiB table chunk. Only
// ordinary heap backing is eligible, never imported or memoryless storage.
inline bool prepareHeap(const Request &trace, const GpuBoCreate &bo) {
    return heapTables() && !std::strcmp(trace.kind, "heap") &&
           bo.source == GpuBoNew && !bo.object && !(bo.flags & ~(GpuBoCached | GpuBoNoCpu)) &&
           bo.bytes >= GpuHeapTableThreshold && bo.bytes <= kernel::info().max_bo_bytes &&
           bo.bytes <= kernel::info().budget_bytes;
}

// On the original ABI a temporary sparse BO creates the translation tables
// without wiring a full heap. Never expose this BO. Close is asynchronous:
// the kernel may choose a different VA for the real, fully charged allocation.
struct TableHint {
    inline static std::mutex gate;
    std::unique_lock<std::mutex> lock;
    GpuBoCreated temporary{};
    int status = 0;

    int prepare(uint64_t bytes) {
        lock = std::unique_lock(gate);
        status = kernel::call(GpuMethodBoCreate, GpuBoCreate{0, bytes, GpuBoNew, GpuBoSparse}, &temporary);
        if (status) return 0; // advisory only, still try the ordinary request
        status = kernel::call(GpuMethodClose, GpuHandle{temporary.handle});
        // Give the asynchronous sweeper one bounded opportunity to return
        // the range. Correctness never relies on this wait or VA reuse.
        if (!status) usleep(20000);
        return status;
    }
    void report(uint64_t bytes, const void *out, int rc) const {
        if (!lock.owns_lock() || !enabled()) return;
        const char *same = "unknown";
        if (!status && !rc)
            same = static_cast<const GpuBoCreated *>(out)->iova == temporary.iova ? "1" : "0";
        std::fprintf(stderr, "GPUTABLES path=sparse bytes=%s prepare_rc=%u same_va=%s rc=%u\n",
                     Number(bytes).value, unsigned(status), same, unsigned(rc));
    }
};
} // namespace elden::allocation
