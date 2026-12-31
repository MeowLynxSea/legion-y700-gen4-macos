// SPDX-License-Identifier: BSD-2-Clause-Patent
// Exercise the staged boundary with and without the private reply. No hardware.
#include <cassert>
#include "backend/kernel.h"
#include <GpuAllocationProbe.h>
static size_t expected;
static int calls, code, hintCode, closeCode;
static int sparseCalls, closeCalls, ordinaryCalls;
static kern_return_t mockCall(io_connect_t, uint32_t method, const void*, uint32_t, const void *in, size_t, void*, void*, void *out, size_t *size) {
    ++calls;
    if (method == GpuMethodClose) {
        ++closeCalls;
        assert(!out && static_cast<const GpuHandle *>(in)->handle == 33);
        return closeCode;
    }
    assert(method == GpuMethodBoCreate);
    if (static_cast<const GpuBoCreate *>(in)->flags == GpuBoSparse) {
        ++sparseCalls;
        assert(*size == sizeof(GpuBoCreated));
        static_cast<GpuBoCreated *>(out)->handle = 33;
        return hintCode;
    }
    ++ordinaryCalls;
    assert(*size == expected);
    if (*size == sizeof(GpuHeapTableReply)) {
        auto &r = *static_cast<GpuHeapTableReply *>(out);
        r.allocation.stage = GpuAllocationStage::TableGrowth;
        r.allocation.status = code;
        r.missingPages = 1539;
        return 0;
    }
    if (*size == sizeof(GpuAllocationReply)) {
        auto &r = *static_cast<GpuAllocationReply *>(out);
        r.stage = GpuAllocationStage::Prepare;
        r.status = code;
        r.available = 521;
        r.created.handle = 93;
        return 0;
    }
    return code;
}
#define IOConnectCallMethod mockCall
#include "backend/kernel.cc"
int main() {
    GpuPage page{};
    kernel::facts.page = uintptr_t(&page);
    int n = 0;
    for (auto magic : {UINT64_C(0), GpuAllocationProbeV1}) {
        page.reserved[0] = magic;
        for (int rc : {int(kIOReturnNoMemory), 0}) {
            elden::allocation::Request log("nocopy", 4096, 4096);
            GpuBoCreated made{};
            bool detailed = magic && elden::allocation::enabled();
            expected = detailed ? sizeof(GpuAllocationReply) : sizeof made;
            code = rc;
            int result = kernel::call(GpuMethodBoCreate, GpuBoCreate{65536,4096,GpuBoPages,0}, &made);
            assert(calls == ++n && result == rc);
            assert(made.handle == unsigned(!rc && detailed ? 93 : 0));
            log.finish(!rc, "import", 10000, uint32_t(rc));
        }
    }
    using namespace elden::allocation;
    constexpr auto gib = GpuHeapTableThreshold;
    kernel::facts.budget_bytes = 6 * gib;
    kernel::facts.max_bo_bytes = 8 * gib;
    GpuBoCreate heap{0, 3 * gib, GpuBoNew, GpuBoNoCpu};
    auto check = [&](bool v2, int prepare, int close, int real, const char *kind = "heap") {
        sparseCalls = closeCalls = ordinaryCalls = 0;
        hintCode = prepare;
        closeCode = close;
        code = real;
        page.reserved[1] = v2 ? GpuHeapTablesV2 : 0;
        Request trace(kind, heap.bytes, 4096);
        GpuBoCreated made{};
        bool qualify = heapTables() && !strcmp(kind, "heap") && heap.bytes >= gib && heap.bytes <= 6 * gib;
        bool hint = qualify && !v2;
        bool denied = hint && !prepare && close;
        expected = qualify && v2 ? sizeof(GpuHeapTableReply) :
                   enabled() && page.reserved[0] ? sizeof(GpuAllocationReply) : sizeof made;
        int rc = kernel::call(GpuMethodBoCreate, heap, &made);
        assert(sparseCalls == hint && closeCalls == (hint && !prepare) && ordinaryCalls == !denied);
        assert(rc == (denied ? close : real));
        assert(made.handle != 33);
        trace.finish(!rc, "heap_backing", 6 * gib);
    };
    check(false, 0, 0, 0);
    check(false, kIOReturnNoMemory, 0, 0);
    check(false, 0, kIOReturnIOError, 0);
    check(true, 0, 0, kIOReturnNoMemory);
    check(true, 0, 0, 0);
    check(false, 0, 0, 0, "private_buffer");
    page.reserved[0] = 0;
    check(false, 0, 0, 0);
    check(false, 0, 0, kIOReturnNoMemory);
    check(false, kIOReturnNoMemory, 0, 0);
    heap.bytes = gib - 1;
    check(false, 0, 0, 0);
    heap.bytes = 7 * gib;
    check(true, 0, 0, 0);
}
