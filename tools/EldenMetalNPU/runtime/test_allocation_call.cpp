// SPDX-License-Identifier: BSD-2-Clause-Patent
// Exercise the staged boundary with and without the private reply. No hardware.
#include <cassert>
#include "backend/kernel.h"
#include <GpuAllocationProbe.h>
static size_t expected;
static int calls, code;
static kern_return_t mockCall(io_connect_t, uint32_t, const void*, uint32_t, const void*, size_t, void*, void*, void *out, size_t *size) {
    ++calls;
    assert(*size == expected);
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
}
