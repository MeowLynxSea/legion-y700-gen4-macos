// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "GpuRig.h"
#include "AllocationProfile.h"

using S = GpuAllocationStage;
using elden::allocation::Request;

int main() {
    {
        Rig rig(10 * Page, 2 * Page);
        Client client(rig);
        constexpr uint64_t address = 0x12345000;
        const GpuBoCreate pages{address, Page, GpuBoPages, 0};
        auto check = [&](GpuBoCreate create, S stage, IOReturn expected) {
            Request trace(create.source == GpuBoPages ? "nocopy" : "private_buffer", create.bytes, Page);
            trace.called = true;
            trace.boBytes = create.bytes;
            auto &result = trace.reply;
            result.status = rig.device.createBo(client.c, &client.task, create, &result.created, &result);
            CHECK(result.status == expected && result.stage == stage);
            CHECK((result.created.handle != 0) == !expected);
            if (expected) {
                GpuBoCreated plain{};
                CHECK(client.create(&plain, create) == expected && !plain.handle);
            }
            trace.finish(!result.status, "allocate", 6 * Page);
            return result;
        };
        check({0, 0, GpuBoNew, 0}, S::Validate, kIOReturnBadArgument);
        auto denied = check({0, 9 * Page, GpuBoNew, 0}, S::Charge, kIOReturnNoResources);
        CHECK(denied.available == 8 * Page && denied.wired == 0 && denied.budget == 10 * Page);
        check(pages, S::Descriptor, kIOReturnNoMemory);
        client.task.place(address, Page);
        auto &object = *client.task.at[address];
        object.refused = true;
        check(pages, S::Prepare, kIOReturnNoMemory);
        object.refused = false;
        // Occupy the VA pool without allocating any physical backing.
        GpuRange occupied{};
        constexpr uint64_t start = UINT64_C(1) << 29;
        CHECK(!rig.space.reserveAt(&occupied, start, (UINT64_C(1) << 39) - start));
        check(pages, S::VaCapacity, kIOReturnNoResources);
        CHECK(!object.wired);
        rig.space.release(&occupied);
        // Enough total space, but the next aligned start is outside the pool.
        GpuSpace small;
        uint64_t root = 0;
        CHECK(!small.prepare({39, 36, UINT64_C(1) << 39, start, start + 2 * Page}, &root));
        CHECK(!small.reserveAt(&occupied, start, Page));
        GpuRange gap{};
        GpuAllocationReply probe{};
        CHECK(small.reserve(&gap, Page, 0, &probe) == kIOReturnNoResources && probe.stage == S::VaGap);
        small.release(&occupied);
        object.read_only = true;
        auto imported = check(pages, S::Done, 0);
        CHECK(imported.available == 8 * Page && object.wired == 1);
        auto made = check({0, Page + 1, GpuBoNew, GpuBoNoCpu}, S::Done, 0);
        CHECK(made.charged == 2 * Page && made.wired == Page && made.available == 7 * Page);
        CHECK(!rig.device.closeHandle(client.c, imported.created.handle));
        CHECK(!rig.device.closeHandle(client.c, made.created.handle));
        rig.settle();
        CHECK(!object.wired);
        Request outer("heap", Page, Page);
        {
            Request inner("remap", Page, Page);
            CHECK(Request::active == (elden::allocation::enabled() ? &inner : nullptr));
            inner.finish(false, "import", 6 * Page, uint32_t(kIOReturnNoMemory));
        }
        CHECK(Request::active == (elden::allocation::enabled() ? &outer : nullptr));
        outer.finish(false, "heap_backing", 6 * Page);
    }
    {
        constexpr uint64_t heap = 3ULL << 30;
        Rig rig(8ULL << 30, 1ULL << 30);
        Client client(rig);
        const GpuBoCreate create{0, heap, GpuBoNew, GpuBoNoCpu};
        const auto baseline = ram.resident();
        auto attempt = [&](bool early, size_t limit, IOReturn expected) {
            GpuHeapTableReply result{};
            auto &a = result.allocation;
            contiguousLimit = limit;
            const auto rc = rig.device.createBo(client.c, &client.task, create, &a.created,
                                                &a, early ? &result.missingPages : nullptr);
            contiguousLimit = SIZE_MAX;
            CHECK(rc == expected && a.charged == heap && a.wired == 0);
            CHECK(a.budget == (8ULL << 30) && a.available == (7ULL << 30));
            CHECK(a.stage == (rc ? S::TableGrowth : S::Done));
            CHECK(early ? result.missingPages > 0 && result.missingPages != UINT64_MAX
                        : result.missingPages == UINT64_MAX);
            if (rc) CHECK(!a.created.handle && !a.created.iova);
            else {
                CHECK(a.created.handle && a.created.bytes == heap);
                CHECK(!rig.device.closeHandle(client.c, a.created.handle));
            }
            rig.settle();
            if (rc) CHECK(ram.resident() == baseline);
            else CHECK(ram.resident() <= baseline + 4096);
        };
        // Reject every chunk size after wiring, then even before wiring.
        // Both failures must release the full charge and the unpublished VA.
        attempt(false, baseline + 4096, kIOReturnNoMemory);
        attempt(true, 0, kIOReturnNoMemory);
        attempt(true, baseline + 4096, kIOReturnSuccess);
        // A warmed range also works with the original ordering.
        attempt(false, 0, kIOReturnSuccess);
    }
    HostShutdown();
    return failures != 0;
}
