// SPDX-License-Identifier: MIT
#pragma once
#include "gpu_abi.h"

// Private, opt-in reply for a matched isolated kernel and driver. Ordinary
// clients use the original structure size and the original IOReturn.
constexpr uint64_t GpuAllocationProbeV1 = UINT64_C(0x454c44414c4c0001);
enum class GpuAllocationStage : uint32_t {
    Unknown, Validate, Charge, Buffer, Descriptor, Prepare, Spans, Reserve,
    VaCapacity, VaGap, VaMetadata, Map, CpuMap, Handle, Done, TableGrowth, TableClose
};
struct GpuAllocationReply {
    GpuBoCreated created{};
    uint64_t available = UINT64_MAX;  // before this charge, after dynamic reserve
    uint64_t wired = UINT64_MAX;
    uint64_t charged = UINT64_MAX;
    uint64_t budget = UINT64_MAX;
    GpuAllocationStage stage = GpuAllocationStage::Unknown;
    int32_t status = 0;
};
static_assert(sizeof(GpuAllocationReply) == 72);

// V2 requests early translation table growth. Only an explicitly opted-in
// heap uses this reply size. A V1 diagnostic request keeps the old ordering.
constexpr uint64_t GpuHeapTablesV2 = UINT64_C(0x454c44414c4c0002);
constexpr uint64_t GpuHeapTableThreshold = UINT64_C(1) << 30;
struct GpuHeapTableReply {
    GpuAllocationReply allocation{};
    uint64_t missingPages = UINT64_MAX;
};
static_assert(sizeof(GpuHeapTableReply) == 80);
