// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "ComputeResidency.h"
#include <mach/mach.h>
#include <mach/mach_vm.h>

namespace elden::residency {
// Keep a right to the original VM object, without wiring it or mapping an
// extra copy. A nil client deallocator cannot be used as a lifetime token.
// Even if a client replaces the VA, the old object ID cannot be recycled.
class PageOwner {
    mach_port_t port = MACH_PORT_NULL;
public:
    PageOwner() = default;
    PageOwner(const PageOwner &) = delete;
    ~PageOwner() {
        if (MACH_PORT_VALID(port)) mach_port_deallocate(mach_task_self(), port);
    }
    bool retain(uintptr_t start, uint64_t bytes) {
        memory_object_size_t size = bytes;
        return mach_make_memory_entry_64(mach_task_self(), &size, start, VM_PROT_READ,
                                         &port, MACH_PORT_NULL) == KERN_SUCCESS &&
               size == bytes && MACH_PORT_VALID(port);
    }
};

enum class Phase { Admission, Retained, Restore, Release };

// V2 has the full object ID but no wired-page count. Admit only private
// anonymous pages. After that, the memory entry and IOKit itself make
// them appear shared. Require exclusive ownership again before each drop.
inline Identity privatePages(uintptr_t start, uint64_t bytes, Phase phase = Phase::Admission,
                             Identity enrolled = {}, const char **reason = nullptr) {
    if (!start || !bytes || bytes > UINTPTR_MAX - start) return {};
    mach_vm_address_t base = start;
    mach_vm_size_t length = 0;
    natural_t depth = 0;
    vm_region_submap_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &base, &length, &depth,
            reinterpret_cast<vm_region_recurse_info_t>(&info), &count) != KERN_SUCCESS ||
        count < VM_REGION_SUBMAP_INFO_V2_COUNT_64 || base > start || start - base >= length ||
        bytes > length - (start - base) || info.is_submap || !(info.protection & VM_PROT_READ) ||
        !info.object_id_full || info.offset > UINT64_MAX - (start - base)) return {};
    if (info.external_pager || info.shadow_depth || info.user_wired_count) {
        if (reason) *reason = info.external_pager ? "external" : "shadow_or_wired";
        return {};
    }
    const Identity current{info.object_id_full, info.offset + (start - base)};
    const bool haveWired = count >= VM_REGION_SUBMAP_INFO_V3_COUNT_64;
    if (phase == Phase::Admission) {
        if (info.share_mode == SM_PRIVATE && info.ref_count == 1 && (!haveWired || !info.pages_wired))
            return current;
        if (reason) *reason = "shared";
        return {};
    }
    if (current != enrolled || info.share_mode != SM_TRUESHARED) return {};
    // A previous BO can still be pending kernel retirement. Restoring this
    // very same retained object is safe. An additional reference at release
    // instead makes the mapping permanent.
    if (phase == Phase::Restore) return current;
    const unsigned expected = phase == Phase::Release ? 3 : 2;
    if (info.ref_count != expected) return {};
    if (haveWired && info.pages_wired &&
        (phase != Phase::Release || uint64_t(info.pages_wired) * vm_page_size != bytes)) return {};
    return current;
}
} // namespace elden::residency
