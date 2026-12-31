// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "ComputePages.h"
#include <iterator>
#include <libproc.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

namespace elden::residency {
// Many no-copy imports can be disjoint slices of one file mapping. Hold
// the original object, not its pages, and account even for small imports.
// A reference not explained by this mapping or our own IOKit descriptors
// vetoes release. Paths and VM identifiers never leave the process.
class FileView {
    struct Region {
        mach_vm_address_t base = 0;
        mach_vm_size_t length = 0;
        uint64_t object = 0, offset = 0;
        int protection = 0;
        bool operator==(const Region &) const = default;
    };
    struct Backing {
        Region region;
        PageOwner owner;
        const void *device = nullptr;
        size_t mapped = 0;
        size_t closed = 0; // upper bound only, never subtracted from observed references
        bool shared = false;
    };
    struct Registry {
        std::mutex mutex;
        std::unordered_map<uint64_t, std::weak_ptr<Backing>> objects;
    };
    static Registry &registry() {
        static auto *state = new Registry;
        return *state;
    }

    static bool inspect(uintptr_t start, uint64_t bytes, Region &region, unsigned &mode, unsigned &refs) {
        if (!start || !bytes || bytes > UINTPTR_MAX - start) return false;
        natural_t depth = 0;
        vm_region_submap_info_data_64_t info{};
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        region.base = start;
        if (mach_vm_region_recurse(mach_task_self(), &region.base, &region.length, &depth,
                reinterpret_cast<vm_region_recurse_info_t>(&info), &count) != KERN_SUCCESS ||
            count < VM_REGION_SUBMAP_INFO_V2_COUNT_64 || info.is_submap || !info.external_pager ||
            info.user_wired_count || info.shadow_depth || !info.object_id_full ||
            !(info.protection & VM_PROT_READ) || (info.protection & VM_PROT_EXECUTE) ||
            region.base > start || start - region.base >= region.length ||
            bytes > region.length - (start - region.base) || info.offset > UINT64_MAX - region.length) return false;
        region.object = info.object_id_full;
        region.offset = info.offset;
        region.protection = info.protection;
        mode = info.share_mode;
        refs = info.ref_count;
        return true;
    }

    static bool ordinaryFile(const Region &region) {
        proc_regionwithpathinfo info{};
        if (proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, region.base, &info, sizeof info) != sizeof info)
            return false;
        const auto &file = info.prp_vip.vip_vi.vi_stat;
        return info.prp_prinfo.pri_address == region.base && info.prp_prinfo.pri_size == region.length &&
               S_ISREG(file.vst_mode) && file.vst_size > 0 &&
               region.offset + region.length <= mach_vm_round_page(uint64_t(file.vst_size));
    }
    std::shared_ptr<Backing> backing;
    const uintptr_t start;
    const uint64_t bytes;
    bool mapped = false;
    FileView(std::shared_ptr<Backing> b, uintptr_t address, uint64_t span)
        : backing(std::move(b)), start(address), bytes(span) {}
public:
    FileView(const FileView &) = delete;
    ~FileView() { if (mapped) closing(); }
    static std::unique_ptr<FileView> open(uintptr_t start, uint64_t bytes, const void *device, const char **reason) {
        auto &state = registry();
        std::lock_guard lock(state.mutex);
        Region region;
        unsigned mode, refs;
        if (!inspect(start, bytes, region, mode, refs)) return {};
        auto it = state.objects.find(region.object);
        auto group = it == state.objects.end() ? nullptr : it->second.lock();
        if (!group) {
            // On Darwin an exclusively mapped vnode has one pager and one
            // map reference. COW, other devices and pre-shared objects stay out.
            if (mode != SM_PRIVATE || refs != 2) { *reason = "external_shared"; return {}; }
            if (!ordinaryFile(region)) { *reason = "external_unverified"; return {}; }
            group = std::make_shared<Backing>();
            group->region = region;
            group->device = device;
            Region held;
            if (!group->owner.retain(region.base, region.length) ||
                !inspect(start, bytes, held, mode, refs) || held != region || refs != 3 ||
                (mode != SM_SHARED && mode != SM_TRUESHARED)) {
                *reason = "external_owner";
                return {};
            }
            std::erase_if(state.objects, [](const auto &item) { return item.second.expired(); });
            state.objects[region.object] = group;
        }
        if (group->device != device || group->region != region) group->shared = true;
        if (group->shared) { *reason = "external_alias"; return {}; }
        return std::unique_ptr<FileView>(new FileView(group, start, bytes));
    }

    const void *group() const { return backing.get(); }
    Identity identity() const {
        const auto &r = backing->region;
        return {r.object, r.offset + (start - r.base)};
    }
    void imported() {
        std::lock_guard lock(registry().mutex);
        ++backing->mapped;
        mapped = true;
    }
    void closing() {
        std::lock_guard lock(registry().mutex);
        --backing->mapped;
        ++backing->closed;
        mapped = false;
    }
    template<class Close>
    void detach(Retired &retired, Close close) {
        // Keep this descriptor in the count until the actual close. A
        // concurrent acquire can now import a different descriptor, even
        // on this same view. Never read the live allocation from the batch.
        retired.emplace_back([group = backing, close] {
            {
                std::lock_guard lock(registry().mutex);
                --group->mapped;
                ++group->closed;
            }
            close();
        });
        mapped = false; // caller holds this view's Mapping lock
    }
    Identity check(Phase phase, bool *retried = nullptr) const {
        // closeHandle schedules a sweep. The previous descriptor can still
        // own its reference when the next slice retires. Wait only for a
        // bounded excess after a known close, never while holding the file
        // registry. Each retry must prove the entire identity again.
        constexpr useconds_t delays[] = {100, 400, 1600};
        for (unsigned attempt = 0; ; ++attempt) {
            {
                std::lock_guard lock(registry().mutex);
                Region current;
                unsigned mode, refs;
                if (!inspect(start, bytes, current, mode, refs) || current != backing->region ||
                    (mode != SM_SHARED && mode != SM_TRUESHARED)) return {};
                if (phase != Phase::Release) return identity();
                if (backing->shared || !mapped) return {};
                const size_t expected = 3 + backing->mapped;
                if (refs == expected) {
                    backing->closed = 0;
                    return identity();
                }
                if (refs < expected || refs - expected > backing->closed || attempt == std::size(delays))
                    return {};
            }
            if (retried) *retried = true;
            usleep(delays[attempt]);
        }
    }
};
} // namespace elden::residency
