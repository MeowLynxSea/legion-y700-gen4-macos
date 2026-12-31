// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#if !defined(ELDEN_GPU_PROFILE) || !defined(ELDEN_ISOLATED_COMPARE)
#error "Direct compute residency is confined to the isolated GPU profile"
#endif
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace elden::residency {
inline bool enabled() {
    static const bool value = [] {
        const char *s = std::getenv("ELDEN_PROFILE_RESIDENCY");
        return s && !std::strcmp(s, "1");
    }();
    return value;
}

// A failed GPU retirement disables further unmaps for this process. An
// already idle import still has to be restored before any subsequent use.
inline std::atomic<bool> stopped{false};

struct Identity {
    uint64_t object = 0, offset = 0;
    bool operator==(const Identity &) const = default;
};

// Register the entire page span, including padding and non-candidate imports.
// An overlap disqualifies both views for their remaining lifetimes. Nothing
// in this table is a cache of GPU addresses or owns the client's memory.
class Mapping {
    struct Registry {
        std::mutex lock;
        std::vector<Mapping *> live;
    };
    static Registry &registry() {
        static Registry *all = new Registry; // clients can die during static destruction
        return *all;
    }
    const uintptr_t start;
    const uint64_t size;
    const Identity original;
    const void *const file;
    const uintptr_t data;
    const uint64_t length;
    static bool overlaps(uintptr_t a, uint64_t n, uintptr_t b, uint64_t m) {
        return a >= b ? a - b < m : b - a < n;
    }
    std::mutex lock;
    size_t users = 0;
    bool permanent, mapped = true;

public:
    void keep() {
        std::lock_guard guard(lock);
        permanent = true;
    }
    Mapping(uintptr_t base, uint64_t bytes, Identity identity,
            const void *group = nullptr, uintptr_t address = 0, uint64_t count = 0)
        : start(base), size(bytes), original(identity), file(group), data(address), length(count),
          permanent(!identity.object) {
        auto &all = registry();
        std::lock_guard guard(all.lock);
        for (Mapping *other : all.live) {
            if (!overlaps(base, bytes, other->start, other->size)) continue;
            // Two disjoint slices of the same verified file can share the
            // padding page. Each descriptor owns its own pin on that page.
            if (file && file == other->file && length && other->length &&
                !overlaps(data, length, other->data, other->length)) continue;
            permanent = true;
            other->keep();
        }
        all.live.push_back(this);
    }
    Mapping(const Mapping &) = delete;
    ~Mapping() {
        auto &all = registry();
        std::lock_guard guard(all.lock);
        std::erase(all.live, this);
    }

    template<class Restore>
    bool acquire(bool escape, Restore restore) {
        std::lock_guard guard(lock);
        if (escape || stopped.load()) permanent = true;
        if (!mapped) {
            if (!restore(original)) return false;
            mapped = true;
        }
        if (!escape) ++users;
        return true;
    }

    template<class Check, class Drop>
    void retire(Check identity, Drop drop) {
        std::lock_guard guard(lock);
        if (!users) { stopped.store(true); return; }
        if (--users || permanent || stopped.load()) return;
        if (identity(original) != original) {
            permanent = true;
            return;
        }
        drop();
        mapped = false;
    }
};

// File views detach the retired descriptor under the mapping lock, then
// close that exact descriptor after checking the other views in this recording.
using Retired = std::vector<std::function<void()>>;

// A Recording is built before submission and retained by the queue through
// the final event/segment. Each recording holds one strong reference per
// buffer, independent of how often the encoder binds it or a slot is reused.
class RecordedUses {
    std::unordered_map<Mapping *, std::function<void(Retired &)>> releases;
public:
    RecordedUses() = default;
    RecordedUses(const RecordedUses &) = delete;
    ~RecordedUses() { finish(); } // abandoned before commit
    template<class Hold, class Release>
    bool bind(Mapping *key, Hold hold, Release release) {
        if (releases.contains(key)) return true;
        if (!hold()) return false;
        releases.emplace(key, std::move(release));
        return true;
    }
    void escape() {
        for (auto &entry : releases) entry.first->keep();
    }
    void finish() {
        Retired retired;
        for (auto &entry : releases) entry.second(retired);
        for (auto &close : retired) close();
        releases.clear();
    }
};
} // namespace elden::residency
