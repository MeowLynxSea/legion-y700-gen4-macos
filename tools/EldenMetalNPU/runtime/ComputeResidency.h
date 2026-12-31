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
    std::mutex lock;
    size_t users = 0;
    bool permanent, mapped = true;

public:
    void keep() {
        std::lock_guard guard(lock);
        permanent = true;
    }
    Mapping(uintptr_t base, uint64_t bytes, Identity identity)
        : start(base), size(bytes), original(identity), permanent(!identity.object) {
        auto &all = registry();
        std::lock_guard guard(all.lock);
        for (Mapping *other : all.live) {
            if (base >= other->start ? base - other->start < other->size : other->start - base < bytes) {
                permanent = true;
                other->keep();
            }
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

// A Recording is built before submission and retained by the queue through
// the final event/segment. Each recording holds one strong reference per
// buffer, independent of how often the encoder binds it or a slot is reused.
class RecordedUses {
    std::unordered_map<Mapping *, std::function<void()>> releases;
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
        for (auto &entry : releases) entry.second();
        releases.clear();
    }
};
} // namespace elden::residency
