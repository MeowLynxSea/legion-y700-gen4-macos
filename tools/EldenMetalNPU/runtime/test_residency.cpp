// SPDX-License-Identifier: BSD-2-Clause-Patent
// The same mapping and recording lifetimes as the isolated driver, backed
// by the pinned kernel, with the upstream fake IOKit pages and GPU.
#include "GpuRig.h"
#include "ComputeResidency.h"
#include <barrier>
#include <thread>

using namespace elden::residency;
constexpr uint64_t MiB = 1u << 20;
constexpr Identity original{19, 37};

struct Import {
    Client &client;
    const uint64_t base;
    Mapping mapping;
    GpuBoCreated bo{};
    int imports = 0, closes = 0;
    Identity identity = original;
    Import(Client &c, uint64_t address) : client(c), base(address), mapping(address, MiB, original) {
        client.task.place(base, MiB);
        CHECK(restore(original));
    }
    bool restore(Identity expected) {
        if (identity != expected) return false;
        GpuBoCreated fresh{};
        if (client.create(&fresh, {base, MiB, GpuBoPages, 0})) return false;
        ++imports;
        bo = fresh;
        return true;
    }
    void close() {
        CHECK(bo.handle && !client.rig.device.closeHandle(client.c, bo.handle));
        bo = {};
        ++closes;
    }
    bool bind(RecordedUses &uses) {
        return uses.bind(&mapping,
            [&] { return mapping.acquire(false, [&](Identity expected) { return restore(expected); }); },
            [this](Retired &) { mapping.retire([&](Identity) { return identity; }, [&] { close(); }); });
    }
    ~Import() { if (bo.handle && client.c) close(); }
};

static void retireBatch() {
    Mapping views[] = {{4 * MiB, MiB, original}, {5 * MiB, MiB, original}};
    unsigned detached = 0, closed = 0;
    RecordedUses uses;
    for (auto &view : views) {
        CHECK(uses.bind(&view, [&] { return view.acquire(false, [](Identity) { return false; }); },
            [&](Retired &retired) {
                view.retire([](Identity) { return original; }, [&] {
                    CHECK(!closed);
                    ++detached;
                    retired.emplace_back([&] {
                        CHECK(detached == 2);
                        ++closed;
                    });
                });
            }));
    }
    uses.finish();
    uses.finish();
    CHECK(detached == 2 && closed == 2);
}

static void repeated() {
    Rig rig(4 * MiB, MiB);
    Client app(rig);
    const auto q = app.queue();
    Import input(app, 4 * MiB);
    auto &pages = *app.task.at[input.base];
    auto *data = reinterpret_cast<uint32_t *>(pages.bytes);
    constexpr size_t words = MiB / 4;
    for (size_t i = 0; i < words; ++i) data[i] = uint32_t(i * 7 + 41);
    // Reuse one recording container and replay identical command data.
    RecordedUses recording;
    for (int pass = 0; pass < 8; ++pass) {
        CHECK(input.bind(recording) && input.bind(recording));
        const uint64_t va = input.bo.iova;
        RecordedUses pending;
        CHECK(input.bind(pending)); // referenced before submission
        { RecordedUses canceled; CHECK(input.bind(canceled)); }
        const auto gate = app.event();
        const GpuIb ib{va, 16, 0};
        app.submit(q.handle, {{ib}, {}, {{gate.handle, 1}}});
        rig.run();
        CHECK(pages.wired == 1 && input.closes == pass);
        CHECK(!rig.device.signal(app.c, {gate.handle, 1}));
        rig.run();
        recording.finish();
        recording.finish();
        CHECK(input.bo.iova == va && pages.wired == 1);
        app.submit(q.handle, {{ib}});
        rig.run();
        // Check the whole same input via the GPU page walk, not a CPU alias.
        for (size_t i = 0; i < words; ++i) CHECK(rig.load(va + 4 * i) == data[i]);
        pending.finish();
        rig.settle();
        CHECK(!rig.reach(va) && !pages.wired && !rig.device.wiredBytes());
        CHECK(input.closes == pass + 1 && input.imports == pass + 1);
    }
    CHECK(rig.ran.size() == 16 && std::ranges::all_of(rig.ran, [](auto x) { return x == 41; }));
    CHECK(!app.slot(q.fault_slot) && rig.faults.empty());
    std::puts("8 passes: 16 submissions, 8 imports, 8 releases, 0 wired after each, 0 faults");
}

// The exact same IB can be on two queues. Retiring the later submission
// first (even twice) must not drop the earlier waiter's mapping.
static void repeatedSubmission() {
    Rig rig;
    Client app(rig);
    Import input(app, 4 * MiB);
    const auto va = input.bo.iova;
    const GpuIb ib{va, 16, 0};
    *reinterpret_cast<uint32_t *>(app.task.at[input.base]->bytes) = 83;
    const auto first = app.queue(), second = app.queue();
    const auto gate = app.event();
    RecordedUses blocked, ready;
    CHECK(input.bind(blocked) && input.bind(ready));
    app.submit(first.handle, {{ib}, {}, {{gate.handle, 1}}});
    app.submit(second.handle, {{ib}});
    rig.run();
    CHECK(rig.ran.size() == 1 && rig.ran[0] == 83);
    ready.finish();
    ready.finish();
    CHECK(!input.closes && rig.reach(va));
    CHECK(!rig.device.signal(app.c, {gate.handle, 1}));
    rig.run();
    CHECK(rig.ran.size() == 2 && rig.ran[1] == 83);
    blocked.finish();
    rig.settle();
    CHECK(input.closes == 1 && !rig.reach(va) && !rig.device.wiredBytes() && rig.faults.empty());
}

static void pressureAndReuse() {
    Rig rig(4 * MiB, MiB);
    Client app(rig);
    Import first(app, 4 * MiB);
    const auto va = first.bo.iova;
    GpuBoCreated next{};
    const GpuBoCreate request{0, 3 * MiB, GpuBoNew, GpuBoNoCpu};
    CHECK(app.create(&next, request) == kIOReturnNoResources);
    { RecordedUses canceled; CHECK(first.bind(canceled)); }
    rig.settle();
    CHECK(!app.create(&next, request) && next.iova == va);
    RecordedUses reuse;
    CHECK(!first.bind(reuse) && !first.bo.handle); // no budget, slot is still empty
    CHECK(!rig.device.closeHandle(app.c, next.handle));
    rig.settle();
    Import second(app, 8 * MiB);
    CHECK(second.bo.iova == va);
    auto &pages = *app.task.at[first.base];
    pages.refused = true;
    CHECK(!first.bind(reuse) && !first.bo.handle && !pages.wired);
    pages.refused = false;
    CHECK(first.bind(reuse) && first.bo.iova != va);
    rig.store(va + 44, 567);
    rig.store(first.bo.iova + 44, 123);
    CHECK(rig.load(va + 44) == 567 && rig.load(first.bo.iova + 44) == 123);
    reuse.finish();
    rig.settle();
    first.identity.object++;
    CHECK(!first.bind(reuse) && !first.bo.handle && first.imports == 2 && first.closes == 2);
    CHECK(rig.faults.empty());
}

static void conservative() {
    Rig rig;
    Client app(rig);
    for (int test = 0; test < 4; ++test) {
        Import input(app, 4 * MiB);
        RecordedUses uses;
        CHECK(input.bind(uses));
        const auto va = input.bo.iova;
        if (test == 0) uses.escape(); // indirect commands
        if (test == 1) { Mapping alias(input.base + MiB - Page, 2 * Page, {}); }
        if (test == 2) input.identity = {}; // VM sharing changed
        if (test == 3) CHECK(input.mapping.acquire(true, [](Identity) { return false; }));
        uses.finish();
        CHECK(!input.closes && input.bo.iova == va);
        CHECK(input.bind(uses));
        uses.finish();
        CHECK(!input.closes && input.bo.iova == va);
    }
    rig.settle();
    CHECK(!rig.device.wiredBytes());
}

static void concurrent() {
    Mapping mapping(4 * MiB, MiB, original);
    std::barrier sync(8);
    std::atomic<unsigned> opens{0}, closes{0}, errors{0};
    std::vector<std::thread> workers;
    for (int n = 0; n < 8; ++n) workers.emplace_back([&] {
        for (unsigned i = 0; i < 128; ++i) {
            RecordedUses uses;
            if (!uses.bind(&mapping,
                [&] { return mapping.acquire(false, [&](Identity) { ++opens; return true; }); },
                [&](Retired &) { mapping.retire([](Identity) { return original; }, [&] { ++closes; }); })) ++errors;
            sync.arrive_and_wait();
            if (closes != i) ++errors;
            uses.finish();
            sync.arrive_and_wait();
        }
    });
    for (auto &t : workers) t.join();
    CHECK(!errors && opens == 127 && closes == 128);
}

// A racing address query must either prevent the last release, or restore
// first. A second view must never undo this permanent decision.
static void raceWithEscape() {
    for (int round = 0; round < 256; ++round) {
        Mapping input(4 * MiB, MiB, original);
        RecordedUses uses;
        std::atomic<bool> mapped{true}, valid{true};
        auto restore = [&](Identity) { mapped = true; return true; };
        CHECK(uses.bind(&input, [&] { return input.acquire(false, restore); }, [&](Retired &) {
            input.retire([](Identity) { return original; }, [&] { mapped = false; });
        }));
        std::thread last([&] { uses.finish(); });
        std::thread expose([&] { valid = input.acquire(true, restore) && mapped; });
        std::thread alias([] { Mapping view(4 * MiB + 16, MiB, {}); });
        last.join();
        expose.join();
        alias.join();
        CHECK(mapped && valid);
    }
}

static void resetAndExit() {
    Rig rig;
    Client app(rig);
    const auto q = app.queue();
    Import input(app, 4 * MiB);
    *reinterpret_cast<uint32_t *>(app.task.at[input.base]->bytes) = 47;
    RecordedUses uses;
    CHECK(input.bind(uses));
    const auto va = input.bo.iova;
    const GpuIb ib{va, 16, 0};
    app.submit(q.handle, {{ib}});
    rig.hang_at = 47;
    rig.run();
    CHECK(rig.onRing() && rig.reach(va));
    rig.hang_at = 0;
    rig.recover(false); // replay on reset
    CHECK(input.bo.iova == va && input.closes == 0);
    rig.run();
    CHECK(rig.ran.size() == 1 && rig.ran[0] == 47);
    stopped.store(true); // terminal failure, preserve existing mappings
    uses.finish();
    CHECK(input.bo.iova == va && !input.closes);
    app.submit(q.handle, {{ib}});
    app.quit(); // no user-mode completion on process death
    CHECK(rig.reach(va));
    rig.run();
    CHECK(!rig.reach(va) && !rig.device.wiredBytes() && !app.task.at[input.base]->wired && rig.faults.empty());
}

int main(int argc, char **argv) {
    if (argc == 2) return enabled() != (std::strcmp(argv[1], "enabled") == 0);
    CHECK(!enabled());
    retireBatch();
    repeated();
    repeatedSubmission();
    pressureAndReuse();
    conservative();
    concurrent();
    raceWithEscape();
    resetAndExit();
    HostShutdown();
    if (!failures) std::puts("compute residency: ok");
    return failures != 0;
}
