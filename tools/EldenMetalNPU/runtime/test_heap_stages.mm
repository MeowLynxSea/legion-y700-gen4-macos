// SPDX-License-Identifier: BSD-2-Clause-Patent
// Idle, isolated test machine only. Neither test submits GPU work.
// "pair" compares two VAs without logging either. "cold" occupies two
// previously warmed ranges with unbacked BOs before asking Metal for a heap.
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include "gpu_abi.h"

namespace {
constexpr uint64_t bytes = 3ULL << 30;
constexpr unsigned lazy = GpuBoNoCpu | GpuBoUnbacked;
io_connect_t conn;

uint64_t pages() {
    uint64_t n = 0;
    size_t size = sizeof n;
    if (sysctlbyname("vm.page_wire_count", &n, &size, nullptr, 0)) std::exit(70);
    return n;
}

void stats() {
    char buf[65536] = {};
    size_t n = sizeof(buf) - 1;
    if (sysctlbyname("machdep.sm8750_gpu_memory", buf, &n, nullptr, 0)) std::exit(70);
    if (auto *end = std::strchr(buf, '\n')) *end = 0;
    unsigned wired, limit, tables;
    const auto *t = std::strstr(buf, "tables ");
    const auto *f = std::strstr(buf, "faults ");
    if (!t || !f || std::strcmp(f, "faults 0") || std::strstr(buf, "LOST") ||
        std::sscanf(buf, "wired %u MiB of %u", &wired, &limit) != 2 ||
        std::sscanf(t, "tables %u KiB", &tables) != 1) std::exit(75);
    std::printf("wired_mib=%u limit_mib=%u tables_kib=%u faults=0\n", wired, limit, tables);
}

int call(GpuMethod method, const void *in, size_t len, void *out, size_t size) {
    size_t n = size;
    int rc = IOConnectCallMethod(conn, method, nullptr, 0, in, len, nullptr, nullptr, out, out ? &n : nullptr);
    return !rc && out && n != size ? int(kIOReturnBadMessageID) : rc;
}

template<class F>
int measure(const char *op, F action) {
    using namespace std::chrono;
    std::atomic<bool> done{}, ready{};
    auto start = pages(), peak = start;
    std::thread observer([&] {
        ready = true;
        while (!done) {
            peak = std::max(peak, pages());
            usleep(500);
        }
    });
    while (!ready) std::this_thread::yield();
    auto t = steady_clock::now();
    int rc = action();
    auto us = duration_cast<microseconds>(steady_clock::now() - t).count();
    auto end = pages();
    done = true;
    observer.join();
    std::printf("stage=%s rc=0x%x us=%lld wired_start=%llu wired_peak=%llu wired_end=%llu\n",
                op, unsigned(rc), us, start, std::max(peak, end), end);
    stats();
    return rc;
}

int create(unsigned flags, GpuBoCreated &bo, const char *op) {
    const GpuBoCreate req{0, bytes, GpuBoNew, flags};
    return measure(op, [&] { return call(GpuMethodBoCreate, &req, sizeof req, &bo, sizeof bo); });
}

int state(GpuBoCreated bo, unsigned value, const char *op) {
    GpuBoState req{bo.handle, value, 0}, before{};
    return measure(op, [&] { return call(GpuMethodBoState, &req, sizeof req, &before, sizeof before); });
}

void drop(GpuBoCreated bo) {
    GpuHandle h{bo.handle};
    if (call(GpuMethodClose, &h, sizeof h, nullptr, 0)) std::exit(74);
    sleep(1);
    stats();
}

int pair(GpuBoCreated first, GpuBoCreated second) {
    GpuBoCreated sparse{}, last{};
    const int rc = state(second, GpuBoKeep, "cold_keep");
    if (!rc) {
        drop(second);
        return 77; // Already warm or sufficient contiguous space. Inconclusive.
    }
    if (rc != int(kIOReturnNoMemory) || state(second, GpuBoKeep, "cold_repeat") != rc) return 72;
    drop(second);
    if (state(first, GpuBoKeep, "warm_keep")) return 73;
    int pressure = create(GpuBoSparse, sparse, "sparse_with_data");
    if (!pressure) drop(sparse);
    if (pressure != rc) return 77;
    if (state(first, GpuBoEmpty, "unwire")) return 74;
    sleep(2);
    if (create(GpuBoSparse, sparse, "sparse_alone")) return 72;
    bool same = sparse.iova == second.iova;
    drop(sparse);
    if (create(lazy, last, "recreate")) return 74;
    same &= last.iova == second.iova;
    std::printf("same_va=%d\n", int(same));
    if (state(last, GpuBoKeep, "after_tables")) return 71;
    drop(last);
    return same ? 0 : 77;
}

int cold(id<MTLDevice> gpu) {
    auto descriptor = [MTLHeapDescriptor new];
    descriptor.size = bytes;
    descriptor.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [gpu newHeapWithDescriptor:descriptor];
    stats();
    std::printf("HEAP_CONTROL bytes=%llu created=%d\n", bytes, int(heap != nil));
    return heap ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 64;
        id<MTLDevice> gpu = nil;
        if (!std::strcmp(argv[1], "cold")) {
            gpu = MTLCreateSystemDefaultDevice();
            if (![gpu supportsFamily:MTLGPUFamilyApple7] ||
                ![NSStringFromClass([gpu class]) isEqualToString:@"ExperimentAdrenoDevice"]) return 77;
        } else if (std::strcmp(argv[1], "pair")) return 64;
        auto port = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
        if (!port || IOServiceOpen(port, mach_task_self(), GpuOpenType, &conn)) return 77;
        IOObjectRelease(port);
        GpuInfo info{};
        if (call(GpuMethodInfo, nullptr, 0, &info, sizeof info) || bytes > info.budget_bytes / 2 ||
            bytes > info.max_bo_bytes) return 77;
        stats();
        GpuBoCreated first{}, second{};
        if (create(lazy, first, "reserve_a") || create(lazy, second, "reserve_b")) return 74;
        int result = gpu ? cold(gpu) : pair(first, second);
        if (gpu) drop(second);
        drop(first);
        IOServiceClose(conn);
        return result;
    }
}
