// SPDX-License-Identifier: BSD-2-Clause-Patent
// Optional isolated control. No inference, no no-copy imports, no submissions.
// Use one process per case. Only request a heap, never fill it.
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (std::strcmp(argv[1], "private") && std::strcmp(argv[1], "shared")) ||
            (std::strcmp(argv[2], "small") && std::strcmp(argv[2], "half"))) return 64;
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || ![gpu supportsFamily:MTLGPUFamilyApple7] ||
            ![NSStringFromClass([gpu class]) isEqualToString:@"ExperimentAdrenoDevice"]) return 77;
        constexpr NSUInteger MiB = 1u << 20;
        const NSUInteger half = gpu.recommendedMaxWorkingSetSize / 2;
        if (half < 64 * MiB || half > 3072 * MiB) return 77;
        auto descriptor = [MTLHeapDescriptor new];
        descriptor.size = !std::strcmp(argv[2], "half") ? half : 64 * MiB;
        descriptor.storageMode = !std::strcmp(argv[1], "private") ? MTLStorageModePrivate : MTLStorageModeShared;
        id<MTLHeap> heap = [gpu newHeapWithDescriptor:descriptor];
        std::printf("HEAP_CONTROL storage=%s bytes=%lu created=%d\n", argv[1], descriptor.size, int(heap != nil));
        return heap ? 0 : 1;
    }
}
