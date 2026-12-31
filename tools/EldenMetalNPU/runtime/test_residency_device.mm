// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run with the isolated profile, then check unmap/remap events in stderr.
// No application, model or system changes required.
#import <Metal/Metal.h>
#include <cassert>
#include <atomic>
#include <mach/mach.h>
#include <mach/mach_vm.h>

int main(int argc, char **) {
    const bool callback = argc == 1;
    mach_vm_address_t allocation = 0;
    constexpr size_t bytes = 1 << 20, words = bytes / sizeof(uint32_t);
    std::atomic<unsigned> callbacks{};
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        assert(gpu && [gpu supportsFamily:MTLGPUFamilyApple7]);
        NSError *error = nil;
        id<MTLLibrary> library = [gpu newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "kernel void check_input(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],"
             "uint i [[thread_position_in_grid]]) { dst[i] = src[i] * 17u + 5u; }"
            options:nil error:&error];
        id<MTLComputePipelineState> pipeline =
            [gpu newComputePipelineStateWithFunction:[library newFunctionWithName:@"check_input"] error:&error];
        assert(pipeline && !error);
        id<MTLCommandQueue> queues[] = {[gpu newCommandQueue], [gpu newCommandQueue]};
        mach_vm_address_t address = 0;
        assert(mach_vm_allocate(mach_task_self(), &address, bytes, VM_FLAGS_ANYWHERE) == KERN_SUCCESS);
        allocation = address;
        auto data = reinterpret_cast<void *>(address);
        for (unsigned i = 0; i < words; ++i) static_cast<uint32_t *>(data)[i] = i + 37;
        auto *count = &callbacks;
        void (^cleanup)(void *, NSUInteger) = ^(void *p, NSUInteger n) {
            assert(n == bytes && p == data);
            ++*count;
            assert(mach_vm_deallocate(mach_task_self(), address, n) == KERN_SUCCESS);
        };
        if (!callback) cleanup = nil;
        id<MTLBuffer> input = [gpu newBufferWithBytesNoCopy:data length:bytes options:MTLResourceStorageModeShared
            deallocator:cleanup];
        assert(input);
        @autoreleasepool {
            auto abandoned = [queues[0] commandBuffer];
            auto encoder = [abandoned computeCommandEncoder];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder endEncoding];
            // No commit. The lease must retire when the recording dies.
        }
        uint64_t exposed = 0;
        for (unsigned round = 0; round < 10; ++round) {
            @autoreleasepool {
                if (round == 8) exposed = input.gpuAddress;
                id<MTLBuffer> output[2];
                id<MTLCommandBuffer> commands[2];
                for (unsigned j = 0; j < 2; ++j) {
                    output[j] = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    commands[j] = [queues[j] commandBuffer];
                    auto encoder = [commands[j] computeCommandEncoder];
                    [encoder setComputePipelineState:pipeline];
                    [encoder setBuffer:input offset:0 atIndex:0];
                    [encoder setBuffer:input offset:0 atIndex:0];
                    [encoder setBuffer:output[j] offset:0 atIndex:1];
                    [encoder dispatchThreads:MTLSizeMake(words,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [encoder endEncoding];
                }
                [commands[1] commit];
                if (round % 2) [commands[0] commit];
                for (int j = 1; j >= 0; --j) {
                    if (!j && !(round % 2)) [commands[0] commit];
                    [commands[j] waitUntilCompleted];
                    assert(commands[j].status == MTLCommandBufferStatusCompleted);
                    const auto *out = static_cast<const uint32_t *>(output[j].contents);
                    for (unsigned i = 0; i < words; ++i) assert(out[i] == (i + 37) * 17 + 5);
                }
                if (round >= 8) assert(exposed && exposed == input.gpuAddress);
                assert(!callbacks);
            }
        }
    }
    if (!callback) assert(mach_vm_deallocate(mach_task_self(), allocation, bytes) == KERN_SUCCESS);
    assert(callbacks == unsigned(callback));
    printf("device: 20/20 outputs match, exposed address stable, callbacks=%u\n", callbacks.load());
}
