// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host Metal smoke test for actual asynchronous compute and VM inspection.
// This is not the Y700 driver's BO backend or a test of the original model.
#import <Metal/Metal.h>
#include "ComputePages.h"
#include <cassert>
#include <sys/mman.h>
#include <unistd.h>

using namespace elden::residency;
constexpr NSUInteger bytes = 1 << 20;
constexpr NSUInteger words = bytes / sizeof(uint32_t);
static const char *source = R"(
#include <metal_stdlib>
using namespace metal;
kernel void calculate(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * 17u + 5u;
})";

static void externalAliases() {
    FILE *file = std::tmpfile();
    assert(file && !ftruncate(fileno(file), bytes));
    void *first = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    void *other = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fileno(file), 0);
    assert(first != MAP_FAILED && other != MAP_FAILED);
    for (auto address : {first, other}) {
        const char *reason = "unknown";
        assert(!privatePages(uintptr_t(address), bytes, Phase::Admission, {}, &reason).object);
        assert(!std::strcmp(reason, "external"));
    }
    assert(!munmap(first, bytes) && !munmap(other, bytes));
    fclose(file);
}

static void replacedObject() {
    mach_vm_address_t base = 0;
    assert(mach_vm_allocate(mach_task_self(), &base, bytes, VM_FLAGS_ANYWHERE) == KERN_SUCCESS);
    *reinterpret_cast<volatile uint32_t *>(base) = 1;
    const auto original = privatePages(base, bytes);
    PageOwner owner;
    assert(original.object && owner.retain(base, bytes));
    assert(privatePages(base, bytes, Phase::Retained, original) == original);
    // A deliberately replaced region at the same address and of the same
    // size must never pass a restore check, even with a new memory entry.
    const auto old = base;
    assert(mach_vm_allocate(mach_task_self(), &base, bytes, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) == KERN_SUCCESS);
    assert(old == base);
    *reinterpret_cast<volatile uint32_t *>(base) = 2;
    PageOwner replacement;
    assert(replacement.retain(base, bytes));
    assert(!privatePages(base, bytes, Phase::Restore, original).object);
    assert(mach_vm_deallocate(mach_task_self(), base, bytes) == KERN_SUCCESS);
}

int main() {
    externalAliases();
    replacedObject();
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [gpu newLibraryWithSource:@(source) options:nil error:&error];
        id<MTLComputePipelineState> pipeline =
            [gpu newComputePipelineStateWithFunction:[library newFunctionWithName:@"calculate"] error:&error];
        assert(pipeline && !error);
        id<MTLCommandQueue> queues[] = {[gpu newCommandQueue], [gpu newCommandQueue]};
        void *data = nullptr;
        assert(!posix_memalign(&data, vm_page_size, bytes));
        for (unsigned i = 0; i < words; ++i) static_cast<uint32_t *>(data)[i] = i + 37;
        const auto base = uintptr_t(data);
        const auto initial = privatePages(base, bytes);
        assert(initial.object && !privatePages(base, UINT64_MAX).object);
        assert(!privatePages(0, bytes).object);
        PageOwner owner;
        assert(owner.retain(base, bytes));
        assert(!privatePages(base, bytes).object);
        assert(privatePages(base, bytes, Phase::Retained, initial) == initial);
        Mapping mapping(base, bytes, initial);
        unsigned imports = 0, drops = 0;
        id<MTLBuffer> buffer;
        auto restore = [&](Identity idBefore) {
            if (privatePages(base, bytes, Phase::Restore, idBefore) != idBefore) return false;
            buffer = [gpu newBufferWithBytesNoCopy:data length:bytes options:MTLResourceStorageModeShared deallocator:nil];
            ++imports;
            return buffer != nil;
        };
        assert(restore(initial));
        Identity other = initial;
        other.offset += vm_page_size;
        assert(!privatePages(base, bytes, Phase::Restore, other).object);
        for (unsigned round = 0; round < 8; ++round) {
            @autoreleasepool {
                RecordedUses holds[2];
                id<MTLBuffer> output[2];
                id<MTLCommandBuffer> commands[2];
                for (unsigned j = 0; j < 2; ++j) {
                    assert(holds[j].bind(&mapping, [&] { return mapping.acquire(false, restore); }, [&] {
                        mapping.retire([&](Identity id) { return privatePages(base, bytes, Phase::Release, id); }, [&] { buffer = nil; ++drops; });
                    }));
                    output[j] = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    commands[j] = [queues[j] commandBuffer];
                    auto enc = [commands[j] computeCommandEncoder];
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:buffer offset:0 atIndex:0];
                    [enc setBuffer:output[j] offset:0 atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(words,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [enc endEncoding];
                }
                [commands[1] commit];
                if (round % 2) [commands[0] commit];
                for (int j = 1; j >= 0; --j) {
                    if (!j && !(round % 2)) [commands[0] commit];
                    [commands[j] waitUntilCompleted];
                    assert(commands[j].status == MTLCommandBufferStatusCompleted);
                    const auto *out = static_cast<const uint32_t *>(output[j].contents);
                    for (unsigned i = 0; i < words; ++i) assert(out[i] == (i + 37) * 17 + 5);
                    holds[j].finish();
                    if (j) assert(buffer);
                }
            }
        }
        assert(imports == 8 && drops == 8 && !buffer);
        std::printf("host Metal: 16/16 outputs match, %u imports, %u drops, %u live\n", imports, drops, buffer != nil);
        buffer = nil;
        free(data);
    }
}
