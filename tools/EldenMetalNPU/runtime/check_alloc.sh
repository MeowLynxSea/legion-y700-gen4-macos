#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Run the real BO core with the pinned project's fake pages and GPU.
set -euo pipefail
runtime=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
if [[ $# == 3 ]]; then
    xcrun clang++ -std=c++20 -Wall -Wextra -Werror -DELDEN_ISOLATED_COMPARE -DELDEN_GPU_PROFILE \
        -I"$2/metal" -I"$3" -framework IOKit "$runtime/test_allocation_call.cpp" -o "$out/call"
    ELDEN_PROFILE_ALLOC=0 "$out/call" 2>"$out/off"
    test ! -s "$out/off"
    ELDEN_PROFILE_ALLOC=1 "$out/call" 2>"$out/on"
    grep -q 'available=unknown .*stage=bo_create rc=3758097085' "$out/on"
    grep -q 'available=521 .*stage=wire_prepare rc=3758097085' "$out/on"
fi
git -C "$1" archive 20f51840c8c2849e208c6e60def9065c5ec51d14 kernel gpu_abi.h tests/kernel | tar -xf - -C "$out"
cd "$out"
git apply --no-index --whitespace=error "$runtime/allocation-kernel.patch"
cp "$runtime"/{GpuAllocationProbe,AllocationProfile}.h "$runtime/test_allocation.cpp" .
mkdir -p host/{IOKit,libkern/c++} obj
for h in IOKit/{IOTypes,IOReturn,IOLib,IOBufferMemoryDescriptor}.h libkern/c++/OSObject.h; do
    echo '#include "GpuHost.h"' > "host/$h"
done
flags=(-O1 -DGPU_HOST_TEST -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
       -isystem host -Itests/kernel/fake -Itests/kernel -Ikernel -Ikernel/ArmSmmu4K -I.)
for f in kernel/ArmSmmu4K/*.c; do
    cc -std=c11 "${flags[@]}" -c "$f" -o "obj/$(basename "$f").o"
done
for f in kernel/Gpu{Device,Memory,Residency,Scheduler,Space,SurfaceCache}.cpp tests/kernel/HostSched.cpp; do
    c++ -std=c++23 "${flags[@]}" -c "$f" -o "obj/$(basename "$f").o"
done
export ASAN_OPTIONS=detect_leaks=0
c++ -std=c++23 "${flags[@]}" -DELDEN_GPU_PROFILE -DELDEN_ISOLATED_COMPARE test_allocation.cpp obj/*.o -pthread -o probe
ELDEN_PROFILE_ALLOC=0 ./probe 2>disabled
test ! -s disabled
ELDEN_PROFILE_ALLOC=1 ./probe 2>enabled || { cat enabled >&2; exit 1; }
grep -q 'available=unknown .*stage=heap_backing rc=unknown' enabled
grep -q 'available=32768 .*stage=wire_prepare rc=3758097085' enabled
! grep -Eq '12345000|305418240' enabled || exit 1
cat enabled
c++ -std=c++23 "${flags[@]}" -DELDEN_GPU_PROFILE -DELDEN_ISOLATED_COMPARE \
    "$runtime/test_residency.cpp" obj/*.o -pthread -o residency
unset ELDEN_PROFILE_RESIDENCY
./residency
ELDEN_PROFILE_RESIDENCY=0 ./residency disabled
ELDEN_PROFILE_RESIDENCY=1 ./residency enabled
for name in gpu-device sparse-memory; do
    c++ -std=c++23 "${flags[@]}" "tests/kernel/$name.cpp" obj/*.o -pthread -o unit
    # GpuHost uses MADV_DONTNEED for zero-fill. Darwin may retain ASan's
    # allocator fill instead. Match the fake device's zero-page contract.
    ASAN_OPTIONS=detect_leaks=0:malloc_fill_byte=0 ./unit
done
