#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Match the arm64e profile plug-in and driver in the synthetic probe only.
set -euo pipefail
ulimit -c 0
if [[ ${1:-} == --build && $# == 6 ]]; then
    src=$(cd "$(dirname "$0")" && pwd)
    mkdir "$6"
    cp "$4"/{libAdrenoCompiler.dylib,compiler.identity} "$5/trialdriver" "$6/"
    flags=(-arch arm64e -mmacosx-version-min=27.0 -std=c++20 -fobjc-arc -O3 -Wall -Wextra -Werror
           -framework Foundation -framework Metal)
    xcrun clang++ "${flags[@]}" -dynamiclib "$src/TrialDevice.mm" -framework IOKit -o "$6/select.dylib"
    xcrun clang++ "${flags[@]}" -DELDEN_GPU_PROFILE=1 -I"$2" -I"$3" -L"$6" \
        -Wl,-rpath,@executable_path -lAdrenoCompiler "$src/test_matrix_fallback.mm" -o "$6/fallback"
    cp "$src/check-paired.sh" "$6/"
    exit
fi
if [[ ${1:-} != --run || $# != 1 || $EUID == 0 ]]; then
    echo 'host: bash check-paired.sh --build TURNIP VULKAN PROFILE_PLUGIN PROFILE_DRIVER NEW_DIR' >&2
    echo 'tablet (ordinary user, inside NEW_DIR): bash check-paired.sh --run' >&2
    exit 64
fi
unset ELDEN_PROFILE_ORIGINAL ELDEN_NATIVE_CONTROL ELDEN_PROFILE_TILED DYLD_LIBRARY_PATH
for arm in forced candidate; do
    if [[ $arm == forced ]]; then export ELDEN_NATIVE_CONTROL=1; else unset ELDEN_NATIVE_CONTROL; fi
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    echo "ARM $arm"
    env DYLD_INSERT_LIBRARIES="$PWD/select.dylib" ELDEN_PROFILE_RATE=1 ./fallback 2>&1 | tee "$log"
    grep -qx 'PROOF strict=0 op=1 gates=0' "$log"
    grep -qx 'PROOF strict=1 op=0 gates=0' "$log"
    grep -qx 'PASS Apple7=1 submitted=10 callbacks=10' "$log"
    awk -v probes="$([[ $arm == forced ]] && echo 0 || echo 2)" '
        /^GPUJOB / {
            ++jobs
            route=(probes && (jobs==1 || jobs==4)) ? 1 : 0
            if ($0 !~ (" route=" route " ")) exit 1
        }
        /^GPUCB / {
            ++buffers
            if ($0 !~ (" seen=1 sampled=1 skipped=0 redirected=" route " ok=1$")) exit 1
        }
        /^NATIVEJOB / {
            ++recognized
            if ($0 !~ (" op=1 recognized=1 probes=" route " used=0 fallback=" (1-route) " ok=1$")) exit 1
        }
        /^NATIVE / {
            ++checks
            if (!route || $0 !~ / selected=0 .* valid=1 /) exit 1
        }
        END {if (jobs!=10 || buffers!=10 || recognized!=5 || checks!=probes) exit 1}
    ' "$log"
    rm -f "$log"
    trap - EXIT
done
echo 'PASS paired profile, two scratch checks, no candidate publication'
