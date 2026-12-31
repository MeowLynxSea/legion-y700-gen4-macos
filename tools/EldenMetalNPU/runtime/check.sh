#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# macOS host test only. No socket or tablet connection required.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/accuracy" "$tmp/fallback" "$tmp/layouts" "$tmp/residency" "$tmp/air" "$tmp/check" "$tmp/contract" "$tmp/wave" "$tmp/store" "$tmp/adreno" "$tmp/submission" "$tmp/trace" "$tmp/panel.metal"; rmdir "$tmp"' EXIT
xcrun clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-sanitize-recover=all test_panels.cpp -o "$tmp/check"
"$tmp/check"
xcrun clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-sanitize-recover=all test_wave.cpp -o "$tmp/wave"
"$tmp/wave"
xcrun clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-sanitize-recover=all test_submission.cpp -o "$tmp/submission"
if ! "$tmp/submission" 2>"$tmp/trace"; then
    cat "$tmp/trace" >&2
    exit 1
fi

xcrun clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-sanitize-recover=all test_contract.cpp -o "$tmp/contract"
"$tmp/contract"

# Optional. Requires a real Metal device. Use the exact production source.
if [[ "${1:-}" == --metal ]]; then
    sed -n '/static NSString \*panelSource=/,/^)msl";/{/static NSString/d;/^)msl";/d;p;}' PanelGPU.inc >"$tmp/panel.metal"
    xcrun clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc test_array_store.mm \
        -o "$tmp/store" -framework Metal -framework Foundation
    "$tmp/store" "$tmp/panel.metal"
    xcrun clang++ -std=c++17 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -fobjc-arc test_adreno.mm \
        -o "$tmp/adreno" -framework Metal -framework Foundation
    "$tmp/adreno"
    xcrun clang++ -std=c++17 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -fobjc-arc \
        -DELDEN_MATRIX_AUDIT=1 test_adreno.mm -o "$tmp/adreno" -framework Metal -framework Foundation
    "$tmp/adreno"
    xcrun clang++ -std=c++20 -fobjc-arc -Wall -Wextra -Werror -O1 -DELDEN_ISOLATED_COMPARE \
        -DELDEN_GPU_PROFILE test_residency_metal.mm -framework Foundation -framework Metal -o "$tmp/residency"
    "$tmp/residency"
    flags=(-std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation -framework MetalPerformanceShaders)
    xcrun clang++ "${flags[@]}" MPSLayouts.mm -o "$tmp/layouts"
    "$tmp/layouts" 1
    xcrun clang++ "${flags[@]}" test_matrix_fallback.mm -o "$tmp/fallback"
    "$tmp/fallback"
    xcrun clang++ "${flags[@]}" test_matrix_accuracy.mm -o "$tmp/accuracy"
    # Replay and tile consistency only. The strict audit has its own exit
    # status and must continue to fail if any reference gate is missed.
    "$tmp/accuracy" --steps
fi

# Optional host AIR end-to-end test. Pass the matching pinned source,
# Vulkan headers and the directory with the freshly built arm64e plug-in.
if [[ "${1:-}" == --air || "${1:-}" == --air-profile ]]; then
    flags=(-arch arm64e)
    if [[ "$1" == --air-profile ]]; then flags+=(-DELDEN_GPU_PROFILE=1); fi
    resources=$(cd "$4" && pwd)
    xcrun clang++ "${flags[@]}" -mmacosx-version-min=26.0 -std=c++20 -fobjc-arc -Wall -Wextra -Werror \
        -I"$2" -I"$3" -L"$resources" -Wl,-rpath,"$resources" -lAdrenoCompiler test_native_air.mm \
        -framework Metal -framework Foundation -o "$tmp/air"
    codesign -fs - "$tmp/air"
    "$tmp/air"
fi
