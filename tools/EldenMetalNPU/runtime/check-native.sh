#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Run on a quiet device. The counts belong to the whole service.
set -euo pipefail
cd "${1:?path to built probes}"
app=/Applications/EldenStatus.app/Contents/MacOS/EldenStatus
unset DYLD_INSERT_LIBRARIES DYLD_LIBRARY_PATH
[[ "$("$app" --npu-status)" == "NPU=0 "* ]]
trap '"$app" --npu-off' EXIT
boot=$(sysctl -n kern.boottime)
window_counts() {
    local report
    report=$(printf D | /usr/bin/nc -U -w 2 /var/run/elden-npu-control-v1.sock)
    [[ "$report" =~ ^wired=([0-9]+)\ staged=([0-9]+)\ switches=([0-9]+)\ refused=([0-9]+)\ active=[01]$ ]]
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${BASH_REMATCH[4]}"
}
vector_counts() {
    local report
    report=$(printf V | /usr/bin/nc -U -w 2 /var/run/elden-npu-control-v1.sock)
    report=${report%%$'\n'*}
    [[ "$report" =~ ^hvx\ calls=([0-9]+).*\ reports=([0-9]+)\ invalid=([0-9]+) ]]
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${BASH_REMATCH[3]}"
}
counts=$(window_counts)
read -r wired staged refused <<< "$counts"
check_steps() {
    local expected="$1" before after direct copies failures
    shift
    before=$("$app" --npu-status | awk -F'[= ]' '{print $4}')
    "$@"
    after=$("$app" --npu-status | awk -F'[= ]' '{print $4}')
    counts=$(window_counts)
    read -r direct copies failures <<< "$counts"
    [[ "$copies" == "$staged" && "$failures" == "$refused" ]]
    (( direct - wired == after - before ))
    wired=$direct
    printf '%s requests before=%s after=%s\n' "$*" "$before" "$after"
    [[ "$before" =~ ^[0-9]+$ && "$after" =~ ^[0-9]+$ ]]
    if (( expected )); then (( after > before )); else (( after == before )); fi
}
for mode in off on off; do
    expected=0
    if [[ "$mode" == on ]]; then expected=1; fi
    [[ "$("$app" --npu-"$mode")" == "NPU=$expected "* ]]
    check_steps "$expected" ./simdprobe
    check_steps "$expected" ./simdprobe --scalar
    check_steps "$expected" ./planeprobe
    check_steps "$expected" ./gridprobe
    check_steps "$expected" ./convprobe
    check_steps 0 ./standardprobe mps 1024 3 --changing
    # TurnipMetal 1.3 exposes Apple7 independently of NPU routing.
    check_steps 0 ./mpslayouts 1
    check_steps 0 ./ordinary metal
    # Vector calibration may execute both accelerators while retaining
    # the faster GPU reference. A completed probe is not an adoption.
    before_v=$(vector_counts)
    check_steps "$expected" ./vectorprobe
    after_v=$(vector_counts)
    if (( expected )); then
        read -r calls reports invalid <<< "$before_v"
        read -r now checked bad <<< "$after_v"
        (( now > calls && now - calls == checked - reports && bad == invalid ))
    else
        [[ "$after_v" == "$before_v" ]]
    fi
done
[[ $(sysctl -n kern.boottime) == "$boot" ]]
echo "PASS native Metal, SIMD, reductions, batch, replay and GPU controls"
