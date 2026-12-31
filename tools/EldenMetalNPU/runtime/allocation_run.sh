#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Run inside an idle, authorized test environment. An administrator can
# monitor the service while the actual workload runs as its non-root owner.
# Current directory contains trialdriver and select.dylib. Only wai sees them.
set -euo pipefail
umask 077
ulimit -c 0
export LC_ALL=C
[[ $# == 2 || ( $# == 3 && ( $3 == --heap-pair || $3 == --matrix-pair ) ) ]] || { echo 'usage: bash allocation_run.sh MODEL_DIR NEW_RESULTS [--heap-pair|--matrix-pair]' >&2; exit 64; }
model=$(cd "$1" && pwd)
owner=$(stat -f %u "$model/wai")
[[ $owner != 0 && ( $EUID == 0 || $EUID == "$owner" ) ]] || exit 77
lab=$PWD
bundle=/System/Library/Extensions/TurnipMetal.bundle/Contents
status=/Applications/EldenStatus.app/Contents/MacOS/EldenStatus
mkdir "$2"
if [[ $EUID == 0 ]]; then chmod 711 "$2"; fi
out=$(cd "$2" && pwd -P)
unset ELDEN_PROFILE_NATIVE ELDEN_PROFILE_TILED ELDEN_PROFILE_RESIDENCY ELDEN_PROFILE_HEAP_TABLES
identity() {
    (
        cd "$model"
        codesign --verify --strict ./wai || exit 1
        find ./*.mlmodelc -type f -exec sha256sum {} + | sort || exit 1
        sha256sum wai vocab.json merges.txt || exit 1
        sha256sum "$lab"/{trialdriver,select.dylib} "$bundle"/{MacOS/TurnipMetal,Resources/libAdrenoCompiler.dylib,Resources/compiler.identity} || exit 1
        uname -r
        sysctl -n kern.boottime
    ) | sha256sum | awk '{print $1}'
}
npu_off() { "$status" --npu-status | grep -E '^NPU=0( |$)' >/dev/null; }
sample() {
    date +%s
    sysctl -n machdep.sm8750_gpu_max_mhz machdep.sm8750_gpu_recovery
    sysctl -n machdep.sm8750_gpu_memory | sed -n '1p'
}
stop() { echo "STOP $name $1" >&2; exit 75; }
unsafe() {
    grep -Eq '(faults|recoveries|lost|jobs_failed|jobs_replayed|failures|watchdog) [1-9]|LOST' "$mon"
}
# A logged-in owner may leave the device unattended. Require a stable
# console and three minutes without HID input throughout the measurement.
console=$(stat -f %u /dev/console)
idle() {
    [[ $console == 0 || $console == "$owner" ]] || return 1
    [[ $(stat -f %u /dev/console) == "$console" ]] || return 1
    ioreg -rc IOHIDSystem | awk '/"HIDIdleTime" = [0-9]+$/ {n++; if ($NF < 180000000000) busy=1}
                                END {exit (!n || busy)}'
}
steps=1
rate=0
baseline=
order=(a1 b1 b2 a2)
if [[ ${3:-} == --heap-pair ]]; then order=(b1 b2); fi
# Both arms keep identical heap and residency settings. Only the second
# enters compute qualification. Record every routed grid without its inputs.
if [[ ${3:-} == --matrix-pair ]]; then
    order=(original fallback)
    steps=15
    rate=1
fi
for name in "${order[@]}"; do
    idle || stop busy
    if pgrep -x wai >/dev/null || ! npu_off; then exit 75; fi
    # New paths can trigger a fresh ~6 GiB compiled cache plus temporary
    # packages. Leave headroom, never remove any existing application cache.
    for volume in "$out" "$model"; do
        kib=$(df -Pk "$volume" | awk 'NR==2 {print $4}')
        [[ $kib =~ ^[0-9]+$ && $kib -ge 10485760 ]] || stop low_disk
    done
    dir="$out/$name"
    mkdir "$dir"
    ln -s "$model"/*.mlmodelc "$model"/{wai,vocab.json,merges.txt} "$lab/trialdriver" "$dir/"
    if [[ $EUID == 0 ]]; then chown "$owner" "$dir"; fi
    log="$out/$name.log"
    mon="$out/$name.mon"
    identity >"$out/$name.id"
    cmp "$out/${order[0]}.id" "$out/$name.id"
    idle && ! pgrep -x wai >/dev/null && npu_off || stop busy
    run=(/usr/bin/time -p env)
    if [[ $EUID == 0 ]]; then run=(sudo -n -Hu "#$owner" "${run[@]}"); fi
    flags=(-u ELDEN_PROFILE_ORIGINAL -u ELDEN_NATIVE_CONTROL -u ELDEN_PROFILE_NATIVE -u ELDEN_PROFILE_TILED
           ELDEN_PROFILE_RATE=$rate ELDEN_PROFILE_ALLOC=1)
    original=1
    if [[ $name == fallback ]]; then original=0; else flags+=(ELDEN_PROFILE_ORIGINAL=1 ELDEN_NATIVE_CONTROL=1); fi
    if [[ $steps == 15 || ${3:-} == --heap-pair ]]; then flags+=(ELDEN_PROFILE_HEAP_TABLES=1); fi
    mode=0
    if [[ $steps == 15 || $name == b* ]]; then flags+=(ELDEN_PROFILE_RESIDENCY=1); mode=1; fi
    sample >"$mon"
    grep -q '^lost 0 recoveries 0 ' "$mon" && grep -q 'faults 0$' "$mon" || exit 75
    if unsafe; then stop counters; fi
    (
        cd "$dir"
        set +e
        "${run[@]}" "${flags[@]}" DYLD_INSERT_LIBRARIES="$lab/select.dylib" ./wai "$steps" 2>&1 |
            awk '/^GPUTABLES / || /^GPURESIDENT / || /^GPUALLOC(_CONFIG)? / || /^GPUPROFILE / || /^real [0-9.]+$/ {print}
                 /^TEST Metal driver: ExperimentAdrenoDevice / {print "ISOLATED"}
                 $3=="steps," && $4=="seed" && $6=="CFG" {print "INPUT", $2,$5,$7}
                 /^GPUCB |^NATIVEJOB |^NATIVE / {print}
                 $2=="Step" && $4=="UNet" && $6=="OK" {
                     if ($3=="1/1") print "UNET" $5 "_OK"
                     else print "UNET" $5 "_OK", $3, $1
                     fflush()
                 }
                 $2=="Saved" {print "SAVED", $1}'
        result=("${PIPESTATUS[@]}")
        [[ ${result[1]} == 0 ]] || exit 74
        set -e
        png=(./*.png)
        if [[ ${#png[@]} == 1 && -s ${png[0]} && ! -L ${png[0]} ]]; then
            sha256sum "${png[0]}" | awk '{print "PNG_SHA256=" $1}'
            echo PNG_OK
        fi
        if [[ -f last.f32 && ! -L last.f32 && $(stat -f %z last.f32) == 262144 ]]; then
            sha256sum last.f32 | awk '{print "LATENT_SHA256=" $1}'
        fi
        echo "RESULT=${result[0]}"
    ) >"$log" &
    job=$!
    while kill -0 "$job" 2>/dev/null; do
        sleep 3
        sample >>"$mon"
        if unsafe || ! idle || ! npu_off; then
            # Only stop this series' own workload, never a different session.
            for pid in $(pgrep -x wai || true); do
                if lsof -a -d cwd -p "$pid" -Fn | grep -Fxq "n$dir"; then kill -TERM "$pid" || true; fi
            done
            wait "$job" || true
            stop interrupted
        fi
    done
    wait "$job"
    sleep 3
    sample >>"$mon"
    npu_off
    grep -qx "GPUALLOC_CONFIG residency=$mode original=$original gpu_only=1" "$log"
    grep -qx "GPUPROFILE apple7=1 rate=$rate" "$log"
    grep -qx ISOLATED "$log"
    grep -Fqx "INPUT $steps 70017, 5.5," "$log"
    if unsafe; then stop counters; fi
    if grep -Eq '^GPURESIDENT state=stopped|kind=remap .* ok=0' "$log"; then stop remap; fi
    if [[ $steps == 15 || ${3:-} == --heap-pair ]] && ! grep -qx 'RESULT=0' "$log"; then stop heap_failure; fi
    if grep -qx 'RESULT=0' "$log"; then
        awk -v n="$steps" '/^UNET/ {
            if ($1!="UNET" (i%2+1) "_OK" || (n>1 && $2!=(int(i/2)+1) "/" n)) exit 1
            ++i
        } END {if (i!=2*n) exit 1}' "$log" && grep -q '^SAVED ' "$log" || stop incomplete
        if [[ $name == fallback ]]; then
            grep -q '^GPUCB .*seen=[1-9]' "$log" || stop missing_trace
            if grep -Eq '^GPUCB .*(redirected=[1-9]|ok=0)|^NATIVEJOB .*used=[1-9]' "$log"; then stop unexpected_route; fi
        fi
        for key in LATENT PNG; do
            [[ $(grep -Ec "^${key}_SHA256=[a-f0-9]{64}$" "$log") == 1 ]] || stop missing_output
        done
        digest=$(grep -E '^(PNG|LATENT)_SHA256=' "$log")
        [[ -z $baseline || $baseline == "$digest" ]] || stop different_output
        baseline=$digest
    elif ! grep -Eq '^GPUALLOC .* ok=0 ' "$log"; then
        stop unexplained_failure
    fi
done
identity >"$out/end.id"
cmp "$out/${order[0]}.id" "$out/end.id"
