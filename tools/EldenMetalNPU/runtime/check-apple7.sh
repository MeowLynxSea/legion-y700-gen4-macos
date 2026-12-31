#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# On an idle tablet, as root, in an isolated --compare-npu probe directory.
set -euo pipefail
umask 077
ulimit -c 0
app=/Applications/EldenStatus.app/Contents/MacOS/EldenStatus
owner=$(stat -f %u /dev/console)
[[ $EUID == 0 && $owner != 0 && $("$app" --npu-status) == 'NPU=0 panels='* ]]
boot=$(sysctl -n kern.boottime)
mkdir evidence
mkfifo evidence/in
restore=0
cleanup() {
    exec 3>&-
    if ((restore)); then "$app" --npu-off; fi
    rm -f evidence/in
}
trap cleanup EXIT
guard() {
    [[ $(stat -f %u /dev/console) == "$owner" && $(sysctl -n kern.boottime) == "$boot" ]]
    ioreg -rc IOHIDSystem | awk '/"HIDIdleTime" = [0-9]+$/ {n++; if ($NF < 180000000000) busy=1} END {exit (!n || busy)}'
    sysctl -n machdep.sm8750_gpu_recovery | grep '^lost 0 recoveries 0 jobs_replayed 0 jobs_failed 0 failures 0 .*watchdog 0 '
    sysctl -n machdep.sm8750_gpu_memory | sed -n '1p' | grep 'faults 0$'
}
run=(sudo -n -Hu "#$owner" env -u TEST_GPU_ONLY DYLD_INSERT_LIBRARIES="$PWD/select.dylib")
read_state() {
    local line
    line=$("$app" --npu-"$1")
    echo "$1 $line"
    [[ $line == "NPU=$2 panels="* ]]
    panels=$(awk -F'[= ]' '{print $4}' <<< "$line")
    [[ $panels =~ ^[0-9]+$ ]]
}
probe() {
    local log="evidence/$mode-$1.log" rc=0 expected=$2
    shift 2
    "${run[@]}" ${opt[@]+"${opt[@]}"} "$@" >"$log" 2>&1 || rc=$?
    echo "$log rc=$rc"
    tail -1 "$log"
    [[ $rc == "$expected" ]]
    grep -q '^TEST Metal driver: ExperimentAdrenoDevice ' "$log"
    grep -qx "COMPUTE apple7=1 route=$route" "$log"
}
guard
"${run[@]}" ./gridprobe --step <evidence/in >evidence/grid.log 2>&1 &
pid=$!
exec 3>evidence/in
round=0
for mode in missing denied allowed restored; do
    guard
    opt=()
    route=0
    state=0
    case $mode in
        denied) restore=1; read_state on 1; state=1; route=1; opt=(TEST_GPU_ONLY=1) ;;
        allowed) state=1; route=5 ;;
        restored) read_state off 0; restore=0 ;;
    esac
    read_state status "$state"
    initial=$panels
    probe layout 0 ./mpslayouts 1
    [[ $(grep -c 'completed=1 bad=0$' "evidence/$mode-layout.log") == 16 ]]
    grep -qx 'MPS Apple7=1 maxThreads=1024' "evidence/$mode-layout.log"
    probe fallback 0 ./matrix-fallback
    probe real 16 ./standardprobe real 1024 1
    grep -qx 'PASS Apple7=1 submitted=10 callbacks=10' "evidence/$mode-fallback.log"
    read_state status "$state"
    ((panels == initial))
    if [[ $mode == denied ]]; then
        probe grid 0 ./gridprobe --bench
        read_state status 1
        ((panels == initial))
        continue
    fi
    for _ in 1 2 3; do
        printf + >&3
        for ((i=0;i<300;i++)); do
            grep -q "^FAMILY round=$round " evidence/grid.log && break
            kill -0 "$pid"
            sleep 0.1
        done
        grep "^PASS grid round=$round " evidence/grid.log
        grep -x "FAMILY round=$round apple7=1 threads=1024" evidence/grid.log
        round=$((round+1))
    done
    read_state status "$state"
    if ((state)); then ((panels > initial)); else ((panels == initial)); fi
done
exec 3>&-
wait "$pid"
guard
echo "PASS same device through off/on/off and independent denied client"
