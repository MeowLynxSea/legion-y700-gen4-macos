#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Run the real boot-switch flow with an in-memory mailbox and a recording power sender.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/main.swift" <<'SWIFT'
import AppKit
import Carbon

func expect(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

// 1. Unavailable service
let unavail = BootSwitchState.from(properties: nil)
expect(!unavail.available, "nil properties must be unavailable")
expect(unavail.primaryTargets.isEmpty, "unavailable must expose no targets")
expect(!unavail.canRequest(.android), "unavailable cannot request android")
expect(!unavail.canRequest(.menu), "unavailable cannot request menu")

// 2. Single-OS macOS with Stage 0 mailbox (no Android/Linux installed)
let single = BootSwitchState.from(properties: [
    "have-android": false,
    "have-linux": false,
])
expect(single.available, "single-OS mailbox must be available")
expect(!single.hasMultiOs, "single-OS hasMultiOs must be false")
expect(single.primaryTargets == [.menu], "single-OS should expose menu only")
expect(!single.canRequest(.android), "cannot request uninstalled android")
expect(!single.canRequest(.linux), "cannot request uninstalled linux")
expect(single.canRequest(.menu), "can request menu")
expect(single.canRequest(.none), "can clear request")

// 3. Dual-boot Android + macOS
let dual = BootSwitchState.from(properties: [
    "have-android": NSNumber(value: 1),
    "have-linux": NSNumber(value: 0),
])
expect(dual.hasMultiOs, "dual-boot hasMultiOs must be true")
expect(dual.primaryTargets == [.android, .menu], "dual-boot targets must be [android, menu]")
expect(dual.canRequest(.android), "dual-boot can request android")
expect(!dual.canRequest(.linux), "dual-boot cannot request uninstalled linux")

// 4. Triple-boot Android + Linux + macOS with pending-next
let triple = BootSwitchState.from(properties: [
    "have-android": true,
    "have-linux": true,
    "pending-next": "android",
])
expect(triple.primaryTargets == [.android, .linux, .menu], "triple-boot targets must be [android, linux, menu]")
expect(triple.pendingNext == .android, "pending-next must parse 'android'")
expect(triple.summaryNote.contains("Android"), "summaryNote must mention pending Android target")

// 5. Invalid/none pending-next is ignored
let cleared = BootSwitchState.from(properties: [
    "have-android": true,
    "have-linux": false,
    "pending-next": "none",
])
expect(cleared.pendingNext == nil, "'none' must not show as pending target")

@MainActor
func testBootSwitchFlow() async throws {
    var state = triple
    var writes: [BootSwitchTarget] = []
    var events: [AEEventID] = []
    var reject = false
    var failedReadbacks = 0
    var readsToFail = 0
    let flow = BootSwitchFlow(read: {
        if readsToFail == 0 { return state }
        readsToFail -= 1
        return .unavailable
    }, write: { target in
        writes.append(target)
        if reject { return false }
        readsToFail = failedReadbacks
        failedReadbacks = 0
        state = BootSwitchState.from(properties: [
            "have-android": true, "have-linux": true, "pending-next": target.rawValue,
        ])
        return true
    })
    func record(_ event: AEEventID) { events.append(event) }

    expect(triple.summaryNote.contains("关机") && triple.summaryNote.contains("电源键"), "Android power-on instructions")
    try await flow.select(.linux, response: .alertThirdButtonReturn, send: record)
    try await flow.select(.menu, response: .abort, send: record)
    expect(writes.isEmpty && events.isEmpty && state == triple, "cancelling must preserve a prior choice without writing")
    try flow.clear()
    expect(state.pendingNext == nil, "explicit clear")

    try await flow.select(.android, response: .alertSecondButtonReturn, send: record)
    try flow.cancelPowerRequest()
    expect(state.pendingNext == .android && events.isEmpty, "deferred Android must survive unrelated cancellation")
    try await flow.select(.linux, response: .alertFirstButtonReturn, send: record)
    expect(events == [kAERestart] && state.pendingNext == .linux, "Linux must still restart")
    try flow.cancelPowerRequest()
    expect(state.pendingNext == .android, "a cancelled restart must restore Android")

    try flow.clear()
    try await flow.select(.android, response: .alertFirstButtonReturn) { event in
        expect(state.pendingNext == .android && event == kAEShutDown, "Android must be armed before shutdown")
        throw NSError(domain: NSOSStatusErrorDomain, code: Int(userCanceledErr))
    }
    expect(state.pendingNext == nil, "cancelled shutdown must clear the new selection")
    try await flow.select(.android, response: .alertFirstButtonReturn) { _ in
        let count = writes.count
        try await flow.select(.android, response: .alertFirstButtonReturn) { _ in }
        expect(writes.count == count, "a repeated selection must not rewrite the mailbox")
        throw NSError(domain: NSOSStatusErrorDomain, code: Int(userCanceledErr))
    }
    expect(state.pendingNext == .android, "a late reply cannot cancel the newer shutdown")
    try flow.cancelPowerRequest()
    expect(state.pendingNext == nil, "repeated shutdown must restore the original empty choice")
    try await flow.select(.menu, response: .alertSecondButtonReturn, send: record)
    try await flow.select(.android, response: .alertFirstButtonReturn) { _ in }
    try await flow.select(.linux, response: .alertFirstButtonReturn) { _ in }
    try flow.cancelPowerRequest()
    expect(state.pendingNext == .menu, "a replacement restart must restore the deferred choice")
    try await flow.select(.android, response: .alertFirstButtonReturn) { _ in }
    try await flow.select(.android, response: .alertSecondButtonReturn, send: record)
    try flow.cancelPowerRequest()
    expect(state.pendingNext == .android, "an explicit deferral keeps the selected target")
    try await flow.select(.menu, response: .alertSecondButtonReturn, send: record)
    failedReadbacks = 1
    do {
        try await flow.select(.android, response: .alertSecondButtonReturn, send: record)
        expect(false, "a deferred write must be verified")
    } catch BootSwitchFlow.Failure.writeFailed {}
    expect(state.pendingNext == .menu, "restore the original choice after a transient readback failure")
    failedReadbacks = 2
    do {
        try await flow.select(.android, response: .alertFirstButtonReturn, send: record)
        expect(false, "unconfirmed write must block shutdown")
    } catch BootSwitchFlow.Failure.restoreFailed {}
    expect(state.pendingNext == .android && events == [kAERestart], "do not write blind or power off")
    try await flow.select(.android, response: .alertFirstButtonReturn) { _ in }
    try flow.cancelPowerRequest()
    expect(state.pendingNext == .menu, "retry after lost readback must retain the original choice")
    do {
        try await flow.select(.android, response: .alertFirstButtonReturn) { _ in
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(errAEEventNotPermitted))
        }
        expect(false, "dispatch failure must be reported")
    } catch BootSwitchFlow.Failure.powerFailed {}
    expect(state.pendingNext == .menu, "dispatch failure must restore the prior menu request")
    try await flow.select(.android, response: .alertFirstButtonReturn, send: record)
    expect(state.pendingNext == .android && events.last == kAEShutDown, "Android must power off")
    state = dual
    try flow.cancelPowerRequest()
    expect(state == dual, "keep a concurrent mailbox change")
    try await flow.select(.menu, response: .alertFirstButtonReturn, send: record)
    expect(events == [kAERestart, kAEShutDown, kAERestart], "menu must still restart")
    reject = true
    do {
        try flow.cancelPowerRequest()
        expect(false, "failed rollback must be reported")
    } catch BootSwitchFlow.Failure.restoreFailed {}
    do {
        try await flow.select(.android, response: .alertFirstButtonReturn, send: record)
        expect(false, "write failure must be reported")
    } catch BootSwitchFlow.Failure.writeFailed {}
    expect(events.count == 3 && state.pendingNext == .menu, "write failure must block shutdown")
    do {
        try flow.clear()
        expect(false, "clear failure must be reported")
    } catch BootSwitchFlow.Failure.writeFailed {}
}

try await testBootSwitchFlow()
print("PASS: BootSwitch inventory, power actions, deferred choices, cancellation and rollback")
SWIFT

swiftc -O -framework Foundation -framework IOKit "$DIR/BootSwitch.swift" "$TMP/main.swift" -o "$TMP/test_boot_switch"
"$TMP/test_boot_switch"
