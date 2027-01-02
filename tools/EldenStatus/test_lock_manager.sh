#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Host unit tests for EldenLockWakeState in LockWakeState.swift (no GUI/WindowServer needed).
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d "$(getconf DARWIN_USER_TEMP_DIR)/elden-switch.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/main.swift" <<'TESTS'
import Foundation

// A native lock can move to a keyboard-equipped LoginWindow only after
// an explicit lock or an actual screen lock that survived the wake transition.
do {
    let native = EldenLoginMode(status: ["ok": true, "authdbEnabled": false, "nativeLoginKeyboardEnabled": true])!
    assert(native.needsLoginWindow(explicitLock: true, screenLocked: false))
    assert(native.needsLoginWindow(explicitLock: false, screenLocked: true))
    assert(!native.needsLoginWindow(explicitLock: false, screenLocked: false))
    let legacy = EldenLoginMode(status: ["ok": true, "authdbEnabled": false])!
    assert(!legacy.needsLoginWindow(explicitLock: false, screenLocked: true))
    let touch = EldenLoginMode(status: ["ok": true, "authdbEnabled": true])!
    assert(touch.needsLoginWindow(explicitLock: false, screenLocked: false))
    assert(EldenLoginMode(status: ["ok": false, "authdbEnabled": false]) == nil)
    assert(EldenLoginMode(status: ["ok": true, "authdbEnabled": NSNull()]) == nil)
}

// 1. Idle display sleep -> normal wake triggers lockscreen takeover.
do {
    var st = EldenLockWakeState()
    st.onDisplaySleepBegan(onConsole: true)
    assert(st.isDisplaySleeping && st.isSleeping && st.pendingLockAfterSleep)
    assert(!st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: true, wakeCheckPending: false))
    assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: false))
    // A second wake notification and preheated shield teardown must not lose the sleep request.
    assert(st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: true))
    assert(st.consumeWakeLockRequest(screenLocked: false, at: .primary))
    assert(!st.consumeWakeLockRequest(screenLocked: false, at: .primary))
    assert(!st.isSleeping && !st.pendingLockAfterSleep)
    assert(st.beginSwitchAttempt(onConsole: true))
    assert(st.switchedForCurrentLock)
    // Duplicate attempt while already switching is suppressed.
    assert(!st.beginSwitchAttempt(onConsole: true))
    st.onSessionResignedConsole()
    assert(st.switchedForCurrentLock && !st.prelockInFlight && !st.pendingLockAfterSleep)
    st.onSessionReturnedToConsole()
    assert(!st.switchedForCurrentLock && !st.isSleeping && !st.pendingLockAfterSleep)
}

// #53: native lock is still drawing at the early wake check. A notification
// and an asynchronous AuthDB response cannot race the scheduled handoff.
func testNativeLockDuringWake() {
    for stillLocked in [false, true] {
        var st = EldenLockWakeState()
        st.onDisplaySleepBegan(onConsole: true)
        assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
        assert(!st.consumeWakeLockRequest(screenLocked: true, at: .primary))
        assert(!st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: true, wakeCheckPending: true))
        st.onNativeUnlock()
        assert(st.pendingLockAfterSleep)
        assert(st.consumeWakeLockRequest(screenLocked: stillLocked, at: .rescue))
        assert(st.beginSwitchAttempt(onConsole: true))
        assert(!st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    }
    var st = EldenLockWakeState()
    assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(!st.consumeWakeLockRequest(screenLocked: true, at: .primary))
    assert(!st.consumeWakeLockRequest(screenLocked: false, at: .rescue))
}
testNativeLockDuringWake()

// 2. Dark wake (didWake while display is still asleep) MUST NOT consume pendingLockAfterSleep.
do {
    var st = EldenLockWakeState()
    st.onDisplaySleepBegan(onConsole: true)
    st.onSystemSleepBegan(onConsole: true)
    assert(st.pendingLockAfterSleep)
    assert(!st.onSystemWakeCompleted(displayAsleep: true, onConsole: true, screenLocked: true))
    assert(!st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    assert(st.isDisplaySleeping && !st.isSystemSleeping && st.pendingLockAfterSleep)
    // Subsequent real display wake still triggers takeover.
    assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    assert(!st.isSleeping && !st.pendingLockAfterSleep)
}

// 3. System wake with display already awake (s2idle didWake-only path) triggers takeover.
do {
    var st = EldenLockWakeState()
    st.onSystemSleepBegan(onConsole: true)
    assert(st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: false))
    assert(st.consumeWakeLockRequest(screenLocked: false, at: .primary))
    assert(!st.isSleeping && !st.pendingLockAfterSleep)
}

// 4. Awake native LWDefaultScreenLockUI rescue works even if pendingLockAfterSleep was never set.
do {
    var st = EldenLockWakeState()
    assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    // Native unlock completed during the primary wake delay.
    assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(!st.consumeWakeLockRequest(screenLocked: false, at: .primary))
    assert(!st.onDisplayWakeCompleted(onConsole: false, screenLocked: true))
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: false))
    assert(st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: true, wakeCheckPending: false))
    assert(!st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: false, wakeCheckPending: false))
    assert(!st.shouldRescueAwakeNativeLock(onConsole: false, screenLocked: true, wakeCheckPending: false))
}

// 5. Cancelling power-key sleep cannot retract an already issued login request.
do {
    var st = EldenLockWakeState()
    st.onPowerKeyPrelockStarted()
    assert(st.prelockInFlight)
    assert(!st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    assert(st.beginSwitchAttempt(onConsole: true))
    st.onPowerKeyCancelOrTimeout()
    assert(!st.prelockInFlight && st.switchInFlight)
    assert(!st.beginSwitchAttempt(onConsole: true))
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: false, soleDesktop: true))
    assert(st.beginSwitchAttempt(onConsole: true))
    st.onSessionResignedConsole()
    st.onPowerKeyCancelOrTimeout()
    assert(!st.switchInFlight && st.switchedForCurrentLock)
}

// 6. Once started, only a verified timeout on the original, sole, locked desktop may retry.
do {
    var st = EldenLockWakeState()
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
    assert(st.beginSwitchAttempt(onConsole: true))
    for _ in 0..<EldenLockWakeState.maxNativeRescueRetries {
        assert(st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
        assert(st.switchInFlight && !st.beginSwitchAttempt(onConsole: true))
    }
    assert(!st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: true))
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
    assert(st.nativeRescueRetries == EldenLockWakeState.maxNativeRescueRetries)
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(!st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: true, wakeCheckPending: false))
    st.onDisplaySleepBegan(onConsole: true)
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(st.nativeRescueRetries == 0)
    assert(st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
}

// 7. A second wake or queued rescue while the first loginwindow is starting used to
// issue a second SAC request just before the first session signalled readiness.
func testSlowLoginHandoff() {
    for lateSystemWake in [false, true] {
        var st = EldenLockWakeState()
        st.onDisplaySleepBegan(onConsole: true)
        st.onSystemSleepBegan(onConsole: true)
        assert(st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
        assert(st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
        assert(st.beginSwitchAttempt(onConsole: true))
        if lateSystemWake {
            assert(!st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: true))
        }
        st.onNativeUnlock() // old lock shield teardown cannot retract the switch
        assert(!st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
        assert(!st.shouldRescueAwakeNativeLock(onConsole: true, screenLocked: true, wakeCheckPending: false))
        assert(st.switchInFlight && st.nativeRescueRetries == 0)
        assert(!st.beginSwitchAttempt(onConsole: true))
        st.onSessionResignedConsole()
        assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
        assert(!st.switchInFlight && st.switchedForCurrentLock)
        st.onSessionReturnedToConsole()
        assert(st.beginSwitchAttempt(onConsole: true))
    }
}
testSlowLoginHandoff()

do {
    var st = EldenLockWakeState()
    assert(st.beginSwitchAttempt(onConsole: true))
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: false))
    assert(st.nativeRescueRetries == 0)
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(!st.beginSwitchAttempt(onConsole: true))
    st.onNativeUnlock()
    assert(st.beginSwitchAttempt(onConsole: true))
    // Verification expiring during sleep must keep phase == .switching (and switchGate held)
    // and defer soleDesktop validation until wake.
    st.onDisplaySleepBegan(onConsole: true)
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: false))
    assert(st.switchInFlight && st.switchVerifyDeferred)
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(st.consumeDeferredSwitchVerify())
    assert(!st.consumeDeferredSwitchVerify())
    // Wake with another session already starting must NOT retry or release switchGate.
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: false))
    assert(st.waitingForUnlock && st.nativeRescueRetries == 0)
    // The next sleep renews verification without allowing an unverified first request.
    st.onDisplaySleepBegan(onConsole: true)
    assert(st.switchInFlight && st.switchVerifyDeferred && !st.beginSwitchAttempt(onConsole: true))
    assert(!st.onSystemWakeCompleted(displayAsleep: true, onConsole: true, screenLocked: true))
    assert(!st.consumeDeferredSwitchVerify())
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(!st.consumeWakeLockRequest(screenLocked: true, at: .rescue))
    assert(st.consumeDeferredSwitchVerify())
    assert(st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
    assert(st.switchInFlight && st.nativeRescueRetries == 1)
}

for sleep in [false, true] {
    var st = EldenLockWakeState()
    assert(st.beginSwitchAttempt(onConsole: true))
    st.onPowerKeyPrelockStarted()
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: false, soleDesktop: true))
    assert(st.switchInFlight && st.nativeRescueRetries == 0)
    if sleep {
        st.onSystemSleepBegan(onConsole: true)
        assert(!st.onSwitchVerifyTimeout(onConsole: false, screenLocked: false, soleDesktop: false))
        assert(!st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: true))
    } else {
        st.onPowerKeyCancelOrTimeout()
    }
    assert(st.switchInFlight && !st.prelockInFlight && st.switchVerifyDeferred)
    assert(st.consumeDeferredSwitchVerify())
    assert(!st.consumeDeferredSwitchVerify())
    assert(st.onSwitchVerifyTimeout(onConsole: true, screenLocked: true, soleDesktop: true))
    assert(st.nativeRescueRetries == 1 && st.switchInFlight)
    assert(!st.onSwitchVerifyTimeout(onConsole: true, screenLocked: false, soleDesktop: true))
    assert(!st.switchedForCurrentLock)
}

do {
    var st = EldenLockWakeState()
    st.onPowerKeyPrelockStarted()
    assert(!st.onDisplayWakeCompleted(onConsole: true, screenLocked: true))
    assert(st.prelockInFlight)
    st.onSystemSleepBegan(onConsole: true)
    assert(st.onSystemWakeCompleted(displayAsleep: false, onConsole: true, screenLocked: true))
    assert(!st.prelockInFlight)
}

// 8. A different TMPDIR must not let the CLI overtake the Aqua process.
func testCrossProcessSwitchGate() throws {
    func probe(_ submit: Bool = false) throws -> Int32 {
        let child = Process()
        child.executableURL = URL(fileURLWithPath: CommandLine.arguments[1])
        child.arguments = submit ? ["submit"] : []
        child.environment = ["TMPDIR": "/tmp"]
        try child.run()
        child.waitUntilExit()
        return child.terminationStatus
    }
    let fd = eldenTryLockSwitch()
    precondition(fd >= 0)
    let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    let busy = try probe()
    assert(busy == 1)
    try handle.close()
    let free = try probe()
    assert(free == 0)
    // Model ctl exiting without observing off-console. Neither a second ctl nor
    // EldenStatus can treat the free descriptor as an unsubmitted request.
    let submitted = try probe(true)
    let refused = try probe(true)
    assert(submitted == 0 && refused == 3)
    // The submitting process has already exited, but its SAC request can still run.
    assert(eldenIsFusOrUnlockTransitionActive())
    let reopened = eldenTryLockSwitch()
    assert(reopened >= 0 && eldenSwitchPending(reopened))
    assert(!eldenBeginSwitch(reopened, false))
    assert(eldenBeginSwitch(reopened, true))
    eldenFinishSwitch(reopened)
    assert(!eldenSwitchPending(reopened))
    // Off-console can arrive before the first plugin callback.
    assert(eldenIsFusOrUnlockTransitionActive())
    eldenClearSwitch(reopened)
    assert(!eldenIsFusOrUnlockTransitionActive())
    close(reopened)
}
try testCrossProcessSwitchGate()

print("PASS: lock wake, slow handoff, bounded recovery and cross-process exclusion")
TESTS

# Run the actual shortcut handler without requesting a login switch or opening a modal on the host.
cat >> "$tmp/main.swift" <<'TESTS'
private final class EldenLockManager {
    static let shared = EldenLockManager()
    var accepted = false
    func lockScreenNow() -> Bool { accepted }
}
private enum NSApp { static func activate() {} }
private final class NSAlert {
    enum Style { case warning }
    var alertStyle: Style = .warning
    var messageText = "", informativeText = ""
    static var shown = [String]()
    func runModal() { Self.shown.append(messageText) }
}
private final class LockShortcut: NSObject {
    var dismiss: (() -> Void)?
    func testLockShortcut() {
        var closed = false
        dismiss = { closed = true }
        lockScreenNow()
        assert(!closed && NSAlert.shown == ["未能发起锁屏"])
        EldenLockManager.shared.accepted = true
        lockScreenNow()
        assert(closed && NSAlert.shown.count == 1)
    }
TESTS
sed -n '/^    @objc private func lockScreenNow() {$/,/^    }$/p' EldenStatus.swift >> "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'TESTS'
}
LockShortcut().testLockShortcut()
print("PASS: lock shortcut warns on rejection and closes only on success")
TESTS

# Drive the real probe completion and wake checks synchronously.
cat >> "$tmp/main.swift" <<'TESTS'
private final class WakeProbe {
    var loginMode: EldenLoginMode? = .touch
    let loginProbe = 2
    var state = EldenLockWakeState()
    var wakeCheckWorks = [Int]()
    var switches = 0
    static var answer: EldenLoginMode?
    static func queryLoginMode() -> EldenLoginMode? { answer }
    static func isMainDisplayAsleep() -> Bool { false }
    static func isSessionOnConsole() -> Bool { true }
    static func isSessionScreenLocked() -> Bool { false }
    func switchToLockScreen() -> Bool {
        guard resolveLoginMode() == .touch else { return false }
        switches += 1
        return state.beginSwitchAttempt(onConsole: true)
    }
    func complete(_ mode: EldenLoginMode?, probe: Int = 2) {
TESTS
sed -n '/guard probe == self.loginProbe/,/self.loginMode = mode$/p' EldenStatus.swift >> "$tmp/main.swift"
echo '    }' >> "$tmp/main.swift"
sed -n '/^    private func resolveLoginMode()/,/^    }$/p; /^    private func checkWakeLock(at /,/^    }$/p' EldenStatus.swift >> "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'TESTS'
    func wake() {
        state.onDisplaySleepBegan(onConsole: true)
        complete(nil)
        complete(.native, probe: 1)
        assert(state.onDisplayWakeCompleted(onConsole: true, screenLocked: false))
        checkWakeLock(at: .primary)
        if loginMode == .touch {
            assert(switches == 1)
        } else {
            assert(switches == 0 && state.pendingLockAfterSleep)
        }
        Self.answer = .touch
        checkWakeLock(at: .rescue)
    }
}
do {
    let cached = WakeProbe()
    cached.wake()
    assert(cached.switches == 1)
    let invalidated = WakeProbe()
    invalidated.loginMode = nil // authentication settings changed
    WakeProbe.answer = nil
    invalidated.wake()
    assert(invalidated.switches == 1)
}
print("PASS: wake retains a confirmed login mode and retries after a missing first probe")
TESTS

# Keep synthetic pending records out of the running desktop's gate & shared handoff file.
sed -e "s|/org.elden.login-switch.lock|/${tmp##*/}/test.lock|" \
    -e "s|/Users/Shared/elden-fus-handoff|$tmp/test-fus-handoff|" \
    -e "s|/var/run/elden-unlock-phase|$tmp/test-unlock-phase|" \
    ../EldenLockSwitch.h > "$tmp/EldenLockSwitch.h"
clang++ -std=c++17 -Wall -Wextra -Werror -I"$tmp" -x c++ - -o "$tmp/probe" <<'CPP'
#include "EldenLockSwitch.h"
int main(int argc, char **) {
    int fd = eldenTryLockSwitch();
    if (fd < 0) return errno == EWOULDBLOCK ? 1 : 2;
    if (argc > 1 && !eldenBeginSwitch(fd, false)) return 3;
    return 0; // Process exit must release the lock.
}
CPP
swiftc -import-objc-header "$tmp/EldenLockSwitch.h" LockWakeState.swift "$tmp/main.swift" -o "$tmp/test_lock_manager"
"$tmp/test_lock_manager" "$tmp/probe"

# Also run cross-component powerkey bridge & safe-cancel C harness (#110 / #130).
bash ../EldenPowerKeySleep/test_powerkey_bridge.sh
