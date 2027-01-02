// SPDX-License-Identifier: BSD-2-Clause-Patent

// The password keyboard belongs to LoginWindow. A wake event alone cannot
// turn a native session into a lock request.
enum EldenLoginMode: Sendable {
    case touch, nativeKeyboard, native

    init?(status: [String: Any]) {
        guard status["ok"] as? Bool == true, let touch = status["authdbEnabled"] as? Bool else { return nil }
        if touch {
            self = .touch
        } else {
            self = status["nativeLoginKeyboardEnabled"] as? Bool == true ? .nativeKeyboard : .native
        }
    }

    func needsLoginWindow(explicitLock: Bool, screenLocked: Bool) -> Bool {
        self == .touch || (self == .nativeKeyboard && (explicitLock || screenLocked))
    }
}

// MARK: - EldenLockWakeState
struct EldenLockWakeState: Equatable {
    // Creation of the new session and takeover of the console are separate events.
    private enum Phase { case idle, switching, waitingForUnlock, offConsole }
    private var phase = Phase.idle
    var switchInFlight: Bool { phase == .switching }
    var waitingForUnlock: Bool { phase == .waitingForUnlock }
    var switchedForCurrentLock: Bool { phase != .idle }
    var pendingLockAfterSleep = false
    var isDisplaySleeping = false
    var isSystemSleeping = false
    var prelockInFlight = false
    var switchVerifyDeferred = false
    var nativeRescueRetries = 0
    static let maxNativeRescueRetries = 2

    var isSleeping: Bool { isDisplaySleeping || isSystemSleeping }

    private mutating func beginSleep(onConsole: Bool) {
        if !isSleeping { nativeRescueRetries = 0 }
        // A new sleep can renew the verification budget, never the right to submit.
        if onConsole && waitingForUnlock {
            phase = .switching
            switchVerifyDeferred = true
        }
        if onConsole && !switchedForCurrentLock && !prelockInFlight {
            pendingLockAfterSleep = true
        }
    }

    mutating func onDisplaySleepBegan(onConsole: Bool) {
        beginSleep(onConsole: onConsole)
        isDisplaySleeping = true
    }

    mutating func onSystemSleepBegan(onConsole: Bool) {
        beginSleep(onConsole: onConsole)
        isSystemSleeping = true
    }

    mutating func onDisplayWakeCompleted(onConsole: Bool, screenLocked: Bool) -> Bool {
        // A watchdog sleep can interrupt prelock without delivering its cancel.
        if isSleeping { prelockInFlight = false }
        isDisplaySleeping = false
        isSystemSleeping = false
        // A late didWake must not restart verification or replenish the retry budget.
        if !onConsole { pendingLockAfterSleep = false }
        return onConsole && !switchedForCurrentLock && !prelockInFlight &&
               (pendingLockAfterSleep || screenLocked)
    }

    mutating func onSystemWakeCompleted(displayAsleep: Bool, onConsole: Bool, screenLocked: Bool) -> Bool {
        if displayAsleep {
            isSystemSleeping = false
            isDisplaySleeping = true
            return false
        }
        return onDisplayWakeCompleted(onConsole: onConsole, screenLocked: screenLocked)
    }

    enum WakeCheck { case primary, rescue }

    mutating func consumeWakeLockRequest(screenLocked: Bool, at check: WakeCheck) -> Bool {
        guard !isSleeping, !prelockInFlight, !switchedForCurrentLock else { return false }
        // Give an active native lock time to finish its wake transition (#53).
        // Keep the pending request even if the shield disappears before rescue.
        if check == .primary && screenLocked { return false }
        defer { pendingLockAfterSleep = false }
        return pendingLockAfterSleep || screenLocked
    }

    mutating func onPowerKeyPrelockStarted() {
        prelockInFlight = true
        pendingLockAfterSleep = false
        nativeRescueRetries = 0
    }

    mutating func onPowerKeyCancelOrTimeout() {
        // Cancelling the pending sleep cannot cancel an already submitted FUS request.
        prelockInFlight = false
    }

    mutating func onSessionResignedConsole() {
        if switchedForCurrentLock { phase = .offConsole }
        prelockInFlight = false
        pendingLockAfterSleep = false
        switchVerifyDeferred = false
        nativeRescueRetries = 0
    }

    mutating func onSessionReturnedToConsole() {
        phase = .idle
        pendingLockAfterSleep = false
        isDisplaySleeping = false
        isSystemSleeping = false
        prelockInFlight = false
        switchVerifyDeferred = false
        nativeRescueRetries = 0
    }

    mutating func beginSwitchAttempt(onConsole: Bool) -> Bool {
        guard onConsole, !isSleeping, !switchedForCurrentLock else { return false }
        phase = .switching
        pendingLockAfterSleep = false
        switchVerifyDeferred = false
        return true
    }

    mutating func onSwitchVerifyTimeout(onConsole: Bool, screenLocked: Bool, soleDesktop: Bool) -> Bool {
        guard switchInFlight else { return false }
        if isSleeping || prelockInFlight {
            // Keep switchGate through sleep. Verify the session after wake or cancellation.
            switchVerifyDeferred = true
            return false
        }
        switchVerifyDeferred = false
        guard onConsole else { phase = .offConsole; return false }
        if soleDesktop && !screenLocked { phase = .idle; return false }
        guard soleDesktop, screenLocked, nativeRescueRetries < Self.maxNativeRescueRetries else {
            // A late didWake/screenIsLocked must not bypass a rejected retry.
            phase = .waitingForUnlock
            return false
        }
        // Retry in place. Going idle would release the shared gate between requests.
        nativeRescueRetries += 1
        return true
    }

    mutating func consumeDeferredSwitchVerify() -> Bool {
        guard switchInFlight, switchVerifyDeferred, !isSleeping, !prelockInFlight else { return false }
        switchVerifyDeferred = false
        return true
    }

    mutating func onNativeUnlock() {
        if waitingForUnlock { phase = .idle }
    }

    func shouldRescueAwakeNativeLock(onConsole: Bool, screenLocked: Bool, wakeCheckPending: Bool) -> Bool {
        !wakeCheckPending && !isSleeping && !prelockInFlight && !switchedForCurrentLock && onConsole && screenLocked
    }
}
