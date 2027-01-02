// SPDX-License-Identifier: BSD-2-Clause-Patent
// Native zero-sudo multi-OS boot switcher for EldenStatus via ErhaiBootMailbox IOKit service.
// Writes one-shot Stage 0 requests ("android" | "linux" | "menu" | "fastboot" | "none")
// directly to PMIC SDAM2 through ErhaiBootMailbox (console user privilege, no sudo required).

import AppKit
import Carbon
import Foundation
import IOKit

enum BootSwitchTarget: String, CaseIterable, Equatable {
    case android = "android"
    case linux = "linux"
    case macos = "macos"
    case menu = "menu"
    case fastboot = "fastboot"
    case none = "none"

    // The launcher can start Android after a power cycle. A direct restart
    // from a running macOS session can hang at the Android boot animation.
    fileprivate var powerEvent: AEEventID {
        self == .android ? AEEventID(kAEShutDown) : AEEventID(kAERestart)
    }

    var powerTitle: String { self == .android ? "关机" : "重启" }

    @MainActor
    func confirmation() -> NSAlert {
        let alert = NSAlert()
        alert.messageText = self == .android ? "关机后进入 Android？" : "重启进入 \(label)？"
        alert.informativeText = self == .android
            ? "请先保存工作。关机完成后，按电源键开机。直接重启可能卡在开机画面。"
            : "请先保存工作。下次重启将进入 \(descriptionText)。"
        alert.addButton(withTitle: "立即" + powerTitle)
        alert.addButton(withTitle: "稍后" + powerTitle)
        alert.addButton(withTitle: "取消").keyEquivalent = "\u{1b}"
        return alert
    }

    var label: String {
        switch self {
        case .android: return "Android"
        case .linux: return "Linux"
        case .macos: return "macOS"
        case .menu: return "启动菜单"
        case .fastboot: return "Fastboot"
        case .none: return "取消切换"
        }
    }

    var symbol: String {
        switch self {
        case .android: return "candybarphone"
        case .linux: return "terminal"
        case .macos: return "laptopcomputer"
        case .menu: return "square.grid.2x2"
        case .fastboot: return "wrench.and.screwdriver"
        case .none: return "xmark.circle"
        }
    }

    var descriptionText: String {
        switch self {
        case .android: return "当前安装的 Android"
        case .linux: return "Linux (elden-linux)"
        case .macos: return "macOS"
        case .menu: return "UniXNU 多系统启动菜单"
        case .fastboot: return "Fastboot 刷机模式"
        case .none: return "无待切换目标"
        }
    }
}

struct BootSwitchState: Equatable {
    let available: Bool
    let haveAndroid: Bool
    let haveLinux: Bool
    let pendingNext: BootSwitchTarget?

    static let unavailable = BootSwitchState(
        available: false,
        haveAndroid: false,
        haveLinux: false,
        pendingNext: nil
    )

    static func from(properties: [String: Any]?) -> BootSwitchState {
        guard let props = properties else { return .unavailable }
        let haveAndroid = Self.boolValue(props["have-android"])
        let haveLinux = Self.boolValue(props["have-linux"])
        let pendingRaw = (props["pending-next"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let pending: BootSwitchTarget?
        if let raw = pendingRaw, !raw.isEmpty,
           let parsed = BootSwitchTarget(rawValue: raw),
           parsed != .none {
            pending = parsed
        } else {
            pending = nil
        }
        return BootSwitchState(
            available: true,
            haveAndroid: haveAndroid,
            haveLinux: haveLinux,
            pendingNext: pending
        )
    }

    /// Primary selectable targets shown in the EldenStatus popover.
    /// Always exposes Boot Menu when ErhaiBootMailbox is loaded so users can also reach
    /// Tier 2/3 chainloaded entries (iPadOS / Windows R&D) or recovery tools.
    var primaryTargets: [BootSwitchTarget] {
        guard available else { return [] }
        var out: [BootSwitchTarget] = []
        if haveAndroid { out.append(.android) }
        if haveLinux { out.append(.linux) }
        out.append(.menu)
        return out
    }

    var hasMultiOs: Bool {
        available && (haveAndroid || haveLinux)
    }

    var summaryNote: String {
        guard available else { return "当前内核未启用多系统切换服务" }
        if pendingNext == .android {
            return "请从苹果菜单选择“关机”，关机完成后按电源键开机进入 Android。"
        }
        if let pending = pendingNext {
            return "下次重启将进入 \(pending.descriptionText)"
        }
        if haveAndroid && haveLinux {
            return "已就绪：Android · Linux · 启动菜单"
        }
        if haveAndroid {
            return "已就绪：Android · 启动菜单"
        }
        if haveLinux {
            return "已就绪：Linux · 启动菜单"
        }
        return "可一键重启进入 UniXNU 启动菜单"
    }

    func canRequest(_ target: BootSwitchTarget) -> Bool {
        guard available else { return false }
        switch target {
        case .android: return haveAndroid
        case .linux: return haveLinux
        case .macos, .menu, .fastboot, .none: return true
        }
    }

    private static func boolValue(_ raw: Any?) -> Bool {
        if let b = raw as? Bool { return b }
        if let n = raw as? NSNumber { return n.int64Value != 0 }
        return false
    }
}

@MainActor
final class BootSwitchFlow {
    enum Failure: Error {
        case writeFailed, powerFailed, restoreFailed
    }

    private struct Change {
        let id = UUID()
        let target: BootSwitchTarget
        let previous: BootSwitchTarget
    }

    private var immediate: Change?
    private let read: () -> BootSwitchState
    private let write: (BootSwitchTarget) -> Bool

    init(read: @escaping () -> BootSwitchState = BootSwitchBackend.readState,
         write: @escaping (BootSwitchTarget) -> Bool = BootSwitchBackend.requestNext) {
        self.read = read
        self.write = write
    }

    func select(_ target: BootSwitchTarget, response: NSApplication.ModalResponse,
                send: (AEEventID) async throws -> Void) async throws {
        guard response == .alertFirstButtonReturn || response == .alertSecondButtonReturn else { return }
        let state = read()
        guard state.canRequest(target) else { throw Failure.writeFailed }
        let pending = state.pendingNext ?? .none
        // A second power request can replace one still waiting on an app's save dialog.
        // Keep the original choice only while the mailbox still holds our target.
        var previous = pending
        if let immediate, immediate.target == pending { previous = immediate.previous }
        if pending != target && !write(target) { throw Failure.writeFailed }
        // The driver has committed the choice even if the registry read fails.
        let change = Change(target: target, previous: previous)
        immediate = change
        if pending != target {
            let result = read()
            guard result.available else {
                try cancelPowerRequest()
                throw Failure.writeFailed
            }
            guard result.pendingNext == target else {
                immediate = nil
                throw Failure.writeFailed
            }
        }
        guard response == .alertFirstButtonReturn else {
            immediate = nil
            return
        }
        do {
            try await send(target.powerEvent)
        } catch {
            guard immediate?.id == change.id else { return }
            try cancelPowerRequest()
            if (error as NSError).code != userCanceledErr { throw Failure.powerFailed }
        }
    }

    func cancelPowerRequest() throws {
        guard let change = immediate else { return }
        // Keep a previously scheduled boot or a newer selection made by another client.
        if change.target != change.previous {
            let state = read()
            guard state.available else { throw Failure.restoreFailed }
            if state.pendingNext == change.target && !writeAndVerify(change.previous) {
                throw Failure.restoreFailed
            }
        }
        immediate = nil
    }

    private func writeAndVerify(_ target: BootSwitchTarget) -> Bool {
        guard write(target) else { return false }
        let state = read()
        return state.available && (state.pendingNext ?? .none) == target
    }

    func clear() throws {
        guard writeAndVerify(.none) else { throw Failure.writeFailed }
        immediate = nil
    }
}

enum BootSwitchBackend {
    static let serviceClass = "ErhaiBootMailbox"

    static func readState() -> BootSwitchState {
        guard let matching = IOServiceMatching(serviceClass) else { return .unavailable }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != IO_OBJECT_NULL else { return .unavailable }
        defer { IOObjectRelease(service) }
        var propsRef: Unmanaged<CFMutableDictionary>?
        guard IORegistryEntryCreateCFProperties(service, &propsRef, kCFAllocatorDefault, 0) == KERN_SUCCESS,
              let dict = propsRef?.takeRetainedValue() as? [String: Any] else {
            return .unavailable
        }
        return BootSwitchState.from(properties: dict)
    }

    static func requestNext(_ target: BootSwitchTarget) -> Bool {
        guard let matching = IOServiceMatching(serviceClass) else { return false }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != IO_OBJECT_NULL else { return false }
        defer { IOObjectRelease(service) }
        let dict: NSDictionary = ["request-next": target.rawValue]
        return IORegistryEntrySetCFProperties(service, dict) == KERN_SUCCESS
    }
}
