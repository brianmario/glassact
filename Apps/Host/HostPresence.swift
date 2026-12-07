import Foundation
import GlassActShare
import ServiceManagement

/// App-level presence preferences (`visibleNearby`) and aliases to `HostSystemInfo`
/// in `GlassActShare`.
enum HostPresence {
    static var serviceType: String { HostSystemInfo.serviceType }
    static var computerName: String { HostSystemInfo.computerName }
    static var localAddress: String { HostSystemInfo.localAddress }
    static var isLaptop: Bool { HostSystemInfo.isLaptop }

    static let visibleKey = "glassact.host.visibleNearby"

    /// Persisted; default on — finding the host is the first thing a new
    /// user has to do.
    static var visibleNearby: Bool {
        get { UserDefaults.standard.object(forKey: visibleKey) as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: visibleKey) }
    }
}

/// Open at Login, so a Mac that restarts is reachable again once someone
/// logs in. System Settings › General › Login Items is the source of truth:
/// the user can switch it off there and the menu follows. It defaults to
/// on: the first launch from /Applications registers it once. A Debug build
/// elsewhere never registers itself, because a login item pointing at a
/// build folder is how stale copies end up holding privacy grants.
@MainActor enum OpenAtLogin {
    private static let defaultAppliedKey = "glassact.host.openAtLoginDefaultApplied"

    static var isEnabled: Bool { SMAppService.mainApp.status == .enabled }
    /// Registered, but switched off (or not yet allowed) in Login Items.
    static var needsApproval: Bool { SMAppService.mainApp.status == .requiresApproval }

    /// The default-on step. Returns an error to report, if registering failed.
    static func applyDefault() -> String? {
        guard !UserDefaults.standard.bool(forKey: defaultAppliedKey),
              Bundle.main.bundleURL.path.hasPrefix("/Applications/") else { return nil }
        UserDefaults.standard.set(true, forKey: defaultAppliedKey)
        return set(true)
    }

    /// Returns an error to report, if the change failed.
    static func set(_ on: Bool) -> String? {
        do {
            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
            return nil
        } catch {
            return "open at login: couldn’t \(on ? "register" : "unregister") (\(error.localizedDescription))"
        }
    }

    static func openLoginItemsSettings() {
        SMAppService.openSystemSettingsLoginItems()
    }

    /// Unregisters the login item when present (uninstall).
    static func unregisterIfNeeded() {
        guard SMAppService.mainApp.status != .notRegistered else { return }
        try? SMAppService.mainApp.unregister()
    }
}
