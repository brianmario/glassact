import AppKit
import ApplicationServices
import GlassActSession
import Observation

/// Privacy permissions the Viewer uses on macOS, checked live with the
/// system's own no-prompt APIs (mirroring `HostPermissions`). Main thread.
///
/// Every Viewer permission is optional:
/// - **Local Network** discovers and reaches Macs on the LAN (`NearbyHosts`).
/// - **Paste from Other Apps** syncs the clipboard without per-copy prompts.
/// - **Device Control and Data Access** (macOS 27) / **Accessibility** runs
///   the active `CGEventTap` for system shortcuts (`⌘Space`, `⌘Tab`, `F1–F16`…,
///   #47). Unlike Screen Recording, granting it takes effect live in the
///   running sandboxed process with no relaunch.
@MainActor @Observable
final class ViewerPermissions {
    /// What System Settings › Privacy & Security calls each permission, so
    /// what we say matches what the user sees there.
    enum PaneName {
        static var deviceControl: String {
            if #available(macOS 27, *) { "Device Control and Data Access" } else { "Accessibility" }
        }
        static let localNetwork = "Local Network"
        static let clipboard = "Paste from Other Apps"
    }

    /// Live, no-prompt Accessibility check. (`CGPreflightPostEventAccess`
    /// caches false for the process's lifetime after an initial denial, whereas
    /// `AXIsProcessTrusted` flips to true as soon as the user enables the
    /// switch in System Settings.)
    private(set) var accessibility = AXIsProcessTrusted()
    /// Pasteboard programmatic-read behavior (macOS 15.4+; Viewer floor is 15.5).
    private(set) var clipboard = NSPasteboard.general.accessBehavior
    /// True once the user clicked Allow… for Device Control during this launch
    /// and we're waiting for them to flip the switch in System Settings.
    private(set) var awaitingAccessibility = false
    /// Whether this Mac already showed the one-time system AX alert.
    private(set) var askedAccessibility = UserDefaults.standard.bool(forKey: ViewerPermissions.askedAccessibilityKey)

    /// Fires when `accessibility` transitions `false → true` during a live
    /// refresh (used by Setup so granting immediately enables system shortcuts).
    @ObservationIgnored var onAccessibilityGranted: (() -> Void)?

    private static let askedAccessibilityKey = "glassact.viewer.askedAccessibility"

    /// Convenience for non-UI callers (`ViewerAppDelegate`).
    static var accessibilityGranted: Bool { AXIsProcessTrusted() }

    func refresh() {
        let ax = AXIsProcessTrusted()
        if ax != accessibility {
            let becameGranted = !accessibility && ax
            accessibility = ax
            if ax { awaitingAccessibility = false }
            if becameGranted { onAccessibilityGranted?() }
        }
        let paste = NSPasteboard.general.accessBehavior
        if paste != clipboard { clipboard = paste }
    }

    /// Ask macOS to prompt the first time (which also lists Glass Act Viewer
    /// in the Privacy pane); open the pane directly after that.
    func requestAccessibility() {
        refresh()
        guard !accessibility else { return }
        awaitingAccessibility = true
        if !askedAccessibility {
            askedAccessibility = true
            UserDefaults.standard.set(true, forKey: Self.askedAccessibilityKey)
            let prompt = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            if AXIsProcessTrustedWithOptions(prompt) { refresh() }
            return
        }
        NearbyHosts.openPrivacySettings("Privacy_Accessibility")
    }

    func requestLocalNetwork(_ nearby: NearbyHosts) {
        if nearby.access == .blocked {
            NearbyHosts.openPrivacySettings()
        } else {
            nearby.start()
        }
    }

    func requestClipboard() {
        if clipboard == .default {
            // macOS asks on an app's first programmatic read and lists it
            // under Paste from Other Apps; fall back to Settings if the
            // clipboard is empty and macOS didn't prompt.
            _ = NSPasteboard.general.string(forType: .string)
            refresh()
            if clipboard == .default {
                NearbyHosts.openPrivacySettings("Privacy_Pasteboard")
            }
        } else {
            NearbyHosts.openPrivacySettings("Privacy_Pasteboard")
        }
    }

    /// Local accessibility features that keep their own shortcuts on this Mac
    /// (⌘F5 for VoiceOver; ⌥⌘=, ⌥⌘-, ⌥⌘8 for Zoom).
    static func localAccessibility() -> SystemShortcuts.LocalAccessibility {
        var flags: SystemShortcuts.LocalAccessibility = []
        if NSWorkspace.shared.isVoiceOverEnabled {
            flags.insert(.voiceOver)
        }
        if let ua = UserDefaults(suiteName: "com.apple.universalaccess"),
           ua.bool(forKey: "closeViewHotkeysEnabled") || ua.bool(forKey: "closeViewZoomed") {
            flags.insert(.zoom)
        }
        return flags
    }
}
