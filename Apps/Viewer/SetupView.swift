import AppKit
import GlassActSession
import SwiftUI

/// First-launch / upgrade permissions walkthrough, and **Glass Act Viewer ›
/// Permissions…**: mirrors `Apps/Host/SetupView.swift`, checks each permission
/// off live as the user grants it, and makes clear that every Viewer permission
/// is optional.
struct SetupView: View {
    enum Mode {
        /// Fresh install: introduce all three optional permissions before Connect.
        case firstLaunch
        /// Existing user upgrading to a release with system-shortcut forwarding.
        case upgrade
        /// Reopened anytime from Glass Act Viewer › Permissions…
        case manage
    }

    let permissions: ViewerPermissions
    let nearby: NearbyHosts
    let mode: Mode
    var onContentSizeChanged: () -> Void = {}
    let onDone: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable()
                    .frame(width: 72, height: 72)
                    .accessibilityHidden(true)
                Text(headerTitle)
                    .font(.title2.weight(.semibold))
                Text(headerSubtitle)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 26)
            .padding(.bottom, 20)

            Card {
                PermissionRow(
                    symbol: "network",
                    title: ViewerPermissions.PaneName.localNetwork,
                    detail: localNetworkDetail,
                    hint: nil,
                    state: localNetworkState,
                    isWarning: nearby.access == .blocked,
                    action: { permissions.requestLocalNetwork(nearby) }
                )
                Divider().padding(.leading, 54)
                PermissionRow(
                    symbol: "doc.on.clipboard",
                    title: ViewerPermissions.PaneName.clipboard,
                    detail: clipboardDetail,
                    hint: nil,
                    state: clipboardState,
                    isWarning: permissions.clipboard == .alwaysDeny,
                    action: permissions.requestClipboard
                )
                Divider().padding(.leading, 54)
                PermissionRow(
                    symbol: "command",
                    title: ViewerPermissions.PaneName.deviceControl,
                    detail: accessibilityDetail,
                    hint: accessibilityHint,
                    state: accessibilityState,
                    isWarning: false,
                    action: permissions.requestAccessibility
                )
            }

            HStack(spacing: 12) {
                Text("All permissions are optional. Change them anytime in Settings or System Settings › Privacy & Security.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 12)
                Button(primaryButtonTitle, action: onDone)
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .fixedSize()
            }
            .padding(.top, 18)
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 20)
        .frame(width: 540)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGSize.self) { $0.size } action: { _ in onContentSizeChanged() }
        .animation(.smooth(duration: 0.25), value: nearby.access)
        .animation(.smooth(duration: 0.25), value: permissions.clipboard)
        .animation(.smooth(duration: 0.25), value: permissions.accessibility)
        .animation(.smooth(duration: 0.25), value: permissions.awaitingAccessibility)
        .animation(.smooth(duration: 0.25), value: permissions.askedAccessibility)
    }

    // MARK: - Copy & states

    private var headerTitle: String {
        switch mode {
        case .firstLaunch, .upgrade: "Set Up Glass Act Viewer"
        case .manage: "Glass Act Viewer Permissions"
        }
    }

    private var headerSubtitle: String {
        switch mode {
        case .firstLaunch:
            "Glass Act Viewer works right away. Grant these optional permissions now to find Macs nearby, "
                + "share your clipboard, and send macOS system shortcuts like ⌘Space and ⌘Tab."
        case .upgrade:
            "Glass Act Viewer can now send macOS system shortcuts like ⌘Space and ⌘Tab to the remote Mac, "
                + "just like Screen Sharing. Granting this is optional — everything else keeps working as before."
        case .manage:
            "Each permission unlocks a feature and is optional. Changes take effect right away."
        }
    }

    private var allGranted: Bool {
        nearby.access == .allowed
            && permissions.clipboard == .alwaysAllow
            && permissions.accessibility
    }

    private var primaryButtonTitle: String {
        (mode == .manage || allGranted) ? "Done" : "Continue"
    }

    private var localNetworkState: PermissionRow.State {
        switch nearby.access {
        case .allowed: .granted("Allowed")
        case .blocked: .needed("Open Settings…")
        case .unknown: .needed("Allow…")
        }
    }

    private var localNetworkDetail: String {
        switch nearby.access {
        case .blocked:
            "Turned off: Glass Act Viewer can’t find or reach Macs on this network. Turn it on under Local Network."
        default:
            "Lets Glass Act Viewer find and reach Macs on your local network. Recommended."
        }
    }

    private var clipboardState: PermissionRow.State {
        switch permissions.clipboard {
        case .alwaysAllow: .granted("Always Allowed")
        case .default: .needed("Allow…")
        default: .needed("Open Settings…")
        }
    }

    private var clipboardDetail: String {
        switch permissions.clipboard {
        case .ask:
            "Clipboard sync: copy here, paste on the remote Mac. Choose Always Allow so macOS doesn’t ask on every copy."
        case .alwaysDeny:
            "Clipboard sync: copy here, paste on the remote Mac. Turned off, so copies won’t reach the remote Mac."
        default:
            "Clipboard sync: copy on either Mac, paste on the other — without macOS asking each time. Recommended."
        }
    }

    private var accessibilityState: PermissionRow.State {
        if permissions.accessibility { return .granted("Allowed") }
        return permissions.askedAccessibility ? .needed("Open Settings…") : .needed("Allow…")
    }

    private var accessibilityDetail: String {
        if permissions.accessibility {
            return "Sends ⌘Space, ⌘Tab, ⌘`, F1–F16 and other macOS shortcuts to the remote Mac while a session "
                + "has focus, like Screen Sharing. Toggle anytime in View › Send System Shortcuts."
        }
        return "Sends ⌘Space, ⌘Tab, ⌘`, F1–F16 and other macOS shortcuts to the remote Mac while a session has "
            + "focus, like Screen Sharing. Optional — Glass Act works fine without it."
    }

    private var accessibilityHint: String? {
        guard permissions.awaitingAccessibility, !permissions.accessibility else { return nil }
        return "Turn on Glass Act Viewer under \(ViewerPermissions.PaneName.deviceControl) — takes effect right away, no restart needed."
    }
}

private struct PermissionRow: View {
    enum State: Equatable {
        case granted(String)
        case needed(String)
    }

    let symbol: String
    let title: String
    let detail: String
    let hint: String?
    let state: State
    let isWarning: Bool
    let action: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: symbol)
                .font(.system(size: 18, weight: .medium))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(iconTint.gradient, in: RoundedRectangle(cornerRadius: 7))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).fontWeight(.medium)
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let hint {
                    Text(hint)
                        .font(.caption)
                        .foregroundStyle(.tint)
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity)
                }
            }
            Spacer(minLength: 12)
            switch state {
            case let .granted(label):
                Label(label, systemImage: "checkmark.circle.fill")
                    .labelStyle(.titleAndIcon)
                    .foregroundStyle(.green)
                    .font(.callout.weight(.medium))
                    .transition(.scale(scale: 0.8).combined(with: .opacity))
            case let .needed(label):
                Button(label, action: action)
                    .controlSize(.regular)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 11)
        .accessibilityElement(children: .combine)
    }

    private var iconTint: Color {
        if case .granted = state { return .green }
        if isWarning { return .orange }
        return .accentColor
    }
}
