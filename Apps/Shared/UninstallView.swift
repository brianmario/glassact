import AppKit
import SwiftUI

/// Describes what an app's **Uninstall Glass Act…** sheet removes and which
/// System Settings › Privacy & Security panes remain for the user to clean up
/// (#36). Shared by Host and Viewer.
struct UninstallConfig {
    struct Item: Identifiable {
        let id = UUID()
        let symbol: String
        let tint: Color
        let title: String
        let detail: String
    }

    struct PrivacyAction: Identifiable {
        let id = UUID()
        let title: String
        let anchor: String?
    }

    let appName: String
    let subtitle: String
    let activeSessionWarning: String?
    let items: [Item]
    let privacyDetail: String
    let privacyActions: [PrivacyAction]
    let defaultOpenPrivacy: Bool
    let defaultPrivacyAnchor: String?
    let fallbackTitle: String
    let fallbackDetail: String

    static var deviceControlPaneName: String {
        if #available(macOS 27, *) { "Device Control and Data Access" } else { "Accessibility" }
    }
}

/// Calm, transparent confirmation window for **Uninstall Glass Act…**: lists
/// everything the app removes, explains the privacy permissions macOS keeps in
/// System Settings, and defaults the keyboard shortcut to **Cancel**.
struct UninstallView: View {
    enum Phase: Equatable {
        case confirm
        case uninstalling
        case revealFallback
    }

    let config: UninstallConfig
    var onContentSizeChanged: () -> Void = {}
    let onCancel: () -> Void
    /// Called when the user confirms Uninstall. `openPrivacy` reflects the
    /// checkbox; call `finish(true)` when the app is terminating or
    /// `finish(false)` if moving the app to Trash failed and the user should
    /// drag it from Finder before quitting.
    let onUninstall: (_ openPrivacy: Bool, _ finish: @escaping @MainActor (Bool) -> Void) -> Void
    let onQuit: () -> Void

    @State private var phase: Phase = .confirm
    @State private var openPrivacyAfter: Bool

    init(
        config: UninstallConfig,
        onContentSizeChanged: @escaping () -> Void = {},
        onCancel: @escaping () -> Void,
        onUninstall: @escaping (_ openPrivacy: Bool, _ finish: @escaping @MainActor (Bool) -> Void) -> Void,
        onQuit: @escaping () -> Void
    ) {
        self.config = config
        self.onContentSizeChanged = onContentSizeChanged
        self.onCancel = onCancel
        self.onUninstall = onUninstall
        self.onQuit = onQuit
        self._openPrivacyAfter = State(initialValue: config.defaultOpenPrivacy)
    }

    var body: some View {
        VStack(spacing: 0) {
            if phase == .revealFallback {
                fallbackContent
            } else {
                confirmContent
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 20)
        .frame(width: 540)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGSize.self) { $0.size } action: { _ in onContentSizeChanged() }
        .animation(.smooth(duration: 0.25), value: phase)
    }

    private var confirmContent: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable()
                    .frame(width: 72, height: 72)
                    .accessibilityHidden(true)
                Text("Uninstall \(config.appName)")
                    .font(.title2.weight(.semibold))
                Text(config.subtitle)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                if let warning = config.activeSessionWarning {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                            .accessibilityHidden(true)
                        Text(warning)
                            .font(.caption.weight(.medium))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                    .padding(.top, 4)
                }
            }
            .padding(.top, 26)
            .padding(.bottom, 18)

            UninstallCard {
                ForEach(Array(config.items.enumerated()), id: \.element.id) { index, item in
                    if index > 0 {
                        Divider().padding(.leading, 54)
                    }
                    UninstallItemRow(item: item)
                }
            }

            UninstallCard {
                HStack(alignment: .top, spacing: 12) {
                    Image(systemName: "lock.shield.fill")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle(.white)
                        .frame(width: 30, height: 30)
                        .background(Color.indigo.gradient, in: RoundedRectangle(cornerRadius: 7))
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Privacy & Security Permissions")
                            .fontWeight(.medium)
                        Text(config.privacyDetail)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 11)
                .accessibilityElement(children: .combine)

                Divider().padding(.leading, 12)

                HStack(spacing: 8) {
                    Toggle("Open Privacy & Security after uninstalling", isOn: $openPrivacyAfter)
                        .toggleStyle(.checkbox)
                        .controlSize(.small)
                        .font(.caption)
                        .disabled(phase == .uninstalling)
                    Spacer(minLength: 8)
                    ForEach(config.privacyActions) { action in
                        Button(action.title) {
                            Self.openPrivacyPane(action.anchor)
                        }
                        .controlSize(.small)
                        .disabled(phase == .uninstalling)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
            }
            .padding(.top, 12)

            HStack(spacing: 10) {
                Text("This can’t be undone.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 12)
                Button("Cancel", action: onCancel)
                    .keyboardShortcut(.cancelAction)
                    .controlSize(.large)
                    .disabled(phase == .uninstalling)
                Button(phase == .uninstalling ? "Uninstalling…" : "Uninstall") {
                    phase = .uninstalling
                    onUninstall(openPrivacyAfter) { willTerminate in
                        if !willTerminate {
                            phase = .revealFallback
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)
                .controlSize(.large)
                .disabled(phase == .uninstalling)
            }
            .padding(.top, 18)
        }
    }

    private var fallbackContent: some View {
        VStack(spacing: 0) {
            VStack(spacing: 10) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 44))
                    .foregroundStyle(.green)
                    .accessibilityHidden(true)
                Text(config.fallbackTitle)
                    .font(.title2.weight(.semibold))
                Text(config.fallbackDetail)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 30)
            .padding(.bottom, 22)

            HStack {
                Spacer()
                Button("Quit \(config.appName)", action: onQuit)
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
            }
        }
    }

    static func openPrivacyPane(_ anchor: String?) {
        let query = anchor.map { "?\($0)" } ?? "?Privacy"
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security\(query)") {
            NSWorkspace.shared.open(url)
        }
    }
}

private struct UninstallItemRow: View {
    let item: UninstallConfig.Item

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: item.symbol)
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(item.tint.gradient, in: RoundedRectangle(cornerRadius: 7))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.title).fontWeight(.medium)
                Text(item.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .accessibilityElement(children: .combine)
    }
}

private struct UninstallCard<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 0) { content }
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator.opacity(0.6)))
            .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}
