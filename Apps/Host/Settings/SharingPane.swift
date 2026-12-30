import AppKit
import GlassActTransport
import ImageIO
import SwiftUI

/// Settings › Sharing: what's happening now, and how someone connects.
struct SharingPane: View {
    let model: HostSettingsModel
    let navigation: HostSettingsNavigation

    private var hostKey: String { model.fingerprint.isEmpty ? "" : QUICIdentity.keyString(model.fingerprint) }

    var body: some View {
        Form {
            Section {
                SharingHero(model: model)
            }

            if let missing = model.permissions.missingSummary {
                Section {
                    AttentionRow(symbol: "hand.raised.fill", title: "Finish Setting Up", detail: missing,
                                 button: "Review…") { navigation.pane = .permissions }
                }
            }
            if let crash = model.crashNoticeTitle {
                Section {
                    AttentionRow(symbol: "exclamationmark.bubble.fill", title: "Send a Report?", detail: crash,
                                 button: "Review…", action: model.onShowCrashNotice)
                }
            }

            Section {
                LabeledContent("Name", value: model.computerName)
                LabeledContent("Address") {
                    HStack(spacing: 6) {
                        Text(model.address).textSelection(.enabled)
                        CopyButton(what: "Address", text: model.address)
                    }
                }
                LabeledContent {
                    HStack(spacing: 6) {
                        Text(hostKey.isEmpty ? "Unavailable" : QUICIdentity.abbreviatedKeyString(model.fingerprint))
                            .monospaced()
                            .help(hostKey)
                        CopyButton(what: "Host Key", text: hostKey)
                    }
                } label: {
                    SettingsLabel("Host key", "Proves to a viewer that it reached this Mac.")
                }
                Toggle(isOn: Binding(get: { model.visibleNearby }, set: model.setVisibleNearby)) {
                    SettingsLabel("Visible to nearby viewers",
                                  "Lists this Mac by name in Glass Act Viewer on this network. Connecting still "
                                      + "needs a password or your approval.")
                }
            } header: {
                Text("Connect to This Mac")
            }

            Section {
                LabeledContent {
                    Button("Choose…", action: model.chooseDisplay)
                        .disabled(model.isCapturing)
                } label: {
                    SettingsLabel(model.choseDisplay ? "Chosen display" : "Main display",
                                  model.isCapturing ? "You can choose another once sharing or recording stops."
                                                    : "What a viewer sees when it connects.")
                }
            } header: {
                Text("Display")
            }
        }
    }
}

/// This Mac's screen in miniature, with the viewer beside it while one is
/// connected, and the one or two things worth doing about it.
private struct SharingHero: View {
    let model: HostSettingsModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HStack(spacing: 22) {
            MiniatureScreen(status: model.status)
            VStack(alignment: .leading, spacing: 5) {
                Text(model.status.title)
                    .font(.title2.weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Text(model.status.subtitle)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if model.hasViewer {
                    HStack {
                        if model.agentControls {
                            Button(model.agentPaused ? "Resume Agent" : "Pause Agent") {
                                if model.agentPaused { model.resumeAgent() } else { model.pauseAgent() }
                            }
                        }
                        Button("Disconnect") { model.disconnectViewer() }
                            .help("Ends the session. The viewer can connect again.")
                    }
                    .padding(.top, 7)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 6)
        .animation(reduceMotion ? nil : .smooth(duration: 0.4), value: model.status.activity)
        .accessibilityElement(children: .contain)
    }
}

private struct MiniatureScreen: View {
    let status: HostStatus
    @State private var wallpaper: CGImage?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colorScheme

    /// A glow reads much stronger on a dark background.
    private var glow: Double { colorScheme == .dark ? 0.3 : 0.55 }
    private var tint: Color { Color(nsColor: status.tint) }
    private var isWatched: Bool { status.activity == .sharing || status.activity == .agent }

    var body: some View {
        screen
            .frame(width: 168, height: 105)
            .saturation(status.activity == .idle ? 0 : 1)
            .shadow(color: isWatched ? tint.opacity(glow) : .black.opacity(0.22), radius: isWatched ? 14 : 6, y: 3)
            .overlay(alignment: .bottomTrailing) {
                SettingsIcon(symbol: status.symbol, tint: tint, size: 36)
                    .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                    .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .strokeBorder(.white.opacity(0.35), lineWidth: 1))
                    .shadow(color: .black.opacity(0.3), radius: 4, y: 2)
                    .offset(x: 10, y: 10)
            }
            .padding(.trailing, 10)
            .padding(.bottom, 10)
            .accessibilityHidden(true)
            .task { wallpaper = await Wallpaper.thumbnail() }
    }

    private var screen: some View {
        ZStack(alignment: .top) {
            LinearGradient(colors: [Color(red: 0.36, green: 0.62, blue: 0.95), Color(red: 0.45, green: 0.36, blue: 0.85),
                                    Color(red: 0.93, green: 0.52, blue: 0.62)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
            if let wallpaper {
                Image(decorative: wallpaper, scale: 2)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: 162, height: 99)
            }
            Rectangle().fill(.black.opacity(0.22)).frame(height: 6)
        }
        .frame(width: 162, height: 99)
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .padding(3)
        .background(.black, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.18), lineWidth: 0.5))
    }
}

/// The main display's desktop picture, small. Only one that came with macOS:
/// reading a person's own picture could make macOS ask whether the Host may
/// open their Documents or Pictures folder. Otherwise the gradient stands in.
private enum Wallpaper {
    @MainActor static func thumbnail() async -> CGImage? {
        guard !HostSettingsGallery.isRunning, let screen = NSScreen.screens.first,
              let url = NSWorkspace.shared.desktopImageURL(for: screen)?.standardizedFileURL,
              ["/System/Library/", "/Library/"].contains(where: url.path.hasPrefix) else { return nil }
        return await Task.detached(priority: .utility) { () -> CGImage? in
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
            return CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: 480,
            ] as CFDictionary)
        }.value
    }
}
