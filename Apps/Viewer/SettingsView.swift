import AppKit
import GlassActCore
import GlassActSession
import GlassActTransport
import GlassActWire
import SwiftUI

/// Glass Act Viewer › Settings…: global defaults for new connections, plus permissions,
/// agents, viewer identity, known hosts, and updates.
struct SettingsView: View {
    @Bindable var settings: ViewerSettings
    let permissions: ViewerPermissions
    let viewerFingerprint: String
    let knownHosts: KnownHosts
    let nearby: NearbyHosts
    var onForgetHost: (_ key: String, _ fingerprint: String) -> Void = { _, _ in }
    @State private var hosts: [(key: String, fingerprint: String)] = []
    @State private var copied = false

    var body: some View {
        Form {
            Section {
                Picker("Show", selection: $settings.defaultShareMode) {
                    Text("Entire Display").tag(0)
                    Text("One Window").tag(1)
                }
                if settings.defaultShareMode == 0 {
                    Picker("Resolution", selection: $settings.defaultResolution) {
                        ForEach(ConnectModel.Resolution.ordered) { option in
                            Text(option.title).tag(option.rawValue)
                        }
                    }
                }
                Picker("When the network is slow", selection: $settings.qualityFloor) {
                    Text("Adjust Quality Automatically").tag(0)
                    Divider()
                    Text("Keep Quality High").tag(1)
                    Text("Keep Quality Medium").tag(2)
                    Text("Keep Quality Low").tag(3)
                }
                Picker("Moving content", selection: $settings.motionPreference) {
                    Text("Balanced").tag(0)
                    Text("Prefer Sharpness").tag(1)
                    Text("Prefer Smooth Motion").tag(2)
                }
                Picker("Color", selection: $settings.colorPreference) {
                    ForEach(ColorPreference.allCases) { option in
                        Text(option.title).tag(option.rawValue)
                    }
                }
                Toggle("Fill the screen in full screen", isOn: $settings.fullScreenReshapesHost)
                Toggle("Use AV1 video", isOn: $settings.videoAV1)
                Toggle("Use GSC4 4:4:4 video", isOn: $settings.videoGSC4)
            } header: {
                Text("New Connection Defaults — Picture")
            } footer: {
                Text("Applied to all new connections. Existing saved hosts keep their own settings — click ⋯ on any "
                     + "host card to customize a host individually. "
                     + "Color automatically uses Display P3 on wide-gamut screens with no extra bandwidth. "
                     + "10-bit Color and HDR use more bandwidth for smoother gradients and HDR highlights "
                     + "(HDR requires an HDR display on both Macs; works with HEVC Main10 or 10-bit AV1 on up-to-date hosts). "
                     + "Keeping quality high holds text crisp on a slow network, at the cost of fewer frames "
                     + "per second. Preferring sharpness also keeps moving content sharper whenever the "
                     + "network has room to spare, using more bandwidth. Preferring smooth motion lets "
                     + "moving content get softer so it arrives sooner, and on a slow network more frames get "
                     + "through; it needs an up-to-date host. Filling the screen asks the host to take this screen's shape while you're in "
                     + "full screen with Scale Down or Match This Mac, instead of showing bars beside a "
                     + "differently shaped picture; it goes back when you leave full screen. "
                     + "AV1 video is experimental. It keeps text sharper than HEVC, but works the host harder. "
                     + (VTRegionDecoder.canDecodeAV1
                        ? "It needs a host with Apple silicon; from an up-to-date one, it also uses "
                            + "less bandwidth than HEVC (even on slow networks). Older hosts fall back to HEVC "
                            + "on a slow network unless you prefer smooth motion."
                        : "It needs an up-to-date host with Apple silicon, and uses less bandwidth "
                            + "than HEVC; other hosts use HEVC.")
                     + " GSC4 4:4:4 video is experimental: on Apple silicon, it keeps colored text and fine "
                     + "1-pixel UI edges full-chroma sharp in 8-bit color (Automatic) once the network has "
                     + "room (6 Mbps or faster), falling back to AV1 or HEVC on slow networks and in "
                     + "10-bit Color or HDR.")
                    .settingsFooter()
            }

            Section {
                let selectedLayout = AudioChannelLayout(rawValue: settings.audioChannelLayout) ?? .stereo
                Picker("Channels", selection: $settings.audioChannelLayout) {
                    ForEach(AudioChannelLayout.allCases) { option in
                        Text(option.title).tag(option.rawValue)
                    }
                }
                Picker("Quality", selection: $settings.audioBitratePreset) {
                    ForEach(AudioBitratePreset.allCases) { preset in
                        Text(preset.label(for: selectedLayout)).tag(preset.rawValue)
                    }
                }
                Picker("Latency", selection: $settings.audioFrameDuration) {
                    ForEach(AudioFrameDuration.allCases) { option in
                        Text(option.title).tag(option.rawValue)
                    }
                }
            } header: {
                Text("New Connection Defaults — Audio")
            } footer: {
                Text("Stereo is used by default. 5.1 and 7.1 Surround use more audio bandwidth and require a host "
                     + "offering surround audio; hosts without it fall back to stereo automatically. "
                     + "Low Latency (5 ms) halves packetization delay on fast links. Adaptive playout buffering "
                     + "and adaptive FEC run automatically with zero overhead on clean LANs. Quality and latency "
                     + "can also be changed live in View › Audio.")
                    .settingsFooter()
            }

            Section {
                Toggle("Send system shortcuts", isOn: $settings.sendSystemShortcuts)
                if settings.sendSystemShortcuts && !permissions.accessibility {
                    LabeledContent(ViewerPermissions.PaneName.deviceControl) {
                        HStack(spacing: 8) {
                            Text("Not Allowed")
                                .foregroundStyle(.secondary)
                            Button(permissions.askedAccessibility ? "Open Settings…" : "Allow…") {
                                permissions.requestAccessibility()
                            }
                        }
                    }
                }
            } header: {
                Text("New Connection Defaults — Keyboard")
            } footer: {
                Text("Default for new connections; can also be overridden per host or toggled mid-session in View › Send System Shortcuts. "
                     + "Sends macOS shortcuts like ⌘Space, ⌘Tab, ⌘`, ⌘H, ⇧⌘3–6 and F1–F16 to the remote Mac while a "
                     + "session window has focus, matching built-in Screen Sharing. Mission Control (⌃↑, ⌃←, ⌃→) and "
                     + "hardware keys stay on this Mac. Needs Glass Act Viewer allowed under "
                     + "\(ViewerPermissions.PaneName.deviceControl).")
                    .settingsFooter()
            }

            Section {
                LabeledContent {
                    switch nearby.access {
                    case .allowed:
                        Label("Allowed", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    case .blocked:
                        Button("Open Settings…") { permissions.requestLocalNetwork(nearby) }
                    case .unknown:
                        Button("Allow…") { permissions.requestLocalNetwork(nearby) }
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(ViewerPermissions.PaneName.localNetwork)
                        Text("Find and reach Macs on your local network.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                LabeledContent {
                    if permissions.clipboard == .alwaysAllow {
                        Label("Always Allowed", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else {
                        HStack(spacing: 8) {
                            Text(permissions.clipboard == .alwaysDeny ? "Off" : "Asks Each Time")
                                .foregroundStyle(.secondary)
                            Button(permissions.clipboard == .default ? "Allow…" : "Open Settings…") {
                                permissions.requestClipboard()
                            }
                        }
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(ViewerPermissions.PaneName.clipboard)
                        Text("Copy and paste between Macs without macOS asking each time.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                LabeledContent {
                    if permissions.accessibility {
                        Label("Allowed", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else {
                        Button(permissions.askedAccessibility ? "Open Settings…" : "Allow…") {
                            permissions.requestAccessibility()
                        }
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(ViewerPermissions.PaneName.deviceControl)
                        Text("Send ⌘Space, ⌘Tab, F1–F16 and other macOS shortcuts while a session has focus.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        if permissions.awaitingAccessibility && !permissions.accessibility {
                            Text("Turn on Glass Act Viewer under \(ViewerPermissions.PaneName.deviceControl) — takes effect right away, no restart needed.")
                                .font(.caption)
                                .foregroundStyle(.tint)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            } header: {
                Text("Permissions")
            } footer: {
                Text(permissions.clipboard == .alwaysDeny
                     ? "All permissions are optional. Clipboard sharing is currently off — choose Always Allow for "
                        + "Glass Act Viewer under Paste from Other Apps to turn it back on."
                     : "All permissions are optional and take effect right away.")
                    .settingsFooter()
            }

            Section {
                Toggle("Allow agents to use this session", isOn: $settings.allowAgents)
            } header: {
                Text("Agents")
            } footer: {
                Text("Lets AI agents on this Mac — the glassact command, or an MCP client like Claude — see and use "
                     + "the Mac you’re connected to, through this window. You’ll see when one is active, your own "
                     + "input always comes first, and Connection › Stop Agent ends it. "
                     + "Connect one with: glassact mcp (attach_viewer), or glassact --session viewer …")
                    .settingsFooter()
            }

            Section {
                LabeledContent("Viewer ID") {
                    HStack(spacing: 8) {
                        Text(viewerFingerprint.isEmpty ? "Unavailable" : Self.abbreviated(viewerFingerprint))
                            .font(.callout.monospaced())
                            .foregroundStyle(.secondary)
                            .fixedSize()
                            .help(QUICIdentity.keyString(viewerFingerprint))
                            .textSelection(.enabled)
                        Button(copied ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(QUICIdentity.keyString(viewerFingerprint), forType: .string)
                            copied = true
                        }
                        .disabled(viewerFingerprint.isEmpty)
                    }
                }
            } header: {
                Text("This Viewer")
            } footer: {
                Text("A host asks its user to approve this viewer the first time you connect.")
                    .settingsFooter()
            }

            Section {
                if hosts.isEmpty {
                    Text("No hosts yet")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(hosts, id: \.key) { entry in
                        LabeledContent {
                            Button("Forget") { forget(entry) }
                        } label: {
                            Text(entry.key)
                            Text(Self.abbreviated(entry.fingerprint))
                                .font(.caption.monospaced())
                        }
                    }
                }
            } header: {
                Text("Known Hosts")
            } footer: {
                Text("Glass Act remembers each host’s key after the first connection, and won’t connect if it "
                     + "changes. Forget a host whose key changed for a reason you know about.")
                    .settingsFooter()
            }

            Section {
                Picker("Pre-release updates", selection: $settings.updateChannel) {
                    Text("Off").tag(UpdateChannel.Preference.regular)
                    Text("Until Next Full Release").tag(UpdateChannel.Preference.prereleaseOnce)
                    Text("Always").tag(UpdateChannel.Preference.prerelease)
                }
            } header: {
                Text("Updates")
            } footer: {
                Text(Self.updatesFooter(for: settings.updateChannel))
                    .settingsFooter()
            }
        }
        .formStyle(.grouped)
        .frame(minWidth: 460, minHeight: 420)
        .onAppear(perform: reload)
        .onChange(of: settings.sendSystemShortcuts) { _, _ in
            permissions.refresh()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didBecomeKeyNotification)) { _ in reload() }
        .animation(.smooth(duration: 0.25), value: nearby.access)
        .animation(.smooth(duration: 0.25), value: permissions.clipboard)
        .animation(.smooth(duration: 0.25), value: permissions.accessibility)
        .animation(.smooth(duration: 0.25), value: permissions.awaitingAccessibility)
    }

    private func reload() {
        hosts = knownHosts.all
        permissions.refresh()
        settings.updateChannel = AppUpdater.preference
        copied = false
    }

    private static func updatesFooter(for preference: UpdateChannel.Preference) -> String {
        switch preference {
        case .regular:
            AppUpdater.isRunningPrerelease
                ? "Only full releases will be offered. Glass Act Viewer will stay on this pre-release until "
                    + "the next full release is out."
                : "Only full releases are offered."
        case .prereleaseOnce:
            "Offers release candidates until the next full release ships, then switches back to Off."
        case .prerelease:
            "Offers release candidates before every full release."
        }
    }

    private func forget(_ entry: (key: String, fingerprint: String)) {
        try? knownHosts.forget(key: entry.key)
        onForgetHost(entry.key, entry.fingerprint)
        withAnimation { reload() }
    }

    /// "e6c9 2d22 cb33 … 8c13 6390".
    static func abbreviated(_ fp: String) -> String { QUICIdentity.abbreviatedKeyString(fp) }
}

private extension Text {
    func settingsFooter() -> some View {
        font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}
