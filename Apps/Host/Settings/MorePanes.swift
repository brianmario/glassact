import GlassActShare
import GlassActTransport
import SwiftUI

/// Settings › Picture & Sound: how much of the network the picture may use,
/// and whether this Mac's sound goes with it.
struct MediaPane: View {
    let model: HostSettingsModel
    @State private var removingDriver = false

    var body: some View {
        Form {
            Section("Picture") {
                Picker(selection: Binding(get: { model.bandwidthMbit }, set: model.setBandwidth)) {
                    Text("Automatic").tag(0)
                    Divider()
                    ForEach(bandwidthChoices, id: \.self) { Text("Up to \($0) Mbit/s").tag($0) }
                } label: {
                    SettingsLabel("Bandwidth", model.bandwidthMbit == 0 ? "Follows what the network can carry."
                                                                       : "Leaves the rest of the network for everything else.")
                }
            }

            Section("Sound") {
                Toggle(isOn: Binding(get: { model.sharesSystemAudio }, set: model.setSharesSystemAudio)) {
                    SettingsLabel("Share system audio",
                                  "Sends sound from apps on this Mac while a whole display is shared. The microphone "
                                      + "stays off.")
                }
            }

            Section {
                HStack(spacing: 12) {
                    SettingsIcon(symbol: "hifispeaker.2.fill", tint: .pink)
                    SettingsLabel("Surround driver", driverDetail)
                    Spacer(minLength: 12)
                    driverControls
                }
                .padding(.vertical, 2)
                .accessibilityElement(children: .contain)
            } header: {
                Text("Surround Sound")
            } footer: {
                Text("Stereo needs no driver. For 5.1 and 7.1, a virtual speaker with no microphone is used only while "
                     + "a viewer asks for surround, and your own speakers come back afterward.")
                    .settingsFooter()
            }
        }
        .confirmationDialog("Remove the surround driver?", isPresented: $removingDriver) {
            Button("Remove", role: .destructive, action: model.uninstallAudioDriver)
        } message: {
            Text("Viewers will hear stereo. macOS asks for an administrator’s password. You can install it again anytime.")
        }
    }

    /// The offered limits, plus one set some other way so the picker can show it.
    private var bandwidthChoices: [Int] {
        Set(HostController.bandwidthChoicesMbit + [model.bandwidthMbit]).filter { $0 > 0 }.sorted()
    }

    private var driverDetail: String {
        if case .notBundled = model.audioDriver { return "Not part of this build." }
        if model.isUpdatingAudioDriver { return "Updating…" }
        if model.hasViewer { return "Can be changed once the viewer disconnects." }
        return switch model.audioDriver {
        case .notBundled, .notInstalled: "Adds 5.1 and 7.1 sound."
        case .installedNotLoaded(let version): "Version \(version) is installed, but macOS hasn’t loaded it yet."
        case .updateAvailable(let installed, let bundled): "Version \(bundled) is ready to replace \(installed)."
        case .ready(let version): "Installed, version \(version)."
        }
    }

    @ViewBuilder private var driverControls: some View {
        if model.isUpdatingAudioDriver {
            ProgressView().controlSize(.small)
        } else {
            Group {
                switch model.audioDriver {
                case .notBundled: EmptyView()
                case .notInstalled: Button("Install…", action: model.installAudioDriver)
                case .installedNotLoaded:
                    Button("Remove…") { removingDriver = true }
                    Button("Reload…", action: model.installAudioDriver)
                case .updateAvailable:
                    Button("Remove…") { removingDriver = true }
                    Button("Update…", action: model.installAudioDriver)
                case .ready:
                    Button("Remove…") { removingDriver = true }
                }
            }
            .disabled(model.hasViewer)
        }
    }
}

/// Settings › Permissions: the setup window's rows, at hand afterward too.
struct PermissionsPane: View {
    let permissions: HostPermissions

    var body: some View {
        Form {
            Section {
                PermissionRows(permissions: permissions)
            } footer: {
                Text("You can change these anytime in System Settings › Privacy & Security.").settingsFooter()
            }
        }
    }
}

/// Settings › General: the app itself.
struct GeneralPane: View {
    let model: HostSettingsModel

    var body: some View {
        Form {
            Section {
                HStack(spacing: 14) {
                    Image(nsImage: NSApp.applicationIconImage)
                        .resizable()
                        .frame(width: 56, height: 56)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Glass Act Host").font(.title3.weight(.semibold))
                        Text("Version \(BuildInfo.version)")
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .help(BuildInfo.stamp)
                    }
                    Spacer()
                    Button("About…", action: model.showAbout)
                }
                .padding(.vertical, 4)
            }

            Section {
                Toggle(isOn: Binding(get: { model.opensAtLogin }, set: model.setOpensAtLogin)) {
                    SettingsLabel("Open at login", "So viewers can reach this Mac after a restart.")
                }
                if model.loginNeedsApproval {
                    LabeledContent {
                        Button("Open Login Items…", action: OpenAtLogin.openLoginItemsSettings)
                    } label: {
                        WarningLabel(text: "Switched off in System Settings")
                    }
                }
            }

            if model.updatesEnabled {
                Section {
                    Toggle("Check for updates automatically",
                           isOn: Binding(get: { model.checksAutomatically }, set: model.setChecksAutomatically))
                    Picker("Pre-release updates",
                           selection: Binding(get: { model.prereleases }, set: model.setPrereleases)) {
                        Text("Off").tag(UpdateChannel.Preference.regular)
                        Text("Until Next Full Release").tag(UpdateChannel.Preference.prereleaseOnce)
                        Text("Always").tag(UpdateChannel.Preference.prerelease)
                    }
                    LabeledContent {
                        Button("Check Now", action: model.checkForUpdates)
                    } label: {
                        if let last = model.lastUpdateCheck {
                            Text("Last checked \(last, format: .relative(presentation: .named))")
                                .foregroundStyle(.secondary)
                        } else {
                            Text("Not checked yet").foregroundStyle(.secondary)
                        }
                    }
                } header: {
                    Text("Updates")
                } footer: {
                    Text(updatesFooter).settingsFooter()
                }
            }

            Section {
                LabeledContent {
                    Button("Uninstall…", action: model.onUninstall)
                } label: {
                    SettingsLabel("Uninstall Glass Act Host", "Shows what will be removed before anything is.")
                }
            }
        }
    }

    private var updatesFooter: String {
        switch model.prereleases {
        case .regular:
            AppUpdater.isRunningPrerelease ? "Stays on this pre-release until the next full release is out."
                                           : "Only full releases are offered."
        case .prereleaseOnce: "Offers release candidates until the next full release, then switches back to Off."
        case .prerelease: "Offers release candidates before every full release."
        }
    }
}

/// Settings › Developer: traces, diagnostics and the raw status line, for
/// whoever is tuning the codec or filing an issue.
struct DeveloperPane: View {
    let model: HostSettingsModel

    var body: some View {
        Form {
            Section {
                LabeledContent {
                    Button(model.isRecording ? "Stop Recording" : "Record", action: model.toggleRecording)
                        .tint(model.isRecording ? .red : nil)
                } label: {
                    SettingsLabel("Record trace", model.isRecording ? "Recording this screen now."
                                                                    : "Captures this screen’s changes to a file on this Mac.")
                }
                LabeledContent {
                    Button("Start", action: model.timedRecording).disabled(model.isRecording)
                } label: {
                    SettingsLabel("Record 30 seconds", "Starts after 5 seconds, so you can set the scene.")
                }
                LabeledContent("Saved traces") { Button("Show in Finder", action: model.showTraces) }
            } header: {
                Text("Traces")
            }

            Section {
                LabeledContent {
                    if model.isSavingDiagnostics {
                        ProgressView().controlSize(.small)
                    } else {
                        Button("Save", action: model.saveDiagnostics)
                    }
                } label: {
                    SettingsLabel("Save diagnostics bundle", model.hasViewer ? "From this Mac and the connected viewer."
                                                                            : "From this Mac only: no viewer is connected.")
                }
                LabeledContent("Saved diagnostics") { Button("Show in Finder", action: model.showDiagnostics) }
                LabeledContent("Crash reports") { Button("Show in Finder", action: model.onShowCrashReports) }
            } header: {
                Text("Diagnostics")
            }

            Section("Latest Event") {
                Text(model.latestEvent)
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}
