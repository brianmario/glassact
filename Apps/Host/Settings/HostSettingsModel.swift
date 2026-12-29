import AppKit
import GlassActShare
import GlassActTransport
import Observation

/// What the settings window shows, copied out of the controller so the window
/// follows changes made elsewhere (a viewer connecting, a switch flipped in
/// System Settings) and so the views never reach into the engine. Without a
/// controller (previews, the screenshot gallery) it only holds values.
@MainActor @Observable
final class HostSettingsModel {
    // Sharing
    var status = HostStatus.starting
    var hasViewer = false
    var isCapturing = false
    var agentControls = false
    var agentPaused = false
    var computerName = ""
    var address = ""
    /// This Mac's key ID, or empty before the identity loads.
    var fingerprint = ""
    var visibleNearby = true
    var choseDisplay = false
    var crashNoticeTitle: String?

    // Viewers and agents
    var newViewers = NewViewerPolicy.signIn
    var failedSignIns = 0
    var lastFailedSignInAddress = ""
    var lockWhenViewerLeaves = true
    var entries: [AuthorizedViewers.Entry] = []
    var connected: String?
    var agentsMayControl = true
    var agentTimeLimit = 60

    // Picture and sound
    var bandwidthMbit = 0
    var sharesSystemAudio = false
    var audioDriver = VirtualAudioDriverStatus.notBundled
    var isUpdatingAudioDriver = false

    // General
    var opensAtLogin = false
    var loginNeedsApproval = false
    var updatesEnabled = false
    var checksAutomatically = false
    var prereleases = UpdateChannel.Preference.regular
    var lastUpdateCheck: Date?

    // Developer
    var isRecording = false
    var latestEvent = "starting"
    var isSavingDiagnostics = false

    let permissions: HostPermissions
    @ObservationIgnored private let controller: HostController?
    @ObservationIgnored var updater: AppUpdater?
    @ObservationIgnored var identityError: String?

    // What only the app delegate can do.
    @ObservationIgnored var onVisibleNearbyChanged: () -> Void = {}
    @ObservationIgnored var onShowCrashNotice: () -> Void = {}
    @ObservationIgnored var onShowCrashReports: () -> Void = {}
    @ObservationIgnored var onUninstall: () -> Void = {}

    init(controller: HostController?, permissions: HostPermissions) {
        self.controller = controller
        self.permissions = permissions
    }

    var viewers: [AuthorizedViewers.Entry] { entries.filter { !$0.isAgent } }
    var agents: [AuthorizedViewers.Entry] { entries.filter(\.isAgent) }

    // MARK: - Refresh

    /// Cheap: called every second while the window is open, and on each change.
    func refresh() {
        guard let controller else { return }
        let agent = controller.agentAccess.snapshot
        update(\.status, .current(controller, identityError: identityError))
        update(\.hasViewer, controller.hasViewer)
        update(\.isCapturing, controller.isRunning)
        update(\.agentControls, agent.agentActive && !agent.viewOnly)
        update(\.agentPaused, agent.paused)
        update(\.fingerprint, controller.fingerprint)
        update(\.visibleNearby, HostPresence.visibleNearby)
        update(\.choseDisplay, controller.choseDisplay)
        update(\.newViewers, controller.newViewerPolicy)
        update(\.failedSignIns, controller.failedSignIns)
        update(\.lastFailedSignInAddress, controller.lastFailedSignInAddress)
        update(\.lockWhenViewerLeaves, controller.lockOnDisconnect)
        update(\.entries, controller.authorizedViewers.all)
        update(\.connected, controller.connectedViewerFingerprint)
        update(\.agentsMayControl, controller.agentAccess.allowControl)
        update(\.agentTimeLimit, controller.agentAccess.timeLimitMinutes)
        update(\.bandwidthMbit, controller.bandwidthLimitMbit)
        update(\.sharesSystemAudio, controller.sharesSystemAudio)
        update(\.isRecording, controller.isRecording)
        update(\.updatesEnabled, updater?.isEnabled == true)
        update(\.checksAutomatically, updater?.checksAutomatically == true)
        update(\.lastUpdateCheck, updater?.lastCheck)
        update(\.prereleases, AppUpdater.preference)
    }

    /// The rest, which asks other processes (login items, Core Audio) or the
    /// network interfaces: when the window opens or comes forward.
    func refreshAll() {
        refresh()
        guard let controller else { return }
        permissions.refresh()
        update(\.computerName, HostPresence.computerName)
        update(\.address, HostPresence.localAddress)
        update(\.opensAtLogin, OpenAtLogin.isEnabled)
        update(\.loginNeedsApproval, OpenAtLogin.needsApproval)
        update(\.audioDriver, controller.virtualAudioDriverStatus())
    }

    private func update<V: Equatable>(_ key: ReferenceWritableKeyPath<HostSettingsModel, V>, _ value: V) {
        if self[keyPath: key] != value { self[keyPath: key] = value }
    }

    // MARK: - Sharing

    func disconnectViewer() { controller?.disconnectViewer(); refresh() }
    func pauseAgent() { controller?.pauseAgent(); refresh() }
    func resumeAgent() { controller?.resumeAgent(); refresh() }
    func chooseDisplay() { controller?.presentPicker() }

    func setVisibleNearby(_ on: Bool) {
        visibleNearby = on
        guard controller != nil else { return }
        HostPresence.visibleNearby = on
        onVisibleNearbyChanged()
        refresh()
    }

    static func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    // MARK: - Viewers and agents

    func setNewViewers(_ policy: NewViewerPolicy) {
        newViewers = policy
        controller?.newViewerPolicy = policy
    }

    func setLockWhenViewerLeaves(_ on: Bool) {
        lockWhenViewerLeaves = on
        controller?.lockOnDisconnect = on
    }

    func rename(_ entry: AuthorizedViewers.Entry, to name: String) {
        controller?.renameViewer(entry.fingerprint, to: name)
        refresh()
    }

    func setViewOnly(_ entry: AuthorizedViewers.Entry, _ viewOnly: Bool) {
        controller?.setViewerViewOnly(entry.fingerprint, viewOnly)
        refresh()
    }

    func allowUnlock(_ entry: AuthorizedViewers.Entry) {
        controller?.confirmViewerForUnlock(entry.fingerprint)
        refresh()
    }

    func forget(_ entry: AuthorizedViewers.Entry) {
        controller?.forgetViewer(entry.fingerprint)
        refresh()
    }

    func forgetAll() {
        controller?.forgetApprovedViewers()
        refresh()
    }

    func setAgentsMayControl(_ on: Bool) {
        agentsMayControl = on
        guard let controller else { return }
        controller.agentAccess.allowControl = on
        controller.agentAudit.log("agent control switched \(on ? "on" : "off") at this Mac")
    }

    func setAgentTimeLimit(_ minutes: Int) {
        agentTimeLimit = minutes
        controller?.agentAccess.timeLimitMinutes = minutes
    }

    func showAgentActivity() {
        guard let url = controller?.agentAudit.fileURL else { return }
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        NSWorkspace.shared.open(url)
    }

    // MARK: - Picture and sound

    func setBandwidth(_ mbit: Int) {
        bandwidthMbit = mbit
        controller?.bandwidthLimitMbit = mbit
    }

    func setSharesSystemAudio(_ on: Bool) {
        sharesSystemAudio = on
        controller?.sharesSystemAudio = on
    }

    func installAudioDriver() {
        guard let controller, !isUpdatingAudioDriver, !controller.hasViewer else { return }
        isUpdatingAudioDriver = true
        controller.installSurroundAudioDriver { [self] result in
            isUpdatingAudioDriver = false
            refreshAll()
            switch result {
            case .success(.installedNotLoaded):
                Self.alert("Surround Driver Installed",
                           "macOS hasn’t finished loading it yet. Try Reload, or restart this Mac.")
            case .success, .failure(.cancelled):
                break
            case .failure(let error):
                Self.alert("Couldn’t Install the Surround Driver", error.localizedDescription)
            }
        }
    }

    func uninstallAudioDriver() {
        guard let controller, !isUpdatingAudioDriver, !controller.hasViewer else { return }
        isUpdatingAudioDriver = true
        controller.uninstallSurroundAudioDriver { [self] result in
            isUpdatingAudioDriver = false
            refreshAll()
            switch result {
            case .success, .failure(.cancelled):
                break
            case .failure(let error):
                Self.alert("Couldn’t Remove the Surround Driver", error.localizedDescription)
            }
        }
    }

    private static func alert(_ title: String, _ message: String) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        NSApp.activate()
        alert.runModal()
    }

    // MARK: - General

    func setOpensAtLogin(_ on: Bool) {
        guard let controller else { opensAtLogin = on; return }
        // Switched off in System Settings: only the user can turn it back on there.
        if OpenAtLogin.needsApproval {
            OpenAtLogin.openLoginItemsSettings()
        } else if let error = OpenAtLogin.set(on) {
            controller.onStatus(error)
        } else if OpenAtLogin.needsApproval {
            OpenAtLogin.openLoginItemsSettings()
        }
        refreshAll()
    }

    func checkForUpdates() { updater?.checkForUpdates(nil) }

    func setChecksAutomatically(_ on: Bool) {
        checksAutomatically = on
        updater?.checksAutomatically = on
    }

    func setPrereleases(_ preference: UpdateChannel.Preference) {
        prereleases = preference
        updater?.setPreference(preference)
    }

    func showAbout() {
        NSApp.activate()
        AboutPanel.show(tagline: "Shares this Mac’s screen with Glass Act Viewer — pixel-exact, over a lossy network.")
    }

    // MARK: - Developer

    func toggleRecording() { controller?.toggleRecording(); refresh() }
    func timedRecording() { controller?.timedRecording() }

    func showTraces() {
        let dir = HostController.dataDirectory.appendingPathComponent("traces")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    func saveDiagnostics() {
        guard let controller, !isSavingDiagnostics else { return }
        isSavingDiagnostics = true
        latestEvent = "assembling diagnostics bundle…"
        controller.saveDiagnosticsBundle { [self] result in
            isSavingDiagnostics = false
            switch result {
            case let .success(saved): NSWorkspace.shared.activateFileViewerSelecting([saved.url])
            case let .failure(error): Self.alert("Couldn’t Save the Diagnostics", error.localizedDescription)
            }
        }
    }

    func showDiagnostics() {
        guard let dir = controller?.diagnosticsDirectory else { return }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        if let newest = DiagnosticsBundleStore(directory: dir).bundles().first {
            NSWorkspace.shared.activateFileViewerSelecting([newest])
        } else {
            NSWorkspace.shared.open(dir)
        }
    }
}
