import AppKit
import Foundation
import GlassActCore
import GlassActHybridVideo
import GlassActShare
import GlassActTransport
import os
import ScreenCaptureKit
import Security

/// Transfer box for `SCContentFilter` across the picker's off-main callback.
private struct PickerFilterBox: @unchecked Sendable {
    let filter: SCContentFilter
}

/// Thin macOS Host menu-bar adapter over `GlassActShare.HostShareServer` (#42).
///
/// Owns app-specific concerns only: identity loading, mutual-TLS viewer
/// approvals (`AuthorizedViewers`, `ApprovalAlert`, `SignInGate`,
/// `HostNotifications`), `UserDefaults`-persisted preferences, and the
/// system `SCContentSharingPicker`. All sharing logic lives in `GlassActShare`.
final class HostController: NSObject, SCContentSharingPickerObserver, @unchecked Sendable {
    static let controlPort: UInt16 = 4433
    static let newViewerPolicyKey = "glassact.host.newViewers"
    static let systemAudioKey = "glassact.shareSystemAudio"
    static let lockOnDisconnectKey = "glassact.lockOnDisconnect"
    static let lockGraceSeconds = HostShareServer.defaultLockGraceSeconds
    static let bandwidthDefaultsKey = "glassact.bandwidthLimitMbit"
    /// 0 = Auto (follow the link). Choices offered in the menu.
    static let bandwidthChoicesMbit = [0, 25, 50, 100]

    /// Pinned full-screen video is simply how the host works.
    /// GLASSACT_TILE_ONLY=1 is a debug-only escape hatch for A/B measuring
    /// against the tile path — not a user-facing mode.
    static var videoEnabled: Bool {
        ProcessInfo.processInfo.environment["GLASSACT_TILE_ONLY"] == nil
    }

    /// Bundle identifier of the embedded sandboxed network XPC service (§13, #35).
    static var networkServiceBundleID: String {
        (Bundle.main.bundleIdentifier ?? "app.glassact.host") + ".network"
    }

    /// Release builds always isolate the network stack in `HostNetworkService.xpc`.
    /// Debug builds honor `GLASSACT_IN_PROCESS_NETWORK=1` for local A/B profiling.
    static var usesSandboxedNetworkService: Bool {
        #if DEBUG
        return ProcessInfo.processInfo.environment["GLASSACT_IN_PROCESS_NETWORK"] == nil
        #else
        return true
        #endif
    }

    /// The Host's AV1 encoder (§4.6): Glass Act's own (`HybridRegionEncoder`), on Apple silicon;
    /// elsewhere HEVC only.
    static let av1Encoder: HostVideoEncoders.AV1 = .glassAct

    /// ~/Library/Application Support/Glass Act (see AppPaths).
    static var dataDirectory: URL { AppPaths.dataDirectory }

    static func rateLimit(forMbit mbit: Int) -> RateLimit {
        mbit > 0 ? .megabits(mbit) : .auto
    }

    typealias Phase = HostShareServer.Phase

    var onStatus: (String) -> Void = { _ in }
    var onPhase: (Phase) -> Void = { _ in }
    var onPermissionProblem: () -> Void = {}
    var onApprovalsChanged: (() -> Void)?

    private var identity: SecIdentity?
    private(set) var fingerprint = ""
    private let activeXPCListener = OSAllocatedUnfairLock<XPCHostListener?>(uncheckedState: nil)

    /// Viewer certificate fingerprints approved by the person at this Mac.
    let authorizedViewers = AuthorizedViewers(
        url: HostController.dataDirectory.appendingPathComponent(IdentityFiles.approvedViewers))
    private var approvalsPending: Set<String> = []
    private var deniedThisRun: Set<String> = []
    private var promptGate = ApprovalPromptGate()

    /// Wrong passwords since launch, for the menu (main thread).
    private(set) var failedSignIns = 0
    private(set) var lastFailedSignInAddress = ""

    private lazy var signInGate = SignInGate(
        verifier: LocalAccountVerifier(),
        policy: { [weak self] in self?.newViewerPolicy ?? .closed },
        isApproved: { [weak self] fingerprint in self?.authorizedViewers.contains(fingerprint) ?? false },
        approve: { [weak self] approval in self?.approveSignedIn(approval) ?? false },
        onEvent: { [weak self] event in
            DispatchQueue.main.async { self?.signInEvent(event) }
        })

    private lazy var shareServer: HostShareServer = makeShareServer()

    override init() {
        super.init()
        _ = shareServer
    }

    private func makeShareServer() -> HostShareServer {
        let videoEncoders: HostVideoEncoderSuite = Self.videoEnabled
            ? .glassAct(av1: Self.av1Encoder)
            : .tileOnly
        let initialLock = UserDefaults.standard.object(forKey: Self.lockOnDisconnectKey) as? Bool ?? true
        let initialMbit = UserDefaults.standard.integer(forKey: Self.bandwidthDefaultsKey)
        let options = HostShareServer.Options(
            videoEncoders: videoEncoders,
            capabilities: .all,
            dataDirectory: Self.dataDirectory,
            viewerLogsDirectory: AppPaths.logsDirectory.appendingPathComponent("from-viewer"),
            persistStatusLog: true,
            rateLimit: Self.rateLimit(forMbit: initialMbit),
            lockOnDisconnect: initialLock,
            lockGraceSeconds: Self.lockGraceSeconds
        )
        let server = HostShareServer(options: options) { [weak self] in
            guard let self, let identity = self.identity else {
                throw NSError(domain: "app.glassact.host", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "host identity not loaded"])
            }
            let gate = self.signInGate
            guard Self.usesSandboxedNetworkService else {
                self.activeXPCListener.withLockUnchecked { $0 = nil }
                return try QUICServer(
                    port: Self.controlPort,
                    identity: identity,
                    authorizePeer: { [weak self] peer in
                        self?.authorize(peer: peer) ?? false
                    },
                    signIn: { request, peer, address, reply in
                        gate.handle(request, peer: peer, address: address, reply: reply)
                    }
                )
            }
            let approved = Set(self.authorizedViewers.all.map(\.fingerprint))
            let listener = try XPCHostListener(
                serviceName: Self.networkServiceBundleID,
                port: Self.controlPort,
                identity: identity,
                approvedFingerprints: approved,
                onUnapprovedPeer: { [weak self] peer in
                    self?.handleUnapprovedPeer(peer)
                },
                signIn: { request, peer, address, reply in
                    gate.handle(request, peer: peer, address: address) { response in
                        reply(response, response.status == .approved ? peer.fingerprint : nil)
                    }
                }
            )
            listener.onServiceRestarted = { [weak self] in
                DispatchQueue.main.async {
                    self?.onStatus("network service restarted — listening on port \(Self.controlPort)")
                }
            }
            self.activeXPCListener.withLockUnchecked { $0 = listener }
            return listener
        }
        server.sharesSystemAudio = UserDefaults.standard.bool(forKey: Self.systemAudioKey)
        server.onStatus = { [weak self] msg in self?.onStatus(msg) }
        server.onPhase = { [weak self] phase in self?.onPhase(phase) }
        server.onPermissionProblem = { [weak self] in self?.onPermissionProblem() }
        server.admitReadyPeer = { [weak self] peer in
            guard let self, let peer, let entry = self.authorizedViewers.entry(for: peer.fingerprint) else {
                return nil
            }
            let isAgent = entry.isAgent || peer.isAgent
            let summary = "\(isAgent ? "agent" : "viewer") key \(QUICIdentity.abbreviatedKeyString(peer.fingerprint))"
            return HostShareServer.SessionAdmission(
                viewOnly: entry.viewOnly,
                isAgent: isAgent,
                allowRemoteUnlock: self.canRemoteUnlock(peer: peer),
                peerSummary: summary
            )
        }
        server.isAgentPeer = { [weak self] peer in
            self?.authorizedViewers.isAgentPeer(peer) ?? peer.isAgent
        }
        server.canRemoteUnlockPeer = { [weak self] peer in
            self?.canRemoteUnlock(peer: peer) ?? false
        }
        server.onPeerConnected = { [weak self] peer, remoteAddress, _ in
            guard let self else { return }
            self.authorizedViewers.noteSeen(peer.fingerprint, kind: peer.isAgent ? .agent : .viewer,
                                            address: remoteAddress)
            self.approvalsChanged()
        }
        server.onViewerDeviceName = { [weak self] peer, name in
            guard let self else { return }
            self.authorizedViewers.noteDevice(peer.fingerprint, device: name)
            self.approvalsChanged()
        }
        server.onAgentLabel = { [weak self] peer, label in
            guard let self else { return }
            self.authorizedViewers.noteLabel(peer.fingerprint, label: label)
            self.approvalsChanged()
        }
        server.hostDiagnosticsMetadataProvider = {
            HostDiagnosticsMetadata.current(
                usesSandboxedNetworkService: Self.usesSandboxedNetworkService,
                surroundAudioDriverStatus: Self.describeAudioDriverStatus(VirtualAudioDriverInstaller.status())
            )
        }
        return server
    }

    // MARK: - Forwarded server state & actions

    var phase: Phase { shareServer.phase }
    var viewerConnectedAt: Date? { shareServer.viewerConnectedAt }
    var isRunning: Bool { shareServer.isRunning }
    var isListening: Bool { shareServer.isListening }
    var isRecording: Bool { shareServer.isRecording }
    var hasViewer: Bool { shareServer.hasViewer }
    var connectedViewerFingerprint: String? { shareServer.connectedViewerFingerprint }
    var agentAccess: AgentAccess { shareServer.agentAccess }
    var agentAudit: AgentAudit { shareServer.agentAudit }

    func startListening() {
        guard identity != nil else { return }
        shareServer.startListening()
    }

    func checkCaptureHealth() {
        shareServer.checkCaptureHealth()
    }

    func disconnectViewer(status: String = "viewer disconnected from this Mac") {
        shareServer.disconnectViewer(status: status)
    }

    func stop() {
        SCContentSharingPicker.shared.isActive = false
        SCContentSharingPicker.shared.remove(self)
        activeXPCListener.withLockUnchecked { $0 = nil }
        shareServer.stop()
    }

    func stopAndDrainForUninstall() {
        SCContentSharingPicker.shared.isActive = false
        SCContentSharingPicker.shared.remove(self)
        activeXPCListener.withLockUnchecked { $0 = nil }
        shareServer.stopAndDrainForUninstall()
    }

    func toggleRecording() { shareServer.toggleRecording() }

    func timedRecording(delaySeconds: Double = 5, durationSeconds: Double = 30) {
        shareServer.timedRecording(delaySeconds: delaySeconds, durationSeconds: durationSeconds)
    }

    var diagnosticsDirectory: URL { shareServer.diagnosticsDirectory }

    func saveDiagnosticsBundle(
        completion: @escaping @MainActor (Result<DiagnosticsBundleStore.SavedBundle, any Error>) -> Void
    ) {
        shareServer.saveDiagnosticsBundle { result in
            DispatchQueue.main.async {
                MainActor.assumeIsolated { completion(result) }
            }
        }
    }

    private static func describeAudioDriverStatus(_ status: VirtualAudioDriverStatus) -> String {
        switch status {
        case .notBundled: "notBundled"
        case .notInstalled: "notInstalled"
        case let .installedNotLoaded(version): "installedNotLoaded(\(version))"
        case let .updateAvailable(installed, bundled): "updateAvailable(\(installed)->\(bundled))"
        case let .ready(version): "ready(\(version))"
        }
    }

    func recoverInterruptedTraces() { shareServer.recoverInterruptedTraces() }
    func recoverInterruptedAudioOutput() { shareServer.recoverInterruptedAudioOutput() }
    func agentPolicyChanged() { shareServer.agentPolicyChanged() }
    func pauseAgent() { shareServer.pauseAgent() }
    func resumeAgent() { shareServer.resumeAgent() }

    // MARK: - Surround Audio Driver (`GlassActAudio.driver`)

    func virtualAudioDriverStatus() -> VirtualAudioDriverStatus {
        let status = VirtualAudioDriverInstaller.status()
        _ = shareServer.refreshVirtualAudioDriverAvailability()
        return status
    }

    func installSurroundAudioDriver(
        completion: @escaping @MainActor (Result<VirtualAudioDriverStatus, VirtualAudioDriverError>) -> Void
    ) {
        shareServer.stopVirtualAudioForDriverChange()
        let hostBundleURL = Bundle.main.bundleURL
        let controller = self
        DispatchQueue.global(qos: .userInitiated).async {
            let result = VirtualAudioDriverInstaller.install(from: hostBundleURL)
            DispatchQueue.main.async {
                _ = controller.shareServer.refreshVirtualAudioDriverAvailability()
                switch result {
                case .success(let status):
                    controller.onStatus("surround audio driver installed (\(status))")
                case .failure(.cancelled):
                    break
                case .failure(let error):
                    controller.onStatus("surround audio driver install failed: \(error.localizedDescription)")
                }
                MainActor.assumeIsolated {
                    completion(result)
                }
            }
        }
    }

    func uninstallSurroundAudioDriver(
        completion: @escaping @MainActor (Result<Void, VirtualAudioDriverError>) -> Void
    ) {
        shareServer.stopVirtualAudioForDriverChange()
        let hostBundleURL = Bundle.main.bundleURL
        let controller = self
        DispatchQueue.global(qos: .userInitiated).async {
            let result = VirtualAudioDriverInstaller.uninstall(hostBundleURL: hostBundleURL)
            DispatchQueue.main.async {
                _ = controller.shareServer.refreshVirtualAudioDriverAvailability()
                switch result {
                case .success:
                    controller.onStatus("surround audio driver uninstalled")
                case .failure(.cancelled):
                    break
                case .failure(let error):
                    controller.onStatus("surround audio driver uninstall failed: \(error.localizedDescription)")
                }
                MainActor.assumeIsolated {
                    completion(result)
                }
            }
        }
    }

    // MARK: - Identity (§13)

    func loadIdentity() throws {
        let (loaded, source) = try QUICIdentity.loadForApp(directory: Self.dataDirectory, name: "identity",
                                                           commonName: "glassact-host")
        identity = loaded
        fingerprint = try QUICIdentity.fingerprint(of: loaded)
        print("glassact-host key: \(QUICIdentity.keyString(fingerprint))")
        onStatus("identity: \(source.description)")
        onStatus("ready (port \(Self.controlPort))")
    }

    // MARK: - Persisted Host preferences

    /// Any thread. What happens to a viewer key this Mac hasn't approved.
    var newViewerPolicy: NewViewerPolicy {
        get {
            UserDefaults.standard.string(forKey: Self.newViewerPolicyKey)
                .flatMap(NewViewerPolicy.init(rawValue:)) ?? .signIn
        }
        set {
            UserDefaults.standard.set(newValue.rawValue, forKey: Self.newViewerPolicyKey)
            onStatus("new viewers: \(newValue.rawValue)")
        }
    }

    var sharesSystemAudio: Bool {
        get { shareServer.sharesSystemAudio }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.systemAudioKey)
            shareServer.sharesSystemAudio = newValue
        }
    }

    /// Main thread. Persisted; default on — a remote session must not leave
    /// the Mac unlocked and unattended when the viewer drops.
    var lockOnDisconnect: Bool {
        get { UserDefaults.standard.object(forKey: Self.lockOnDisconnectKey) as? Bool ?? true }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.lockOnDisconnectKey)
            shareServer.lockOnDisconnect = newValue
            onStatus(newValue ? "lock on disconnect: on" : "lock on disconnect: off")
        }
    }

    /// Main thread. Persisted; the default (nothing stored) is Auto.
    var bandwidthLimitMbit: Int {
        get { UserDefaults.standard.integer(forKey: Self.bandwidthDefaultsKey) }
        set {
            UserDefaults.standard.set(newValue, forKey: Self.bandwidthDefaultsKey)
            shareServer.rateLimit = Self.rateLimit(forMbit: newValue)
            onStatus(newValue == 0 ? "bandwidth: auto (follows the link)" : "bandwidth: limited to \(newValue) Mbit/s")
        }
    }

    // MARK: - Viewer authorization & sign-in (§13)

    private func approvalsChanged() {
        let approved = Set(authorizedViewers.all.map(\.fingerprint))
        activeXPCListener.withLockUnchecked { $0 }?.updateApprovedFingerprints(approved)
        DispatchQueue.main.async { [weak self] in self?.onApprovalsChanged?() }
    }

    private func handleUnapprovedPeer(_ peer: QUICTransport.PeerCertificate) {
        guard !authorizedViewers.contains(peer.fingerprint) else { return }
        let policy = newViewerPolicy
        if policy == .ask || (peer.isAgent && policy != .closed) {
            DispatchQueue.main.async { [weak self] in self?.requestApproval(peer) }
        }
    }

    private func authorize(peer: QUICTransport.PeerCertificate) -> Bool {
        if authorizedViewers.contains(peer.fingerprint) { return true }
        handleUnapprovedPeer(peer)
        return false
    }

    private func canRemoteUnlock(peer: QUICTransport.PeerCertificate?) -> Bool {
        guard let peer,
              !peer.isAgent,
              let entry = authorizedViewers.entry(for: peer.fingerprint),
              !entry.isAgent,
              entry.approvedAs == .viewer,
              !entry.viewOnly else { return false }
        return true
    }

    private func approveSignedIn(_ approval: SignInGate.Approval) -> Bool {
        do {
            try authorizedViewers.add(approval.fingerprint, viewOnly: false, kind: .viewer)
            authorizedViewers.noteDevice(approval.fingerprint, device: approval.device)
            approvalsChanged()
            return true
        } catch {
            onStatus("couldn't save a signed-in viewer: \(error.localizedDescription)")
            return false
        }
    }

    private func signInEvent(_ event: SignInGate.Event) {
        switch event {
        case let .signedIn(approval):
            let who = approval.device.isEmpty ? "A new viewer" : "“\(approval.device)”"
            onStatus("viewer \(QUICIdentity.abbreviatedKeyString(approval.fingerprint)) signed in from \(approval.address)")
            HostNotifications.post(title: "New viewer signed in",
                                   body: "\(who) can now connect to this Mac. Forget it in Settings › Viewers if that wasn’t you.")
        case let .wrongPassword(address):
            failedSignIns += 1
            lastFailedSignInAddress = address
            onStatus("wrong password from \(address) (\(failedSignIns) since launch)")
        case let .throttled(seconds):
            onStatus("viewer sign-in paused for \(seconds / 60 + 1) min after repeated wrong passwords")
            HostNotifications.post(title: "Viewer sign-in paused",
                                   body: "Someone entered the wrong password \(SignInThrottle.maxFailuresPerWindow) times. "
                                       + "Sign-in resumes in \(seconds / 60 + 1) minutes.")
        }
    }

    private func requestApproval(_ peer: QUICTransport.PeerCertificate) {
        let fingerprint = peer.fingerprint
        guard isListening, !approvalsPending.contains(fingerprint),
              !deniedThisRun.contains(fingerprint), !authorizedViewers.contains(fingerprint) else { return }
        guard promptGate.begin(now: ProcessInfo.processInfo.systemUptime) else { return }
        approvalsPending.insert(fingerprint)
        defer { approvalsPending.remove(fingerprint) }
        let code = QUICIdentity.verificationCode(hostFingerprint: self.fingerprint,
                                                 viewerFingerprint: fingerprint)
        let who = peer.isAgent ? "agent" : "viewer"
        onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) is asking to connect (code \(code))")
        let decision = MainActor.assumeIsolated {
            ApprovalAlert.run(code: code, viewerFingerprint: fingerprint, isAgent: peer.isAgent)
        }
        promptGate.end(allowed: decision != .deny, now: ProcessInfo.processInfo.systemUptime)
        guard decision != .deny else {
            deniedThisRun.insert(fingerprint)
            onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) denied")
            if peer.isAgent { agentAudit.log("approval denied for agent key \(QUICIdentity.abbreviatedKeyString(fingerprint))") }
            return
        }
        do {
            try authorizedViewers.add(fingerprint, viewOnly: decision == .viewOnly,
                                      kind: peer.isAgent ? .agent : .viewer)
            onStatus("\(who) \(QUICIdentity.abbreviatedKeyString(fingerprint)) approved\(decision == .viewOnly ? " (view only)" : "") "
                     + "— connecting on its next retry")
            if peer.isAgent {
                agentAudit.log("approved agent key \(QUICIdentity.abbreviatedKeyString(fingerprint)) for \(decision == .viewOnly ? "viewing only" : "control")")
            }
            approvalsChanged()
        } catch {
            onStatus("couldn't save the approval: \(error.localizedDescription)")
        }
    }

    func forgetViewer(_ fingerprint: String) {
        let entry = authorizedViewers.entry(for: fingerprint)
        do {
            guard try authorizedViewers.remove(fingerprint) else { return }
        } catch {
            onStatus("couldn't forget that viewer: \(error.localizedDescription)")
            return
        }
        deniedThisRun.remove(fingerprint)
        let isAgent = entry?.isAgent == true
        let what = isAgent ? "agent" : "viewer"
        if isAgent { agentAudit.log("forgot agent key \(QUICIdentity.abbreviatedKeyString(fingerprint))") }
        if shareServer.disconnectIfConnected(fingerprint: fingerprint, status: "forgetting the connected \(what)") {
            onStatus("\(what) \(QUICIdentity.abbreviatedKeyString(fingerprint)) forgotten and disconnected")
        } else {
            onStatus("\(what) \(QUICIdentity.abbreviatedKeyString(fingerprint)) forgotten")
        }
        approvalsChanged()
    }

    func renameViewer(_ fingerprint: String, to name: String) {
        do {
            try authorizedViewers.rename(fingerprint, to: name)
        } catch {
            onStatus("couldn't rename: \(error.localizedDescription)")
        }
        approvalsChanged()
    }

    func setViewerViewOnly(_ fingerprint: String, _ viewOnly: Bool) {
        do {
            try authorizedViewers.setViewOnly(fingerprint, viewOnly)
        } catch {
            onStatus("couldn't change access: \(error.localizedDescription)")
            return
        }
        agentAudit.log("key \(QUICIdentity.abbreviatedKeyString(fingerprint)) set to \(viewOnly ? "view only" : "control") at this Mac")
        shareServer.updateConnectedPeerAccess(fingerprint: fingerprint, viewOnly: viewOnly)
        approvalsChanged()
    }

    func confirmViewerForUnlock(_ fingerprint: String) {
        do {
            guard try authorizedViewers.confirmAsViewer(fingerprint) else { return }
        } catch {
            onStatus("couldn't confirm viewer for unlock: \(error.localizedDescription)")
            return
        }
        onStatus("viewer \(QUICIdentity.abbreviatedKeyString(fingerprint)) confirmed for remote unlock")
        shareServer.updateConnectedPeerUnlockEligibility(fingerprint: fingerprint)
        approvalsChanged()
    }

    func forgetApprovedViewers() {
        do {
            try authorizedViewers.removeAll()
        } catch {
            onStatus("couldn't clear approvals: \(error.localizedDescription)")
            return
        }
        deniedThisRun.removeAll()
        disconnectViewer(status: "forgetting the connected viewer")
        onStatus("approved viewers forgotten")
        approvalsChanged()
    }

    // MARK: - Display picker UI (`SCContentSharingPicker`)

    /// Main thread: a display was picked since launch, instead of the main one.
    private(set) var choseDisplay = false

    func presentPicker() {
        guard !isRunning, identity != nil else { return }
        MainActor.assumeIsolated { NSApp.activate() }
        let picker = SCContentSharingPicker.shared
        var configuration = SCContentSharingPickerConfiguration()
        configuration.allowedPickerModes = [.singleDisplay]
        picker.configuration = configuration
        picker.add(self)
        picker.isActive = true
        picker.present(using: .display)
        onStatus("choose the display to share in the picker…")
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didUpdateWith filter: SCContentFilter, for stream: SCStream?) {
        guard stream == nil else { return }
        let boxed = PickerFilterBox(filter: filter)
        DispatchQueue.main.async { [self] in
            let picker = SCContentSharingPicker.shared
            picker.isActive = false
            picker.remove(self)
            onStatus("display chosen — shared when a viewer connects")
            shareServer.setPreferredFilter(boxed.filter)
            choseDisplay = true
        }
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        DispatchQueue.main.async { [self] in
            if !isRunning {
                let picker = SCContentSharingPicker.shared
                picker.isActive = false
                picker.remove(self)
                onStatus("picker cancelled")
            }
        }
    }

    func contentSharingPickerStartDidFailWithError(_ error: Error) {
        DispatchQueue.main.async { [self] in
            onStatus("picker failed: \(error.localizedDescription)")
        }
    }
}
