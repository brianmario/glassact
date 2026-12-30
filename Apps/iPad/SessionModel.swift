import GlassActAV1Decode
import GlassActCore
import GlassActSession
import GlassActTransport
import GlassActWire
import MetricKit
import Observation
import Security
import UIKit
import os

/// The iPad Viewer's state: what the connect screen edits, and the session
/// it starts. The connect flow is the Mac Viewer's (§3.9, §13): pin the
/// host's key or trust it on first use; a host that hasn't approved this
/// iPad is asked how new viewers join (sign in with the Mac's account, or
/// its user allows it while both screens show a code); a lost session
/// redials, bounded. Main thread.
@MainActor @Observable
final class SessionModel {
    /// Each window can be on a different screen. Read its rate at dial time.
    @ObservationIgnored weak var windowScene: UIWindowScene?

    /// How the host's screen meets this one. Raw values are persisted.
    enum Resolution: Int, CaseIterable, Identifiable {
        case fitToIPad = 0, scaleDown = 1, native = 2
        var id: Int { rawValue }

        var title: String {
            switch self {
            case .fitToIPad: "Fit to iPad"
            case .scaleDown: "Scale Down"
            case .native: "Native"
            }
        }

        var symbol: String {
            switch self {
            case .fitToIPad: "ipad.landscape"
            case .scaleDown: "arrow.down.right.and.arrow.up.left"
            case .native: "1.magnifyingglass"
            }
        }

        var explanation: String {
            switch self {
            case .fitToIPad: "The Mac adds a display shaped like this iPad, so everything is sharp and sized to fit."
            case .scaleDown: "The Mac’s display stays as it is, scaled down to fit this screen."
            case .native: "Every pixel of the Mac’s display. Pinch to zoom in."
            }
        }

        var geometryMode: UInt8 {
            switch self {
            case .fitToIPad: GeometryMode.virtualDisplay
            case .scaleDown: GeometryMode.scale
            case .native: GeometryMode.native
            }
        }
    }

    enum MotionPreference: Int, CaseIterable, Identifiable {
        case balanced = 0, sharpness = 1, smoothness = 2
        var id: Int { rawValue }
        var title: String {
            switch self {
            case .balanced: "Balanced"
            case .sharpness: "Sharp Text"
            case .smoothness: "Smooth Motion"
            }
        }
    }

    enum Phase: Equatable {
        case idle
        case connecting
        /// The host is asking its user; both screens show `code`.
        case awaitingApproval(code: String)
        /// The host takes new viewers that sign in with its Mac's account.
        case signingIn
        case reconnecting(attempt: Int)
        /// Connected; the picture shows once it has arrived.
        case loadingPicture
        case inSession

        var isBusy: Bool { self != .idle && self != .inSession }

        var approvalCode: String? {
            if case let .awaitingApproval(code) = self { code } else { nil }
        }
    }

    struct Notice: Equatable {
        enum Kind { case info, problem }
        var kind: Kind
        var title: String
        var text: String
        /// The host's key changed: offer to forget the saved one.
        var offersForgetKey = false
    }

    // MARK: Connect screen

    var host = ""
    var port = "4433"
    var hostKey = ""
    var resolution: Resolution = .fitToIPad { didSet { save() } }
    var motion: MotionPreference = .balanced { didSet { save() } }
    var av1 = false { didSet { save() } }
    var gsc4 = false { didSet { save() } }
    var colorPreference: ColorPreference = .automatic { didSet { save() } }
    var audioChannelLayout: AudioChannelLayout = .stereo { didSet { save() } }
    var audioBitratePreset: AudioBitratePreset = .balanced { didSet { save() } }
    var audioFrameDuration: AudioFrameDuration = .ms10 { didSet { save() } }
    var phase: Phase = .idle
    var notice: Notice?
    var connectHint: String?
    private(set) var recents: [String] = []
    let nearby = NearbyHosts()
    private(set) var tailnetPresence: TailnetPresenceMonitor?
    let savedHosts = SavedHostStore(directory: AppPaths.dataDirectoryURL)
    var activeHostID: UUID?
    var activeSettings: ConnectionSettings = .standard
    var editingHost: SavedHost?
    /// What the session is called: the saved/nearby Mac's name, else the address.
    private(set) var sessionName = ""
    /// True while the active live session is running over a Tailscale endpoint.
    private(set) var isConnectedViaTailscale = false

    var defaultConnectionSettings: ConnectionSettings {
        ConnectionSettings(
            shareMode: 0,
            resolution: resolution.rawValue,
            qualityFloor: 0,
            motionPreference: motion.rawValue,
            videoAV1: av1,
            videoGSC4: gsc4,
            colorPreference: colorPreference.rawValue,
            audioChannelLayout: audioChannelLayout.rawValue,
            audioBitratePreset: audioBitratePreset.rawValue,
            audioFrameDuration: audioFrameDuration.rawValue,
            fullScreenReshapesHost: false,
            sendSystemShortcuts: false
        )
    }

    var resolvedLists: (saved: [ResolvedSavedHost], unvisitedNearby: [NearbyHost]) {
        savedHosts.resolveDisplayList(
            nearby: nearby.hosts,
            nearbyAccess: nearby.access,
            tailnetReachable: tailnetPresence?.reachableEndpoints ?? [:],
            hasLocalTailscale: tailnetPresence?.hasLocalTailscale ?? false,
            knownHosts: knownHosts
        )
    }

    var signInUser = ""
    var signInPassword = ""
    var signInSaveUnlockPassword = false
    var signInError: String?
    var signInBusy = false
    var canSignIn: Bool {
        !signInBusy && !signInUser.trimmingCharacters(in: .whitespaces).isEmpty && !signInPassword.isEmpty
    }

    // MARK: Session

    private(set) var controller: ViewerController?
    /// The canvas, once the first picture has arrived.
    private(set) var grid: TileGrid?
    /// Bumped when the canvas is reconfigured in session (a new grid).
    private(set) var gridGeneration = 0
    /// What the host says is wrong with its screen (HOST_NOTICE), if anything.
    private(set) var hostNotice: String?
    /// Display choice (§4.10): the Mac's displays, for the controls' Displays popover.
    private(set) var displayPicker = DisplayPicker()
    /// Overview snapshots (§4.10): cached WebP/AVIF/JPEG stills for the Displays popover.
    private(set) var displaySnapshotCache = DisplaySnapshotCache()
    private(set) var decodedDisplayImages: [UInt32: CGImage] = [:]
    /// Remote unlock (§4.10): lock state, capability, and live feedback.
    private(set) var unlockState = RemoteUnlockState()
    private(set) var hasSavedUnlockPassword = false
    private(set) var isAuthenticatingUnlock = false
    var showingUnlockSheet = false
    /// "4.2 Mbps · 60 fps (HEVC)", refreshed while the session runs.
    private(set) var throughput: String?
    /// Latest unified diagnostics bundle status shown inside the Connection popover.
    private(set) var diagnosticsStatus: String?
    private let crashReportStore = CrashReportStore.forApp(prefix: "viewer")
    @ObservationIgnored private var metricReportsTask: Task<Void, Never>?
    /// The picture's area, in points, and the screen's scale: the geometry
    /// the host is asked for.
    var viewport = CGSize(width: 1180, height: 820)
    var screenScale: CGFloat = 2

    static let log = Logger(subsystem: "app.glassact.viewer", category: "ipad")
    private var identity: SecIdentity?
    private(set) var viewerFingerprint = ""
    private let knownHosts = KnownHosts(url: AppPaths.dataDirectory.appendingPathComponent(IdentityFiles.knownHosts))
    private var dialHost = ""
    private var dialPort: UInt16 = 0
    private var dialPin = ""
    private var dialTicket: UInt64 = 0
    private var preflightInProgress = false
    private var cancelPreflight: (@Sendable () -> Void)?
    private var currentReconnectAttempt = 1
    /// The address that carried this session, for the redials after it is lost.
    private var lastWorkingEndpoint: HostEndpoint?
    private var pendingAdvertisedEndpoints: [WireHostEndpoint] = []
    private var sessionPathMonitor: SessionPathMonitor?
    private var trustingOnFirstUse = false
    private var askedHowToJoin = false
    private var hostConfirmedViewerApproved = false
    private var signInGeneration = 0
    private var pendingSignInSecret: SecretBytes?
    private var pendingUnlockSaveSecret: SecretBytes?
    private var pendingUnlockSaveFingerprint: String?
    private var pendingUnlockSaveTimer: Timer?
    private var unlockSendTimeoutWork: DispatchWorkItem?
    private var snapshotDecodeGenerations: [UInt32: Int] = [:]
    private var snapshotRefreshTimeout: DispatchWorkItem?
    private var reconnect = ReconnectPolicy()
    private var approvalWaitStarted: Date?
    private static let approvalWaitLimit: TimeInterval = 180
    private var pendingRedial: DispatchWorkItem?
    private var pollTimer: Timer?
    private var pollInFlight = false
    private var throughputTimer: Timer?
    private var thumbnailTimer: Timer?
    private var requestedGeometry: (mode: UInt8, w: Int, h: Int, scale: Int)?
    /// The app went to the background mid-session and the session ended
    /// there: dial again on the way back.
    private var resumeOnForeground = false
    private var backgroundTask: UIBackgroundTaskIdentifier = .invalid

    static var deviceName: String { UIDevice.current.name }

    init() {
        restore()
        do {
            let (identity, source) = try QUICIdentity.loadForApp(directory: AppPaths.dataDirectory,
                                                                 name: "viewer-identity", commonName: "glassact-viewer")
            self.identity = identity
            viewerFingerprint = try QUICIdentity.fingerprint(of: identity)
            note("viewer key \(QUICIdentity.keyString(viewerFingerprint)) (\(source.description))")
        } catch {
            note("identity error: \(error)")
            notice = .init(kind: .problem, title: "This iPad has no identity",
                           text: "Macs will refuse it. Restart Glass Act and try again.")
        }
        nearby.start()
        ViewerVideoDecoders.prepareGSC4Metal()
        tailnetPresence = TailnetPresenceMonitor(probe: EndpointProber.live(identity: identity))
        startTailnetPresence()
        startMetricKitDiagnostics()
    }

    func startTailnetPresence() {
        tailnetPresence?.start { [weak self] in
            guard let self else { return ([], [], KnownHosts(url: URL(fileURLWithPath: "/dev/null"))) }
            return (self.savedHosts.hosts, self.nearby.hosts, self.knownHosts)
        }
    }

    func stopTailnetPresence() {
        tailnetPresence?.stop()
    }

    private func startMetricKitDiagnostics() {
        let manager = MetricManager()
        let store = crashReportStore
        metricReportsTask = Task { [weak self] in
            for await report in manager.diagnosticReports {
                guard let payload = MetricKitReports.payloadJSON(report),
                      let saved = store.save(payload.json, timestamp: payload.end) else { continue }
                self?.note("crash report: \(saved.summary.logLine) → \(saved.url.lastPathComponent)")
            }
        }
    }

    func sendDiagnosticsBundle() {
        guard let controller else { return }
        diagnosticsStatus = "Sending diagnostics to Mac…"
        controller.requestDiagnosticsBundle { _ in }
    }

    /// One log for the app: its header names the first window's size.
    private static var headerWritten = false

    /// The window's first size: the log's header names it as this
    /// device's display.
    func noteScreen(size: CGSize, scale: CGFloat) {
        viewport = size
        screenScale = scale
        guard !Self.headerWritten else { return }
        Self.headerWritten = true
        SessionLog.shared.writeHeader(arguments: CommandLine.arguments,
                                      displays: ["\(Int(size.width))x\(Int(size.height))@\(Int(scale))x"])
        SessionLog.shared.write("identity", "viewer_fp=\(viewerFingerprint)")
    }

    var trimmedHost: String { host.trimmingCharacters(in: .whitespacesAndNewlines) }
    var displayName: String {
        if let id = activeHostID, let saved = savedHosts.hosts.first(where: { $0.id == id }), !saved.name.isEmpty {
            return saved.name
        }
        return nearby.hosts.first { $0.host == trimmedHost }?.name ?? trimmedHost
    }

    private func note(_ text: String) {
        Self.log.notice("\(text, privacy: .public)")
        SessionLog.shared.text("status", text)
    }

    /// Scriptable runs (the Simulator, demos): `--host H [--port P]
    /// [--fingerprint F] [--resolution fit|scale|native] --connect`.
    func applyLaunchArguments(_ args: [String]) {
        guard !Self.launchArgumentsApplied else { return } // the first window only
        Self.launchArgumentsApplied = true
        func value(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        if let h = value("--host") { host = h }
        if let p = value("--port") { port = p }
        if let f = value("--fingerprint") { hostKey = f }
        switch value("--resolution") {
        case "fit": resolution = .fitToIPad
        case "scale": resolution = .scaleDown
        case "native": resolution = .native
        default: break
        }
        if args.contains("--gsc4") { gsc4 = true }
        if args.contains("--connect"), phase == .idle { connect() }
    }

    private static var launchArgumentsApplied = false

    // MARK: - Persistence

    private static let defaultsKey = "glassact.ipad.connect"

    private func restore() {
        let d = UserDefaults.standard.dictionary(forKey: Self.defaultsKey) ?? [:]
        host = d["host"] as? String ?? ""
        port = d["port"] as? String ?? "4433"
        recents = d["recents"] as? [String] ?? []
        resolution = Resolution(rawValue: d["resolution"] as? Int ?? 0) ?? .fitToIPad
        motion = MotionPreference(rawValue: d["motion"] as? Int ?? 0) ?? .balanced
        av1 = d["av1"] as? Bool ?? false
        gsc4 = d["gsc4"] as? Bool ?? false
        colorPreference = ColorPreference(rawValue: d["color"] as? Int ?? 0) ?? .automatic
        audioChannelLayout = AudioChannelLayout(rawValue: d["audioChannels"] as? Int ?? 0) ?? .stereo
        audioBitratePreset = AudioBitratePreset(rawValue: d["audioBitrate"] as? Int ?? 0) ?? .balanced
        audioFrameDuration = AudioFrameDuration(rawValue: d["audioFrameDuration"] as? Int ?? 0) ?? .ms10
        activeSettings = defaultConnectionSettings

        let legacyPort = UInt16(port.trimmingCharacters(in: .whitespaces)) ?? HostEndpoint.defaultPort
        savedHosts.migrateLegacyRecentsIfNeeded(
            recents: recents,
            lastHost: host.isEmpty ? nil : host,
            lastPort: legacyPort,
            lastHostName: nil,
            lastPinnedKey: nil,
            defaultSettings: defaultConnectionSettings,
            knownHosts: knownHosts
        )
    }

    private func save() {
        UserDefaults.standard.set([
            "host": host, "port": port, "recents": recents,
            "resolution": resolution.rawValue, "motion": motion.rawValue, "av1": av1, "gsc4": gsc4,
            "color": colorPreference.rawValue, "audioChannels": audioChannelLayout.rawValue,
            "audioBitrate": audioBitratePreset.rawValue, "audioFrameDuration": audioFrameDuration.rawValue,
        ], forKey: Self.defaultsKey)
    }

    private func remember(_ address: String) {
        // Other windows may have added theirs since this one loaded.
        if let stored = UserDefaults.standard.dictionary(forKey: Self.defaultsKey)?["recents"] as? [String] {
            recents = stored
        }
        recents.removeAll { $0 == address }
        recents.insert(address, at: 0)
        if recents.count > 6 { recents.removeLast(recents.count - 6) }
    }

    func forgetRecent(_ address: String) {
        recents.removeAll { $0 == address }
        save()
    }

    func choose(_ nearbyHost: NearbyHost) {
        activeHostID = nil
        activeSettings = defaultConnectionSettings
        host = nearbyHost.host
        port = String(nearbyHost.port)
        hostKey = ""
        connect(useActiveSettings: true)
    }

    func choose(saved resolved: ResolvedSavedHost) {
        activeHostID = resolved.host.id
        activeSettings = resolved.host.settings
        host = resolved.effectiveEndpoint.host
        port = String(resolved.effectiveEndpoint.port)
        hostKey = resolved.host.pinnedKey
        connect(useActiveSettings: true)
    }

    func removeSavedHost(_ host: SavedHost, forgetKey: Bool) {
        savedHosts.remove(id: host.id)
        if activeHostID == host.id { activeHostID = nil }
        guard forgetKey else { return }
        for ep in host.knownAddresses {
            try? knownHosts.forget(host: ep.host, port: ep.port)
        }
        if let fp = host.fingerprint {
            for entry in knownHosts.all where entry.fingerprint == fp {
                try? knownHosts.forget(key: entry.key)
            }
            HostUnlockCredentials.deletePassword(forFingerprint: fp)
        }
    }

    func choose(recent address: String) {
        let parts = address.split(separator: ":", maxSplits: 1)
        host = String(parts.first ?? "")
        port = parts.count > 1 ? String(parts[1]) : "4433"
        hostKey = ""
        connect()
    }

    // MARK: - Connecting

    func connect(useActiveSettings: Bool = false) {
        guard controller == nil, !preflightInProgress else { return }
        pendingRedial?.cancel()
        pendingRedial = nil
        let host = trimmedHost
        guard !host.isEmpty else { return }
        guard let port = UInt16(port.trimmingCharacters(in: .whitespaces)), port > 0 else {
            notice = .init(kind: .problem, title: "Check the port", text: "Enter a port number from 1 to 65535.")
            return
        }
        let typed = hostKey.trimmingCharacters(in: .whitespaces)
        var resolvedFingerprint = typed.isEmpty ? (knownHosts.fingerprint(host: host, port: port) ?? "") : typed
        var savedRecord: SavedHost?
        if !useActiveSettings {
            if let existing = savedHosts.find(
                fingerprint: resolvedFingerprint.isEmpty ? nil : resolvedFingerprint, host: host, port: port
            ) {
                savedRecord = existing
                activeHostID = existing.id
                activeSettings = existing.settings
                if resolvedFingerprint.isEmpty, let savedFP = existing.fingerprint, !savedFP.isEmpty {
                    resolvedFingerprint = savedFP
                }
            } else {
                activeHostID = nil
                activeSettings = defaultConnectionSettings
            }
        } else {
            if let id = activeHostID {
                savedRecord = savedHosts.hosts.first(where: { $0.id == id })
            }
            if savedRecord == nil {
                savedRecord = savedHosts.find(
                    fingerprint: resolvedFingerprint.isEmpty ? nil : resolvedFingerprint, host: host, port: port
                )
            }
            if resolvedFingerprint.isEmpty, let savedFP = savedRecord?.fingerprint, !savedFP.isEmpty {
                resolvedFingerprint = savedFP
            }
        }
        let fingerprint = resolvedFingerprint
        let sessionSettings = activeSettings
        trustingOnFirstUse = fingerprint.isEmpty
        sessionName = displayName
        remember(port == 4433 ? host : "\(host):\(port)")
        save()
        notice = nil
        if phase == .idle { phase = .connecting }

        let matchedNearby: NearbyHost? = nearby.hosts.first { nb in
            if HostEndpoint.normalizeHost(nb.host) == HostEndpoint.normalizeHost(host) && nb.port == port {
                return true
            }
            if let savedRecord, savedRecord.matchesAddress(host: nb.host, port: nb.port) {
                return true
            }
            if !fingerprint.isEmpty,
               let nbFP = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: nb.host, port: nb.port)),
               nbFP == QUICIdentity.normalize(fingerprint) {
                return true
            }
            return false
        }
        let verifiedTailnet = savedRecord.flatMap { tailnetPresence?.reachableEndpoints[$0.id] }
        let candidates = HostDialPlan.candidates(
            requested: HostEndpoint(host: host, port: port),
            savedHost: savedRecord,
            nearbyHost: matchedNearby,
            verifiedTailnet: verifiedTailnet
        )

        dialTicket &+= 1
        let ticket = dialTicket
        if candidates.count > 1 && !fingerprint.isEmpty {
            cancelPreflight?()
            preflightInProgress = true
            cancelPreflight = HostDialPlan.selectBestCandidate(
                candidates: candidates,
                pinnedFingerprint: fingerprint,
                fallbackAttempt: currentReconnectAttempt,
                lastWorking: lastWorkingEndpoint,
                cancellableProbe: EndpointProber.liveCancellable(identity: identity)
            ) { [weak self] outcome in
                guard let self, self.dialTicket == ticket else { return }
                self.cancelPreflight = nil
                self.preflightInProgress = false
                switch outcome {
                case let .selected(winner):
                    self.beginSessionDial(candidate: winner, fingerprint: fingerprint, sessionSettings: sessionSettings)
                case let .hostKeyMismatch(ep, expected, presented):
                    self.dialHost = ep.host
                    self.dialPort = ep.port
                    self.dialPin = fingerprint
                    self.handleHostKeyChanged(expected: expected, presented: presented ?? "")
                }
            }
        } else {
            let candidate = HostDialPlan.candidate(forAttempt: currentReconnectAttempt, in: candidates,
                                                   lastWorking: lastWorkingEndpoint)
                ?? HostDialPlan.Candidate(endpoint: HostEndpoint(host: host, port: port))
            beginSessionDial(candidate: candidate, fingerprint: fingerprint, sessionSettings: sessionSettings)
        }
    }

    private func beginSessionDial(
        candidate: HostDialPlan.Candidate,
        fingerprint: String,
        sessionSettings: ConnectionSettings
    ) {
        guard controller == nil else { return }
        let host = candidate.endpoint.host
        let port = candidate.endpoint.port
        dialHost = host
        dialPort = port
        dialPin = fingerprint
        isConnectedViaTailscale = candidate.endpoint.isTailscale
        pendingAdvertisedEndpoints.removeAll()
        note(trustingOnFirstUse
            ? "connecting to a new host (trust on first use)…"
            : "connecting to \(candidate.endpoint.displayAddress)…")

        let screen = windowScene?.screen
        let colorPref = ColorPreference(rawValue: sessionSettings.colorPreference) ?? .automatic
        let displaySupportsP3 = screen?.traitCollection.displayGamut == .P3
        let displaySupportsEDR = (screen?.potentialEDRHeadroom ?? 1.0) > 1.0
        let requestedColorCaps = colorPref.requestedCaps(displaySupportsP3: displaySupportsP3,
                                                         displaySupportsEDR: displaySupportsEDR)
        let audioLayout = AudioChannelLayout(rawValue: sessionSettings.audioChannelLayout) ?? .stereo
        let audioBitrate = AudioBitratePreset(rawValue: sessionSettings.audioBitratePreset) ?? .balanced
        let audioFrameDuration = AudioFrameDuration(rawValue: sessionSettings.audioFrameDuration) ?? .ms10
        let controller = ViewerController(host: host, port: port, fingerprint: fingerprint, identity: identity,
                                          boundInterfaceIndex: candidate.boundInterfaceIndex,
                                          videoDecoders: .glassAct(av1: sessionSettings.videoAV1,
                                                                   gsc4: sessionSettings.videoGSC4),
                                          deviceName: Self.deviceName,
                                          maximumFramesPerSecond: screen?.maximumFramesPerSecond ?? 60,
                                          audioChannelLayout: audioLayout,
                                          audioBitratePreset: audioBitrate,
                                          audioFrameDuration: audioFrameDuration,
                                          requestedColorCaps: requestedColorCaps)
        controller.pasteboard = IPadPasteboard()
        controller.onStatus = { text in
            Self.log.notice("\(text, privacy: .public)")
            SessionLog.shared.text("status", text)
        }
        controller.onConnectionFailed = { [weak self, weak controller] in
            guard let self, let controller, self.controller === controller else { return }
            self.handleConnectionFailure()
        }
        controller.onHostKeyChanged = { [weak self, weak controller] expected, presented in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostKeyChanged(expected: expected, presented: presented)
        }
        controller.onHostEndedSession = { [weak self, weak controller] reason in
            guard let self, let controller, self.controller === controller else { return }
            SessionLog.shared.write("ended_by_host", "reason=\"\(reason)\"")
            let name = self.sessionName
            self.endSession()
            self.notice = .init(kind: .info, title: "Session ended", text: "“\(name)” ended the session: \(reason).")
        }
        controller.onIncompatibleHost = { [weak self, weak controller] version in
            guard let self, let controller, self.controller === controller else { return }
            self.handleIncompatibleHost(version)
        }
        controller.onHostNotice = { [weak self, weak controller] code in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostNotice(code)
        }
        controller.onUnlockState = { [weak self, weak controller] state in
            guard let self, let controller, self.controller === controller else { return }
            self.handleUnlockState(state)
        }
        controller.onHostEndpoints = { [weak self, weak controller] endpoints in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostEndpoints(endpoints)
        }
        controller.onGeometryChanged = { [weak self, weak controller] _, _ in
            guard let self, let controller, self.controller === controller,
                  let grid = controller.configuredGrid() else { return }
            self.grid = grid
            self.gridGeneration += 1
        }
        controller.onDisplayPickerChanged = { [weak self, weak controller] in
            guard let self, let controller, self.controller === controller else { return }
            self.displayPicker = controller.displayPicker
            self.syncDisplaySnapshots(with: controller.displayPicker.displays)
        }
        controller.onDisplaySnapshot = { [weak self, weak controller] snapshot in
            guard let self, let controller, self.controller === controller else { return }
            self.receiveDisplaySnapshot(snapshot)
        }
        controller.diagnosticsCrashReportStore = crashReportStore
        controller.onDiagnosticsProgress = { [weak self, weak controller] text in
            MainActor.assumeIsolated {
                guard let self, let controller, self.controller === controller else { return }
                self.diagnosticsStatus = text
                self.note(text)
            }
        }
        diagnosticsStatus = nil
        resetRemoteUnlockState()
        clearDisplaySnapshots()
        controller.setQualityPrefs(floor: sessionSettings.qualityFloor,
                                   motionPreference: sessionSettings.motionPreference)
        if hostConfirmedViewerApproved {
            controller.setViewerAlreadyApproved(true)
        }
        // Handshake geometry (set BEFORE start): rides HELLO_OK, before any pixels.
        let g = geometryRequest(for: viewport)
        controller.setRequestedGeometry(mode: g.mode, widthPoints: g.w, heightPoints: g.h, scale: g.scale)
        requestedGeometry = g
        self.controller = controller
        controller.onConfigured = { [weak self, weak controller] _ in
            MainActor.assumeIsolated {
                guard let self, self.controller === controller,
                      self.phase != .loadingPicture, self.phase != .inSession else { return }
                self.configured()
            }
        }
        controller.onFirstPictureAvailable = { [weak self, weak controller] in
            MainActor.assumeIsolated {
                guard let self, self.controller === controller, self.pollTimer != nil else { return }
                self.picturePollFired()
            }
        }
        controller.start()
        startPolling { [weak self] in self?.configurePollFired() }
    }

    private func geometryRequest(for size: CGSize) -> (mode: UInt8, w: Int, h: Int, scale: Int) {
        let activeRes = Resolution(rawValue: activeSettings.resolution) ?? resolution
        return (activeRes.geometryMode, Int(size.width.rounded()), Int(size.height.rounded()), Int(screenScale.rounded()))
    }

    private func startPolling(_ fire: @escaping @MainActor () -> Void) {
        pollTimer?.invalidate()
        pollInFlight = false
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { _ in
            MainActor.assumeIsolated { fire() }
        }
    }

    private func stopPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
        pollInFlight = false
    }

    private func configurePollFired() {
        guard !pollInFlight, let controller else { return }
        pollInFlight = true
        controller.configuredGrid { [weak self] grid in
            guard let self else { return }
            self.pollInFlight = false
            guard grid != nil, self.controller === controller, self.pollTimer != nil else { return }
            self.configured()
        }
    }

    /// The handshake finished: wait for a picture before showing it, so the
    /// screen never sits black.
    private func configured() {
        approvalWaitStarted = nil
        reconnect.sessionEstablished()
        rememberHostKeyIfNew()
        phase = .loadingPicture
        startPolling { [weak self] in self?.picturePollFired() }
        picturePollFired()
    }

    private func picturePollFired() {
        guard !pollInFlight, let controller else { return }
        pollInFlight = true
        controller.hasPicture { [weak self] ready in
            guard let self else { return }
            self.pollInFlight = false
            guard ready, self.controller === controller, self.pollTimer != nil,
                  let grid = controller.configuredGrid() else { return }
            self.stopPolling()
            self.grid = grid
            self.gridGeneration += 1
            self.phase = .inSession
            self.stopTailnetPresence()
            self.currentReconnectAttempt = 1
            self.lastWorkingEndpoint = HostEndpoint(host: self.dialHost, port: self.dialPort)
            self.connectHint = nil
            self.holdsAwake = true
            self.isConnectedViaTailscale = HostEndpoint(host: self.dialHost, port: self.dialPort).isTailscale
            let matchedNearby = self.nearby.hosts.first {
                HostEndpoint.normalizeHost($0.host) == HostEndpoint.normalizeHost(self.dialHost) && $0.port == self.dialPort
            }
            let fp = controller.observedHostFingerprint ?? (self.dialPin.isEmpty ? nil : self.dialPin)
            let observedGSC4: Bool? = controller.hostSupportsGSC4()
                ? true
                : (controller.configuredColorMode().is10Bit ? nil : false)
            if let saved = self.savedHosts.recordConnection(
                host: self.dialHost,
                port: self.dialPort,
                fingerprint: fp,
                pinnedKey: self.hostKey,
                bonjourName: matchedNearby?.name,
                isLaptop: matchedNearby?.isLaptop,
                settings: self.activeSettings,
                updateSettings: false,
                hostSupportsAV1: controller.hostSupportsAV1(),
                hostSupportsGSC4: observedGSC4,
                hostSupports10Bit: controller.hostSupports10Bit(),
                hostSupportsHDR: controller.hostSupportsHDR(),
                hostSupportsSurround51: controller.hostSupportsSurround51(),
                hostSupportsSurround71: controller.hostSupportsSurround71()
            ) {
                self.activeHostID = saved.id
                self.sessionName = saved.name
            }
            if !self.pendingAdvertisedEndpoints.isEmpty {
                _ = self.savedHosts.recordAdvertisedEndpoints(
                    fingerprint: fp,
                    activeHost: self.dialHost,
                    activePort: self.dialPort,
                    advertised: self.pendingAdvertisedEndpoints
                )
            }
            self.startSessionPathMonitorIfNeeded(for: controller, hostFingerprint: fp)
            self.scheduleThumbnailCapture()
            self.refreshSavedUnlockPassword()
            SessionLog.shared.write("presenting", "canvas=\(grid.width)x\(grid.height)")
            self.startThroughput()
        }
    }

    private func startThroughput() {
        throughputTimer?.invalidate()
        throughputTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, let controller = self.controller else { return }
                if let mon = self.sessionPathMonitor, mon.isMonitoring {
                    let fp = controller.observedHostFingerprint ?? (self.dialPin.isEmpty ? nil : self.dialPin)
                    let saved = self.savedHosts.find(fingerprint: fp, host: self.dialHost, port: self.dialPort)
                    let matched = self.nearby.hosts.first { nb in
                        if let saved, saved.matchesAddress(host: nb.host, port: nb.port) { return true }
                        if let fp = SavedHost.normalizeFingerprint(fp),
                           let nbFP = SavedHost.normalizeFingerprint(self.knownHosts.fingerprint(host: nb.host, port: nb.port)) {
                            return nbFP == fp
                        }
                        return false
                    }
                    mon.noteMatchedNearbyHost(matched)
                }
                controller.bandwidthSummary { [weak self] line in self?.throughput = line }
            }
        }
    }

    private func rememberHostKeyIfNew() {
        guard trustingOnFirstUse, let presented = controller?.observedHostFingerprint else { return }
        trustingOnFirstUse = false
        do {
            try knownHosts.remember(host: dialHost, port: dialPort, fingerprint: presented)
            note("trusted new host key \(presented) for \(dialHost):\(dialPort)")
        } catch {
            note("couldn't remember the host key: \(error.localizedDescription)")
        }
    }

    /// The picture area settled at a new size (rotation, Split View, Stage
    /// Manager): Fit to iPad and Scale Down follow it.
    func viewportSettled(_ size: CGSize) {
        viewport = size
        let activeRes = Resolution(rawValue: activeSettings.resolution) ?? resolution
        guard phase == .inSession, let controller, activeRes != .native else { return }
        let g = geometryRequest(for: size)
        if let r = requestedGeometry, r == g { return }
        requestedGeometry = g
        note("resize request: \(g.w)×\(g.h) @\(g.scale)x")
        SessionLog.shared.write("virtual_resize", "size=\(g.w)x\(g.h) scale=\(g.scale)")
        controller.requestResize(mode: g.mode, widthPoints: g.w, heightPoints: g.h, scale: g.scale)
    }

    // MARK: - Ending

    func cancel() {
        note("cancelled")
        endSession()
    }

    /// Show another of the Mac's displays (the host answers; the menu follows its answer).
    func selectDisplay(_ id: UInt32) { controller?.selectDisplay(id) }

    /// Ask the host for fresh display overview stills (DISPLAY_SNAPSHOT_REQUEST 0x65).
    func requestDisplaySnapshots() {
        guard !unlockState.isHostScreenLocked, !displayPicker.displays.isEmpty else { return }
        displaySnapshotCache.beginRefresh(for: displayPicker.displays.map(\.displayID))
        controller?.requestDisplaySnapshots(maxSide: 640)
        snapshotRefreshTimeout?.cancel()
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.displaySnapshotCache.finishRefresh() }
        }
        snapshotRefreshTimeout = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5, execute: work)
    }

    private func syncDisplaySnapshots(with displays: [WireDisplay]) {
        let oldEntries = displaySnapshotCache.entries
        displaySnapshotCache.sync(with: displays)
        let validIDs = Set(displays.map(\.displayID))
        for id in Array(decodedDisplayImages.keys) where !validIDs.contains(id) {
            decodedDisplayImages.removeValue(forKey: id)
            snapshotDecodeGenerations.removeValue(forKey: id)
        }
        for (id, entry) in displaySnapshotCache.entries where oldEntries[id] != entry {
            decodeDisplaySnapshotInBackground(displayID: id, bytes: entry.bytes, format: entry.format)
        }
    }

    private func receiveDisplaySnapshot(_ snapshot: WireDisplaySnapshot) {
        displaySnapshotCache.record(snapshot)
        if !displaySnapshotCache.isRefreshing {
            snapshotRefreshTimeout?.cancel()
            snapshotRefreshTimeout = nil
        }
        guard let entry = displaySnapshotCache.entries[snapshot.displayID] else { return }
        decodeDisplaySnapshotInBackground(displayID: snapshot.displayID, bytes: entry.bytes, format: entry.format)
    }

    private func decodeDisplaySnapshotInBackground(displayID: UInt32, bytes: [UInt8], format: UInt8) {
        let gen = (snapshotDecodeGenerations[displayID] ?? 0) &+ 1
        snapshotDecodeGenerations[displayID] = gen
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let image = DisplaySnapshotImage.decodeCGImage(bytes: bytes, format: format)
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.snapshotDecodeGenerations[displayID] == gen else { return }
                    if let image {
                        self.decodedDisplayImages[displayID] = image
                    }
                }
            }
        }
    }

    private func clearDisplaySnapshots() {
        snapshotRefreshTimeout?.cancel()
        snapshotRefreshTimeout = nil
        displaySnapshotCache.clear()
        decodedDisplayImages.removeAll()
        snapshotDecodeGenerations.removeAll()
    }

    // MARK: - Remote Unlock (§4.10)

    var activeHostFingerprint: String? {
        controller?.observedHostFingerprint ?? (dialPin.isEmpty ? nil : dialPin)
    }

    var canSaveUnlockPassword: Bool {
        HostUnlockCredentials.isAvailable
            && HostUnlockCredentials.accountKey(forFingerprint: activeHostFingerprint) != nil
    }

    var unlockBiometry: HostUnlockCredentials.BiometryKind {
        HostUnlockCredentials.currentBiometryKind()
    }

    var isUnlockBusy: Bool {
        unlockState.isSending || isAuthenticatingUnlock
    }

    func refreshSavedUnlockPassword() {
        hasSavedUnlockPassword = HostUnlockCredentials.hasSavedPassword(forFingerprint: activeHostFingerprint)
    }

    func submitUnlockPassword(_ password: String, saveInKeychain: Bool) {
        guard let controller else { return }
        switch HostUnlockCredentials.secretBytes(fromPassword: password) {
        case let .failure(err):
            unlockState.showError(err.userMessage)
            UINotificationFeedbackGenerator().notificationOccurred(.error)
        case let .success(sendSecret):
            clearPendingUnlockSave()
            if saveInKeychain, let fp = HostUnlockCredentials.accountKey(forFingerprint: activeHostFingerprint) {
                let saveCopy = sendSecret.withUnsafeBytes { SecretBytes(copying: $0) }
                pendingUnlockSaveSecret = saveCopy
                pendingUnlockSaveFingerprint = fp
            }
            sendUnlockSecret(sendSecret, via: controller)
        }
    }

    func unlockWithSavedPassword() {
        guard let controller, !isUnlockBusy else { return }
        guard let normalized = HostUnlockCredentials.accountKey(forFingerprint: activeHostFingerprint) else {
            unlockState.showError(HostUnlockCredentials.Failure.invalidHostKey.userMessage ?? "Host key unavailable.")
            return
        }
        isAuthenticatingUnlock = true
        unlockState.clearFeedback()
        let name = sessionName.isEmpty ? "your Mac" : sessionName
        HostUnlockCredentials.loadPassword(forFingerprint: normalized, reason: "Unlock “\(name)”") { [weak self, weak controller] result in
            guard let self else { return }
            self.isAuthenticatingUnlock = false
            guard let controller, self.controller === controller else {
                if case let .success(secret) = result { secret.wipe() }
                return
            }
            switch result {
            case let .success(secret):
                guard self.unlockState.canShowUnlockBanner else {
                    secret.wipe()
                    return
                }
                self.clearPendingUnlockSave()
                self.sendUnlockSecret(secret, via: controller)
            case .failure(.cancelled):
                break
            case let .failure(err):
                if err == .notFound { self.refreshSavedUnlockPassword() }
                if let msg = err.userMessage {
                    self.unlockState.showError(msg)
                    UINotificationFeedbackGenerator().notificationOccurred(.error)
                }
            }
        }
    }

    func removeSavedUnlockPassword() {
        HostUnlockCredentials.deletePassword(forFingerprint: activeHostFingerprint)
        refreshSavedUnlockPassword()
    }

    private func sendUnlockSecret(_ secret: SecretBytes, via controller: ViewerController) {
        unlockState.beginSend()
        controller.sendUnlockPassword(secret)
        unlockSendTimeoutWork?.cancel()
        let timeout = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.clearPendingUnlockSave()
                self.unlockState.sendTimedOut()
            }
        }
        unlockSendTimeoutWork = timeout
        DispatchQueue.main.asyncAfter(deadline: .now() + 12, execute: timeout)
    }

    private func handleHostNotice(_ code: UInt8) {
        switch code {
        case HostNotice.sessionOffScreen:
            hostNotice = "This Mac switched to another user, so its screen can’t be shared right now."
        case HostNotice.none, HostNotice.screenLocked:
            hostNotice = nil
        default:
            return
        }
        let unlocked = unlockState.receivedHostNotice(code)
        if code == HostNotice.screenLocked {
            snapshotRefreshTimeout?.cancel()
            snapshotRefreshTimeout = nil
            displaySnapshotCache.finishRefresh()
            refreshSavedUnlockPassword()
        } else if unlocked {
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            if let secret = pendingUnlockSaveSecret, let fp = pendingUnlockSaveFingerprint {
                if case let .failure(err) = HostUnlockCredentials.savePassword(secret, forFingerprint: fp) {
                    note("remote unlock password not saved: \(err)")
                } else {
                    note("saved remote unlock password in Keychain after confirmed unlock")
                }
            }
            clearPendingUnlockSave()
            showingUnlockSheet = false
            refreshSavedUnlockPassword()
            UINotificationFeedbackGenerator().notificationOccurred(.success)
        } else if code == HostNotice.sessionOffScreen {
            clearPendingUnlockSave()
            showingUnlockSheet = false
        }
    }

    private func handleUnlockState(_ state: UInt8) {
        let outcome = unlockState.receivedUnlockState(state)
        switch outcome {
        case .available:
            note("remote unlock is available for this session")
            refreshSavedUnlockPassword()
        case .typed:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            note("remote unlock password typed on host")
            if pendingUnlockSaveSecret != nil {
                pendingUnlockSaveTimer?.invalidate()
                pendingUnlockSaveTimer = Timer.scheduledTimer(withTimeInterval: 8, repeats: false) { [weak self] _ in
                    MainActor.assumeIsolated { self?.clearPendingUnlockSave() }
                }
            }
        case .notLocked:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            clearPendingUnlockSave()
            showingUnlockSheet = false
        case .failed:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            clearPendingUnlockSave()
            UINotificationFeedbackGenerator().notificationOccurred(.error)
            note("remote unlock refused or not ready on host")
        case .ignored:
            break
        }
    }

    private func clearPendingUnlockSave() {
        pendingUnlockSaveTimer?.invalidate()
        pendingUnlockSaveTimer = nil
        pendingUnlockSaveSecret?.wipe()
        pendingUnlockSaveSecret = nil
        pendingUnlockSaveFingerprint = nil
    }

    private func resetRemoteUnlockState() {
        clearPendingUnlockSave()
        unlockSendTimeoutWork?.cancel()
        unlockSendTimeoutWork = nil
        unlockState.sessionEnded()
        hasSavedUnlockPassword = false
        isAuthenticatingUnlock = false
        showingUnlockSheet = false
    }

    func disconnect() {
        guard controller != nil else { return }
        note("disconnected by the user")
        endSession()
    }

    private func scheduleThumbnailCapture() {
        thumbnailTimer?.invalidate()
        thumbnailTimer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.captureActiveHostThumbnail() }
        }
    }

    private func captureActiveHostThumbnail() {
        guard let controller, let hostID = activeHostID else { return }
        let store = savedHosts
        controller.captureThumbnail { jpeg in
            guard let jpeg else { return }
            store.saveThumbnail(jpeg, for: hostID)
        }
    }

    private func endSession() {
        thumbnailTimer?.invalidate(); thumbnailTimer = nil
        if grid != nil { captureActiveHostThumbnail() }
        pendingRedial?.cancel(); pendingRedial = nil
        dialTicket &+= 1
        cancelPreflight?()
        cancelPreflight = nil
        preflightInProgress = false
        currentReconnectAttempt = 1
        lastWorkingEndpoint = nil
        pendingAdvertisedEndpoints.removeAll()
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        isConnectedViaTailscale = false
        stopPolling()
        throughputTimer?.invalidate(); throughputTimer = nil
        controller?.stop()
        controller = nil
        grid = nil
        hostNotice = nil
        displayPicker = DisplayPicker()
        clearDisplaySnapshots()
        resetRemoteUnlockState()
        throughput = nil
        reconnect.reset()
        approvalWaitStarted = nil
        askedHowToJoin = false
        hostConfirmedViewerApproved = false
        signInGeneration += 1
        pendingSignInSecret?.wipe()
        pendingSignInSecret = nil
        signInPassword = ""
        signInSaveUnlockPassword = false
        signInError = nil
        signInBusy = false
        connectHint = nil
        requestedGeometry = nil
        phase = .idle
        holdsAwake = false
        startTailnetPresence()
    }

    private func handleHostEndpoints(_ endpoints: [WireHostEndpoint]) {
        pendingAdvertisedEndpoints = endpoints
        let fp = controller?.observedHostFingerprint ?? (dialPin.isEmpty ? nil : dialPin)
        _ = savedHosts.recordAdvertisedEndpoints(
            fingerprint: fp,
            activeHost: dialHost,
            activePort: dialPort,
            advertised: endpoints
        )
        sessionPathMonitor?.noteAdvertisedEndpoints(endpoints)
    }

    private func startSessionPathMonitorIfNeeded(for controller: ViewerController, hostFingerprint: String?) {
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        let activeEP = HostEndpoint(host: dialHost, port: dialPort)
        guard activeEP.isTailscale,
              let fp = SavedHost.normalizeFingerprint(hostFingerprint),
              fp.count == 64 else { return }
        let saved = savedHosts.find(fingerprint: fp, host: dialHost, port: dialPort)
        let monitor = SessionPathMonitor(
            activeEndpoint: activeEP,
            hostFingerprint: fp,
            initialKnownAddresses: saved?.knownAddresses ?? [],
            probe: EndpointProber.live(identity: identity),
            currentRTTProvider: { [weak controller] in
                guard let rtt = controller?.transportRTT else { return nil }
                return rtt.minUS > 0 ? rtt.minUS : rtt.smoothedUS
            },
            migrateTransport: { [weak self, weak controller] endpoint, ifIndex, done in
                guard let self, let controller, self.controller === controller else {
                    done(false)
                    return
                }
                controller.migratePath(toHost: endpoint.host, port: endpoint.port, boundInterfaceIndex: ifIndex) { ok in
                    MainActor.assumeIsolated { done(ok) }
                }
            },
            onCutover: { [weak self, weak controller] newEndpoint, probeRTTUS in
                guard let self, let controller, self.controller === controller else { return }
                self.dialHost = newEndpoint.host
                self.dialPort = newEndpoint.port
                self.lastWorkingEndpoint = newEndpoint
                self.host = newEndpoint.host
                self.port = String(newEndpoint.port)
                self.isConnectedViaTailscale = false
                try? self.knownHosts.remember(host: newEndpoint.host, port: newEndpoint.port, fingerprint: fp)
                _ = self.savedHosts.recordAdvertisedEndpoints(
                    fingerprint: fp,
                    activeHost: newEndpoint.host,
                    activePort: newEndpoint.port,
                    advertised: [WireHostEndpoint(kind: HostEndpointKind.lan, port: newEndpoint.port, host: newEndpoint.host)]
                )
                let msText = probeRTTUS.map { String(format: "%.1f ms", Double($0) / 1000.0) } ?? "direct"
                self.note("switched from Tailscale to direct LAN (\(newEndpoint.displayAddress), \(msText))")
                SessionLog.shared.write("path_cutover", "to=\(newEndpoint.normalizedKey) rtt_us=\(probeRTTUS.map(String.init) ?? "-")")
            }
        )
        if !pendingAdvertisedEndpoints.isEmpty {
            monitor.noteAdvertisedEndpoints(pendingAdvertisedEndpoints)
        }
        let matchedNearby = nearby.hosts.first { nb in
            if let saved, saved.matchesAddress(host: nb.host, port: nb.port) { return true }
            if let nbFP = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: nb.host, port: nb.port)) {
                return nbFP == fp
            }
            return false
        }
        monitor.noteMatchedNearbyHost(matchedNearby)
        sessionPathMonitor = monitor
        monitor.start()
    }

    /// The window went away (closed in the app switcher): so does its session.
    func windowClosed() {
        endBackgroundTask()
        guard controller != nil || phase != .idle else { return }
        note("window closed")
        endSession()
    }

    /// Windows in a session keep the screen awake; the last one out lets it
    /// sleep again.
    private static var awakeHolders = 0
    @ObservationIgnored private var holdsAwake = false {
        didSet {
            guard holdsAwake != oldValue else { return }
            Self.awakeHolders += holdsAwake ? 1 : -1
            UIApplication.shared.isIdleTimerDisabled = Self.awakeHolders > 0
        }
    }

    // MARK: - Failures

    private func handleConnectionFailure() {
        guard let failed = controller else { return }
        let wasInSession = phase == .inSession
        let awaitingApproval = failed.lastFailureAwaitsApproval && !wasInSession && !hostConfirmedViewerApproved
        // A redial can fail before the host's key is seen, without a code;
        // while its user is still deciding, the code is the one shown.
        let code = awaitingApproval ? failed.verificationCode() : phase.approvalCode
        let presentedKey = failed.observedHostFingerprint
        let reason = failed.lastFailureReason
        stopPolling()
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        throughputTimer?.invalidate(); throughputTimer = nil
        failed.stop()
        controller = nil
        if !wasInSession, !askedHowToJoin, phase == .connecting {
            askedHowToJoin = true
            askHowToJoin(code: code, presentedKey: presentedKey, reason: reason)
            return
        }
        continueAfterFailure(code: code, wasInSession: wasInSession, reason: reason)
    }

    private func continueAfterFailure(code: String?, wasInSession: Bool, reason: String) {
        if let code {
            let started = approvalWaitStarted ?? Date()
            approvalWaitStarted = started
            if Date().timeIntervalSince(started) > Self.approvalWaitLimit {
                SessionLog.shared.write("gave_up", "reason=approval_timeout")
                let name = sessionName
                endSession()
                notice = .init(kind: .problem, title: "Not allowed yet",
                               text: "“\(name)” didn’t allow this iPad. Connect again, then click Allow on the Mac.")
                return
            }
            reconnect.reset()
            phase = .awaitingApproval(code: code)
        }
        guard let attempt = reconnect.nextAttempt() else {
            SessionLog.shared.write("gave_up", "attempts=\(ReconnectPolicy.maxAttempts)")
            let name = sessionName
            let blocked = nearby.isBlocked
            endSession()
            notice = .init(kind: .problem, title: "Couldn’t reach “\(name)”",
                           text: blocked
                               ? "Glass Act isn’t allowed on the local network. Turn on Local Network for it in Settings › Privacy & Security."
                               : "Check that Glass Act Host is running on that Mac and that both are on the same network.")
            return
        }
        SessionLog.shared.write("reconnect", "attempt=\(attempt) of=\(ReconnectPolicy.maxAttempts)")
        currentReconnectAttempt = attempt
        grid = nil
        if code == nil, wasInSession || phase != .connecting {
            phase = .reconnecting(attempt: attempt)
        } else if code == nil, trustingOnFirstUse, !hostConfirmedViewerApproved {
            connectHint = "If this is your first time connecting, “\(sessionName)” may be asking its user to allow this iPad."
        }
        let redial = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.connect(useActiveSettings: true) }
        }
        pendingRedial = redial
        DispatchQueue.main.asyncAfter(deadline: .now() + ReconnectPolicy.delaySeconds, execute: redial)
    }

    private func handleHostKeyChanged(expected: String, presented: String) {
        let remembered = knownHosts.fingerprint(host: dialHost, port: dialPort) == expected
        let name = sessionName
        endSession()
        notice = .init(kind: .problem,
                       title: remembered ? "“\(name)” has a new identity" : "The host key doesn’t match",
                       text: "It presented a different key than \(remembered ? "the one saved from earlier connections" : "the one you entered"). "
                           + "That happens when a Mac’s identity is reset, and it’s also exactly what someone listening in "
                           + "between would look like. Only continue if you know why it changed.",
                       offersForgetKey: remembered)
    }

    func forgetSavedKey() {
        guard let port = UInt16(port.trimmingCharacters(in: .whitespaces)) else { return }
        if let fp = knownHosts.fingerprint(host: trimmedHost, port: port) {
            HostUnlockCredentials.deletePassword(forFingerprint: fp)
        }
        try? knownHosts.forget(host: trimmedHost, port: port)
        notice = .init(kind: .info, title: "Saved key forgotten",
                       text: "Connect again to trust the Mac’s new key, then check the code it shows matches.")
    }

    private func handleIncompatibleHost(_ hostVersion: UInt8) {
        SessionLog.shared.write("incompatible_host", "host_wire=\(hostVersion) viewer_wire=\(WireVersion.current)")
        let name = sessionName
        endSession()
        let hostNewer = hostVersion > WireVersion.current
        notice = .init(kind: .problem, title: "Different versions",
                       text: hostNewer ? "“\(name)” runs a newer Glass Act. Update this app."
                                       : "“\(name)” runs an older Glass Act Host. Update it from its menu › Check for Updates….")
    }

    // MARK: - Signing in (§3.9)

    private func askHowToJoin(code: String?, presentedKey: String?, reason: String) {
        let generation = signInGeneration
        let pin = dialPin.isEmpty ? (presentedKey ?? "") : dialPin
        note("asking how new viewers join…")
        SignInClient.send(SignInRequest(op: .query, device: Self.deviceName),
                          host: dialHost, port: dialPort, pinnedFingerprint: pin,
                          identity: identity, timeout: 5) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.signInGeneration == generation, self.controller == nil else { return }
                    self.handleHowToJoin(outcome, code: code, pin: pin, reason: reason)
                }
            }
        }
    }

    private var signInPin = ""

    private func handleHowToJoin(_ outcome: SignInClient.Outcome, code: String?, pin: String, reason: String) {
        note("join: \(outcome.response.map { "\($0.status)" } ?? "no answer (\(outcome.error ?? "?"))")")
        if outcome.hostKeyMismatch {
            return handleHostKeyChanged(expected: pin, presented: outcome.hostFingerprint ?? "unrecognized certificate")
        }
        switch outcome.response?.status {
        case .signInAvailable?:
            signInPin = dialPin.isEmpty ? (outcome.hostFingerprint ?? pin) : dialPin
            pendingSignInSecret?.wipe()
            pendingSignInSecret = nil
            signInPassword = ""
            signInSaveUnlockPassword = false
            signInError = nil
            phase = .signingIn
        case .approved?:
            hostConfirmedViewerApproved = true
            connectHint = nil
            continueAfterFailure(code: nil, wasInSession: false, reason: reason)
        case .closed?:
            hostIsClosed()
        case .askOnHost?:
            let hostKey = outcome.hostFingerprint ?? (pin.isEmpty ? nil : pin)
            let askCode = code ?? hostKey.map {
                QUICIdentity.verificationCode(hostFingerprint: $0, viewerFingerprint: viewerFingerprint)
            }
            continueAfterFailure(code: askCode, wasInSession: false, reason: reason)
        default:
            continueAfterFailure(code: code, wasInSession: false, reason: reason)
        }
    }

    func signIn() {
        guard canSignIn else { return }
        let generation = signInGeneration
        let pin = signInPin
        let password = signInPassword
        let request = SignInRequest(op: .signIn, user: signInUser.trimmingCharacters(in: .whitespaces),
                                    password: password, device: Self.deviceName)
        pendingSignInSecret?.wipe()
        if signInSaveUnlockPassword, case let .success(secret) = HostUnlockCredentials.secretBytes(fromPassword: password) {
            pendingSignInSecret = secret
        } else {
            pendingSignInSecret = nil
        }
        signInPassword = ""
        signInBusy = true
        signInError = nil
        note("signing in…")
        SignInClient.send(request, host: dialHost, port: dialPort, pinnedFingerprint: pin,
                          identity: identity) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.signInGeneration == generation, self.phase == .signingIn else { return }
                    self.handleSignIn(outcome, pin: pin)
                }
            }
        }
    }

    private func handleSignIn(_ outcome: SignInClient.Outcome, pin: String) {
        let signInSecret = pendingSignInSecret
        pendingSignInSecret = nil
        defer { signInSecret?.wipe() }
        signInBusy = false
        note("sign in: \(outcome.response.map { "\($0.status)" } ?? "no answer (\(outcome.error ?? "?"))")")
        if outcome.hostKeyMismatch {
            return handleHostKeyChanged(expected: pin, presented: outcome.hostFingerprint ?? "unrecognized certificate")
        }
        switch outcome.response?.status {
        case .approved?:
            let verifiedKey = outcome.hostFingerprint ?? (pin.isEmpty ? nil : pin)
            if trustingOnFirstUse, let key = outcome.hostFingerprint {
                try? knownHosts.remember(host: dialHost, port: dialPort, fingerprint: key)
            }
            if let signInSecret, let verifiedKey {
                if case let .failure(err) = HostUnlockCredentials.savePassword(signInSecret, forFingerprint: verifiedKey) {
                    note("remote unlock password not saved: \(err)")
                } else {
                    note("saved remote unlock password in Keychain")
                }
            }
            signInSaveUnlockPassword = false
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            phase = .connecting
            reconnect.reset()
            connect()
        case .wrongCredentials?:
            UINotificationFeedbackGenerator().notificationOccurred(.error)
            signInError = "The name or password is incorrect."
        case .tooManyAttempts?:
            let minutes = max(1, (Int(outcome.response?.retryAfterSeconds ?? 60) + 59) / 60)
            signInError = minutes == 1 ? "Too many attempts. Try again in a minute."
                                       : "Too many attempts. Try again in \(minutes) minutes."
        case .closed?:
            hostIsClosed()
        case .askOnHost?:
            phase = .connecting
            connect()
        default:
            signInError = "Couldn’t reach “\(sessionName)”. Check that it’s still on the network and try again."
        }
    }

    private func hostIsClosed() {
        let name = sessionName
        endSession()
        notice = .init(kind: .problem, title: "Not accepting new viewers",
                       text: "On “\(name)”, choose who can connect in Glass Act Host › Options › New Viewers.")
    }

    // MARK: - App lifecycle

    /// Backgrounded: pause the picture (the Mac stops sending it) and keep
    /// the session for as long as iPadOS lets the app run; past that, leave
    /// cleanly and dial again on return.
    func didEnterBackground() {
        guard let controller else { return }
        controller.windowVisibilityChanged(visible: false)
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Glass Act session") { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                if self.controller != nil {
                    self.note("background time is up: leaving the session")
                    self.resumeOnForeground = true
                    self.endSession()
                }
                self.endBackgroundTask()
            }
        }
    }

    func willEnterForeground() {
        endBackgroundTask()
        if let controller {
            controller.windowVisibilityChanged(visible: true)
        } else if resumeOnForeground {
            resumeOnForeground = false
            phase = .reconnecting(attempt: 1)
            connect()
        }
    }

    private func endBackgroundTask() {
        guard backgroundTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(backgroundTask)
        backgroundTask = .invalid
    }

    /// Paste to Mac: this iPad's clipboard text becomes the Mac's, ready for ⌘V.
    func sendClipboard(_ text: String) {
        controller?.session.sendClipboard(format: 1, data: Array(text.utf8))
    }

    var verificationCode: String? { controller?.verificationCode() }
}
