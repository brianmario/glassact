import AppKit
import ApplicationServices
public import CoreGraphics
public import CoreMedia
public import Foundation
public import GlassActCore
public import GlassActTransport
public import GlassActWire
import IOKit.pwr_mgt
import Network
public import ScreenCaptureKit

/// Embeddable Host screen-sharing server (#42): wires screen capture (or custom
/// synthetic frames) → `HostFramePipeline` → `HostEngine` → `HostSessionListener`,
/// plus capability-gated display geometry, single-window sharing, HID input,
/// clipboard sync, cursor metadata, text focus, UI tree reads, remote unlock,
/// and agent access policy.
///
/// Concurrency (§8.8): queue-confined, not actor-isolated. Session lifecycle
/// state lives on the main thread; the pixel & engine path lives on `encodeQueue`
/// (`qos: .userInteractive`). Marked `@unchecked Sendable` so explicit queue
/// hops compile under Swift 6 strict concurrency without introducing actors
/// into the pixel path.
public final class HostShareServer: @unchecked Sendable {
    /// High-level lifecycle summary for UI status indicators.
    public enum Phase: Equatable, Sendable {
        case starting, needsScreenRecording, listening, viewerConnected, stopped
    }

    /// Feature capabilities enabled on this Host server. Embedders and headless
    /// tests can pass a minimal subset (e.g. `[]`) to avoid touching system
    /// observers, pasteboard, HID, IOKit assertions, or CoreGraphics callbacks.
    public struct Capabilities: OptionSet, Sendable, Hashable {
        public let rawValue: UInt32
        public init(rawValue: UInt32) { self.rawValue = rawValue }

        public static let input                 = Capabilities(rawValue: 1 << 0)
        public static let clipboard             = Capabilities(rawValue: 1 << 1)
        public static let cursorMetadata        = Capabilities(rawValue: 1 << 2)
        public static let resize                = Capabilities(rawValue: 1 << 3)
        public static let displayChoice         = Capabilities(rawValue: 1 << 4)
        public static let singleWindow          = Capabilities(rawValue: 1 << 5)
        public static let textFocus             = Capabilities(rawValue: 1 << 6)
        public static let uiTree                = Capabilities(rawValue: 1 << 7)
        public static let remoteUnlock          = Capabilities(rawValue: 1 << 8)
        public static let agentControl          = Capabilities(rawValue: 1 << 9)
        public static let viewerLogs            = Capabilities(rawValue: 1 << 10)
        public static let lockOnDisconnect      = Capabilities(rawValue: 1 << 11)
        public static let displayAwake          = Capabilities(rawValue: 1 << 12)
        public static let screenLockObservation = Capabilities(rawValue: 1 << 13)
        public static let systemAudio           = Capabilities(rawValue: 1 << 14)

        /// All Host features enabled (used by the shipping Glass Act Host app).
        public static let all: Capabilities = [
            .input, .clipboard, .cursorMetadata, .resize, .displayChoice,
            .singleWindow, .textFocus, .uiTree, .remoteUnlock, .agentControl,
            .viewerLogs, .lockOnDisconnect, .displayAwake, .screenLockObservation, .systemAudio,
        ]
    }

    /// Admission verdict evaluated atomically when a viewer transport reaches `.ready`.
    public struct SessionAdmission: Sendable, Equatable {
        public var viewOnly: Bool
        public var isAgent: Bool
        public var allowRemoteUnlock: Bool
        public var peerSummary: String

        public init(
            viewOnly: Bool = false,
            isAgent: Bool = false,
            allowRemoteUnlock: Bool = false,
            peerSummary: String = "viewer"
        ) {
            self.viewOnly = viewOnly
            self.isAgent = isAgent
            self.allowRemoteUnlock = allowRemoteUnlock
            self.peerSummary = peerSummary
        }
    }

    /// Configuration options for `HostShareServer` (mirrors `ViewerSession.Options`).
    public struct Options: @unchecked Sendable {
        /// Video encoder suite (§4.6). Pass `.glassAct(av1: .glassAct)` from
        /// `GlassActHybridVideo` to enable AV1 on Apple silicon, or `.tileOnly`
        /// for lossless tiles only.
        public var videoEncoders: HostVideoEncoderSuite
        /// Host features enabled on this instance.
        public var capabilities: Capabilities
        /// Base directory for traces and agent audit logs.
        public var dataDirectory: URL
        /// Directory for uploaded viewer logs (`VIEWER_LOG`).
        public var viewerLogsDirectory: URL
        /// Directory where unified Host-assembled `.zip` diagnostics bundles are saved.
        public var diagnosticsDirectory: URL
        /// Write rolling `host-<UTC>.log` files alongside `from-viewer/` and `Diagnostics/`
        /// (`false` by default so unit tests stay purely in-memory unless opted in).
        public var persistStatusLog: Bool
        /// Initial outbound bandwidth cap.
        public var rateLimit: RateLimit
        /// Lock the screen when a viewer disconnects (only if it was locked on arrival).
        public var lockOnDisconnect: Bool
        /// Reconnect grace (seconds) before locking or stopping capture after a drop.
        public var lockGraceSeconds: Int
        /// Idle delay (seconds) after a viewer disconnects before releasing pooled GPU video
        /// encoder working sets (`HostVideoEncoderSuite.releaseIdleResources`), keeping `GSC4`
        /// warm across transient reconnects while freeing memory when idle.
        public var encoderIdleReleaseSeconds: TimeInterval
        /// How long a new session waits for capture's first frame (microseconds).
        public var firstFrameDeadlineUS: UInt64
        /// Start macOS ScreenCaptureKit capture automatically when a viewer connects.
        /// Set to `false` when pushing custom/synthetic frames via `submitBGRAFrame`
        /// or `submitSampleBuffer`.
        public var startCaptureOnConnect: Bool
        /// Require `CGPreflightScreenCaptureAccess()` before listening/capturing.
        public var requireScreenRecordingPreflight: Bool
        /// Backing store for agent policy preferences.
        public var agentPolicyStore: any AgentPolicyStore
        /// Optional custom HID input sink (defaults to `CGEventInputSink`).
        public var inputSink: (any InputEventSink)?
        /// Optional custom pasteboard (defaults to `SystemHostPasteboard`).
        public var pasteboard: (any HostPasteboard)?
        /// Optional custom unlock HID sink (defaults to `CGEventUnlockSink`).
        public var unlockSink: (any HostUnlockSink)?
        /// Optional injected virtual audio controller for deterministic tests.
        package var virtualAudioController: VirtualAudioSessionController?
        /// The Mac's screen lock (tests replace it).
        package var screenLock: HostScreenLock = .system

        public init(
            videoEncoders: HostVideoEncoderSuite = .hevcOnly(),
            capabilities: Capabilities = .all,
            dataDirectory: URL = AppPaths.dataDirectory,
            viewerLogsDirectory: URL = AppPaths.logsDirectory.appendingPathComponent("from-viewer"),
            diagnosticsDirectory: URL? = nil,
            persistStatusLog: Bool = false,
            rateLimit: RateLimit = .auto,
            lockOnDisconnect: Bool = true,
            lockGraceSeconds: Int = 30,
            encoderIdleReleaseSeconds: TimeInterval = 30,
            firstFrameDeadlineUS: UInt64 = 10_000_000,
            startCaptureOnConnect: Bool = true,
            requireScreenRecordingPreflight: Bool = true,
            agentPolicyStore: any AgentPolicyStore = UserDefaultsAgentPolicyStore(),
            inputSink: (any InputEventSink)? = nil,
            pasteboard: (any HostPasteboard)? = nil,
            unlockSink: (any HostUnlockSink)? = nil
        ) {
            self.videoEncoders = videoEncoders
            self.capabilities = capabilities
            self.dataDirectory = dataDirectory
            self.viewerLogsDirectory = viewerLogsDirectory
            self.diagnosticsDirectory = diagnosticsDirectory
                ?? viewerLogsDirectory.deletingLastPathComponent()
                    .appendingPathComponent(DiagnosticsBundleStore.folderName, isDirectory: true)
            self.persistStatusLog = persistStatusLog
            self.rateLimit = rateLimit
            self.lockOnDisconnect = lockOnDisconnect
            self.lockGraceSeconds = lockGraceSeconds
            self.encoderIdleReleaseSeconds = encoderIdleReleaseSeconds
            self.firstFrameDeadlineUS = firstFrameDeadlineUS
            self.startCaptureOnConnect = startCaptureOnConnect
            self.requireScreenRecordingPreflight = requireScreenRecordingPreflight
            self.agentPolicyStore = agentPolicyStore
            self.inputSink = inputSink
            self.pasteboard = pasteboard
            self.unlockSink = unlockSink
        }
    }

    public static let defaultLockGraceSeconds = 30
    public static let defaultEncoderIdleReleaseSeconds: TimeInterval = 30
    public static let defaultFirstFrameDeadlineUS: UInt64 = 10_000_000

    // MARK: - Public state & callbacks

    /// Status lines for logs and UI (may fire on `main` or `encodeQueue`).
    public var onStatus: @Sendable (String) -> Void = { _ in }
    /// Main thread; fires on change only.
    public var onPhase: (Phase) -> Void = { _ in }
    /// Main thread: a permission this session needs is missing (Accessibility or Screen Recording).
    public var onPermissionProblem: () -> Void = {}
    /// Main thread: fires when `isRecording` changes.
    public var onRecordingChanged: ((Bool) -> Void)?

    /// Main thread: evaluates whether a newly `.ready` transport is admitted and
    /// what session permissions it receives. Returning `nil` immediately revokes
    /// media and disconnects the transport. When unset, peers are admitted with
    /// full control and remote unlock disabled.
    public var admitReadyPeer: ((QUICTransport.PeerCertificate?) -> SessionAdmission?)?
    /// Any thread: checks whether a peer certificate is an approved agent key.
    public var isAgentPeer: ((QUICTransport.PeerCertificate) -> Bool)?
    /// Any thread: re-evaluates whether `peer` is currently eligible for remote unlock.
    public var canRemoteUnlockPeer: ((QUICTransport.PeerCertificate?) -> Bool)?
    /// Main thread: notified after an admitted peer transitions to `.ready`.
    public var onPeerConnected: ((_ peer: QUICTransport.PeerCertificate, _ remoteAddress: String, _ isAgent: Bool) -> Void)?
    /// `encodeQueue`: notified when the viewer sends `VIEWER_INFO` (device name).
    public var onViewerDeviceName: ((_ peer: QUICTransport.PeerCertificate, _ deviceName: String) -> Void)?
    /// `encodeQueue`: notified when an agent sends `AGENT_STATE` with its label.
    public var onAgentLabel: ((_ peer: QUICTransport.PeerCertificate, _ label: String) -> Void)?

    /// Main thread.
    public private(set) var phase: Phase = .starting {
        didSet { if phase != oldValue { onPhase(phase) } }
    }
    /// Main thread: when the current viewer's transport became ready.
    public private(set) var viewerConnectedAt: Date?
    /// Main thread: ScreenCaptureKit capture is running.
    public private(set) var isRunning = false
    /// Main thread: listener is active and accepting viewers.
    public private(set) var isListening = false
    /// Main thread: a `.scap` trace recording is armed or active.
    public private(set) var isRecording = false {
        didSet { if isRecording != oldValue { onRecordingChanged?(isRecording) } }
    }
    /// Main thread: a viewer session is currently live.
    public var hasViewer: Bool { viewerSessionLive }
    /// Main thread: the connected viewer's certificate fingerprint, if any.
    public var connectedViewerFingerprint: String? {
        viewerSessionLive ? transport?.peerCertificate?.fingerprint : nil
    }
    /// Main thread: the bound control port of the active listener, if any.
    public var boundPort: UInt16? { listener?.port }
    /// Main thread: the bound datagram port of the active listener, if any.
    public var boundDatagramPort: UInt16? { listener?.datagramPort }

    /// Main thread: lock screen when a viewer disconnects (if locked on arrival).
    public var lockOnDisconnect: Bool {
        didSet {
            if lockOnDisconnect {
                recordLockDebt()
            } else {
                pendingLock?.cancel()
                pendingLock = nil
                if viewerSessionLive {
                    lockDebtStore.clear() // (turned on again before it leaves: owed again)
                } else {
                    clearLockDebt()
                }
            }
        }
    }

    /// Main thread: live outbound bandwidth limit (also pushed to active engine).
    public var rateLimit: RateLimit {
        didSet {
            let limit = rateLimit
            encodeQueue.async { [weak self] in self?.engine?.rateLimit = limit }
        }
    }

    /// Main thread: optional pre-selected display filter (e.g. from `SCContentSharingPicker`).
    public var preferredFilter: SCContentFilter?

    public let encodeQueue = DispatchQueue(label: "glassact.host.encode", qos: .userInteractive)
    private let diagnosticsQueue = DispatchQueue(label: "glassact.host.diagnostics", qos: .utility)
    public let captureScope = CaptureScopeState()
    public let agentAccess: AgentAccess
    public let agentAudit: AgentAudit
    public let statusLog: HostStatusLog
    public var diagnosticsDirectory: URL { options.diagnosticsDirectory }
    /// Optional provider supplying live Host app metadata (version, permissions, driver state)
    /// when a diagnostics bundle is triggered locally or remotely by an approved Viewer.
    public var hostDiagnosticsMetadataProvider: (@Sendable () -> HostDiagnosticsMetadata)?
    /// Optional override supplying dialable Host endpoints for `HOST_ENDPOINTS` (`0x25`)
    /// (defaults to live `NetworkEndpoints.discoverHostEndpoints` over `getifaddrs()`).
    public var hostEndpointsProvider: (@Sendable (_ port: UInt16) -> [WireHostEndpoint])?

    // MARK: - Internal components & state

    private let options: Options
    private let listenerFactory: () throws -> any HostSessionListener
    private let slot = LatestFrameSlot()
    private let logInbox: ViewerLogInbox
    private let displayAwake = DisplayAwakeAssertion()
    private let clipboardBridge: HostClipboardBridge
    private let cursorImageTracker = HostCursorImageTracker()

    private lazy var pipeline: HostFramePipeline = HostFramePipeline(
        slot: slot,
        tracesDirectory: options.dataDirectory.appendingPathComponent("traces"),
        onStatus: { [weak self] msg in self?.emitStatus(msg) },
        onRecordingDisarmed: { [weak self] in
            DispatchQueue.main.async {
                guard let self else { return }
                self.isRecording = false
                self.stopCaptureIfIdle()
            }
        }
    )

    // Main-thread session rate, including a pause. A restart may precede
    // the replacement engine's HELLO_OK or even the first capture frame.
    private var captureFPS = 60
    /// Color mode currently configured on ScreenCaptureKit (`lockStateLock`-guarded
    /// so `makeEngine` on `encodeQueue` reads the exact mode that `restart` started).
    private var _captureColorMode: ColorMode = .sRGB8
    private var _hdrDisplayAvailable = false
    private var captureColorMode: ColorMode {
        get { lockStateLock.withLock { _captureColorMode } }
        set { lockStateLock.withLock { _captureColorMode = newValue } }
    }
    private var hdrDisplayAvailable: Bool {
        get { lockStateLock.withLock { _hdrDisplayAvailable } }
        set { lockStateLock.withLock { _hdrDisplayAvailable = newValue } }
    }
    private let audioCapture: SystemAudioCapture?
    private let virtualAudio: VirtualAudioSessionController?
    private var audioCodecs: UInt32 = 0
    private var audioEnhanced = false
    private var audioRedundancy = false
    private var activeAudioConfig = AudioConfig.default
    private var sendingAudio: UInt32 = 0
    private var sendingAudioEnhanced = false
    private var sendingAudioRedundancy = false
    private var surroundFallbackToStereoForSession = false
    private var audioEpoch: UInt64 = 0 // lockStateLock, also read from the audio queue

    /// Main thread. Negotiate capability up front so a local change can
    /// take effect immediately. Capturing sound requires explicit consent.
    public var sharesSystemAudio = false {
        didSet { refreshSystemAudio() }
    }

    /// Main thread. A wire codec ID, or nil for Host preference order.
    /// Changing this never enables capture or expands the negotiated set.
    public var preferredAudioCodec: UInt8? {
        didSet { refreshSystemAudio() }
    }

    /// Main thread. Optional local audio configuration override (bitrate, frame duration,
    /// FEC mode). When nil, honors the connected Viewer's `AUDIO_CONFIG` (or defaults).
    public var preferredAudioConfig: AudioConfig? {
        didSet {
            let effective = preferredAudioConfig ?? activeAudioConfig
            audioCapture?.applyConfig(effective)
        }
    }

    private lazy var capture: ScreenCapture<ScreenCaptureKitBackend> = {
        let capture = ScreenCapture(backend: ScreenCaptureKitBackend(audio: audioCapture), frames: slot, onFrame: { [weak self] in
            self?.encodeQueue.async { [weak self] in self?.drainSlot() }
        })
        capture.onStatus = { [weak self] msg in self?.emitStatus(msg) }
        capture.onEvent = { [weak self] event in self?.captureEvent(event) }
        capture.onColorModeFallback = { [weak self] fallback in
            guard let self else { return }
            self.captureColorMode = fallback
            let scope = self.captureScope.snapshot()
            let w = scope.captureWidth, h = scope.captureHeight
            guard w > 0, h > 0 else { return }
            self.encodeQueue.async { [weak self] in
                guard let self, self.sessionTransport != nil else { return }
                self.pipeline.clearRetainedFrame()
                self.reconfigureEngineInSession(width: w, height: h)
            }
        }
        capture.onCapturingChanged = { [weak self] capturing in
            guard let self else { return }
            self.captureScope.setCaptureActive(capturing)
            self.refreshSystemAudio()
            if !capturing {
                self.invalidateTextFocusForScopeChange()
            } else if self.options.capabilities.contains(.textFocus) {
                self.textFocusWatch.refreshGateNow()
            }
        }
        capture.target = { [weak self] in
            guard let self else { return .display(CGMainDisplayID()) }
            return self.windowController.singleWindowID != 0
                ? .window(self.windowController.singleWindowID)
                : .display(self.displayController.activeCaptureDisplayID)
        }
        return capture
    }()

    private lazy var inputInjector = HostInputInjector(
        sink: options.inputSink ?? CGEventInputSink(),
        ensureTrusted: { [weak self] in self?.ensureAccessibility() ?? false }
    )
    private lazy var textFocusWatch: TextFocusWatch = makeTextFocusWatch()
    private lazy var remoteUnlock: HostRemoteUnlock = makeRemoteUnlock()
    private lazy var displayController: HostDisplayController = makeDisplayController()
    private lazy var windowController: HostWindowController = makeWindowController()

    // Session lifecycle (main-thread)
    private var listener: (any HostSessionListener)?
    private var transport: (any HostSessionTransport)?
    private var tickTimer: (any DispatchSourceTimer)?
    private var pendingCaptureStop: DispatchWorkItem?
    private var pendingEncoderIdleRelease: DispatchWorkItem?
    private var pendingLock: DispatchWorkItem?
    private var unlockRecheckWork: DispatchWorkItem?
    private var defaultDisplayRetries = 0
    private var endedHere = false
    private var viewerSessionLive = false
    /// This run of sessions began at a locked screen, so the Host owes a lock at its end.
    /// It holds across the run's reconnects; `clearLockDebt` ends it.
    private var lockedWhenViewerArrived = false
    /// Keeps `lockedWhenViewerArrived` when the Host restarts mid-session (§13).
    private let lockDebtStore: LockDebtStore
    private var lockDebtSavedAt: Date?
    private var disconnectingTransportID: ObjectIdentifier?
    private var disconnectingMeta: (id: ObjectIdentifier, isSessionAgent: Bool, agentActive: Bool, agentTag: String)?
    private var currentPeerSummary = "viewer"
    private var workspaceObservers: [any NSObjectProtocol] = []
    private var distributedObservers: [any NSObjectProtocol] = []
    private let pathMonitorQueue = DispatchQueue(label: "glassact.host.pathmonitor", qos: .utility)
    private var sessionPathMonitor: NWPathMonitor?

    // Cross-queue lock state
    private let lockStateLock = NSLock()
    private var _boundControlPort: UInt16 = 0
    private var sessionOffScreen = false
    private var screenLock: ScreenLockState
    private var warnedNoAccessibility = false

    // `encodeQueue`-confined session state
    private enum PendingInboundControl {
        case raw(Data, UInt64)
        case validated(ControlMessage, UInt64)
    }
    private static let maxPendingPreEngineControls = 32
    private static let maxPendingPreEngineControlBytes = 65_536

    private var engine: HostEngine?
    private var sessionTransport: (any HostSessionTransport)?
    private var engineAwaitsFrame: (any HostSessionTransport)?
    private var pendingPreEngineControls: [PendingInboundControl] = []
    private var pendingPreEngineControlBytes = 0
    private var engineStartPending = false
    private var engineAwaitedSinceUS: UInt64 = 0
    private var viewerConnectedUS: UInt64 = 0
    private var viewerByeSlot = HostViewerByeSlot()
    private var autoScaleRecovery: (pixels: Int, holdUS: UInt64)?
    private var cursorPosition = HostCursorPositionTracker()
    private var uiTreeBusy = false
    private var nextDiagnosticsRequestID: UInt32 = 1
    private var diagnosticsAssemblyBusy = false
    private var pendingDiagnosticsCollect: PendingDiagnosticsCollect?

    private struct PendingDiagnosticsCollect {
        let requestID: UInt32
        let metadata: HostDiagnosticsMetadata
        let mainState: MainDiagnosticsCapture
        let startedAtUS: UInt64
        let inactivityTimeoutS: Double
        let maxDurationS: Double
        var timeoutWork: DispatchWorkItem
        let completion: @Sendable (Result<DiagnosticsBundleStore.SavedBundle, any Error>) -> Void
    }

    private struct MainDiagnosticsCapture: Sendable {
        let phase: String
        let isRunning: Bool
        let isListening: Bool
        let isRecording: Bool
        let hasViewer: Bool
        let peerSummary: String?
        let sharesSystemAudio: Bool
        let lockOnDisconnect: Bool
        let rateLimit: String
        let captureFPS: Int
        let singleWindowMode: Bool
    }

    // MARK: - Init & deinit

    public init(
        options: Options = Options(),
        listenerFactory: @escaping () throws -> any HostSessionListener
    ) {
        self.options = options
        let audioEnabled = options.startCaptureOnConnect
            && options.capabilities.contains([.systemAudio, .screenLockObservation])
        audioCapture = audioEnabled ? SystemAudioCapture(codecs: SystemAudioCodec.supported) : nil
        virtualAudio = audioCapture != nil
            ? (options.virtualAudioController ?? VirtualAudioSessionController(dataDirectory: options.dataDirectory))
            : nil
        self.listenerFactory = listenerFactory
        self.lockOnDisconnect = options.lockOnDisconnect
        self.lockDebtStore = LockDebtStore(dataDirectory: options.dataDirectory)
        self.rateLimit = options.rateLimit
        self.agentAccess = AgentAccess(store: options.agentPolicyStore)
        self.agentAudit = AgentAudit(directory: options.dataDirectory)
        self.logInbox = ViewerLogInbox(directory: options.viewerLogsDirectory)
        self.statusLog = HostStatusLog(
            directory: options.viewerLogsDirectory.deletingLastPathComponent(),
            persistToDisk: options.persistStatusLog
        )
        self.clipboardBridge = HostClipboardBridge(pasteboard: options.pasteboard ?? SystemHostPasteboard())
        self.screenLock = ScreenLockState(
            systemLocked: options.capabilities.contains(.screenLockObservation) && options.screenLock.reading() == true
        )
    }

    deinit {
        removeSystemObservers()
    }

    // MARK: - Helper queries

    private func emitStatus(_ message: String) {
        statusLog.record("status", message)
        onStatus(message)
    }

    private var captureWanted: Bool { transport != nil || isRecording }

    /// Main thread: `t` is the live viewer session's transport (and not in local-disconnect grace).
    public func isLiveSession(_ t: (any HostSessionTransport)?) -> Bool {
        guard let t else { return false }
        return viewerSessionLive && transport === t && disconnectingTransportID != ObjectIdentifier(t)
    }

    /// "agent claude" — how the audit log names whoever is driving.
    public var agentTag: String {
        let label = agentAccess.snapshot.label
        return label.isEmpty || label == "agent" ? "agent" : "agent \(label)"
    }

    private var isUnlockNotificationPendingClear: Bool {
        guard options.capabilities.contains(.screenLockObservation) else { return false }
        return lockStateLock.withLock { screenLock.unlockPendingClear }
    }

    private var isScreenLockedNow: Bool {
        guard options.capabilities.contains(.screenLockObservation) else { return false }
        return lockStateLock.withLock { screenLock.isLocked } || options.screenLock.reading() == true
    }

    private var isSessionOffScreenNow: Bool {
        guard options.capabilities.contains(.screenLockObservation) else { return false }
        return lockStateLock.withLock { sessionOffScreen } || !ConsoleSession.sessionIsOnConsole
    }

    private func effectiveHostNotice(locked: Bool? = nil) -> UInt8 {
        guard options.capabilities.contains(.screenLockObservation) else { return HostNotice.none }
        let (offScreen, trackedLocked) = lockStateLock.withLock { (sessionOffScreen, screenLock.isLocked) }
        return HostNotice.effective(sessionOffScreen: offScreen,
                                    screenLocked: locked ?? (trackedLocked || options.screenLock.reading() == true))
    }

    private func invalidateTextFocusForScopeChange() {
        guard options.capabilities.contains(.textFocus) else { return }
        encodeQueue.async { [weak self] in
            self?.engine?.setTextFocus(.none)
        }
        textFocusWatch.refreshGateNow()
    }

    private func ensureAccessibility() -> Bool {
        if options.inputSink?.isTrusted ?? AXIsProcessTrusted() { return true }
        let shouldWarn = lockStateLock.withLock { () -> Bool in
            guard !warnedNoAccessibility else { return false }
            warnedNoAccessibility = true
            return true
        }
        if shouldWarn {
            emitStatus("remote input needs Device Control and Data Access — allow Glass Act Host in System Settings › Privacy & Security")
            DispatchQueue.main.async { [weak self] in self?.onPermissionProblem() }
        }
        return false
    }

    private func canRemoteUnlock(peer: QUICTransport.PeerCertificate?) -> Bool {
        guard options.capabilities.contains(.remoteUnlock) else { return false }
        return canRemoteUnlockPeer?(peer) ?? false
    }

    private func cancelPendingUnlock(replyState: UInt8? = nil) {
        guard options.capabilities.contains(.remoteUnlock) else { return }
        remoteUnlock.cancelPending(replyState: replyState)
    }

    private func resolveIsAgentPeer(_ peer: QUICTransport.PeerCertificate) -> Bool {
        isAgentPeer?(peer) ?? peer.isAgent
    }

    // MARK: - Lifecycle (main thread)

    /// Main thread. Starts the listener so viewers can connect; capture stays
    /// idle until a viewer connects or a trace recording starts.
    public func startListening() {
        if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
            displayController.startWatchingDisplayReconfiguration()
        }
        if options.capabilities.contains(.screenLockObservation) {
            installSystemObservers()
        }
        if options.capabilities.contains(.singleWindow) { _ = windowController }
        if options.capabilities.contains(.textFocus) { _ = textFocusWatch }
        if options.capabilities.contains(.remoteUnlock) { _ = remoteUnlock }
        // The Mac's keyboard layout, for keys that carry a character (§3.8): read
        // here, on the main thread, and again on input source changes.
        if options.capabilities.contains(.input) { LiveKeyboardLayout.shared.start() }
        guard !isListening else { return }
        if options.requireScreenRecordingPreflight, !CGPreflightScreenCaptureAccess() {
            emitStatus("needs Screen Recording — grant Glass Act in System Settings › Privacy, then reopen")
            phase = .needsScreenRecording
            onPermissionProblem()
            return
        }
        isListening = true
        resumeLockDebt()
        options.videoEncoders.prepare { [weak self] ready, summary in
            DispatchQueue.main.async {
                if let summary, summary.hasPrefix("GSC4:") {
                    self?.emitStatus(summary)
                } else {
                    let detail = summary.map { " (\($0))" } ?? ""
                    self?.emitStatus(ready ? "AV1: Glass Act's encoder ready\(detail)"
                                           : "AV1: Glass Act's encoder didn't start (its kernels didn't compile) — video is HEVC only")
                }
            }
        }
        phase = .starting
        ensureListener()
    }

    /// Main thread. Sets a pre-selected capture filter (e.g. from Choose Display…);
    /// starts capture immediately if a viewer or recording is already waiting.
    public func setPreferredFilter(_ filter: SCContentFilter) {
        preferredFilter = filter
        if captureWanted && !isRunning && options.startCaptureOnConnect {
            startCapture(filter: filter)
        }
    }

    /// Main thread, 1 Hz: reconciles screen-lock state and checks capture health.
    public func checkCaptureHealth() {
        if options.capabilities.contains(.screenLockObservation) {
            refreshScreenLockState()
        }
        if let saved = lockDebtSavedAt, abs(options.screenLock.now().timeIntervalSince(saved)) >= 30 {
            recordLockDebt()
        }
        if options.startCaptureOnConnect {
            capture.checkHealth()
        }
        _ = virtualAudio?.refreshDriverAvailability()
    }

    /// Main thread. Called at Host startup to restore any default output device
    /// stranded on `GlassActAudio.driver` by a prior crash or `SIGKILL`.
    public func recoverInterruptedAudioOutput() {
        let result: AudioOutputRestoreResult
        if let virtualAudio {
            result = virtualAudio.recoverOnLaunch()
        } else {
            let store = VirtualAudioOutputStore(dataDirectory: options.dataDirectory)
            result = store.recoverOnLaunch(
                hal: SystemVirtualAudioHAL(),
                driverBundleID: VirtualAudioDriverConstants.driverBundleID()
            )
        }
        switch result {
        case .nothingToRestore:
            break
        case .restored(let uid):
            emitStatus("restored audio output after unexpected exit (\(uid))")
        case .restoredFallback(let uid):
            emitStatus("restored fallback audio output after unexpected exit (\(uid))")
        case .alreadyOnPhysicalDevice:
            emitStatus("cleared Glass Act Audio virtual device after unexpected exit")
        case .clearedWithoutFallback:
            emitStatus("hid Glass Act Audio virtual device after unexpected exit")
        }
    }

    /// Re-checks Core Audio HAL for `GlassActAudio.driver` so subsequent sessions
    /// advertise (or withhold) 5.1 / 7.1 surround capabilities immediately.
    @discardableResult
    public func refreshVirtualAudioDriverAvailability() -> Bool {
        virtualAudio?.refreshDriverAvailability() ?? VirtualAudioDriverInstaller.isDriverLoaded()
    }

    /// Lock-free snapshot of whether `GlassActAudio.driver` is loaded in `coreaudiod`.
    public var isVirtualAudioDriverLoaded: Bool {
        virtualAudio?.isDriverAvailable ?? false
    }

    /// Stops any active virtual audio tap and restores the user's speakers before
    /// installing, updating, or uninstalling `GlassActAudio.driver`.
    public func stopVirtualAudioForDriverChange() {
        setAudioCodecs(0)
        virtualAudio?.stopSync()
    }

    /// Main thread. Stops capture, any active session, and the listener.
    public func stop() {
        recordLockDebt() // an update's relaunch still owes the lock
        lockDebtSavedAt = nil
        viewerSessionLive = false
        isRunning = false
        isListening = false
        surroundFallbackToStereoForSession = false
        setAudioCodecs(0)
        virtualAudio?.stopSync()
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        pendingEncoderIdleRelease?.cancel()
        pendingEncoderIdleRelease = nil
        phase = .stopped
        viewerConnectedAt = nil
        pendingLock?.cancel()
        pendingLock = nil
        cancelPendingUnlock()
        if options.capabilities.contains(.textFocus) { textFocusWatch.sessionEnded() }
        unlockRecheckWork?.cancel()
        unlockRecheckWork = nil
        if options.capabilities.contains(.clipboard) { clipboardBridge.stop() }
        if options.capabilities.contains(.cursorMetadata) { cursorImageTracker.stop() }
        if options.capabilities.contains(.singleWindow) { windowController.resetForStop() }
        if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
            displayController.resetCaptureState()
            displayController.stopWatchingDisplayReconfiguration()
        }
        removeSystemObservers()
        stopSessionPathMonitor()
        lockStateLock.withLock { _boundControlPort = 0 }
        captureScope.resetCapture(clearLiveTransport: true)
        if options.startCaptureOnConnect { capture.stop() }
        if options.capabilities.contains(.displayAwake) { displayAwake.setHeld(false) }
        listener?.cancel()
        listener = nil
        let ending = transport
        transport = nil
        ending?.cancel()
        tickTimer?.cancel()
        tickTimer = nil
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.engine = nil
            self.options.videoEncoders.releaseIdleResources()
            self.sessionTransport = nil
            self.engineAwaitsFrame = nil
            self.engineStartPending = false
            self.pipeline.resetForCaptureStop()
            if self.pipeline.finishOnStop(encodeQueue: self.encodeQueue) {
                DispatchQueue.main.async { self.isRecording = false }
            }
        }
    }

    /// Main thread. Stops sharing and drains all file-writing queues before uninstall.
    public func stopAndDrainForUninstall() {
        stop()
        encodeQueue.sync {}
        diagnosticsQueue.sync {}
        logInbox.flush()
        statusLog.close()
        pipeline.drainTraceQueue()
        agentAudit.close()
    }

    /// Main thread. Ends the live session intentionally from the Host side
    /// (viewer receives `WindowAction.endSession` and does not redial).
    public func disconnectViewer(status: String = "viewer disconnected from this Mac") {
        pendingLock?.cancel()
        pendingLock = nil
        clearLockDebt()
        endViewerSession(status: status)
    }

    /// Main thread. Ends the live session as `disconnectViewer` does, but keeps a lock that is
    /// owed: for a session the Host can't go on with, not one a person at this Mac ended.
    func endViewerSession(status: String) {
        guard let targetTransport = transport else { return }
        let tid = ObjectIdentifier(targetTransport)
        disconnectingTransportID = tid
        surroundFallbackToStereoForSession = false
        setAudioCodecs(0)
        if disconnectingMeta?.id != tid {
            disconnectingMeta = (tid, agentAccess.isSessionAgent(for: tid),
                                 agentAccess.snapshot.agentActive, agentTag)
        }
        agentAccess.endSession(transportID: tid)
        cancelPendingUnlock()
        if options.capabilities.contains(.textFocus) { textFocusWatch.sessionEnded() }
        if options.capabilities.contains(.displayChoice) { displayController.viewerWantsDisplayList = false }
        endedHere = true
        targetTransport.revokeMedia()
        emitStatus(status)
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            if self.engineAwaitsFrame === targetTransport {
                self.engineAwaitsFrame = nil
                self.engineStartPending = false
            }
            if let live = HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                     deliveredBy: targetTransport) {
                live.revokeMedia()
                live.sendSharedWindowClosed()
            } else if let targetTransport, self.sessionTransport === targetTransport,
                      let bytes = ControlMessage.windowControl(action: WindowAction.endSession,
                                                               width: 0, height: 0).encodedForSend() {
                targetTransport.sendControl(Data(bytes))
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
            guard let self, let targetTransport, self.transport === targetTransport else { return }
            targetTransport.cancel()
        }
    }

    /// Main thread: disconnects the connected viewer if its fingerprint matches.
    @discardableResult
    public func disconnectIfConnected(fingerprint: String, status: String) -> Bool {
        guard let active = transport, active.peerCertificate?.fingerprint == fingerprint else { return false }
        disconnectViewer(status: status)
        return true
    }

    /// Main thread: updates View Only / remote-unlock state for a live peer whose
    /// approval flags were edited mid-session.
    public func updateConnectedPeerAccess(fingerprint: String, viewOnly: Bool) {
        guard let active = transport, active.peerCertificate?.fingerprint == fingerprint else { return }
        agentAccess.setViewOnly(viewOnly, for: ObjectIdentifier(active))
        if viewOnly {
            if options.capabilities.contains(.displayChoice) { displayController.viewerWantsDisplayList = false }
            encodeQueue.async { [weak self, weak active] in
                guard let self, self.sessionTransport === active else { return }
                self.releaseHeldInput()
            }
        }
        let allow = canRemoteUnlock(peer: active.peerCertificate)
        encodeQueue.async { [weak self, weak active] in
            guard let self,
                  let live = HostControlDelivery.engine(current: self.engine,
                                                        sessionTransport: self.sessionTransport,
                                                        deliveredBy: active) else { return }
            let wasAvailable = live.unlockAvailable
            live.unlockAvailable = allow
            if !wasAvailable && allow && live.isRunning {
                live.sendUnlockState(UnlockState.available)
            }
        }
        if !allow { cancelPendingUnlock(replyState: UnlockState.failed) }
        if options.capabilities.contains(.textFocus) { textFocusWatch.refreshGateNow() }
    }

    /// Main thread: updates remote-unlock eligibility for a live peer (e.g. after confirming legacy viewer).
    public func updateConnectedPeerUnlockEligibility(fingerprint: String) {
        guard let active = transport, active.peerCertificate?.fingerprint == fingerprint else { return }
        let allow = canRemoteUnlock(peer: active.peerCertificate)
        encodeQueue.async { [weak self, weak active] in
            guard let self,
                  let live = HostControlDelivery.engine(current: self.engine,
                                                        sessionTransport: self.sessionTransport,
                                                        deliveredBy: active) else { return }
            let wasAvailable = live.unlockAvailable
            live.unlockAvailable = allow
            if !wasAvailable && allow && live.isRunning {
                live.sendUnlockState(UnlockState.available)
            }
        }
    }

    // MARK: - Agent policy controls (main thread)

    public func agentPolicyChanged() {
        if options.capabilities.contains(.textFocus) { textFocusWatch.refreshGateNow() }
        guard let targetTransport = transport, isLiveSession(targetTransport) else { return }
        let snap = agentAccess.snapshot
        if snap.agentActive { cancelPendingUnlock(replyState: UnlockState.failed) }
        guard snap.agentActive else { return }
        let scope = agentAccess.scope(transportID: ObjectIdentifier(targetTransport))
        if !scope.control, options.capabilities.contains(.displayChoice) {
            displayController.viewerWantsDisplayList = false
        }
        encodeQueue.async { [weak self, weak targetTransport] in
            guard let self else { return }
            if !scope.control, self.sessionTransport === targetTransport {
                self.releaseHeldInput()
            }
            HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                       deliveredBy: targetTransport)?.sendAgentScope(control: scope.control,
                                                                                     reason: scope.reason)
        }
    }

    public func pauseAgent() {
        agentAccess.pause("paused from the Glass Act Host menu")
        agentAudit.log("\(agentTag) paused by the person at this Mac")
        if let active = transport, isLiveSession(active) {
            encodeQueue.async { [weak self, weak active] in
                guard let self, self.sessionTransport === active else { return }
                self.releaseHeldInput()
            }
        }
    }

    public func resumeAgent() {
        agentAccess.resume()
        agentAudit.log("\(agentTag) resumed by the person at this Mac")
    }

    // MARK: - Trace recording (main thread)

    public func timedRecording(delaySeconds: Double = 5, durationSeconds: Double = 30) {
        emitStatus("timed recording: starts in \(Int(delaySeconds)) s, runs \(Int(durationSeconds)) s — hands off the menu bar")
        encodeQueue.asyncAfter(deadline: .now() + delaySeconds) { [weak self] in
            guard let self else { return }
            self.pipeline.armRecording(status: "⏺ timed recording started")
            DispatchQueue.main.async {
                self.isRecording = true
                if self.isListening && !self.isRunning && self.options.startCaptureOnConnect {
                    self.beginCapture()
                }
            }
            self.encodeQueue.asyncAfter(deadline: .now() + durationSeconds) { [weak self] in
                guard let self, self.pipeline.isRecordingActive else { return }
                DispatchQueue.main.async {
                    self.isRecording = false
                    self.stopCaptureIfIdle()
                }
                self.pipeline.disarmAndCloseRecorder(
                    savedStatus: { "⏹ timed recording done — trace saved: \($0)" },
                    noFramesStatus: "⏹ timed recording done (no frames)",
                    encodeQueue: self.encodeQueue
                )
            }
        }
    }

    public func toggleRecording() {
        let arming = !isRecording
        isRecording = arming
        if arming && isListening && !isRunning && options.startCaptureOnConnect { beginCapture() }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            if arming {
                self.pipeline.armRecording(status: "recording armed — waiting for frames (move the cursor)")
            } else {
                self.pipeline.disarmAndCloseRecorder(
                    savedStatus: { "trace saved: \($0)" },
                    noFramesStatus: "recording cancelled",
                    encodeQueue: self.encodeQueue
                )
            }
        }
        if !arming && transport == nil { stopCaptureIfIdle() }
    }

    public func recoverInterruptedTraces() {
        pipeline.recoverInterruptedTraces(encodeQueue: encodeQueue)
    }

    // MARK: - Direct frame submission (synthetic / custom capture embedders)

    /// Any thread: pushes a `CMSampleBuffer` through the `LatestFrameSlot` +
    /// `HostFramePipeline` path (zero-copy).
    public func submitSampleBuffer(_ sampleBuffer: CMSampleBuffer) {
        slot.publish(sampleBuffer)
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.pipeline.acceptsFrames = true
            self.drainSlot()
        }
    }

    /// Any thread: pushes a BGRA frame directly into `HostFramePipeline` on
    /// `encodeQueue` (for embedders or tests without ScreenCaptureKit).
    public func submitBGRAFrame(
        _ bgra: [UInt8],
        bytesPerRow: Int,
        width: Int,
        height: Int,
        dirtyRects: [DirtyRect]? = nil,
        captureTimestampUS: UInt64? = nil
    ) {
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.pipeline.acceptsFrames = true
            self.captureScope.setCaptureActive(true)
            self.captureScope.setGeometry(origin: .zero, pixelScale: 1,
                                          captureWidth: width, captureHeight: height)
            bgra.withUnsafeBytes { frame in
                self.pipeline.ingestRawFrame(
                    frame,
                    bytesPerRow: bytesPerRow,
                    width: width,
                    height: height,
                    dirtyRects: dirtyRects,
                    captureTimestampUS: captureTimestampUS,
                    nowUS: MonotonicClock.nowUS,
                    engineProvider: { [weak self] w, h in
                        self?.engineForFrameOnEncodeQueue(width: w, height: h)
                    }
                )
            }
        }
    }

    // MARK: - System observers & screen lock (main thread)

    private func installSystemObservers() {
        guard workspaceObservers.isEmpty && distributedObservers.isEmpty else { return }
        refreshScreenLockState()
        let ws = NSWorkspace.shared.notificationCenter
        workspaceObservers.append(ws.addObserver(
            forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.refreshScreenLockState()
                if self?.options.startCaptureOnConnect == true {
                    self?.capture.displayMayBeBack()
                }
            }
        })
        for (name, offScreen) in [(NSWorkspace.sessionDidResignActiveNotification, true),
                                  (NSWorkspace.sessionDidBecomeActiveNotification, false)] {
            workspaceObservers.append(ws.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.sessionOffScreenChanged(offScreen) }
            })
        }
        let distributed = DistributedNotificationCenter.default()
        for (name, locked) in [(NSNotification.Name("com.apple.screenIsLocked"), true),
                               (NSNotification.Name("com.apple.screenIsUnlocked"), false)] {
            distributedObservers.append(distributed.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.screenLockNotification(locked: locked) }
            })
        }
    }

    private func removeSystemObservers() {
        let ws = NSWorkspace.shared.notificationCenter
        for token in workspaceObservers { ws.removeObserver(token) }
        workspaceObservers.removeAll()
        let distributed = DistributedNotificationCenter.default()
        for token in distributedObservers { distributed.removeObserver(token) }
        distributedObservers.removeAll()
    }

    private func sessionOffScreenChanged(_ offScreen: Bool) {
        let changed = lockStateLock.withLock { () -> Bool in
            guard offScreen != sessionOffScreen else { return false }
            sessionOffScreen = offScreen
            return true
        }
        guard changed else { return }
        refreshSystemAudio()
        emitStatus(offScreen ? "this session went off the screen (another user) — telling the viewer"
                             : "this session is back on the screen")
        if offScreen {
            if options.capabilities.contains(.singleWindow) { windowController.handleSessionOffScreen() }
        } else {
            refreshScreenLockState()
            if options.startCaptureOnConnect { capture.displayMayBeBack() }
            if options.capabilities.contains(.displayChoice) { displayController.refreshDisplayListIfSubscribed() }
        }
        let code = effectiveHostNotice()
        encodeQueue.async { [weak self] in self?.engine?.setHostNotice(code) }
        if offScreen { cancelPendingUnlock(replyState: UnlockState.failed) }
        if options.capabilities.contains(.textFocus) { textFocusWatch.refreshGateNow() }
    }

    private func screenLockNotification(locked: Bool) {
        if locked {
            let systemLocked = options.screenLock.reading() ?? false
            unlockRecheckWork?.cancel()
            unlockRecheckWork = nil
            let changed = lockStateLock.withLock {
                screenLock.noteLockNotification(systemLocked: systemLocked, nowUS: MonotonicClock.nowUS)
            }
            if changed { handleScreenLockChanged(locked: true) }
        } else {
            let systemLocked = options.screenLock.reading() ?? true
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            let result = lockStateLock.withLock {
                screenLock.noteUnlockNotification(systemLocked: systemLocked)
            }
            if result.changed {
                unlockRecheckWork?.cancel()
                unlockRecheckWork = nil
                handleScreenLockChanged(locked: false)
            } else if result.needsRecheck {
                scheduleUnlockRecheck(remaining: 20)
            }
        }
    }

    private func scheduleUnlockRecheck(remaining: Int) {
        unlockRecheckWork?.cancel()
        unlockRecheckWork = nil
        guard remaining > 0 else { return }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.unlockRecheckWork = nil
            self.refreshScreenLockState()
            if self.lockStateLock.withLock({ self.screenLock.isLocked }) {
                self.scheduleUnlockRecheck(remaining: remaining - 1)
            }
        }
        unlockRecheckWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1, execute: work)
    }

    private func refreshScreenLockState() {
        guard options.capabilities.contains(.screenLockObservation),
              let systemLocked = options.screenLock.reading() else { return }
        let nowUS = MonotonicClock.nowUS
        let (changed, nowLocked) = lockStateLock.withLock { () -> (Bool, Bool) in
            let changed = screenLock.sync(systemLocked: systemLocked, nowUS: nowUS)
            return (changed, screenLock.isLocked)
        }
        guard changed else { return }
        if !nowLocked {
            unlockRecheckWork?.cancel()
            unlockRecheckWork = nil
        }
        handleScreenLockChanged(locked: nowLocked)
    }

    private func handleScreenLockChanged(locked: Bool) {
        refreshSystemAudio()
        emitStatus(locked ? "screen locked" : "screen unlocked")
        let notice = effectiveHostNotice(locked: locked)
        encodeQueue.async { [weak self] in self?.engine?.setHostNotice(notice) }
        if locked {
            if !viewerSessionLive, lockedWhenViewerArrived {
                // Locked during the grace, by the Host or by someone else: nothing more to do.
                pendingLock?.cancel()
                pendingLock = nil
                clearLockDebt()
            }
            if options.capabilities.contains(.singleWindow) { windowController.handleScreenLocked() }
        } else {
            cancelPendingUnlock(replyState: UnlockState.notLocked)
            if options.capabilities.contains(.remoteUnlock) { remoteUnlock.recordObservedUnlock() }
            if options.capabilities.contains(.clipboard) { clipboardBridge.syncChangeCount() }
            if options.capabilities.contains(.displayChoice) { displayController.refreshDisplayListIfSubscribed() }
        }
        if options.capabilities.contains(.textFocus) { textFocusWatch.refreshGateNow() }
    }

    // MARK: - Capture lifecycle (main thread)

    private func beginCapture() {
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        guard !isRunning else { return }
        if options.requireScreenRecordingPreflight, !CGPreflightScreenCaptureAccess() {
            emitStatus("can't capture: Screen Recording is off")
            phase = .needsScreenRecording
            onPermissionProblem()
            return
        }
        if let preferredFilter {
            startCapture(filter: preferredFilter)
            return
        }
        Task { [weak self] in
            guard let self else { return }
            do {
                let displays = try await ShareableDisplays.fetch(requiring: CGMainDisplayID())
                guard let display = CaptureTarget.pick(displays, wanted: CGMainDisplayID(), id: \.displayID) else {
                    self.retryDefaultDisplay(after: 2, reason: "no display available to capture")
                    return
                }
                let filter = SCContentFilter(display: display, excludingWindows: [])
                let displayID = display.displayID
                let boxed = ShareSendableBox(filter)
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.captureWanted else { return }
                    self.startCapture(filter: boxed.value, displayID: displayID)
                }
            } catch {
                self.retryDefaultDisplay(after: 5, reason: "display enumeration failed: \(error.localizedDescription)")
            }
        }
    }

    private func retryDefaultDisplay(after seconds: Double, reason: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isRunning, self.captureWanted else { return }
            self.defaultDisplayRetries += 1
            if self.defaultDisplayRetries == 1 || self.defaultDisplayRetries % 30 == 0 {
                self.emitStatus("\(reason) — waking the display, retrying (attempt \(self.defaultDisplayRetries))")
            }
            var activity: IOPMAssertionID = 0
            IOPMAssertionDeclareUserActivity("Glass Act host starting" as CFString, kIOPMUserActiveLocal, &activity)
            DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
                guard let self, !self.isRunning, self.captureWanted else { return }
                self.beginCapture()
            }
        }
    }

    private func startCapture(filter: SCContentFilter, displayID: CGDirectDisplayID? = nil) {
        guard !isRunning else { return }
        isRunning = true
        let scale = CGFloat(filter.pointPixelScale)
        let size = CaptureGeometry.clamp(Int(filter.contentRect.width * scale),
                                         Int(filter.contentRect.height * scale))
        encodeQueue.async { [weak self] in self?.pipeline.acceptsFrames = true }
        let shared = displayID ?? HostDisplayController.display(containing: filter.contentRect)
        displayController.setSharedDisplayID(shared)
        let origin = shared != 0 ? CGDisplayBounds(shared).origin : filter.contentRect.origin
        captureScope.setGeometry(origin: origin, pixelScale: scale * size.factor,
                                 captureWidth: size.w, captureHeight: size.h)
        displayController.lastFilter = filter
        capture.start(filter: filter, settings: CaptureSettings(width: size.w, height: size.h, framesPerSecond: captureFPS))
    }

    private func captureEvent(_ event: ScreenCapture<ScreenCaptureKitBackend>.Event) {
        switch event {
        case .started:
            break
        case let .startFailed(reason):
            isRunning = false
            captureScope.setCaptureActive(false)
            if options.requireScreenRecordingPreflight, !CGPreflightScreenCaptureAccess() {
                phase = .needsScreenRecording
            }
            emitStatus("capture failed: \(reason)")
            if transport != nil { endViewerSession(status: "capture failed — ending the session") }
        case .stoppedFromMenuBar:
            captureScope.setCaptureActive(false)
            disconnectViewer(status: "sharing stopped from the menu bar — viewer disconnected")
            if isRecording { toggleRecording() }
            stopCaptureIfIdle(force: true)
        case .screenRecordingRevoked:
            captureScope.setCaptureActive(false)
            phase = .needsScreenRecording
            onPermissionProblem()
        case let .recovered(_, filter, displayID):
            displayController.captureRecovered(filter: filter, displayID: displayID,
                                               isCapturing: isRunning && capture.isCapturing)
        case .sharedWindowClosed:
            endSessionForClosedWindow()
        }
    }

    private func endSessionForClosedWindow() {
        guard isRunning, windowController.singleWindowID != 0 else { return }
        emitStatus("shared window closed on the host — ending the session")
        let closingTransport = transport
        if let closingTransport {
            let tid = ObjectIdentifier(closingTransport)
            disconnectingTransportID = tid
            if disconnectingMeta?.id != tid {
                disconnectingMeta = (tid, agentAccess.isSessionAgent(for: tid),
                                     agentAccess.snapshot.agentActive, agentTag)
            }
            agentAccess.endSession(transportID: tid)
            displayController.viewerWantsDisplayList = false
            closingTransport.revokeMedia()
        }
        encodeQueue.async { [weak self, weak closingTransport] in
            guard let self else { return }
            if self.engineAwaitsFrame === closingTransport {
                self.engineAwaitsFrame = nil
                self.engineStartPending = false
            }
            if let live = HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                     deliveredBy: closingTransport) {
                live.revokeMedia()
                live.sendSharedWindowClosed()
            } else if let closingTransport, self.sessionTransport === closingTransport,
                      let bytes = ControlMessage.windowControl(action: WindowAction.endSession,
                                                               width: 0, height: 0).encodedForSend() {
                closingTransport.sendControl(Data(bytes))
            }
        }
        cancelPendingUnlock()
        if options.capabilities.contains(.textFocus) { textFocusWatch.sessionEnded() }
        windowController.clearWindowForClosedSession()
        Task { @MainActor [weak self, weak closingTransport] in
            try? await Task.sleep(for: .milliseconds(500))
            guard let self, let closingTransport, self.transport === closingTransport else { return }
            closingTransport.cancel()
        }
    }

    private func stopCaptureIfIdle(force: Bool = false) {
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        guard isRunning, force || !captureWanted else { return }
        isRunning = false
        if options.capabilities.contains(.clipboard) { clipboardBridge.stop() }
        if options.capabilities.contains(.cursorMetadata) { cursorImageTracker.stop() }
        if options.capabilities.contains(.singleWindow) { windowController.resetForStop() }
        if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
            displayController.resetCaptureState()
        }
        captureColorMode = .sRGB8
        captureScope.setCaptureSize(width: 0, height: 0)
        captureScope.resetCapture(clearLiveTransport: false)
        if options.startCaptureOnConnect { capture.stop() }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.autoScaleRecovery = nil
            self.pipeline.resetForCaptureStop()
        }
        emitStatus("capture stopped — nobody watching; still listening")
    }

    private func scheduleCaptureStop(clean: Bool) {
        pendingCaptureStop?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.stopCaptureIfIdle() }
        pendingCaptureStop = work
        DispatchQueue.main.asyncAfter(deadline: .now() + (clean ? 1 : Double(options.lockGraceSeconds)), execute: work)
    }

    private func scheduleEncoderIdleRelease() {
        pendingEncoderIdleRelease?.cancel()
        let delay = max(0, options.encoderIdleReleaseSeconds)
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.pendingEncoderIdleRelease = nil
            guard self.transport == nil else { return }
            self.encodeQueue.async { [weak self] in
                guard let self, self.sessionTransport == nil else { return }
                self.options.videoEncoders.releaseIdleResources()
            }
        }
        pendingEncoderIdleRelease = work
        if delay == 0 {
            work.perform()
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        }
    }

    private func scheduleLockAfterDisconnect(clean: Bool) {
        guard options.capabilities.contains(.lockOnDisconnect), lockOnDisconnect else {
            clearLockDebt()
            return
        }
        guard lockedWhenViewerArrived else {
            emitStatus("viewer gone — leaving the screen unlocked, as it was when the viewer connected")
            return
        }
        guard options.screenLock.reading() != true else {
            // Whoever unlocks it from here on is at the Mac: don't lock it under them.
            clearLockDebt()
            return
        }
        let delay = clean ? 1 : options.lockGraceSeconds
        emitStatus(clean ? "viewer left — locking the screen"
                         : "viewer gone — locking the screen in \(delay)s unless it reconnects")
        armLock(after: delay)
    }

    private func armLock(after delay: Int) {
        pendingLock?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.isListening, self.lockOnDisconnect, !self.viewerSessionLive else { return }
            self.pendingLock = nil
            MainActor.assumeIsolated {
                self.options.screenLock.lock({ [weak self] msg in self?.emitStatus(msg) }) { [weak self] locked in
                    guard let self else { return }
                    if !self.viewerSessionLive { self.clearLockDebt() }
                    if locked {
                        self.emitStatus("screen locked (viewer disconnected)")
                    } else {
                        self.emitStatus("couldn't lock the screen — neither login.framework's lock nor ⌃⌘Q locked it "
                                        + "within 3 s (does Glass Act Host have Device Control?)")
                    }
                }
            }
        }
        pendingLock = work
        DispatchQueue.main.asyncAfter(deadline: .now() + Double(delay), execute: work)
    }

    /// Main thread. Writes down that this Mac is to be locked when the viewer leaves,
    /// and that the Host was running just now. Does nothing when no lock is owed.
    private func recordLockDebt() {
        guard options.capabilities.contains(.lockOnDisconnect), lockOnDisconnect, isListening,
              lockedWhenViewerArrived,
              let session = options.screenLock.loginSession() else { return }
        let now = options.screenLock.now()
        lockDebtSavedAt = now
        if !lockDebtStore.save(LockDebt(loginSession: session, lastSeen: now)) {
            emitStatus("couldn't note that the screen is to be locked — a Host restart now would leave it unlocked")
        }
    }

    /// Main thread. No lock is owed any more.
    private func clearLockDebt() {
        lockedWhenViewerArrived = false
        lockDebtSavedAt = nil
        lockDebtStore.clear()
    }

    /// Main thread, as the Host starts listening. If it stopped while a viewer was using a
    /// Mac that had been locked, that viewer usually reconnects: treat it as a dropped
    /// connection, so the reconnect keeps the first answer and no reconnect locks.
    private func resumeLockDebt() {
        guard options.capabilities.contains(.lockOnDisconnect), let debt = lockDebtStore.load() else { return }
        guard lockOnDisconnect, options.screenLock.reading() != true,
              debt.isOwed(loginSession: options.screenLock.loginSession(), now: options.screenLock.now()) else {
            clearLockDebt()
            return
        }
        lockedWhenViewerArrived = true
        emitStatus("the Host restarted during a session that began at a locked screen — locking it in "
                   + "\(options.lockGraceSeconds)s unless the viewer reconnects")
        armLock(after: options.lockGraceSeconds)
        recordLockDebt()
    }

    // MARK: - Frame pipeline & cursor (`encodeQueue`)

    private func drainSlot() {
        pipeline.drain(nowUS: MonotonicClock.nowUS) { [weak self] width, height in
            self?.engineForFrameOnEncodeQueue(width: width, height: height)
        }
    }

    private func clearPendingPreEngineControls() {
        pendingPreEngineControls.removeAll(keepingCapacity: false)
        pendingPreEngineControlBytes = 0
    }

    private func drainPendingPreEngineControls(onto engine: HostEngine, transport: any HostSessionTransport) {
        guard !pendingPreEngineControls.isEmpty else { return }
        let queued = pendingPreEngineControls
        clearPendingPreEngineControls()
        for item in queued {
            let wasRunning = engine.state == .running
            switch item {
            case let .raw(data, arrivedUS):
                engine.handleControl(data, nowUS: arrivedUS)
            case let .validated(message, arrivedUS):
                engine.handleControlMessage(message, nowUS: arrivedUS)
            }
            if !wasRunning && engine.state == .running {
                noteHandshakeCompleteOnEncodeQueue(transport: transport)
            }
        }
    }

    private func engineForFrameOnEncodeQueue(width: Int, height: Int) -> HostEngine? {
        if let waiting = engineAwaitsFrame, engine == nil {
            engineAwaitsFrame = nil
            let made = makeEngine(on: waiting, width: width, height: height, startFrameSeq: 1)
            engine = made
            if engineStartPending {
                engineStartPending = false
                made.unlockAvailable = canRemoteUnlock(peer: waiting.peerCertificate)
                made.start(nowUS: MonotonicClock.nowUS)
                drainPendingPreEngineControls(onto: made, transport: waiting)
            }
        }
        return engine
    }

    private func publishCursorState(_ engine: HostEngine) {
        guard options.capabilities.contains(.cursorMetadata) else { return }
        let scope = captureScope.snapshot()
        cursorPosition.tick(
            cursorNegotiated: engine.cursorNegotiated,
            pointerLocation: CGEvent(source: nil)?.location,
            scope: scope,
            mappingScale: scope.mappingScale(),
            frameWidth: pipeline.frameWidth,
            frameHeight: pipeline.frameHeight,
            onEnableMetadata: {
                DispatchQueue.main.async { [weak self] in self?.enableCursorMetadata() }
            },
            onPublishPosition: { x, y, visible in
                engine.publishCursor(x: x, y: y, visible: visible)
            }
        )
    }

    private func enableCursorMetadata() {
        guard options.capabilities.contains(.cursorMetadata) else { return }
        cursorImageTracker.enable(
            setShowsCursor: { [weak self] show in
                guard let self, self.options.startCaptureOnConnect else { return }
                self.capture.setShowsCursor(show)
            },
            onStatus: { [weak self] msg in self?.emitStatus(msg) },
            onImage: { [weak self] cursor in
                self?.encodeQueue.async { [weak self] in
                    self?.engine?.publishCursorImage(width: cursor.width, height: cursor.height,
                                                     hotspotX: cursor.hotspotX, hotspotY: cursor.hotspotY,
                                                     scale: cursor.scale, bgra: cursor.bgra)
                }
            }
        )
    }

    private func setAudioCodecs(_ codecs: UInt32) {
        setAudioState(
            codecs: codecs,
            enhanced: codecs != 0 && audioEnhanced,
            redundancy: codecs != 0 && audioRedundancy,
            config: codecs == 0 ? nil : activeAudioConfig
        )
    }

    private func setAudioState(codecs: UInt32, enhanced: Bool, redundancy: Bool = false, config: AudioConfig?) {
        audioCodecs = codecs
        audioEnhanced = enhanced
        audioRedundancy = enhanced && redundancy
        if let config {
            activeAudioConfig = config
        } else if codecs == 0 {
            activeAudioConfig = .default
        }
        refreshSystemAudio()
    }

    /// Thread-safe: `encodeQueue` reads this in `makeEngine`. Offers stereo
    /// (`audioOpus`) unconditionally when system audio is enabled, and adds
    /// discrete 5.1 / 7.1 (`audioOpus51 | audioOpus71`) only when `GlassActAudio.driver`
    /// is loaded in `coreaudiod`.
    package func advertisedAudioCapabilities() -> UInt32 {
        guard let audioCapture else { return 0 }
        let all = audioCapture.capabilities
        if virtualAudio?.isDriverAvailable == true {
            return all
        }
        return all & ~WireCaps.audioSurroundCodecs
    }

    /// Main thread. Revoke the old sink immediately, even if a previous
    /// stream still has samples queued or SCK is updating its configuration.
    private func refreshSystemAudio() {
        guard let audioCapture else { return }
        let target = transport
        let permitted = audioCodecs != 0 && sharesSystemAudio && !agentAccess.sessionIsAgent
            && target.map { transport in
                isLiveSession(transport) && SystemAudioCapture.permits(
                    captureScope.snapshot(), for: ObjectIdentifier(transport),
                    locked: isScreenLockedNow, offScreen: isSessionOffScreenNow)
            } == true
        var allowed = permitted ? audioCodecs : 0
        if surroundFallbackToStereoForSession {
            allowed &= ~WireCaps.audioSurroundCodecs
        }
        let codec = SystemAudioCodec.select(allowed: allowed, preferred: preferredAudioCodec)
        let selected = codec?.capability ?? 0
        let selectedEnhanced = selected != 0 && audioEnhanced
        let selectedRedundancy = selectedEnhanced && audioRedundancy
        let effectiveConfig = preferredAudioConfig ?? activeAudioConfig
        guard sendingAudio != selected
            || sendingAudioEnhanced != selectedEnhanced
            || sendingAudioRedundancy != selectedRedundancy else { return }
        sendingAudio = selected
        sendingAudioEnhanced = selectedEnhanced
        sendingAudioRedundancy = selectedRedundancy
        let epoch = lockStateLock.withLock {
            audioEpoch &+= 1
            return audioEpoch
        }
        if selected != 0, let codec, let target {
            let id = ObjectIdentifier(target)
            audioCapture.setSink(
                codecs: selected,
                enhanced: selectedEnhanced,
                redundancy: selectedRedundancy,
                config: effectiveConfig
            ) { [weak self, weak target] data in
                guard let self, let target, data.count <= target.maxDatagramSize else { return }
                let scope = self.captureScope.snapshot()
                guard self.lockStateLock.withLock({
                    self.audioEpoch == epoch && SystemAudioCapture.permits(
                        scope, for: id, locked: self.screenLock.isLocked, offScreen: self.sessionOffScreen)
                }) else { return }
                target.sendAudioDatagram(data)
            }
            if codec.channels > 2, let virtualAudio {
                capture.setSystemAudio(false)
                virtualAudio.startSurround(channels: codec.channels, audioCapture: audioCapture) { [weak self] error in
                    DispatchQueue.main.async {
                        guard let self else { return }
                        let stillCurrent = self.lockStateLock.withLock { self.audioEpoch == epoch }
                        guard stillCurrent else { return }
                        let canFallbackStereo = (self.audioCodecs & WireCaps.audioOpus) != 0
                        self.emitStatus(
                            "surround audio unavailable (\(error.summary))"
                                + (canFallbackStereo ? " — falling back to stereo" : "")
                        )
                        self.surroundFallbackToStereoForSession = true
                        self.refreshSystemAudio()
                    }
                }
            } else {
                virtualAudio?.stop(wait: false)
                capture.setSystemAudio(true)
            }
        } else {
            audioCapture.setSink(codecs: 0, nil)
            capture.setSystemAudio(false)
            virtualAudio?.stop(wait: false)
        }
    }

    private func applyCaptureSettings(_ engine: HostEngine, transport: (any HostSessionTransport)?) {
        let fps = engine.captureFramesPerSecond
        let codecs: UInt32 = engine.contentPaused ? 0 : engine.negotiatedAudioCodecs
        let enhanced = !engine.contentPaused && engine.negotiatedAudioEnhanced
        let redundancy = enhanced && engine.negotiatedAudioRedundancy
        let config = engine.clientAudioConfig
        guard options.startCaptureOnConnect else { return }
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, self.isLiveSession(transport) else { return }
            self.captureFPS = fps
            self.capture.setFrameRate(fps)
            self.setAudioState(codecs: codecs, enhanced: enhanced, redundancy: redundancy, config: config)
        }
    }

    // MARK: - Input (`encodeQueue`)

    private func injectInput(kind rawKind: Int, canvasX: Int, canvasY: Int, a: Int, b: Int,
                             transportID: ObjectIdentifier) {
        guard options.capabilities.contains(.input) else { return }
        let raw = UInt8(truncatingIfNeeded: rawKind)
        let kind = Int(raw & InputFlags.kindMask)
        let agentInput = raw & InputFlags.agent != 0 || agentAccess.isSessionAgent(for: transportID)
        let release = inputInjector.isReleaseOfHeldInput(kind: kind, canvasX: canvasX, button: b)
        if let denial = agentAccess.admit(transportID: transportID, agentInput: agentInput && !release) {
            if kind != 1 { agentAudit.denied(HostInputInjector.inputName(kind), denial.reason) }
            return
        }
        if agentInput && !release && (isScreenLockedNow || isSessionOffScreenNow) {
            if kind != 1 {
                agentAudit.denied(HostInputInjector.inputName(kind),
                                  "agents cannot send input while the screen is locked or off console")
            }
            return
        }
        if agentInput, kind == 2 || kind == 4 || kind == 5 || kind == 7 {
            agentAudit.log("\(agentTag) \(HostInputInjector.inputName(kind)) "
                           + "\(kind == 5 ? HostInputInjector.auditKey(code: canvasX, flags: a) : "at \(canvasX),\(canvasY)")"
                           + (kind == 2 ? " button \(b) count \(max(1, a))" : "")
                           + (kind == 4 || kind == 7 ? " by \(a),\(b)" : ""))
        }
        let scope = captureScope.snapshot()
        let scale = scope.mappingScale()
        inputInjector.inject(
            kind: kind, canvasX: canvasX, canvasY: canvasY, a: a,
            b: HostInputInjector.admittedB(kind: kind, b: b, agentInput: agentInput),
            scope: scope, mappingScale: scale,
            onFirstInject: { [weak self] firstKind in
                self?.emitStatus("remote input active (first event kind \(firstKind))")
            },
            onTextFocusPoke: { [weak self] in
                if self?.options.capabilities.contains(.textFocus) == true {
                    self?.textFocusWatch.poke()
                }
            }
        )
    }

    private func releaseHeldInput() {
        guard options.capabilities.contains(.input) else { return }
        let (keys, mouse) = inputInjector.releaseHeldInput()
        if keys > 0 || mouse {
            emitStatus("session ended with input held — released \(keys) key(s)"
                       + (mouse ? " and the mouse" : ""))
        }
    }

    // MARK: - Sub-controller factories

    private func isTextFocusPolicyAllowedOnEncodeQueue(transport: any HostSessionTransport, engine: HostEngine) -> Bool {
        guard engine.isBound(to: transport), !engine.contentPaused, !engine.mediaRevoked else { return false }
        let scope = captureScope.snapshot()
        let (locked, offScreen) = lockStateLock.withLock { (screenLock.isLocked, sessionOffScreen) }
        guard scope.captureActive, !locked, !offScreen, scope.singleWindowID == 0 else { return false }
        return agentAccess.admitShare(transportID: ObjectIdentifier(transport)) == nil
    }

    private func makeTextFocusWatch() -> TextFocusWatch {
        TextFocusWatch(
            queryGate: { [weak self] reply in
                guard let self else { reply(.inactive); return }
                self.encodeQueue.async { [weak self] in
                    guard let self,
                          let engine = self.engine,
                          let transport = self.sessionTransport,
                          engine.isBound(to: transport) else {
                        reply(.inactive)
                        return
                    }
                    guard self.isTextFocusPolicyAllowedOnEncodeQueue(transport: transport, engine: engine),
                          let (bounds, gen) = self.captureScope.displayBoundsAndGeneration() else {
                        reply(.suppressed(transport))
                        return
                    }
                    guard engine.isRunning else {
                        reply(.inactive)
                        return
                    }
                    reply(.active(transport, bounds, gen))
                }
            },
            deliver: { [weak self] transport, expectedGen, focus in
                guard let self else { return }
                self.encodeQueue.async { [weak self, weak transport] in
                    guard let self, let transport,
                          let live = HostControlDelivery.engine(current: self.engine,
                                                                sessionTransport: self.sessionTransport,
                                                                deliveredBy: transport) else { return }
                    if let expectedGen {
                        guard expectedGen == self.captureScope.generation else { return }
                    }
                    let effective: WireTextFocus
                    if focus.hasText {
                        effective = self.isTextFocusPolicyAllowedOnEncodeQueue(transport: transport, engine: live)
                            ? focus : WireTextFocus.none
                    } else {
                        effective = WireTextFocus.none
                    }
                    live.setTextFocus(effective)
                }
            }
        )
    }

    private func makeRemoteUnlock() -> HostRemoteUnlock {
        HostRemoteUnlock(
            environment: HostRemoteUnlock.Environment(
                canRemoteUnlock: { [weak self] peer in self?.canRemoteUnlock(peer: peer) ?? false },
                isAgentPeer: { [weak self] peer in
                    guard let peer else { return false }
                    return self?.resolveIsAgentPeer(peer) ?? peer.isAgent
                },
                isAgentDriving: { [weak self] tid in self?.agentAccess.isAgentDriving(for: tid) ?? false },
                admitHumanInput: { [weak self] tid in self?.agentAccess.admit(transportID: tid, agentInput: false) },
                isLiveTransport: { [weak self] tid in self?.captureScope.isLiveTransport(tid) ?? false },
                isLiveSession: { [weak self] transport in self?.isLiveSession(transport) ?? false },
                isUnlockNotificationPendingClear: { [weak self] in self?.isUnlockNotificationPendingClear ?? true },
                isSessionOffScreen: { [weak self] in self?.isSessionOffScreenNow ?? true },
                ensureAccessibility: { [weak self] in self?.ensureAccessibility() ?? false },
                onStatus: { [weak self] msg in self?.emitStatus(msg) },
                onAuditDenied: { [weak self] what, reason in self?.agentAudit.denied(what, reason) },
                onReply: { [weak self] state, transport in
                    self?.encodeQueue.async { [weak self, weak transport] in
                        guard let self else { return }
                        HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                                   deliveredBy: transport)?.sendUnlockState(state)
                    }
                },
                onTypedScheduleRecheck: { [weak self] in self?.scheduleUnlockRecheck(remaining: 30) }
            ),
            sink: options.unlockSink ?? CGEventUnlockSink()
        )
    }

    private func makeDisplayController() -> HostDisplayController {
        let queue = encodeQueue
        return HostDisplayController(
            captureScope: captureScope,
            agentAccess: agentAccess,
            agentAudit: agentAudit,
            environment: HostDisplayController.Environment(
                isRunning: { [weak self] in self?.isRunning ?? false },
                isLiveSession: { [weak self] transport in self?.isLiveSession(transport) ?? false },
                activeTransport: { [weak self] in self?.transport },
                hasNoActiveViewer: { [weak self] in
                    guard let self else { return false }
                    return self.transport == nil && !self.viewerSessionLive
                },
                isCapturing: { [weak self] in
                    guard let self, self.options.startCaptureOnConnect else { return false }
                    return self.capture.isCapturing
                },
                isScreenLocked: { [weak self] in self?.isScreenLockedNow ?? true },
                isSessionOffScreen: { [weak self] in self?.isSessionOffScreenNow ?? true },
                refreshScreenLockState: { [weak self] in self?.refreshScreenLockState() },
                restartCaptureStream: { [weak self] filter, width, height in
                    guard let self, self.options.startCaptureOnConnect else { return false }
                    return self.capture.restart(filter: filter, width: width, height: height,
                                                framesPerSecond: self.captureFPS,
                                                colorMode: self.captureColorMode)
                },
                retryCaptureNow: { [weak self] in
                    guard let self, self.options.startCaptureOnConnect else { return }
                    self.capture.retryNow()
                },
                displayMayBeBack: { [weak self] in
                    guard let self, self.options.startCaptureOnConnect else { return }
                    self.capture.displayMayBeBack()
                },
                onScopeChanged: { [weak self] in
                    self?.refreshSystemAudio()
                    self?.invalidateTextFocusForScopeChange()
                },
                runOnEncodeQueue: { block in queue.async(execute: block) },
                isLiveEngine: { [weak self] transport in
                    guard let self else { return false }
                    return HostControlDelivery.engine(current: self.engine,
                                                      sessionTransport: self.sessionTransport,
                                                      deliveredBy: transport) != nil
                },
                onCaptureRestartedOnEncodeQueue: { [weak self] width, height, inSession in
                    guard let self else { return }
                    self.pipeline.clearRetainedFrame()
                    if inSession {
                        self.reconfigureEngineInSession(width: width, height: height)
                    } else {
                        self.engine = nil
                        DispatchQueue.main.async { self.listener?.resetSession() }
                    }
                },
                setAutoScaleRecoveryOnEncodeQueue: { [weak self] recovery in
                    self?.autoScaleRecovery = recovery
                },
                updateAutoScaleRecoveryPixelsOnEncodeQueue: { [weak self] full in
                    if let self, self.autoScaleRecovery != nil {
                        self.autoScaleRecovery?.pixels = full
                    }
                },
                setHostDisplaySizeOnEncodeQueue: { [weak self] width, height in
                    self?.engine?.setHostDisplaySize(width: width, height: height)
                },
                sendDisplayListOnEncodeQueue: { [weak self] list, transport in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine,
                                               sessionTransport: self.sessionTransport,
                                               deliveredBy: transport)?.sendDisplayList(list)
                },
                sendDisplaySelectedOnEncodeQueue: { [weak self] selection, transport in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine,
                                               sessionTransport: self.sessionTransport,
                                               deliveredBy: transport)?.sendDisplaySelected(selection)
                },
                sendDisplaySnapshotOnEncodeQueue: { [weak self] snapshot, transport in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine,
                                               sessionTransport: self.sessionTransport,
                                               deliveredBy: transport)?.sendDisplaySnapshot(snapshot)
                },
                reofferGeometryFinalOnEncodeQueue: { [weak self] transport in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine,
                                               sessionTransport: self.sessionTransport,
                                               deliveredBy: transport)?.reofferHelloFinal(nowUS: MonotonicClock.nowUS)
                },
                placePointerOnEncodeQueue: { [weak self] point in
                    guard let self, self.options.capabilities.contains(.input) else { return }
                    self.inputInjector.placePointer(at: point)
                },
                disconnectViewer: { [weak self] status in
                    self?.endViewerSession(status: status)
                },
                onStatus: { [weak self] msg in self?.emitStatus(msg) },
                activeCaptureColorMode: { [weak self] in self?.captureColorMode ?? .sRGB8 },
                setCaptureColorMode: { [weak self] mode in self?.captureColorMode = mode },
                suspendCaptureStream: { [weak self] in self?.suspendCaptureForDisplayTransition() },
                isCaptureWanted: { [weak self] in self?.captureWanted ?? false },
                prewarmVideoEncoders: { [weak self] w, h in
                    guard let self, !self.captureColorMode.is10Bit else { return }
                    self.encodeQueue.async { [weak self] in
                        guard let self, let engine = self.engine,
                              engine.wantsGSC4Prewarm(width: w, height: h) else { return }
                        self.options.videoEncoders.prewarm(width: w, height: h)
                    }
                }
            )
        )
    }

    private func suspendCaptureForDisplayTransition() {
        guard options.startCaptureOnConnect else { return }
        captureScope.setCaptureSize(width: 0, height: 0)
        capture.suspend()
        encodeQueue.async { [weak self] in
            guard let self else { return }
            _ = self.slot.take()
            self.pipeline.clearForDisplayTransition()
        }
    }

    private func makeWindowController() -> HostWindowController {
        let queue = encodeQueue
        return HostWindowController(
            captureScope: captureScope,
            agentAccess: agentAccess,
            agentAudit: agentAudit,
            environment: HostWindowController.Environment(
                isRunning: { [weak self] in self?.isRunning ?? false },
                isLiveSession: { [weak self] transport in self?.isLiveSession(transport) ?? false },
                isScreenLocked: { [weak self] in self?.isScreenLockedNow ?? true },
                isSessionOffScreen: { [weak self] in self?.isSessionOffScreenNow ?? true },
                refreshScreenLockState: { [weak self] in self?.refreshScreenLockState() },
                ensureAccessibility: { [weak self] in self?.ensureAccessibility() ?? false },
                onPermissionProblem: { [weak self] in self?.onPermissionProblem() },
                onScopeChanged: { [weak self] in
                    self?.refreshSystemAudio()
                    self?.invalidateTextFocusForScopeChange()
                },
                onRefreshTextFocusGate: { [weak self] in
                    if self?.options.capabilities.contains(.textFocus) == true {
                        self?.textFocusWatch.refreshGateNow()
                    }
                },
                runOnEncodeQueue: { block in queue.async(execute: block) },
                isLiveEngine: { [weak self] transport in
                    guard let self else { return false }
                    return HostControlDelivery.engine(current: self.engine,
                                                      sessionTransport: self.sessionTransport,
                                                      deliveredBy: transport) != nil
                },
                sendWindowListOnEncodeQueue: { [weak self] list, transport in
                    guard let self else { return }
                    HostControlDelivery.engine(current: self.engine,
                                               sessionTransport: self.sessionTransport,
                                               deliveredBy: transport)?.sendWindowList(list)
                },
                currentLastFilter: { [weak self] in self?.displayController.lastFilter },
                setLastFilter: { [weak self] filter in self?.displayController.lastFilter = filter },
                invalidateVirtualDisplayRequests: { [weak self] in
                    self?.displayController.invalidateVirtualDisplayRequests()
                },
                restartCapture: { [weak self] pw, ph, scale, origin, inSession in
                    self?.displayController.restartCapture(pixelWidth: pw, pixelHeight: ph,
                                                           pointScale: scale, origin: origin,
                                                           inSession: inSession) ?? false
                },
                restoreDisplayAfterWindow: { [weak self] saved, reason in
                    self?.displayController.restoreAfterSingleWindow(savedDisplayFilter: saved, reason: reason)
                },
                onStatus: { [weak self] msg in self?.emitStatus(msg) }
            )
        )
    }

    // MARK: - Listener & session wiring (main thread + `encodeQueue`)

    private func ensureListener() {
        guard isListening, listener == nil else { return }
        do {
            let srv = try listenerFactory()
            srv.onSessionTransport = { [weak self] transport in
                DispatchQueue.main.async { self?.adopt(transport) }
            }
            srv.onReady = { [weak self, weak srv] in
                guard let self else { return }
                let resolvedPort = srv?.port ?? 0
                self.lockStateLock.withLock { self._boundControlPort = resolvedPort }
                self.refreshAdvertisedEndpoints()
                let portText = srv?.port.map { " on \($0)" } ?? ""
                self.emitStatus("listening\(portText) — capturing only while a viewer is connected")
                DispatchQueue.main.async {
                    guard self.isListening, !self.viewerSessionLive else { return }
                    self.phase = .listening
                }
            }
            srv.onFailed = { [weak self, weak srv] reason in
                DispatchQueue.main.async {
                    guard let self, let srv, self.listener === srv else { return }
                    self.listener = nil
                    self.emitStatus("\(reason) — retrying in 2 s")
                    self.retryListener()
                }
            }
            lockStateLock.withLock { _boundControlPort = srv.port ?? 0 }
            srv.start()
            listener = srv
        } catch {
            emitStatus("listen failed: \(error) — retrying in 2 s")
            retryListener()
        }
    }

    private func retryListener() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.isListening, self.listener == nil else { return }
            self.ensureListener()
        }
    }

    private func makeEngine(on transport: any HostSessionTransport, width: Int, height: Int,
                            startFrameSeq: UInt32) -> HostEngine {
        let encodeQueue = self.encodeQueue
        let encoders = options.videoEncoders
        let activeColor = captureColorMode
        let engine = HostEngine(
            width: width, height: height, transport: transport,
            videoEncoderFactory: encoders.factory(callbackQueue: encodeQueue),
            videoCodecPreference: encoders.preference,
            videoAV1FromGlassAct: encoders.av1FromGlassAct,
            colorMode: activeColor,
            startFrameSeq: startFrameSeq,
            clock: { MonotonicClock.nowUS })
        engine.hostIsBaseApple7GPU = encoders.isBaseApple7GPU
        if options.startCaptureOnConnect {
            var offered = WireCaps.colorP3 | WireCaps.color10Bit
            if hdrDisplayAvailable {
                offered |= WireCaps.colorHDR
            }
            engine.offeredColorCaps = offered
        }
        let locked = isScreenLockedNow
        let notice = effectiveHostNotice(locked: locked)
        if notice != HostNotice.none { engine.setHostNotice(notice) }
        if locked, options.capabilities.contains(.screenLockObservation),
           !lockStateLock.withLock({ screenLock.isLocked }) {
            DispatchQueue.main.async { [weak self] in self?.refreshScreenLockState() }
        }
        if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
            if let d = displayController.sharedDisplayPixelSize() {
                engine.setHostDisplaySize(width: d.width, height: d.height)
            }
        }
        let geometryFinal = options.capabilities.contains(.resize)
            ? displayController.resolveGeometryFinalForHello()
            : true
        engine.extraHelloCaps = (geometryFinal ? WireCaps.geometryFinal : 0)
            | (options.startCaptureOnConnect ? WireCaps.highRefresh : 0)
            | ((options.capabilities.contains(.singleWindow) && !locked) ? WireCaps.windowList : 0)
            | (options.capabilities.contains(.viewerLogs) ? WireCaps.logUpload | WireCaps.diagnosticsBundle : 0)
            | (options.capabilities.contains(.agentControl) ? WireCaps.agentControl : 0)
            | (options.capabilities.contains(.displayChoice) ? WireCaps.displayList : 0)
            | ((options.capabilities.contains(.resize) && VirtualDisplay.isAvailable) ? WireCaps.virtualDisplay : 0)
            | WireCaps.hostEndpoints
        if !agentAccess.isSessionAgent(for: ObjectIdentifier(transport)) {
            engine.extraHelloCaps |= advertisedAudioCapabilities()
        }
        let endpointPort = currentControlPortForEndpoints()
        if endpointPort > 0 {
            engine.setHostEndpoints(currentHostEndpoints(port: endpointPort))
        }
        engine.rateLimit = rateLimit
        if !encoders.videoEnabled {
            emitStatus("GLASSACT_TILE_ONLY: video off — lossless tiles only")
        } else {
            emitStatus("video encoders: \(encoders.summary)")
        }
        engine.onFirstVideoFrame = { [weak self] bytes, sync, encodeUS in
            guard let self else { return }
            let sinceConnect = self.viewerConnectedUS == 0 ? "-"
                : String((MonotonicClock.nowUS &- self.viewerConnectedUS) / 1000)
            self.emitStatus("first video frame: \(bytes / 1024) KB \(sync ? "keyframe" : "delta"), encode "
                            + "\(encodeUS / 1000) ms, handed \(sinceConnect) ms after connect")
        }
        engine.onVideoCodecChanged = { [weak self] codec in
            self?.emitStatus(codec.map { "video codec: \(VideoCodec.name($0))" }
                             ?? "video off — lossless tiles")
        }
        if options.capabilities.contains(.cursorMetadata) {
            cursorPosition.reset()
        }
        let tid = ObjectIdentifier(transport)
        if options.capabilities.contains(.input) {
            engine.onInput = { [weak self] kind, cx, cy, a, b in
                self?.injectInput(kind: kind, canvasX: cx, canvasY: cy, a: a, b: b, transportID: tid)
            }
            engine.onTextInput = { [weak self] text in
                guard let self else { return }
                if let denial = self.agentAccess.admit(transportID: tid, agentInput: true) {
                    self.agentAudit.denied("typing", denial.reason)
                    return
                }
                if self.isScreenLockedNow || self.isSessionOffScreenNow {
                    self.agentAudit.denied("typing", "agents cannot type while the screen is locked or off console")
                    return
                }
                self.agentAudit.log("\(self.agentTag) typed \(text.count) characters")
                self.inputInjector.injectText(text)
            }
        }
        if options.capabilities.contains(.clipboard) {
            engine.onClipboard = { [weak self, weak transport] format, data in
                guard let self else { return }
                let agent = self.agentAccess.isAgentDriving(for: tid)
                if let denial = self.agentAccess.admit(transportID: tid, agentInput: agent) {
                    self.agentAudit.denied("clipboard", denial.reason)
                    return
                }
                if agent { self.agentAudit.log("\(self.agentTag) set the clipboard (\(data.count) bytes)") }
                DispatchQueue.main.async { [weak self, weak transport] in
                    guard let self, let transport, self.isLiveSession(transport),
                          self.agentAccess.admitShare(transportID: tid) == nil else { return }
                    self.clipboardBridge.applyInbound(format: format, data: data)
                }
            }
        }
        if options.capabilities.contains(.agentControl) {
            engine.onAgentState = { [weak self, weak engine, weak transport] active, rawLabel in
                guard let self else { return }
                let label = String(String.UnicodeScalarView(rawLabel.unicodeScalars.filter {
                    !CharacterSet.controlCharacters.contains($0)
                }))
                let state = self.agentAccess.agentState(transportID: tid, active: active, label: label)
                guard state.accepted else { return }
                if let peer = transport?.peerCertificate, self.resolveIsAgentPeer(peer) {
                    self.onAgentLabel?(peer, label)
                }
                if state.changed {
                    self.agentAudit.log(active ? "\(self.agentTag) started driving (\(self.currentPeerSummary))"
                                               : "agent \(label) stopped driving")
                    self.emitStatus(active ? "an agent (\(label)) is driving this Mac" : "the agent stopped driving")
                }
                let scope = self.agentAccess.scope(transportID: tid)
                engine?.sendAgentScope(control: scope.control, reason: scope.reason)
                if self.options.capabilities.contains(.textFocus) { self.textFocusWatch.refreshGateNow() }
                if self.agentAccess.isAgentDriving(for: tid) {
                    DispatchQueue.main.async { [weak self] in
                        self?.cancelPendingUnlock(replyState: UnlockState.failed)
                    }
                }
            }
        }
        engine.onViewerBye = { [weak self] reason in
            guard let self else { return }
            self.viewerByeSlot.record(transportID: tid, reason: reason)
            self.emitStatus("viewer leaving — \(ViewerBye.describe(reason))")
        }
        engine.onViewerInfo = { [weak self, weak transport] name in
            guard let self, self.agentAccess.matches(transportID: tid),
                  let peer = transport?.peerCertificate else { return }
            self.onViewerDeviceName?(peer, name)
        }
        if options.capabilities.contains(.uiTree) {
            engine.onUITreeRequest = { [weak self, weak engine, weak transport] requestID, windowID, maxNodes in
                self?.handleUITreeRequest(requestID: requestID, windowID: windowID, maxNodes: maxNodes,
                                          tid: tid, engine: engine, transport: transport)
            }
        }
        if options.startCaptureOnConnect {
            engine.onColorModeRequested = { [weak self, weak transport] colorMode in
                guard let self, let transport else { return }
                self.displayController.handleColorModeRequestFromEngine(colorMode, transport: transport)
            }
        }
        if options.capabilities.contains(.resize) {
            engine.onResizeRequested = { [weak self, weak engine, weak transport] requested, w, h, scale in
                guard let self, let engine, let transport else { return }
                self.displayController.handleResizeRequestFromEngine(
                    mode: requested, widthPoints: w, heightPoints: h, scale: scale, transport: transport,
                    highRefresh: engine.highRefreshNegotiated,
                    colorMode: engine.negotiatedColorMode)
            }
            engine.onScalePressureConstrained = { [weak self, weak engine, weak transport] in
                let why = engine?.scaleReason ?? ""
                DispatchQueue.main.async { [weak self, weak transport] in
                    guard let self, self.isLiveSession(transport) else { return }
                    self.displayController.handleScalePressureConstrained(why: why)
                }
            }
            engine.onLinkRoomForFullResolution = { [weak self, weak engine, weak transport] in
                let why = engine?.scaleReason ?? ""
                DispatchQueue.main.async { [weak self, weak transport] in
                    guard let self, self.isLiveSession(transport) else { return }
                    self.displayController.handleScaleRecovery(why: why)
                }
            }
            if let recovery = autoScaleRecovery {
                engine.armScaleRecovery(fullPixels: recovery.pixels, holdUS: recovery.holdUS)
            }
        }
        engine.onPausedChanged = { [weak self, weak engine, weak transport] paused in
            guard let self, let engine else { return }
            self.applyCaptureSettings(engine, transport: transport)
            if self.options.capabilities.contains(.textFocus) { self.textFocusWatch.refreshGateNow() }
            self.emitStatus(paused ? "viewer occluded — content paused (keep-alives only)"
                                   : "viewer visible — capture at full rate")
        }
        engine.onAudioConfig = { [weak self, weak transport] config in
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, self.isLiveSession(transport) else { return }
                self.activeAudioConfig = config
                if self.preferredAudioConfig == nil {
                    self.audioCapture?.applyConfig(config)
                }
            }
        }
        engine.onAudioFeedback = { [weak self] feedback in
            self?.audioCapture?.applyFeedback(feedback)
        }
        if options.capabilities.contains(.singleWindow) {
            engine.onWindowSelect = { [weak self, weak transport] windowID in
                guard let self, let transport else { return }
                self.windowController.handleWindowSelectFromEngine(windowID, transport: transport)
            }
            engine.onWindowControl = { [weak self, weak transport] action, width, height in
                guard let self, let transport else { return }
                self.windowController.handleWindowControlFromEngine(
                    action: action, width: width, height: height, transport: transport)
            }
        }
        if options.capabilities.contains(.displayChoice) {
            engine.onDisplaySelect = { [weak self, weak transport] displayID, place, x, y in
                guard let self, let transport else { return }
                self.displayController.handleDisplaySelectFromEngine(
                    displayID: displayID, placePointer: place, x: x, y: y, transport: transport)
            }
            engine.onDisplaySnapshotRequest = { [weak self, weak transport] maxSide in
                guard let self, let transport else { return }
                self.displayController.handleDisplaySnapshotRequestFromEngine(maxSide: maxSide, transport: transport)
            }
        }
        if options.capabilities.contains(.remoteUnlock) {
            engine.unlockAvailable = canRemoteUnlock(peer: transport.peerCertificate)
            engine.onUnlockType = { [weak self, weak engine, weak transport] password in
                guard let self else { password.wipe(); return }
                self.remoteUnlock.handleRequest(password, from: transport) { state in
                    engine?.sendUnlockState(state)
                }
            }
        }
        if options.capabilities.contains(.viewerLogs) {
            engine.onViewerLog = { [weak self] name, offset, total, data in
                guard let self, self.agentAccess.matches(transportID: tid) else { return }
                self.noteDiagnosticsCollectChunkActivityOnEncodeQueue()
                self.logInbox.receive(name: name, offset: Int(offset), total: Int(total), data: data) { [weak self] text in
                    self?.emitStatus(text)
                }
            }
            engine.onDiagnosticsBundle = { [weak self, weak engine] requestID, files in
                guard let self, self.agentAccess.matches(transportID: tid) else { return }
                self.handleInboundDiagnosticsBundleOnEncodeQueue(requestID: requestID, files: files, engine: engine)
            }
        }
        engine.onVideoRecovery = { [weak self] r in
            let what = switch r.action {
            case .restart: "restarted at the rate the link has proven"
            case .compactSync: "restarted small for a thin link"
            case .tiles: "falling back to tiles"
            }
            let line = "video stalled — \(what) (\(VideoCodec.name(r.codec)), \(r.elapsedUS / 1_000) ms, "
                + "\(r.offeredBytes / 1_000) KB offered, \(r.inFlightBytes / 1_000) KB unacked, "
                + "\(r.backlogBytes / 1_000) KB unsent, rtt \(r.rttUS / 1_000)/\(r.minRTTUS / 1_000) ms, "
                + "drained \(r.drainedRate / 1_000) KB/s, proven \(r.provenRate / 1_000) KB/s)"
            DispatchQueue.main.async { self?.emitStatus(line) }
        }
        engine.onVideoEncoderStalled = { [weak self] codec, continues in
            let name = VideoCodec.name(codec)
            DispatchQueue.main.async {
                self?.emitStatus(continues
                    ? "\(name) encoder stopped answering — other video codecs for the rest of this session"
                    : "\(name) encoder stopped answering — lossless tiles for the rest of this session")
            }
        }
        engine.onFailed = { [weak self, weak transport] reason in
            self?.emitStatus("session failed — \(reason)")
            transport?.cancel()
        }
        return engine
    }

    private func handleUITreeRequest(
        requestID: UInt32,
        windowID: UInt32,
        maxNodes: Int,
        tid: ObjectIdentifier,
        engine: HostEngine?,
        transport: (any HostSessionTransport)?
    ) {
        if isScreenLockedNow || isSessionOffScreenNow {
            agentAudit.denied("UI tree", "the screen is locked or off console")
            engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
            DispatchQueue.main.async { [weak self] in self?.refreshScreenLockState() }
            return
        }
        if let denial = agentAccess.admitRead(transportID: tid) {
            agentAudit.denied("UI tree", denial.reason)
            engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
            return
        }
        guard let snapshot = captureScope.uiTreeScopeSnapshot() else {
            agentAudit.denied("UI tree", "capture target is unavailable")
            engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
            return
        }
        let scope = snapshot.scope
        let scopeGen = snapshot.generation
        guard scope.resolve(requestedWindowID: windowID) != .refused else {
            agentAudit.denied("UI tree", "window \(windowID) is outside the shared capture scope")
            engine?.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
            return
        }
        let pinned = options.capabilities.contains(.singleWindow) ? windowController.pinnedAXWindow : nil
        guard !uiTreeBusy else {
            agentAudit.denied("UI tree", "another read is still running")
            return
        }
        uiTreeBusy = true
        agentAudit.log("\(agentTag) read the UI tree\(windowID == 0 ? "" : " of window \(windowID)")")
        let geo = captureScope.snapshot()
        let scale = geo.mappingScale(), origin = geo.contentOrigin
        let engineQueue = encodeQueue
        DispatchQueue.global(qos: .userInitiated).async { [weak self, weak transport] in
            let answer = UITreeBuilder.build(windowID: windowID, scope: scope,
                                             pinnedWindow: pinned, maxNodes: maxNodes) { rect in
                CGRect(x: (rect.minX - origin.x) * scale, y: (rect.minY - origin.y) * scale,
                       width: rect.width * scale, height: rect.height * scale)
            }
            engineQueue.async { [weak self, weak transport] in
                guard let self else { return }
                self.uiTreeBusy = false
                guard let live = HostControlDelivery.engine(current: self.engine,
                                                            sessionTransport: self.sessionTransport,
                                                            deliveredBy: transport) else { return }
                if self.isScreenLockedNow || self.isSessionOffScreenNow {
                    self.agentAudit.denied("UI tree", "the screen locked or went off console while reading")
                    live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                    DispatchQueue.main.async { self.refreshScreenLockState() }
                    return
                }
                if let denial = self.agentAccess.admitRead(transportID: tid) {
                    self.agentAudit.denied("UI tree", denial.reason)
                    live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                    return
                }
                guard let current = self.captureScope.uiTreeScopeSnapshot(),
                      current.scope == scope,
                      current.generation == scopeGen else {
                    self.agentAudit.denied("UI tree", "capture scope changed while reading")
                    live.sendUITree(requestID: requestID, status: UITreeStatus.refused, json: [])
                    return
                }
                live.sendUITree(requestID: requestID, status: answer.status, json: answer.json)
            }
        }
    }

    private func reconfigureEngineInSession(width: Int, height: Int) {
        guard let transport = sessionTransport else { return }
        engineAwaitsFrame = nil
        engineStartPending = false
        let seed = engine?.currentFrameSeq ?? 1
        if audioCapture != nil {
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, self.isLiveSession(transport) else { return }
                self.setAudioCodecs(0)
            }
        }
        let newEngine = makeEngine(on: transport, width: width, height: height, startFrameSeq: seed)
        if let oldEngine = engine {
            newEngine.continueSession(from: oldEngine)
            oldEngine.revokeMedia()
        }
        engine = newEngine
        captureScope.setCaptureSize(width: width, height: height)
        newEngine.start(nowUS: MonotonicClock.nowUS)
        emitStatus("in-session geometry → \(width)×\(height) (seq \(seed))")
    }

    private func adopt(_ transport: any HostSessionTransport) {
        guard isListening else {
            transport.cancel()
            return
        }
        pendingEncoderIdleRelease?.cancel()
        pendingEncoderIdleRelease = nil
        endSession()
        if options.capabilities.contains(.screenLockObservation) { refreshScreenLockState() }
        let adoptedTID = ObjectIdentifier(transport)
        self.transport = transport
        captureScope.setLiveTransportID(adoptedTID)
        startSessionPathMonitor()
        endedHere = false
        pendingCaptureStop?.cancel()
        pendingCaptureStop = nil
        if options.startCaptureOnConnect {
            hdrDisplayAvailable = HostDisplayController.anyDisplaySupportsHDR
        }
        if !isRunning && options.startCaptureOnConnect { beginCapture() }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.sessionTransport = transport
            self.viewerByeSlot.clear()
            if self.pipeline.frameWidth > 0 {
                self.engine = self.makeEngine(on: transport, width: self.pipeline.frameWidth,
                                              height: self.pipeline.frameHeight, startFrameSeq: 1)
            } else {
                self.engineAwaitsFrame = transport
                self.engineStartPending = false
                self.engineAwaitedSinceUS = MonotonicClock.nowUS
            }
        }
        if options.capabilities.contains(.clipboard) {
            clipboardBridge.start(
                canSend: { [weak self] in
                    guard let self else { return false }
                    return !self.isScreenLockedNow && !self.isSessionOffScreenNow
                },
                send: { [weak self, weak transport] fmt, data in
                    guard let self else { return }
                    guard !self.isScreenLockedNow, !self.isSessionOffScreenNow,
                          self.agentAccess.admitShare(transportID: adoptedTID) == nil else { return }
                    self.encodeQueue.async { [weak self, weak transport] in
                        guard let self,
                              let live = HostControlDelivery.engine(current: self.engine,
                                                                    sessionTransport: self.sessionTransport,
                                                                    deliveredBy: transport),
                              !self.isScreenLockedNow,
                              !self.isSessionOffScreenNow,
                              self.agentAccess.admitShare(transportID: adoptedTID) == nil else { return }
                        live.sendClipboard(format: fmt, data: data)
                    }
                }
            )
        }
        transport.onControl = { [weak self, weak transport] data in
            guard let self else { return }
            let arrivedUS = MonotonicClock.nowUS
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self else { return }
                if let engine = HostControlDelivery.engine(current: self.engine,
                                                           sessionTransport: self.sessionTransport,
                                                           deliveredBy: transport) {
                    let wasRunning = engine.state == .running
                    engine.handleControl(data, nowUS: arrivedUS)
                    if !wasRunning && engine.state == .running {
                        self.noteHandshakeCompleteOnEncodeQueue(transport: transport)
                    }
                } else if let transport,
                          self.sessionTransport === transport,
                          self.engineAwaitsFrame === transport,
                          self.pendingPreEngineControls.count < Self.maxPendingPreEngineControls,
                          self.pendingPreEngineControlBytes + data.count <= Self.maxPendingPreEngineControlBytes {
                    self.pendingPreEngineControls.append(.raw(data, arrivedUS))
                    self.pendingPreEngineControlBytes += data.count
                }
            }
        }
        transport.onValidatedControl = { [weak self, weak transport] message in
            guard let self else { return }
            let arrivedUS = MonotonicClock.nowUS
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self else { return }
                if let engine = HostControlDelivery.engine(current: self.engine,
                                                           sessionTransport: self.sessionTransport,
                                                           deliveredBy: transport) {
                    let wasRunning = engine.state == .running
                    engine.handleControlMessage(message, nowUS: arrivedUS)
                    if !wasRunning && engine.state == .running {
                        self.noteHandshakeCompleteOnEncodeQueue(transport: transport)
                    }
                } else if let transport,
                          self.sessionTransport === transport,
                          self.engineAwaitsFrame === transport,
                          self.pendingPreEngineControls.count < Self.maxPendingPreEngineControls {
                    self.pendingPreEngineControls.append(.validated(message, arrivedUS))
                }
            }
        }
        transport.onControlMalformed = { [weak self, weak transport] in
            guard let self else { return }
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine,
                                           sessionTransport: self.sessionTransport,
                                           deliveredBy: transport)?.handleControlStreamMalformed()
            }
        }
        transport.onVideoReset = { [weak self, weak transport] in
            guard let self else { return }
            self.encodeQueue.async { [weak self, weak transport] in
                guard let self else { return }
                HostControlDelivery.engine(current: self.engine, sessionTransport: self.sessionTransport,
                                           deliveredBy: transport)?.videoChannelReset()
            }
        }
        transport.onState = { [weak self, weak transport] state in
            switch state {
            case .failed, .cancelled:
                self?.captureScope.clearLiveTransportID(ifMatching: adoptedTID)
            case .connecting, .ready:
                break
            }
            DispatchQueue.main.async {
                guard let self, let transport, self.transport === transport else { return }
                self.transportStateChanged(state)
            }
        }
        transport.start()

        let timer = DispatchSource.makeTimerSource(queue: encodeQueue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(10))
        var watchdog = HostSessionWatchdog()
        let deadlineUS = options.firstFrameDeadlineUS
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            guard let engine = self.engine else {
                if self.engineAwaitsFrame != nil,
                   MonotonicClock.nowUS &- self.engineAwaitedSinceUS > deadlineUS {
                    self.engineAwaitsFrame = nil
                    self.engineStartPending = false
                    self.resetSessionFromTimer("no frame from capture in \(deadlineUS / 1_000_000) s — session reset")
                }
                return
            }
            let now = MonotonicClock.nowUS
            engine.tick(nowUS: now)
            self.pipeline.drainPendingWhileStatic(engine: engine, nowUS: now)
            self.publishCursorState(engine)
            if case let .reset(reason) = watchdog.check(engine, nowUS: now) {
                self.resetSessionFromTimer("\(reason) — session reset")
            }
        }
        timer.resume()
        tickTimer = timer
    }

    private func noteHandshakeCompleteOnEncodeQueue(transport: (any HostSessionTransport)?) {
        guard let engine else { return }
        let fps = engine.captureFramesPerSecond
        applyCaptureSettings(engine, transport: transport)
        emitStatus("handshake complete — streaming to viewer (\(engine.colorMode), capture up to \(fps) fps)")
        if options.capabilities.contains(.textFocus) { textFocusWatch.refreshGateNow() }
        if let transport, options.capabilities.contains(.displayChoice) {
            displayController.flushPendingDisplaySwitchOnHandshakeComplete(for: transport)
        }
        if let transport, options.capabilities.contains(.agentControl) {
            let tid = ObjectIdentifier(transport)
            let scope = agentAccess.scope(transportID: tid)
            if agentAccess.isSessionAgent(for: tid) || agentAccess.isAgentDriving(for: tid) || !scope.control {
                engine.sendAgentScope(control: scope.control, reason: scope.reason)
            }
        }
        _ = pipeline.drainRetainedImmediatelyIfReady(engine: engine, nowUS: MonotonicClock.nowUS)
    }

    private func resetSessionFromTimer(_ status: String) {
        engine = nil
        DispatchQueue.main.async { [weak self] in
            self?.listener?.resetSession()
            self?.emitStatus(status)
        }
    }

    private func transportStateChanged(_ state: TransportState) {
        switch state {
        case .ready:
            if options.capabilities.contains(.screenLockObservation) { refreshScreenLockState() }
            guard let activeTransport = transport else { return }
            let activeTID = ObjectIdentifier(activeTransport)
            if disconnectingTransportID == activeTID {
                activeTransport.revokeMedia()
                activeTransport.cancel()
                return
            }
            let peer = activeTransport.peerCertificate
            let admission: SessionAdmission
            if let admitReadyPeer {
                guard let resolved = admitReadyPeer(peer) else {
                    emitStatus("viewer approval revoked before session became ready — disconnecting")
                    disconnectingTransportID = activeTID
                    activeTransport.revokeMedia()
                    activeTransport.cancel()
                    return
                }
                admission = resolved
            } else {
                admission = SessionAdmission(
                    viewOnly: false,
                    isAgent: peer?.isAgent == true,
                    allowRemoteUnlock: false,
                    peerSummary: peer.map { "viewer key \(QUICIdentity.abbreviatedKeyString($0.fingerprint))" } ?? "viewer"
                )
            }
            // A viewer that reconnects finds the screen it unlocked itself, so a lock already
            // owed stays owed. An agent can't unlock and never owes one, but it doesn't
            // cancel a person's either.
            if !admission.isAgent, isScreenLockedNow { lockedWhenViewerArrived = true }
            if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
                displayController.cancelPendingRestore()
            }
            pendingLock?.cancel()
            pendingLock = nil
            viewerSessionLive = true
            disconnectingTransportID = nil
            disconnectingMeta = nil
            currentPeerSummary = admission.peerSummary
            if options.capabilities.contains(.displayAwake) { displayAwake.setHeld(true) }
            let effectivePeer = peer ?? QUICTransport.PeerCertificate(fingerprint: "anonymous", commonName: "viewer")
            agentAccess.beginSession(transportID: activeTID, peer: effectivePeer,
                                     viewOnly: admission.viewOnly, isAgent: admission.isAgent)
            recordLockDebt()
            var awaitingRebuiltCapture = false
            if options.capabilities.contains(.singleWindow),
               windowController.singleWindowID == 0,
               let display = windowController.takeSavedDisplayFilter() {
                awaitingRebuiltCapture = displayController.prepareFullDisplayOnSessionReady(
                    savedDisplayFilter: display, for: activeTransport)
            } else if (options.capabilities.contains(.resize)
                       || options.capabilities.contains(.displayChoice)
                       || options.capabilities.contains(.singleWindow)),
                      displayController.prepareNativeDisplayOnSessionReadyIfNeeded() {
                awaitingRebuiltCapture = true
            }
            if isRunning && !awaitingRebuiltCapture && options.startCaptureOnConnect { capture.retryNow() }
            let connectedUS = MonotonicClock.nowUS
            let allowUnlock = options.capabilities.contains(.remoteUnlock) && admission.allowRemoteUnlock
            let shouldAwaitRebuiltCapture = awaitingRebuiltCapture
            encodeQueue.async { [weak self, weak activeTransport] in
                guard let self, let activeTransport, self.sessionTransport === activeTransport else { return }
                self.viewerConnectedUS = connectedUS
                if shouldAwaitRebuiltCapture {
                    self.clearPendingPreEngineControls()
                    self.pipeline.clearRetainedFrame()
                    self.pipeline.resetForCaptureStop()
                    self.pipeline.acceptsFrames = true
                    self.engine = nil
                    self.engineAwaitsFrame = activeTransport
                    self.engineStartPending = true
                    self.engineAwaitedSinceUS = MonotonicClock.nowUS
                } else if let engine = HostControlDelivery.engine(current: self.engine,
                                                                  sessionTransport: self.sessionTransport,
                                                                  deliveredBy: activeTransport) {
                    let locked = self.isScreenLockedNow
                    engine.setHostNotice(self.effectiveHostNotice(locked: locked))
                    engine.unlockAvailable = allowUnlock
                    // An engine can predate admission of the peer.
                    if admission.isAgent {
                        engine.extraHelloCaps &= ~(WireCaps.systemAudio | WireCaps.audioCodecs)
                    }
                    if self.options.capabilities.contains(.singleWindow) {
                        if locked {
                            engine.extraHelloCaps &= ~WireCaps.windowList
                        } else {
                            engine.extraHelloCaps |= WireCaps.windowList
                        }
                    }
                    engine.start(nowUS: MonotonicClock.nowUS)
                    self.drainPendingPreEngineControls(onto: engine, transport: activeTransport)
                } else if self.engineAwaitsFrame === activeTransport {
                    self.engineStartPending = true
                }
            }
            viewerConnectedAt = Date()
            phase = .viewerConnected
            if let peer {
                onPeerConnected?(peer, activeTransport.remoteAddress, admission.isAgent)
            }
            if admission.isAgent { agentAudit.log("agent connected (\(admission.peerSummary))") }
            emitStatus(admission.isAgent ? "agent connected" : "viewer connected")
            if options.capabilities.contains(.textFocus) { textFocusWatch.sessionStarted() }
        case .failed, .cancelled:
            let closingTransport = transport
            let closingID = closingTransport.map(ObjectIdentifier.init)
            let reason = closingTransport?.lastFailReason ?? ""
            let closedCleanly = closingTransport?.peerClosedCleanly ?? false
            let hadSession = viewerSessionLive
            let here = endedHere
            endedHere = false
            viewerSessionLive = false
            disconnectingTransportID = nil
            let meta = (disconnectingMeta?.id == closingID) ? disconnectingMeta : nil
            disconnectingMeta = nil
            viewerConnectedAt = nil
            let wasAgentActive = meta?.agentActive ?? agentAccess.snapshot.agentActive
            if wasAgentActive { agentAudit.log("\(meta?.agentTag ?? agentTag) disconnected") }
            let agentLeft = meta?.isSessionAgent
                ?? closingID.map { agentAccess.isSessionAgent(for: $0) }
                ?? agentAccess.sessionIsAgent
            agentAccess.endSession(transportID: closingID)
            if isListening { phase = .listening }
            if options.capabilities.contains(.displayAwake) { displayAwake.setHeld(false) }
            endSession(forDisconnect: true)
            listener?.resetSession()
            emitStatus("viewer disconnected" + (reason.isEmpty ? "" : " — \(reason)"))
            encodeQueue.async { [weak self] in
                let bye = self?.viewerByeSlot.consume(for: closingID)
                DispatchQueue.main.async {
                    guard let self, !self.viewerSessionLive else { return }
                    let onPurpose = here || ViewerBye.leftOnPurpose(bye: bye, closedCleanly: closedCleanly)
                    if self.isRunning && (self.options.capabilities.contains(.resize)
                                          || self.options.capabilities.contains(.singleWindow)) {
                        self.displayController.scheduleRestore(
                            clean: onPurpose,
                            windowState: self.options.capabilities.contains(.singleWindow)
                                ? self.windowController.restoreState : .init(),
                            onPerformWindowRestore: { [weak self] in
                                self?.windowController.completeDisconnectRestore()
                            }
                        )
                    }
                    if !onPurpose || self.captureWanted {
                        self.resetWarmCaptureColorToSRGBIfNeeded()
                    }
                    if self.isListening && hadSession && ((!here && !agentLeft) || self.lockedWhenViewerArrived) {
                        self.scheduleLockAfterDisconnect(clean: onPurpose)
                    }
                    if self.isRunning { self.scheduleCaptureStop(clean: onPurpose) }
                }
            }
        case .connecting:
            break
        }
    }

    private func resetWarmCaptureColorToSRGBIfNeeded() {
        guard captureColorMode != .sRGB8 else { return }
        let was10Bit = captureColorMode.is10Bit
        captureColorMode = .sRGB8
        if was10Bit {
            encodeQueue.async { [weak self] in self?.pipeline.clearRetainedFrame() }
        }
        guard isRunning, options.startCaptureOnConnect,
              !displayController.needsNativeCaptureOnNextViewer,
              let filter = displayController.lastFilter else { return }
        let scope = captureScope.snapshot()
        guard scope.captureWidth > 0 && scope.captureHeight > 0 else { return }
        capture.restart(filter: filter, width: scope.captureWidth, height: scope.captureHeight,
                        framesPerSecond: captureFPS, colorMode: .sRGB8)
    }

    private func endSession(forDisconnect: Bool = false) {
        surroundFallbackToStereoForSession = false
        setAudioCodecs(0)
        // Capture can stay warm between viewers. Don't leak 120 Hz or
        // the old viewer's pause into the next connection.
        if captureFPS != 60 {
            captureFPS = 60
            capture.setFrameRate(60)
        }
        if !forDisconnect {
            resetWarmCaptureColorToSRGBIfNeeded()
        }
        cancelPendingUnlock()
        if options.capabilities.contains(.textFocus) { textFocusWatch.sessionEnded() }
        if options.capabilities.contains(.resize) || options.capabilities.contains(.displayChoice) {
            displayController.endSession()
        }
        disconnectingTransportID = nil
        disconnectingMeta = nil
        stopSessionPathMonitor()
        tickTimer?.cancel()
        tickTimer = nil
        if options.capabilities.contains(.clipboard) { clipboardBridge.stop() }
        if options.capabilities.contains(.cursorMetadata) {
            cursorImageTracker.stop {
                if self.options.startCaptureOnConnect { self.capture.setShowsCursor(true) }
            }
        }
        if options.capabilities.contains(.viewerLogs) { logInbox.endSession() }
        let ending = transport
        if let ending {
            agentAccess.endSession(transportID: ObjectIdentifier(ending))
        }
        transport = nil
        captureScope.setLiveTransportID(nil)
        ending?.cancel()
        encodeQueue.async { [weak self] in
            self?.finalizePendingDiagnosticsCollectOnDisconnect()
            self?.releaseHeldInput()
            self?.engine?.revokeMedia()
            self?.engine = nil
            self?.sessionTransport = nil
            self?.engineAwaitsFrame = nil
            self?.clearPendingPreEngineControls()
            self?.engineStartPending = false
        }
        if forDisconnect {
            scheduleEncoderIdleRelease()
        }
    }

    // MARK: - Live Host Endpoint Discovery (`HOST_ENDPOINTS`, `0x25`, §3.5 / §6)

    private func currentControlPortForEndpoints() -> UInt16 {
        lockStateLock.withLock { _boundControlPort }
    }

    private func currentHostEndpoints(port: UInt16) -> [WireHostEndpoint] {
        if let provider = hostEndpointsProvider {
            return provider(port)
        }
        return NetworkEndpoints.discoverHostEndpoints(
            port: port,
            localBonjourHost: HostSystemInfo.localAddress
        )
    }

    /// Recomputes dialable LAN and Tailscale endpoints and pushes `HOST_ENDPOINTS` (`0x25`)
    /// to the active Viewer if the list changed (`INV-10`: no traffic when unchanged).
    public func refreshAdvertisedEndpoints() {
        let port = currentControlPortForEndpoints()
        guard port > 0 else { return }
        let endpoints = currentHostEndpoints(port: port)
        encodeQueue.async { [weak self] in
            self?.engine?.setHostEndpoints(endpoints)
        }
    }

    private func startSessionPathMonitor() {
        stopSessionPathMonitor()
        let monitor = NWPathMonitor()
        monitor.pathUpdateHandler = { [weak self] _ in
            self?.refreshAdvertisedEndpoints()
        }
        sessionPathMonitor = monitor
        monitor.start(queue: pathMonitorQueue)
    }

    private func stopSessionPathMonitor() {
        sessionPathMonitor?.cancel()
        sessionPathMonitor = nil
    }

    // MARK: - Unified Host-Assembled Diagnostics Bundles (§13)

    /// Assembles a unified `.zip` diagnostics bundle in `diagnosticsDirectory` combining Host
    /// telemetry, rolling logs, and MetricKit crash reports with the connected Viewer's live
    /// snapshot, logs, and crash reports (or exports an immediate Host-side bundle when offline
    /// or connected to an older Viewer without `WireCaps.diagnosticsBundle`).
    public func saveDiagnosticsBundle(
        metadata: HostDiagnosticsMetadata? = nil,
        collectTimeoutSeconds: Double = 10.0,
        maxCollectSeconds: Double = 45.0,
        completion: @escaping @Sendable (Result<DiagnosticsBundleStore.SavedBundle, any Error>) -> Void
    ) {
        let executeOnMain: @Sendable () -> Void = { [weak self] in
            guard let self else { return }
            let resolvedMetadata = metadata ?? self.hostDiagnosticsMetadataProvider?() ?? .current()
            let mainState = self.captureMainDiagnosticsState()
            self.encodeQueue.async { [weak self] in
                self?.beginHostDiagnosticsBundleOnEncodeQueue(
                    metadata: resolvedMetadata,
                    mainState: mainState,
                    collectTimeoutS: collectTimeoutSeconds,
                    maxCollectS: maxCollectSeconds,
                    completion: completion
                )
            }
        }
        if Thread.isMainThread {
            executeOnMain()
        } else {
            DispatchQueue.main.async(execute: executeOnMain)
        }
    }

    private func captureMainDiagnosticsState() -> MainDiagnosticsCapture {
        let phaseName: String = switch phase {
        case .starting: "starting"
        case .needsScreenRecording: "needsScreenRecording"
        case .listening: "listening"
        case .viewerConnected: "viewerConnected"
        case .stopped: "stopped"
        }
        let rateDesc: String = switch rateLimit {
        case .auto: "auto"
        case let .capped(bps): "\(bps) B/s"
        }
        return MainDiagnosticsCapture(
            phase: phaseName,
            isRunning: isRunning,
            isListening: isListening,
            isRecording: isRecording,
            hasViewer: hasViewer,
            peerSummary: hasViewer ? currentPeerSummary : nil,
            sharesSystemAudio: sharesSystemAudio,
            lockOnDisconnect: lockOnDisconnect,
            rateLimit: rateDesc,
            captureFPS: captureFPS,
            singleWindowMode: options.capabilities.contains(.singleWindow) && windowController.singleWindowID != 0
        )
    }

    /// `encodeQueue`.
    private func beginHostDiagnosticsBundleOnEncodeQueue(
        metadata: HostDiagnosticsMetadata,
        mainState: MainDiagnosticsCapture,
        collectTimeoutS: Double,
        maxCollectS: Double,
        completion: @escaping @Sendable (Result<DiagnosticsBundleStore.SavedBundle, any Error>) -> Void
    ) {
        guard !diagnosticsAssemblyBusy, pendingDiagnosticsCollect == nil else {
            DispatchQueue.main.async { completion(.failure(DiagnosticsBundleError.busy)) }
            return
        }
        if options.capabilities.contains(.viewerLogs),
           let live = engine, live.isRunning, live.diagnosticsBundleNegotiated {
            let reqID = allocateDiagnosticsRequestID()
            if live.sendDiagnosticsCollect(requestID: reqID) {
                let work = makeDiagnosticsCollectTimeoutWork(requestID: reqID)
                pendingDiagnosticsCollect = PendingDiagnosticsCollect(
                    requestID: reqID,
                    metadata: metadata,
                    mainState: mainState,
                    startedAtUS: MonotonicClock.nowUS,
                    inactivityTimeoutS: max(0.05, collectTimeoutS),
                    maxDurationS: max(collectTimeoutS, maxCollectS),
                    timeoutWork: work,
                    completion: completion
                )
                encodeQueue.asyncAfter(deadline: .now() + max(0.05, collectTimeoutS), execute: work)
                return
            }
        }

        diagnosticsAssemblyBusy = true
        let hostSnap = captureHostSnapshotOnEncodeQueue(mainState: mainState)
        let viewerNegotiated = engine?.diagnosticsBundleNegotiated ?? false
        let trigger = mainState.hasViewer ? "host" : "host-offline"
        writeDiagnosticsBundleOnUtilityQueue(
            trigger: trigger,
            metadata: metadata,
            hostSnapshot: hostSnap,
            viewerBundleNegotiated: viewerNegotiated,
            explicitViewerFileNames: nil,
            replyRequestID: nil,
            replyEngine: nil,
            completion: completion
        )
    }

    /// `encodeQueue`: refreshes the one-shot inactivity timer while `VIEWER_LOG` chunks arrive,
    /// bounded by `maxDurationS` (`0` idle timers when inactive — `INV-10`).
    private func noteDiagnosticsCollectChunkActivityOnEncodeQueue() {
        guard var pending = pendingDiagnosticsCollect else { return }
        let elapsedS = Double(MonotonicClock.nowUS &- pending.startedAtUS) / 1_000_000.0
        let remainingMaxS = pending.maxDurationS - elapsedS
        guard remainingMaxS > 0.05 else { return }
        pending.timeoutWork.cancel()
        let nextDelay = min(pending.inactivityTimeoutS, remainingMaxS)
        let work = makeDiagnosticsCollectTimeoutWork(requestID: pending.requestID)
        pending.timeoutWork = work
        pendingDiagnosticsCollect = pending
        encodeQueue.asyncAfter(deadline: .now() + nextDelay, execute: work)
    }

    private func makeDiagnosticsCollectTimeoutWork(requestID: UInt32) -> DispatchWorkItem {
        DispatchWorkItem { [weak self] in
            guard let self, let pending = self.pendingDiagnosticsCollect, pending.requestID == requestID else { return }
            self.pendingDiagnosticsCollect = nil
            self.diagnosticsAssemblyBusy = true
            let hostSnap = self.captureHostSnapshotOnEncodeQueue(mainState: pending.mainState)
            self.writeDiagnosticsBundleOnUtilityQueue(
                trigger: "host-timeout",
                metadata: pending.metadata,
                hostSnapshot: hostSnap,
                viewerBundleNegotiated: self.engine?.diagnosticsBundleNegotiated ?? false,
                explicitViewerFileNames: nil,
                replyRequestID: nil,
                replyEngine: nil,
                completion: pending.completion
            )
        }
    }

    /// `encodeQueue`: if the Viewer disconnects mid-collection, finish assembling immediately.
    private func finalizePendingDiagnosticsCollectOnDisconnect() {
        guard let pending = pendingDiagnosticsCollect else { return }
        pending.timeoutWork.cancel()
        pendingDiagnosticsCollect = nil
        diagnosticsAssemblyBusy = true
        let hostSnap = captureHostSnapshotOnEncodeQueue(mainState: pending.mainState)
        writeDiagnosticsBundleOnUtilityQueue(
            trigger: "host-disconnected",
            metadata: pending.metadata,
            hostSnapshot: hostSnap,
            viewerBundleNegotiated: false,
            explicitViewerFileNames: nil,
            replyRequestID: nil,
            replyEngine: nil,
            completion: pending.completion
        )
    }

    /// `encodeQueue`: inbound `DIAGNOSTICS_BUNDLE` (`0x23`) from the Viewer.
    private func handleInboundDiagnosticsBundleOnEncodeQueue(
        requestID: UInt32,
        files: [String],
        engine: HostEngine?
    ) {
        if requestID >= 1, let pending = pendingDiagnosticsCollect, pending.requestID == requestID {
            pending.timeoutWork.cancel()
            pendingDiagnosticsCollect = nil
            diagnosticsAssemblyBusy = true
            let hostSnap = captureHostSnapshotOnEncodeQueue(mainState: pending.mainState)
            writeDiagnosticsBundleOnUtilityQueue(
                trigger: "host",
                metadata: pending.metadata,
                hostSnapshot: hostSnap,
                viewerBundleNegotiated: true,
                explicitViewerFileNames: files,
                replyRequestID: requestID,
                replyEngine: engine,
                completion: pending.completion
            )
            return
        }

        // Viewer-initiated (`requestID == 0`, or stale non-zero ID when none is pending).
        guard requestID == 0 else { return }
        guard !diagnosticsAssemblyBusy, pendingDiagnosticsCollect == nil else {
            _ = engine?.sendDiagnosticsResult(
                requestID: 0,
                status: DiagnosticsStatus.busy,
                message: "host busy"
            )
            return
        }
        diagnosticsAssemblyBusy = true
        let resolvedMetadata = hostDiagnosticsMetadataProvider?() ?? .current()
        DispatchQueue.main.async { [weak self, weak engine] in
            guard let self else { return }
            let mainState = self.captureMainDiagnosticsState()
            self.encodeQueue.async { [weak self, weak engine] in
                guard let self else { return }
                let hostSnap = self.captureHostSnapshotOnEncodeQueue(mainState: mainState)
                self.writeDiagnosticsBundleOnUtilityQueue(
                    trigger: "viewer",
                    metadata: resolvedMetadata,
                    hostSnapshot: hostSnap,
                    viewerBundleNegotiated: true,
                    explicitViewerFileNames: files,
                    replyRequestID: 0,
                    replyEngine: engine,
                    completion: nil
                )
            }
        }
    }

    /// `encodeQueue`.
    private func captureHostSnapshotOnEncodeQueue(mainState: MainDiagnosticsCapture) -> HostDiagnosticsSnapshot {
        HostDiagnosticsSnapshot(
            schemaVersion: 1,
            capturedAtUTC: ISO8601DateFormatter().string(from: Date()),
            phase: mainState.phase,
            isRunning: mainState.isRunning,
            isListening: mainState.isListening,
            isRecording: mainState.isRecording,
            hasViewer: mainState.hasViewer,
            peerSummary: mainState.peerSummary,
            sharesSystemAudio: mainState.sharesSystemAudio,
            lockOnDisconnect: mainState.lockOnDisconnect,
            rateLimit: mainState.rateLimit,
            captureFPS: mainState.captureFPS,
            captureColorMode: captureColorMode.description,
            singleWindowMode: mainState.singleWindowMode,
            screenLocked: isScreenLockedNow,
            sessionOffScreen: isSessionOffScreenNow,
            heldKeyCount: inputInjector.keysDown.count,
            heldMouseButtonsMask: inputInjector.mouseButtonsDown,
            engine: engine?.diagnosticsSnapshot()
        )
    }

    private func allocateDiagnosticsRequestID() -> UInt32 {
        let id = nextDiagnosticsRequestID
        nextDiagnosticsRequestID = id == .max ? 1 : id + 1
        return id
    }

    private func writeDiagnosticsBundleOnUtilityQueue(
        trigger: String,
        metadata: HostDiagnosticsMetadata,
        hostSnapshot: HostDiagnosticsSnapshot,
        viewerBundleNegotiated: Bool,
        explicitViewerFileNames: [String]?,
        replyRequestID: UInt32?,
        replyEngine: HostEngine?,
        completion: (@Sendable (Result<DiagnosticsBundleStore.SavedBundle, any Error>) -> Void)?
    ) {
        let diagDir = options.diagnosticsDirectory
        let logsRoot = options.viewerLogsDirectory.deletingLastPathComponent()
        let auditURL = options.dataDirectory.appendingPathComponent("agent-audit.log")
        let inbox = logInbox
        let statusLogger = statusLog

        diagnosticsQueue.async { [weak self, weak replyEngine] in
            // Guarantee any preceding VIEWER_LOG chunk writes are flushed & closed on disk.
            inbox.flush()

            let viewerURLs: [URL]
            if let names = explicitViewerFileNames {
                var resolved: [URL] = []
                var seen: Set<String> = []
                for name in names where ControlMessage.isSafeLogName(name) && seen.insert(name).inserted {
                    let candidate = inbox.directory.appendingPathComponent(name)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        resolved.append(candidate)
                    }
                }
                viewerURLs = resolved
            } else {
                viewerURLs = inbox.recentFiles(limit: 10)
            }

            let now = Date()
            let manifest = HostDiagnosticsManifest(
                schemaVersion: 1,
                createdAtUTC: ISO8601DateFormatter().string(from: now),
                trigger: trigger,
                wireVersion: WireVersion.current,
                viewerBundleNegotiated: viewerBundleNegotiated,
                includedViewerFiles: viewerURLs.map(\.lastPathComponent),
                host: metadata
            )
            let eventsData = statusLogger.flushAndSnapshot()
            let hostLogs = statusLogger.recentLogFiles(limit: 5)
            let crashStore = CrashReportStore(
                directory: logsRoot.appendingPathComponent("CrashReports", isDirectory: true),
                prefix: "host"
            )
            let hostCrashes = crashStore.reports()
            let store = DiagnosticsBundleStore(directory: diagDir)
            let result = Result {
                try store.save(
                    trigger: trigger,
                    timestamp: now,
                    manifestJSON: manifest.encodeJSON(),
                    hostSnapshotJSON: hostSnapshot.encodeJSON(),
                    hostEventsLog: eventsData,
                    hostLogFiles: hostLogs,
                    hostCrashReports: hostCrashes,
                    agentAuditLog: FileManager.default.fileExists(atPath: auditURL.path) ? auditURL : nil,
                    viewerFiles: viewerURLs
                )
            }

            guard let self else {
                if let completion {
                    DispatchQueue.main.async { completion(result) }
                }
                return
            }

            self.encodeQueue.async { [weak self, weak replyEngine] in
                self?.diagnosticsAssemblyBusy = false
                if let reqID = replyRequestID, let replyEngine {
                    switch result {
                    case let .success(saved):
                        _ = replyEngine.sendDiagnosticsResult(
                            requestID: reqID,
                            status: DiagnosticsStatus.ok,
                            message: saved.name
                        )
                    case let .failure(err):
                        _ = replyEngine.sendDiagnosticsResult(
                            requestID: reqID,
                            status: DiagnosticsStatus.failed,
                            message: err.localizedDescription
                        )
                    }
                }
            }

            switch result {
            case let .success(saved):
                let kb = max(1, saved.byteCount / 1024)
                self.emitStatus("saved diagnostics bundle \(saved.name) (\(kb) KB, trigger=\(trigger)) → \(saved.url.path)")
            case let .failure(err):
                self.emitStatus("diagnostics bundle failed (\(trigger)): \(err.localizedDescription)")
            }

            if let completion {
                DispatchQueue.main.async { completion(result) }
            }
        }
    }
}
