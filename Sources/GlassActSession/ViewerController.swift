public import CoreGraphics
public import Dispatch
public import Foundation
public import GlassActCore
public import GlassActTransport
public import GlassActWire
import os
public import Security

/// An app's side of a viewer session: presenting telemetry, clipboard sync,
/// pausing while occluded, and log upload around a `ViewerSession`
/// (transport → engine, tick, watchdog — shared with the headless agent).
/// The engine is confined to `queue` (the session's apply queue). Shared by
/// the Mac and iPad Viewers; each brings its own pasteboard
/// (`ViewerPasteboard`) and presenting view.
///
/// Concurrency (§8): queue-confined, not actor-isolated — state lives on
/// `queue` or the main thread as documented per property; hops are explicit
/// `DispatchQueue.async`. `@unchecked Sendable` so those hops compile under
/// Swift 6 strict concurrency without actors in the apply/present path.
public final class ViewerController: @unchecked Sendable {
    static let log = Logger(subsystem: "app.glassact.viewer", category: "diag")
    /// Transport → engine, tick and watchdog (package; also drives agents).
    public let session: ViewerSession
    public var queue: DispatchQueue { session.queue }
    public var engine: ViewerEngine { session.engine }
    public var onStatus: (String) -> Void = { _ in }

    /// The host key this dial saw (for trust-on-first-use and for reporting
    /// a changed key). Any thread.
    public var observedHostFingerprint: String? { session.observedHostFingerprint }

    /// Main thread: a pinned host presented a different key. The session is
    /// over; onConnectionFailed does NOT fire (redialing can't help).
    public var onHostKeyChanged: ((_ expected: String, _ presented: String) -> Void)?

    /// Main thread, valid inside onConnectionFailed: why the dial ended, and
    /// whether it looked like a host waiting on its user to approve this
    /// viewer (it refuses the handshake until then).
    public var lastFailureReason: String { session.lastFailureReason }
    public var lastFailureAwaitsApproval: Bool { session.lastFailureAwaitsApproval }

    /// The short code both screens show for this host/viewer pair, once the
    /// host's key is known.
    public func verificationCode() -> String? { session.verificationCode() }
    // Client quality policy (QUALITY)
    public private(set) var qualityFloor = 0        // QualityFloor: 0 = automatic
    public private(set) var qualityMotionPreference = 0 // ViewerSettings.motionPreference
    private var lastSentScalePct = -1
    public func setQualityPrefs(floor: Int, motionPreference: Int) {
        qualityFloor = floor; qualityMotionPreference = motionPreference
        queue.async { [engine] in
            engine.initialQualityPolicy = (floor, motionPreference == 1, motionPreference == 2)
        }
    }
    /// Send the policy (presented scale + stored floor/preference). Throttled
    /// on scale so a resize storm doesn't flood the control stream.
    public func updatePresentedScale(_ pct: Int) {
        guard pct != lastSentScalePct else { return }
        lastSentScalePct = pct
        queue.async { [weak self] in
            guard let self else { return }
            self.engine.sendQualityPolicy(presentedScalePct: pct,
                                          floor: self.qualityFloor,
                                          preferSharpness: self.qualityMotionPreference == 1,
                                          preferSmoothness: self.qualityMotionPreference == 2)
        }
    }
    // Clipboard sync (main thread)
    private var clipboardTimer: Timer?
    private var lastClipboardHash = 0
    private var clipboardChangeCount = -1
    // Session-scoped App Nap exemption: held only while a session is live —
    // the ACK/PONG cadence has millisecond deadlines then (App Nap throttling
    // a hidden viewer's timers runs SRTT up to seconds). Outside a session
    // the app naps normally. Deliberately no display/system-sleep
    // assertions.
    private var sessionActivity: (any NSObjectProtocol)?
    // Occlusion-aware pausing. Hidden/occluded ≥ 3 s → ask the host to
    // pause content and release the activity assertion (App Nap becomes
    // safe: only keep-alives flow). Visible → resume + assertion,
    // immediately. --no-pause (demo flag) disables this: a hidden-but-live
    // viewer is the demo posture, not a real one.
    private var pauseEnabled = true
    private var occluded = false
    private var pausePending: DispatchWorkItem?
    private var pausedNow = false
    public static let occlusionDebounceS = 3.0

    // Glass-to-glass (capture_ts → present) sliding window. Same-machine
    // loopback only — the timestamps are the host's monotonic clock (§10.1).
    private var g2gSamplesUS: [UInt64] = []
    // Session-log telemetry, main thread only.
    private let sessionTarget: String
    private let cursorMode: String
    private var telemetryTimer: Timer?
    private var stallProbe: Timer?
    private var telemetryLastUS: UInt64 = 0
    private var telemetryLastStallFire: UInt64 = 0
    private var telemetryStallMaxUS: UInt64 = 0
    private var telemetryStalls50 = 0
    private var telemetryStalls250 = 0
    private var telemetryG2G: [UInt64] = []
    private var telemetryBlits: [UInt64] = []
    private var telemetryFlipDelays: [UInt64] = []
    private var telemetryPrevStats: ViewerStats?
    private var g2gLock = NSLock()
    private var lastG2GPrint = Date()

    public func setPauseEnabled(_ enabled: Bool) {
        queue.async { self.pauseEnabled = enabled }
    }

    /// Main thread (AppKit) → engine queue. Debounced on hide, instant on show.
    public func windowVisibilityChanged(visible: Bool) {
        queue.async { [self] in
            let newOccluded = !visible
            guard pauseEnabled, occluded != newOccluded else { return }
            occluded = newOccluded
            pausePending?.cancel()
            pausePending = nil
            if visible {
                if pausedNow {
                    pausedNow = false
                    engine.setContentPaused(false)
                    if sessionActivity == nil {
                        sessionActivity = ProcessInfo.processInfo.beginActivity(
                            options: [.userInitiated, .latencyCritical],
                            reason: "glassact session active")
                    }
                    onStatus("visible — content resumed")
                }
            } else {
                let work = DispatchWorkItem { [weak self] in
                    guard let self, self.occluded, !self.pausedNow else { return }
                    self.pausedNow = true
                    self.engine.setContentPaused(true)
                    if let token = self.sessionActivity {
                        ProcessInfo.processInfo.endActivity(token)
                        self.sessionActivity = nil
                    }
                    self.onStatus("occluded — content paused (keep-alives only, App Nap allowed)")
                }
                pausePending = work
                queue.asyncAfter(deadline: .now() + Self.occlusionDebounceS, execute: work)
            }
        }
    }

    /// `identity`: this viewer's certificate, presented to the host (mutual
    /// TLS). The host admits only viewer fingerprints its user approved.
    /// `fingerprint` pins the host; empty = trust on first use.
    /// `videoDecoders`: what video is decoded with and offered (the apps:
    /// `ViewerVideoDecoders.glassAct(av1:)`, the user's AV1 opt-in).
    /// `deviceName`: what the host's approved-viewers list calls this device.
    /// `maximumFramesPerSecond`: the destination screen at connection time.
    /// `requestedColorCaps`: color capability bits derived from the user's
    /// `ColorPreference` and the destination display's gamut/EDR support (§3.2, §3.8).
    public convenience init(host: String, port: UInt16, fingerprint: String, identity: SecIdentity?,
                            boundInterfaceIndex: UInt32 = 0,
                            cursorMetadata: Bool = true, videoDecoders: ViewerVideoDecoders = .videoToolbox(av1: false),
                            deviceName: String = ViewerSession.computerName, maximumFramesPerSecond: Int = 60,
                            systemAudio: Bool = true, audioChannelLayout: AudioChannelLayout = .stereo,
                            audioBitratePreset: AudioBitratePreset = .balanced,
                            audioFrameDuration: AudioFrameDuration = .ms10,
                            audioFECMode: AudioFECMode = .automatic,
                            requestedColorCaps: UInt32 = 0) {
        let session = ViewerSession(host: host, port: port, fingerprint: fingerprint, identity: identity,
                                    boundInterfaceIndex: boundInterfaceIndex,
                                    options: .init(cursorMetadata: cursorMetadata, video: true,
                                                   systemAudio: systemAudio, audioChannelLayout: audioChannelLayout,
                                                   audioBitratePreset: audioBitratePreset,
                                                   audioFrameDuration: audioFrameDuration,
                                                   audioFECMode: audioFECMode,
                                                   videoDecoders: videoDecoders, deviceName: deviceName,
                                                   requestedColorCaps: requestedColorCaps))
        self.init(session: session, cursorMetadata: cursorMetadata)
        session.engine.requestHighRefresh = maximumFramesPerSecond > 60
        // Both apps construct their canvas after HELLO. Opt in before the
        // first START so the cold-start region also uses native VT.
        session.queue.async { [session] in
            if MetalCanvasRenderer.device != nil { session.engine.enableNativeVideo(on: session.queue) }
        }
    }

    /// Creates a viewer controller over any `ViewerSessionTransport` (§6, #42).
    public convenience init(transport: any ViewerSessionTransport,
                            queue: DispatchQueue = DispatchQueue(label: "glassact.viewer.apply", qos: .userInteractive),
                            deliversOnQueue: Bool = false,
                            target: String = "custom",
                            pinnedHostFingerprint: String = "",
                            viewerFingerprint: String = "",
                            cursorMetadata: Bool = true,
                            video: Bool = true, systemAudio: Bool = false,
                            audioChannelLayout: AudioChannelLayout = .stereo,
                            audioBitratePreset: AudioBitratePreset = .balanced,
                            audioFrameDuration: AudioFrameDuration = .ms10,
                            audioFECMode: AudioFECMode = .automatic,
                            videoDecoders: ViewerVideoDecoders = .videoToolbox(av1: false),
                            deviceName: String = ViewerSession.computerName,
                            requestedColorCaps: UInt32 = 0) {
        let session = ViewerSession(
            transport: transport, queue: queue, deliversOnQueue: deliversOnQueue,
            target: target, pinnedHostFingerprint: pinnedHostFingerprint,
            viewerFingerprint: viewerFingerprint,
            options: .init(cursorMetadata: cursorMetadata, video: video, systemAudio: systemAudio,
                           audioChannelLayout: audioChannelLayout,
                           audioBitratePreset: audioBitratePreset,
                           audioFrameDuration: audioFrameDuration,
                           audioFECMode: audioFECMode,
                           videoDecoders: videoDecoders, deviceName: deviceName,
                           requestedColorCaps: requestedColorCaps)
        )
        self.init(session: session, cursorMetadata: cursorMetadata)
    }

    /// Wraps an already-constructed `ViewerSession` with presenting telemetry,
    /// clipboard sync, occlusion pausing, cursor state, and display picking.
    public init(session: ViewerSession, cursorMetadata: Bool = true) {
        self.session = session
        sessionTarget = session.target
        cursorMode = cursorMetadata ? "metadata" : "burned"
        engine.onVideoCodecChanged = { [weak self] codec in
            let msg = codec.map { "video codec: \(VideoCodec.name($0))" }
                ?? "video off — lossless tiles"
            DispatchQueue.main.async { self?.onStatus(msg) }
        }
        engine.onVideoLog = { kind, fields in
            SessionLog.shared.write(kind, fields)
        }
        engine.onHostDisplay = { [weak self] width, height in
            DispatchQueue.main.async { self?.hostDisplaySize = (width, height) }
        }
        engine.onHostNotice = { [weak self] code in
            DispatchQueue.main.async { self?.onHostNotice?(code) }
        }
        engine.onDiagnosticsCollect = { [weak self] requestID in
            self?.handleDiagnosticsCollect(requestID: requestID)
        }
        engine.onDiagnosticsResult = { [weak self] requestID, status, message in
            self?.handleDiagnosticsResult(requestID: requestID, status: status, message: message)
        }
    }

    /// Auto-reconnect hook (main thread): fired when the transport dies.
    public var onConnectionFailed: (() -> Void)?
    /// The host's HOST_NOTICE changed (main thread).
    public var onHostNotice: ((UInt8) -> Void)?
    /// Main thread: the pixel size of the display the host shares (HOST_DISPLAY), or nil (a host
    /// without it, or none heard yet).
    public private(set) var hostDisplaySize: (width: Int, height: Int)?

    // MARK: - Clipboard sync (main thread)

    /// This device's clipboard, synced with the host's while a session
    /// runs (main thread). Set before `start`; nil syncs nothing.
    public var pasteboard: (any ViewerPasteboard)?

    private func startClipboardSync(_ send: @escaping @Sendable (UInt8, [UInt8]) -> Void) {
        guard let pasteboard else { return }
        clipboardChangeCount = pasteboard.changeCount
        clipboardTimer?.invalidate()
        clipboardTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            guard let self, let pasteboard = self.pasteboard else { return }
            guard pasteboard.changeCount != self.clipboardChangeCount else { return }
            self.clipboardChangeCount = pasteboard.changeCount
            guard let str = pasteboard.shareableText() else { return }
            let bytes = Array(str.utf8)
            var h = Hasher(); h.combine(bytes); let hash = h.finalize()
            guard hash != self.lastClipboardHash else { return }
            self.lastClipboardHash = hash
            send(1, bytes)
        }
    }

    private func applyInboundClipboard(_ format: UInt8, _ data: [UInt8]) {
        guard format == 1, let str = String(bytes: data, encoding: .utf8) else { return }
        var h = Hasher(); h.combine(data); let hash = h.finalize()
        guard hash != lastClipboardHash, let pasteboard else { return }
        lastClipboardHash = hash
        pasteboard.setText(str)
        clipboardChangeCount = pasteboard.changeCount
    }

    /// Remote input (main thread → engine queue, reliable). Also the person
    /// at this viewer touching the session — an attached agent yields.
    public func sendInput(kind: UInt8, x: Int, y: Int, a: Int, b: Int) {
        agentDriver?.noteHumanInput()
        let hadModifiers = held.hasHeldModifiers
        held.sent(kind: kind, x: x, y: y, b: b)
        session.sendInput(kind: kind, x: x, y: y, a: a, b: b)
        notifyHeldModifiersIfChanged(from: hadModifiers)
    }

    /// Main thread: what this Viewer's person has pressed on the Host and not released (`HeldInput`).
    public private(set) var held = HeldInput()

    /// Main thread: system uptime (`ProcessInfo.processInfo.systemUptime`, matching
    /// `NSEvent.timestamp`) of the most recent out-of-band live-HID modifier check
    /// or full held-input release. Used to drop stale AppKit `flagsChanged(down)`
    /// events that drain after `SystemShortcutTap` already delivered a shortcut key-up.
    public private(set) var lastLiveModifierCheckUptime: TimeInterval = 0

    /// Main thread hook notifying an attached `GlassActCanvasView` whenever
    /// `held.hasHeldModifiers` changes, arming the modifier watchdog only while
    /// a chord modifier is held (`0` idle timers / `INV-10`).
    var onHeldModifiersChanged: ((Bool) -> Void)?

    private func notifyHeldModifiersIfChanged(from hadModifiers: Bool) {
        let hasNow = held.hasHeldModifiers
        if hasNow != hadModifiers {
            onHeldModifiersChanged?(hasNow)
        }
    }

    /// Main thread: release every key and button this Viewer holds on the Host. The app calls it as
    /// its canvas stops taking input (window resigns key, app resigns active, local menu opens,
    /// sheet begins, fullscreen/miniaturize/occlusion/Space transition, or canvas resigns first responder).
    public func releaseHeldInput() {
        let hadModifiers = held.hasHeldModifiers
        lastLiveModifierCheckUptime = max(lastLiveModifierCheckUptime, ProcessInfo.processInfo.systemUptime)
        for e in held.releaseAll() { session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b) }
        notifyHeldModifiersIfChanged(from: hadModifiers)
    }

    /// Main thread: release any chord modifier (⌘/⇧/⌥/⌃) still recorded as held on the Host that
    /// is no longer down in `modifierFlags` (from an `NSEvent` snapshot).
    public func releaseStaleModifiers(modifierFlags: UInt) {
        let hadModifiers = held.hasHeldModifiers
        for e in held.releaseStaleModifiers(modifierFlags: modifierFlags) {
            session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
        }
        notifyHeldModifiersIfChanged(from: hadModifiers)
    }

    /// Main thread: reconcile held chord modifiers against live hardware HID modifier state
    /// (`CGEventSource.flagsState(.hidSystemState)`) and record `atUptime` so a queued older
    /// AppKit `flagsChanged(down)` cannot re-press a modifier that was already released.
    public func releaseStaleLiveModifiers(
        modifierFlags: UInt,
        atUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        lastLiveModifierCheckUptime = max(lastLiveModifierCheckUptime, atUptime)
        releaseStaleModifiers(modifierFlags: modifierFlags)
    }

    /// Main thread: a mouse button's release where the pointer has left the picture: at the last
    /// position sent, so the Host doesn't keep the button down (nil: none sent yet).
    public var lastInputPosition: (x: Int, y: Int)? { held.position }
    /// An agent using this session (Settings › Agents), if any. It sends
    /// through `session` directly, so its input never counts as the person's.
    public var agentDriver: AgentDriver?

    /// Handshake geometry (main thread → engine queue, BEFORE HELLO lands).
    public func setRequestedGeometry(mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int) {
        updateRequestedVirtualDisplaySize(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints)
        session.setRequestedGeometry(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints, scale: scale)
        noteGeometryRequest(mode)
    }

    /// Lazy handshake geometry resolver (main thread → engine queue, BEFORE `start()`).
    public func setRequestedGeometryResolver(
        _ resolver: (@Sendable (_ observedHostFingerprint: String?) -> (mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int)?)?
    ) {
        session.setRequestedGeometryResolver(resolver)
    }

    /// Records that the host has already confirmed this viewer is approved.
    public func setViewerAlreadyApproved(_ approved: Bool) {
        session.setViewerAlreadyApproved(approved)
    }

    /// RESIZE request (main thread → engine queue).
    public func requestResize(mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int) {
        updateRequestedVirtualDisplaySize(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints)
        session.requestResize(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints, scale: scale)
        noteGeometryRequest(mode)
    }

    /// Point size of the requested virtual display, when `GeometryMode.virtualDisplay` is active
    /// (main thread). Used as fallback global bounds for `TEXT_FOCUS` when `DISPLAY_LIST` isn't
    /// active in virtual-display mode.
    public private(set) var requestedVirtualDisplayPointSize: CGSize?

    private func updateRequestedVirtualDisplaySize(mode: UInt8, widthPoints: Int, heightPoints: Int) {
        if mode == GeometryMode.virtualDisplay, widthPoints > 0, heightPoints > 0 {
            requestedVirtualDisplayPointSize = CGSize(width: widthPoints, height: heightPoints)
        } else {
            requestedVirtualDisplayPointSize = nil
        }
    }

    /// Best known global-point bounds of the display currently shared (main thread), for
    /// mapping `TEXT_FOCUS` coordinates onto the canvas.
    public var sharedDisplayPointBounds: CGRect? {
        if let d = displayPicker.shownDisplay, d.width > 0, d.height > 0 {
            return CGRect(x: Int(d.x), y: Int(d.y), width: Int(d.width), height: Int(d.height))
        }
        if let size = requestedVirtualDisplayPointSize, size.width > 0, size.height > 0 {
            return CGRect(origin: .zero, size: size)
        }
        return nil
    }

    /// Main thread: a geometry that lets a pick take effect asks for the list, if it hasn't one.
    private func noteGeometryRequest(_ mode: UInt8) {
        let before = displayPicker
        if displayPicker.geometryRequested(mode: mode, singleWindow: singleWindow), sessionRunning {
            session.selectDisplay(0)
        }
        if displayPicker != before { onDisplayPickerChanged?() }
    }

    // MARK: - Single-window mode (main thread → engine queue)

    /// Fired when the host's pickable-window snapshot arrives.
    public var onWindowList: (([WireWindow]) -> Void)?
    /// The host's screen list (main thread).
    public var onDisplayList: (([WireDisplay]) -> Void)?
    /// The host's answer to each screen choice
    /// (main thread): the screen now shared, its place, the picture size, the
    /// pointer it placed, or a refusal. Choices are serialized until each answer.
    public var onDisplaySelected: ((WireDisplaySelection) -> Void)?
    /// Overview snapshots (§4.10): one display's still (main thread).
    public var onDisplaySnapshot: ((WireDisplaySnapshot) -> Void)?
    /// Text focus (§4.10): where typing goes on the host (main thread).
    public var onTextFocus: ((WireTextFocus) -> Void)?
    /// Remote unlock (§4.10): UNLOCK_STATE (main thread). An older host never sends it.
    public var onUnlockState: ((UInt8) -> Void)?
    /// Host endpoint advertisement (`HOST_ENDPOINTS`, `0x25`, main thread).
    public var onHostEndpoints: (([WireHostEndpoint]) -> Void)?
    /// Current transport-level RTT estimate (`smoothedUS`, `minUS`), if available.
    public var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? { session.transportRTT }

    /// Seamlessly migrates the active session transport onto a verified direct-LAN endpoint.
    public func migratePath(
        toHost host: String,
        port: UInt16,
        boundInterfaceIndex: UInt32 = 0,
        completion: @escaping @Sendable (Bool) -> Void
    ) {
        session.migratePath(toHost: host, port: port, boundInterfaceIndex: boundInterfaceIndex, completion: completion)
    }
    /// Display choice (§4.10), main thread: the host's displays and when to show the picker.
    /// The controller asks for the list itself, once the session runs and whenever the
    /// geometry asked for lets a pick take effect; `selectDisplay` picks.
    public private(set) var displayPicker = DisplayPicker()
    /// Main thread: `displayPicker` changed.
    public var onDisplayPickerChanged: (() -> Void)?
    /// Single-window mode (no display to pick): set by the app before `start`, and cleared if
    /// it falls back to the whole display.
    public var singleWindow = false {
        didSet { if singleWindow != oldValue { noteGeometryRequest(displayPicker.geometryMode) } }
    }
    private var sessionRunning = false
    /// Main thread: the host ended the session on purpose (shared window
    /// closed) — show why, don't redial.
    public var onHostEndedSession: ((String) -> Void)?
    /// Main thread: the host runs a different build; don't redial.
    public var onIncompatibleHost: ((_ hostVersion: UInt8) -> Void)?
    /// Host advertised single-window support (has Screen Recording).
    /// Which host the upload ledger is kept for (the pinned or observed key).
    /// How `session_start` names this session's host in the log.
    public var logTarget: String { sessionTarget }

    public var uploadHostKey: String {
        String((observedHostFingerprint ?? session.pinnedHostFingerprint).prefix(16))
    }

    /// Upload log files to the host over the control stream, paced: 2 KB
    /// every 125 ms (~16 KB/s). The stream also carries ACKs and PINGs: at
    /// 8 KB / 100 ms (~640 kbit/s) a 2.7 MB upload on a phone tether queues
    /// them for seconds, which the host reads as a collapsing link (SRTT 44
    /// → 320 ms, tile and video rates to their floors, viewer g2g p50 3 s).
    /// `onFileSent` (main) fires per completed file; `onProgress` runs on
    /// main.
    public func sendLogs(_ files: [URL], onFileSent: @escaping @Sendable (_ name: String, _ size: Int) -> Void = { _, _ in },
                  onProgress: @escaping @Sendable (String) -> Void) {
        queue.async { [weak self] in
            guard let self else { return }
            guard self.engine.hostAcceptsLogs else {
                DispatchQueue.main.async { onProgress("this host can't receive logs (update the host)") }
                return
            }
            // One upload at a time: a second would interleave its chunks
            // with the first's on the same stream.
            guard self.logUpload == nil else {
                DispatchQueue.main.async { onProgress("already sending logs to the host") }
                return
            }
            var jobs: [LogUpload.Job] = []
            for url in files {
                guard let data = try? Data(contentsOf: url), data.count <= Int(ControlMessage.maxViewerLogTotal),
                      ControlMessage.isSafeLogName(url.lastPathComponent) else { continue }
                jobs.append(.init(name: url.lastPathComponent, bytes: [UInt8](data), trackInLedger: true))
            }
            self.logUpload = LogUpload(jobs: jobs, bundleRequestID: nil, onFileSent: onFileSent, onProgress: onProgress)
            self.sendNextLogChunk()
        }
    }

    /// Main-thread or UI observer for unified diagnostics bundle status updates (including
    /// Host-initiated `DIAGNOSTICS_COLLECT` completions).
    public var onDiagnosticsProgress: (@Sendable (String) -> Void)?
    /// Overrideable crash-report store for diagnostics bundles (defaults to `viewer-*` reports).
    public var diagnosticsCrashReportStore: CrashReportStore = .forApp(prefix: "viewer")
    /// Overrideable current session log file URL for tests (defaults to `SessionLog.shared.url`).
    public var diagnosticsCurrentLogURL: URL?
    /// Overrideable `UserDefaults` for upload ledger tracking in tests.
    public var diagnosticsLedgerDefaults: UserDefaults = .standard
    /// Overrideable chunk pacing interval for deterministic fast unit tests (`nil` = `0.125` s).
    public var logChunkIntervalOverride: Double?

    /// Uploads `viewer-snapshot.json`, eligible single-host `viewer-*.log` files, and MetricKit
    /// crash reports to the Host and requests a unified Host-assembled `.zip` bundle (§13).
    /// Seamlessly falls back to `VIEWER_LOG`-only upload when connected to an older Host without
    /// `WireCaps.diagnosticsBundle` (§12).
    public func requestDiagnosticsBundle(
        files: [URL]? = nil,
        onFileSent: (@Sendable (_ name: String, _ size: Int) -> Void)? = nil,
        onProgress: @escaping @Sendable (String) -> Void
    ) {
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                self.startDiagnosticsBundleOnMain(
                    explicitFiles: files,
                    requestID: 0,
                    onFileSent: onFileSent,
                    onProgress: onProgress
                )
            }
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.startDiagnosticsBundleOnMain(
                    explicitFiles: files,
                    requestID: 0,
                    onFileSent: onFileSent,
                    onProgress: onProgress
                )
            }
        }
    }

    @MainActor
    private func startDiagnosticsBundleOnMain(
        explicitFiles: [URL]?,
        requestID: UInt32,
        onFileSent: (@Sendable (_ name: String, _ size: Int) -> Void)?,
        onProgress: @escaping @Sendable (String) -> Void
    ) {
        let currentURL = diagnosticsCurrentLogURL ?? SessionLog.shared.url
        if currentURL == SessionLog.shared.url {
            SessionLog.shared.flush()
        }
        let target = logTarget
        let hostKey = uploadHostKey
        let pickedFiles: [URL]
        if let explicitFiles {
            pickedFiles = explicitFiles
        } else {
            let sent = SessionLogUploadSelector.uploadedLogs(for: hostKey, defaults: diagnosticsLedgerDefaults)
            let selection = SessionLogUploadSelector.selectFiles(
                currentLogURL: currentURL,
                crashReports: diagnosticsCrashReportStore.reports(),
                target: target,
                hostKey: hostKey,
                sentSizes: sent
            )
            pickedFiles = selection.picked
            if currentURL == SessionLog.shared.url {
                SessionLog.shared.write(
                    "diagnostics_upload",
                    "request_id=\(requestID) files=\(pickedFiles.count) already_sent=\(selection.skippedAlreadySent)"
                )
            }
        }

        let effectiveFileSent: @Sendable (String, Int) -> Void = onFileSent ?? { [weak self] name, size in
            DispatchQueue.main.async {
                guard let self else { return }
                SessionLogUploadSelector.noteUploadedLog(
                    name,
                    size: size,
                    for: hostKey,
                    defaults: self.diagnosticsLedgerDefaults
                )
            }
        }
        let uiState = MainDiagnosticsState(
            qualityFloor: qualityFloor,
            qualityMotionPreference: qualityMotionPreference,
            singleWindow: singleWindow,
            hostDisplaySize: hostDisplaySize,
            heldKeyCount: held.keys.count,
            heldButtonsMask: held.buttons
        )

        queue.async { [weak self] in
            self?.enqueueDiagnosticsBundle(
                files: pickedFiles,
                requestID: requestID,
                uiState: uiState,
                onFileSent: effectiveFileSent,
                onProgress: onProgress
            )
        }
    }

    private struct MainDiagnosticsState: Sendable {
        let qualityFloor: Int
        let qualityMotionPreference: Int
        let singleWindow: Bool
        let hostDisplaySize: (width: Int, height: Int)?
        let heldKeyCount: Int
        let heldButtonsMask: Int
    }

    /// `queue`.
    private func enqueueDiagnosticsBundle(
        files: [URL],
        requestID: UInt32,
        uiState: MainDiagnosticsState,
        onFileSent: @escaping @Sendable (String, Int) -> Void,
        onProgress: @escaping @Sendable (String) -> Void
    ) {
        let reportProgress: @Sendable (String) -> Void = { [weak self] text in
            onProgress(text)
            self?.onDiagnosticsProgress?(text)
        }
        guard engine.hostAcceptsLogs else {
            DispatchQueue.main.async { reportProgress("this host can't receive diagnostics (update the host)") }
            return
        }
        if var active = logUpload {
            if requestID >= 1 {
                // Attach the Host's collection ID so when the active upload finishes, it answers
                // the Host immediately instead of dropping the request.
                active.bundleRequestID = requestID
                logUpload = active
            } else {
                DispatchQueue.main.async { reportProgress("already sending diagnostics to the host") }
            }
            return
        }
        guard pendingBundleResult == nil else {
            if requestID == 0 {
                DispatchQueue.main.async { reportProgress("waiting for the host to finish saving diagnostics") }
            }
            return
        }

        let snapshot = ViewerDiagnosticsSnapshot.capture(
            engine: engine.diagnosticsSnapshot(),
            audio: audioTelemetry(),
            qualityFloor: uiState.qualityFloor,
            qualityMotionPreference: uiState.qualityMotionPreference,
            singleWindow: uiState.singleWindow,
            hostDisplaySize: uiState.hostDisplaySize,
            heldKeyCount: uiState.heldKeyCount,
            heldButtonsMask: uiState.heldButtonsMask
        )
        var jobs: [LogUpload.Job] = [
            .init(name: ViewerDiagnosticsSnapshot.fileName, bytes: [UInt8](snapshot.encodeJSON()), trackInLedger: false)
        ]
        let maxExtra = ControlMessage.maxDiagnosticsBundleFiles - 1
        for url in files.prefix(maxExtra) {
            let name = url.lastPathComponent
            guard name != ViewerDiagnosticsSnapshot.fileName,
                  ControlMessage.isSafeLogName(name),
                  let data = try? Data(contentsOf: url),
                  data.count <= Int(ControlMessage.maxViewerLogTotal) else { continue }
            jobs.append(.init(name: name, bytes: [UInt8](data), trackInLedger: true))
        }

        let bundleReq: UInt32? = engine.hostSupportsDiagnosticsBundle ? requestID : nil
        logUpload = LogUpload(
            jobs: jobs,
            bundleRequestID: bundleReq,
            onFileSent: onFileSent,
            onProgress: reportProgress
        )
        sendNextLogChunk()
    }

    /// `queue`: Host sent `DIAGNOSTICS_COLLECT` (`0x22`).
    private func handleDiagnosticsCollect(requestID: UInt32) {
        DispatchQueue.main.async { [weak self] in
            self?.startDiagnosticsBundleOnMain(
                explicitFiles: nil,
                requestID: requestID,
                onFileSent: nil,
                onProgress: { _ in }
            )
        }
    }

    /// `queue`: Host sent `DIAGNOSTICS_RESULT` (`0x24`).
    private func handleDiagnosticsResult(requestID: UInt32, status: UInt8, message: String) {
        let waiting = pendingBundleResult
        if let waiting, waiting.requestID == requestID {
            waiting.timeout.cancel()
            pendingBundleResult = nil
        }
        let summary: String = switch status {
        case DiagnosticsStatus.ok:
            message.isEmpty ? "saved diagnostics bundle on the host" : "saved diagnostics bundle on the host: \(message)"
        case DiagnosticsStatus.busy:
            "the host is already assembling a diagnostics bundle"
        default:
            message.isEmpty ? "the host couldn't save the diagnostics bundle" : "diagnostics bundle failed: \(message)"
        }
        let cb = waiting?.onProgress
        let observer = onDiagnosticsProgress
        DispatchQueue.main.async {
            cb?(summary)
            if cb == nil || requestID != 0 {
                observer?(summary)
            }
        }
    }

    /// An upload in progress (`queue`-confined, like everything it touches).
    private struct LogUpload {
        struct Job {
            let name: String
            let bytes: [UInt8]
            let trackInLedger: Bool
        }
        let jobs: [Job]
        let totalBytes: Int
        var bundleRequestID: UInt32?
        let onFileSent: @Sendable (_ name: String, _ size: Int) -> Void
        let onProgress: @Sendable (String) -> Void
        var job = 0, offset = 0, sent = 0
        var uploadedNames: [String] = []

        init(jobs: [Job], bundleRequestID: UInt32?,
             onFileSent: @escaping @Sendable (String, Int) -> Void,
             onProgress: @escaping @Sendable (String) -> Void) {
            self.jobs = jobs
            self.totalBytes = jobs.reduce(0) { $0 + $1.bytes.count }
            self.bundleRequestID = bundleRequestID
            self.onFileSent = onFileSent
            self.onProgress = onProgress
        }
    }

    private struct PendingBundleResult {
        let requestID: UInt32
        let onProgress: @Sendable (String) -> Void
        let timeout: DispatchWorkItem
    }

    /// `queue`.
    private var logUpload: LogUpload?
    private var pendingBundleResult: PendingBundleResult?
    private static let logChunkBytes = 2 << 10
    private static let logChunkInterval = 0.125
    private static let bundleResultTimeoutS = 15.0

    /// `queue`. Send the next chunk of `logUpload` and schedule the one after.
    private func sendNextLogChunk() {
        guard var upload = logUpload else { return }
        let report = upload.onProgress
        guard upload.job < upload.jobs.count else {
            let uploadedNames = upload.uploadedNames
            let count = upload.jobs.count
            let kb = upload.totalBytes / 1024
            let bundleReq = upload.bundleRequestID
            logUpload = nil
            if let reqID = bundleReq, engine.sendDiagnosticsBundle(requestID: reqID, files: uploadedNames) {
                if reqID == 0 {
                    let timeout = DispatchWorkItem { [weak self] in
                        guard let self, let pending = self.pendingBundleResult, pending.requestID == 0 else { return }
                        self.pendingBundleResult = nil
                        let cb = pending.onProgress
                        DispatchQueue.main.async { cb("sent diagnostics to the host (timed out waiting for bundle confirmation)") }
                    }
                    pendingBundleResult = PendingBundleResult(requestID: 0, onProgress: report, timeout: timeout)
                    queue.asyncAfter(deadline: .now() + Self.bundleResultTimeoutS, execute: timeout)
                    DispatchQueue.main.async { report("assembling diagnostics bundle on the host…") }
                }
            } else {
                let done = "sent \(count) log(s), \(kb) KB, to the host"
                DispatchQueue.main.async { report(done) }
            }
            return
        }
        let current = upload.jobs[upload.job]
        let end = min(current.bytes.count, upload.offset + Self.logChunkBytes)
        guard engine.sendViewerLogChunk(name: current.name, offset: UInt32(upload.offset),
                                        total: UInt32(current.bytes.count),
                                        data: Array(current.bytes[upload.offset..<end])) else {
            logUpload = nil
            DispatchQueue.main.async { report("log upload stopped — session ended") }
            return
        }
        upload.sent += end - upload.offset
        upload.offset = end
        if upload.offset >= current.bytes.count {
            upload.uploadedNames.append(current.name)
            if current.trackInLedger {
                let fileSent = upload.onFileSent, size = current.bytes.count
                DispatchQueue.main.async { fileSent(current.name, size) }
            }
            upload.job += 1
            upload.offset = 0
        }
        if upload.sent % (32 << 10) < Self.logChunkBytes || upload.job == upload.jobs.count {
            let pct = upload.totalBytes == 0 ? 100 : upload.sent * 100 / upload.totalBytes
            DispatchQueue.main.async { report("sending logs to the host… \(pct)%") }
        }
        logUpload = upload
        let interval = logChunkIntervalOverride ?? Self.logChunkInterval
        queue.asyncAfter(deadline: .now() + interval) { [weak self] in
            self?.sendNextLogChunk()
        }
    }

    public func hostSupportsVirtualDisplay() -> Bool { session.hostSupportsVirtualDisplay() }

    public func hostSupportsWindowList() -> Bool { session.hostSupportsWindowList() }
    /// Ask the host to enumerate + send its window list.
    public func requestWindowList() { session.requestWindowList() }
    /// Pick a window (the host swaps its capture filter and re-HELLOs in
    /// place — see onGeometryChanged).
    public func selectWindow(_ id: UInt32) { session.selectWindow(id) }
    /// Display choice (§4.10): True when the host lists screens.
    public func hostSupportsDisplayList() -> Bool { session.hostSupportsDisplayList() }

    public func hostSupportsAV1() -> Bool { session.hostSupportsAV1() }
    public func hostSupportsGSC4() -> Bool { session.hostSupportsGSC4() }
    public func hostSupports10Bit() -> Bool { session.hostSupports10Bit() }
    public func hostSupportsHDR() -> Bool { session.hostSupportsHDR() }
    public func hostSupportsSurround51() -> Bool { session.hostSupportsSurround51() }
    public func hostSupportsSurround71() -> Bool { session.hostSupportsSurround71() }
    public func configuredColorMode() -> ColorMode { session.configuredColorMode() }
    /// Overview snapshots (§4.10): ask the host for a still of every offered display
    /// (long side at most `maxSide` px). Older hosts ignore the request.
    public func requestDisplaySnapshots(maxSide: UInt16 = 480) {
        session.requestDisplaySnapshots(maxSide: maxSide)
    }
    /// Remote unlock (§4.10): send the Mac password; the host types it with
    /// Return only if its session is on console and still locked.
    public func sendUnlockPassword(_ bytes: [UInt8]) {
        session.sendUnlockType(bytes)
    }

    /// Remote unlock (§4.10): send a `SecretBytes` password without intermediate
    /// `[UInt8]` copies; `secret` is wiped in place once queued onto the transport.
    public func sendUnlockPassword(_ secret: SecretBytes) {
        session.sendUnlockType(secret)
    }
    /// A screen choice is waiting for its answer.
    public func displaySelectPending() -> Bool { session.displaySelectPending() }
    /// 0 = ask for the list; else share that screen,
    /// with the host placing the pointer at `pointerAt` (global points) if given.
    public func selectDisplay(_ id: UInt32, pointerAt point: (x: Int32, y: Int32)? = nil) {
        if id != 0 {
            guard displayPicker.pick(id) else { return }
            onDisplayPickerChanged?()
        }
        session.selectDisplay(id, pointerAt: point)
    }
    /// A window-chrome action (fullscreen / resize / endSession).
    public func windowControl(action: UInt8, width: Int = 0, height: Int = 0) {
        session.windowControl(action: action, width: width, height: height)
    }

    /// Main thread: fired immediately when initial handshake configuration settles.
    public var onConfigured: ((TileGrid) -> Void)?
    /// Main thread: fired immediately when the configured canvas receives its first picture.
    public var onFirstPictureAvailable: (() -> Void)?
    /// In-session geometry change (re-HELLO on the live connection): the canvas
    /// was reconfigured to new dims without a reconnect. Fired on the main
    /// thread; the app opens or rebuilds the present surfaces to the new grid.
    public var onGeometryChanged: ((_ width: Int, _ height: Int) -> Void)?
    /// Active negotiated color mode (main thread).
    public private(set) var colorMode: ColorMode = .sRGB8
    /// Main thread: negotiated color mode changed.
    public var onColorModeChanged: ((ColorMode) -> Void)?

    /// Cursor as metadata: cursor state for the present-time composite (main thread).
    public var onCursorUpdate: (() -> Void)? // main thread
    public private(set) var cursorX = 0
    public private(set) var cursorY = 0
    public private(set) var cursorVisible = false
    public private(set) var cursorImage: CGImage?
    public private(set) var cursorHotspot = CGPoint.zero // image pixels
    /// The pointer image's pixels per point on the host (1 or 2): its size on screen is
    /// `cursorImage`'s pixels divided by this, whatever the picture's zoom.
    public private(set) var cursorScale: CGFloat = 1

    /// First-picture timing (see SessionMilestones): session start and
    /// transport-ready times (MonotonicClock µs), and whether the one-time
    /// `first_picture` line was taken (queue-confined).
    private var sessionStartUS: UInt64 = 0
    private var transportReadyUS: UInt64 = 0 // queue
    private var firstPictureTaken = false    // queue

    /// Queue only (the present path's blit hop). The engine's milestones the
    /// first time a blit carries content; nil afterwards.
    public func takeFirstPicture() -> SessionMilestones? {
        guard !firstPictureTaken, engine.milestones.firstContentUS != 0 else { return nil }
        firstPictureTaken = true
        return engine.milestones
    }

    /// Main thread: that blit is on glass. One line per session, every time
    /// in ms after session_start ("-" = never happened).
    public func logFirstPicture(_ m: SessionMilestones, presentedUS: UInt64) {
        let t0 = sessionStartUS
        func ms(_ us: UInt64) -> String { us == 0 || us < t0 ? "-" : String((us - t0) / 1000) }
        SessionLog.shared.write("first_picture",
            "presented_ms=\(ms(presentedUS)) ready_ms=\(ms(transportReadyUS)) hello_ms=\(ms(m.firstHelloUS))"
            + " hellos=\(m.hellos) configured_ms=\(ms(m.runningUS)) video_start_ms=\(ms(m.videoStartUS))"
            + " video_rx_ms=\(ms(m.firstVideoRxUS)) video_bytes=\(m.firstVideoBytes) video_sync=\(m.firstVideoSync ? 1 : 0)"
            + " video_decoded_ms=\(ms(m.firstVideoAppliedUS)) tile_ms=\(ms(m.firstTileUS)) keyframe_ms=\(ms(m.firstKeyframeUS))")
    }

    public func start() {
        sessionStartUS = MonotonicClock.nowUS
        SessionLog.shared.write("session_start", "\(sessionTarget)"
            + " host_fp=\(session.pinnedHostFingerprint.isEmpty ? "tofu" : String(session.pinnedHostFingerprint.prefix(16)))"
            + " viewer_fp=\(session.viewerFingerprint.prefix(16))"
            + " cursor=\(cursorMode)")
        startTelemetry()
        session.onStatus = { [weak self] text in self?.onStatus(text) }
        session.onTransportReady = { [weak self] in // queue
            guard let self else { return }
            if self.transportReadyUS == 0 { self.transportReadyUS = MonotonicClock.nowUS }
            if self.sessionActivity == nil, !self.pausedNow {
                self.sessionActivity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .latencyCritical],
                    reason: "glassact session active")
            }
        }
        session.onTransportEnded = { [weak self] in // queue
            self?.pendingBundleResult?.timeout.cancel()
            self?.pendingBundleResult = nil
            self?.logUpload = nil
            DispatchQueue.main.async { [weak self] in // nothing to pick until the next session's list
                guard let self else { return }
                self.sessionRunning = false
                self.requestedVirtualDisplayPointSize = nil
                self.displayPicker.sessionEnded()
                self.onDisplayPickerChanged?()
            }
            guard let self, let token = self.sessionActivity else { return }
            ProcessInfo.processInfo.endActivity(token)
            self.sessionActivity = nil
        }
        session.onCursorPos = { [weak self] x, y, visible in
            guard let self else { return }
            self.cursorX = x
            self.cursorY = y
            self.cursorVisible = visible
            self.onCursorUpdate?()
        }
        session.onCursorImage = { [weak self] image, hotspot, scale in
            guard let self else { return }
            self.cursorImage = image
            self.cursorHotspot = hotspot
            self.cursorScale = CGFloat(scale)
            self.onCursorUpdate?()
        }
        session.onClipboard = { [weak self] format, data in
            self?.agentDriver?.noteHostClipboard(format: format, data: data)
            self?.applyInboundClipboard(format, data)
        }
        session.onDisplayList = { [weak self] displays in
            guard let self else { return }
            self.displayPicker.received(displays)
            SessionLog.shared.write("display_list", "count=\(displays.count) shown=\(self.displayPicker.shownID)"
                + " visible=\(self.displayPicker.isVisible ? 1 : 0)")
            self.onDisplayList?(displays)
            self.onDisplayPickerChanged?()
        }
        session.onDisplaySelected = { [weak self] result in
            guard let self else { return }
            self.displayPicker.received(result)
            SessionLog.shared.write("display_selected", "requested=\(result.requestedID) status=\(result.status.rawValue)"
                + " shown=\(result.displayID) picture=\(result.pictureWidth)x\(result.pictureHeight)")
            self.onDisplaySelected?(result)
            self.onDisplayPickerChanged?()
        }
        session.onDisplaySnapshot = { [weak self] snapshot in self?.onDisplaySnapshot?(snapshot) }
        session.onTextFocus = { [weak self] focus in self?.onTextFocus?(focus) }
        session.onUnlockState = { [weak self] state in self?.onUnlockState?(state) }
        session.onHostEndpoints = { [weak self] endpoints in self?.onHostEndpoints?(endpoints) }
        session.onRunning = { [weak self] caps in
            guard let self else { return }
            self.sessionRunning = true
            if self.displayPicker.sessionStarted(hostLists: caps & WireCaps.displayList != 0) {
                self.session.selectDisplay(0)
            }
            if let grid = self.configuredGrid() {
                self.onConfigured?(grid)
            }
        }
        session.onFirstPictureAvailable = { [weak self] in
            self?.onFirstPictureAvailable?()
        }
        session.onWindowList = { [weak self] windows in
            self?.agentDriver?.noteWindowList(windows)
            self?.onWindowList?(windows)
        }
        session.onHostEndedSession = { [weak self] reason in self?.onHostEndedSession?(reason) }
        session.onIncompatibleHost = { [weak self] version in self?.onIncompatibleHost?(version) }
        session.onGeometryChanged = { [weak self] w, h in self?.onGeometryChanged?(w, h) }
        session.onColorModeChanged = { [weak self] mode in
            guard let self else { return }
            self.colorMode = mode
            self.onStatus("color mode: \(mode)")
            self.onColorModeChanged?(mode)
        }
        session.onConnectionFailed = { [weak self] in self?.onConnectionFailed?() }
        session.onHostKeyChanged = { [weak self] expected, presented in self?.onHostKeyChanged?(expected, presented) }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.startClipboardSync { [weak self] fmt, data in
                self?.session.sendClipboard(format: fmt, data: data)
            }
        }
        session.start()
    }

    /// Main thread. Deliberate end of the session: no onConnectionFailed.
    /// `bye`: why, for the host (`ViewerBye`).
    public func stop(bye: UInt8 = ViewerBye.disconnected) {
        stopTelemetry(reason: "stopped")
        clipboardTimer?.invalidate(); clipboardTimer = nil
        queue.async { [self] in
            pendingBundleResult?.timeout.cancel()
            pendingBundleResult = nil
            logUpload = nil
            if let token = sessionActivity {
                ProcessInfo.processInfo.endActivity(token)
                sessionActivity = nil
            }
        }
        session.stop(bye: bye)
    }

    /// Blocks (at most `timeout` s) until the connection has closed: lets a
    /// quitting Viewer's goodbye reach the host.
    public func waitUntilClosed(timeout: Double) { session.waitUntilClosed(timeout: timeout) }

    /// Main thread: the configured canvas grid, synchronously — waits for
    /// the apply queue, so only for one-off events (a geometry change), never
    /// for polling (use the async form).
    public func configuredGrid() -> TileGrid? { session.configuredGrid() }

    /// Main-thread poll: non-nil once the HELLO has configured the canvas.
    public func configuredGrid(_ done: @escaping @MainActor (TileGrid?) -> Void) { session.configuredGrid(done) }

    /// Main-thread poll: true once the canvas has any content.
    public func hasPicture(_ done: @escaping @MainActor (Bool) -> Void) { session.hasPicture(done) }

    /// Main-thread cache of the engine's PING-derived clock offset (the
    /// engine is queue-confined; the present path must not hop queues). Nil
    /// until the engine has one: a frame's capture time rides the Host's
    /// clock, so without it a latency sample is the two Macs' clock difference
    /// (days of uptime apart, which the window title showed for the first
    /// second or two of a session).
    public private(set) var hostClockOffsetUS: Int64?
    /// Main thread: an offset fetch is on its way back from the engine's queue.
    private var offsetFetchPending = false

    /// Shared A/V sync clock for lip-sync alignment and telemetry.
    public var avSyncClock: AVSyncClock { session.avSyncClock }

    /// Sends live `AUDIO_CONFIG` (`0x20`) to the Host without reconnecting.
    public func sendAudioConfig(_ config: AudioConfig) {
        session.sendAudioConfig(config)
    }

    /// Active audio playout & FEC telemetry (`nil` if audio is disabled or inactive).
    public func audioTelemetry() -> AudioSessionTelemetry? {
        session.audioTelemetry()
    }

    /// Feeds presented video region frame timestamps into the shared A/V sync clock.
    public func recordVideoPresent(captureUS: UInt64, presentedUS: UInt64) {
        session.avSyncClock.recordVideoPresent(captureUS: captureUS, presentedUS: presentedUS)
    }

    /// Called by the present path (main thread) as a frame flips, with its
    /// capture timestamps (the Host's clock) and the Viewer's `MonotonicClock`
    /// at the flip. Dropped until the clock offset is known, which this then
    /// fetches at once rather than at the next 2 s refresh.
    public func recordGlassToGlass(captureTimestampsUS: [UInt64], presentedUS: UInt64) {
        captureTimestampsUS.withUnsafeBufferPointer {
            recordGlassToGlass(captureTimestampsUS: $0, presentedUS: presentedUS)
        }
    }

    /// `glassact-bench present`: each present's capture timestamps (the Host's clock) and when it reached the glass.
    package var onPresentedCaptures: ((_ captureTimestampsUS: UnsafeBufferPointer<UInt64>, _ presentedUS: UInt64) -> Void)?

    package func recordGlassToGlass(captureTimestampsUS: UnsafeBufferPointer<UInt64>, presentedUS: UInt64) {
        guard !captureTimestampsUS.isEmpty else { return }
        onPresentedCaptures?(captureTimestampsUS, presentedUS)
        guard let offset = hostClockOffsetUS else {
            fetchHostClockOffset()
            return
        }
        let now = Int64(bitPattern: presentedUS)
        for ts in captureTimestampsUS {
            let g2g = now &- (Int64(bitPattern: ts) &+ offset)
            telemetryG2G.append(g2g > 0 ? UInt64(g2g) : 0)
        }
    }

    /// Capture → present latency per timestamp: the Viewer's time at the
    /// present minus the capture time moved onto the Viewer's clock (0 where
    /// the offset's error puts it before the capture).
    static func glassToGlassUS(captureTimestampsUS: [UInt64], presentedUS: UInt64, hostClockOffsetUS offset: Int64) -> [UInt64] {
        let now = Int64(bitPattern: presentedUS)
        return captureTimestampsUS.map {
            let g2g = now &- (Int64(bitPattern: $0) &+ offset)
            return g2g > 0 ? UInt64(g2g) : 0
        }
    }

    private func fetchHostClockOffset() {
        guard !offsetFetchPending else { return }
        offsetFetchPending = true
        queue.async { [weak self] in
            guard let self else { return }
            let offset = self.engine.hostClockOffsetEstimateUS
            DispatchQueue.main.async {
                self.offsetFetchPending = false
                if let offset { self.hostClockOffsetUS = offset }
            }
        }
    }

    /// Capture→present latency samples (µs).
    func recordGlassToGlass(_ samples: [UInt64]) {
        telemetryG2G.append(contentsOf: samples)
        g2gLock.lock()
        g2gSamplesUS.append(contentsOf: samples)
        if g2gSamplesUS.count > 5000 {
            g2gSamplesUS.removeFirst(g2gSamplesUS.count - 5000)
        }
        g2gLock.unlock()
        if Date().timeIntervalSince(lastG2GPrint) >= 2 {
            lastG2GPrint = Date()
            // Snapshot engine state on its queue: offset for the next g2g
            // window, stats for the diagnostic line.
            queue.async { [weak self] in
                guard let self else { return }
                let offset = self.engine.hostClockOffsetEstimateUS
                let s = self.engine.stats
                DispatchQueue.main.async { if let offset { self.hostClockOffsetUS = offset } }
                let codec = self.engine.activeVideoCodec.map(VideoCodec.name) ?? "off"
                let diag = "applied \(s.recordsApplied) · stale \(s.recordsStale)"
                    + " · deltas \(s.deltasApplied)/\(s.deltaBaseMisses) miss"
                    + " · reasm-exp \(s.reasmExpired) · scrolls \(s.scrollsApplied)"
                    + " · video \(s.videoFramesApplied) [\(codec)] · kf \(s.keyframesApplied)"
                    + " · cache \(s.cacheRefsApplied)/\(s.cacheRefMisses) miss"
                print("glassact-viewer: \(diag)")
                Self.log.notice("\(diag, privacy: .public)")
            }
            if let summary = glassToGlassSummary() {
                print("glassact-viewer: \(summary)")
                Self.log.notice("\(summary, privacy: .public)")
            }
        }
    }

    // Title-bar bandwidth/framerate: rates between consecutive samples of
    // the engine's counters. State is only touched on `queue`.
    private var bwLastBytes = 0
    private var bwLastVideoFrames = 0
    private var bwLastSampleUS: UInt64 = 0

    /// Received bandwidth + video framerate, plus the active codec — e.g.
    /// "623 KB/s · 42 fps (HEVC)". Computed on the apply queue, delivered on
    /// main: a `queue.sync` from the 1 s title poll would block the main
    /// thread on apply work up to 33 % of the time.
    public func bandwidthSummary(_ done: @escaping @MainActor (String?) -> Void) {
        queue.async { [self] in
            let line = bandwidthSummaryOnQueue()
            DispatchQueue.main.async { MainActor.assumeIsolated { done(line) } }
        }
    }

    /// `queue` only.
    private func bandwidthSummaryOnQueue() -> String? {
        do {
            let now = MonotonicClock.nowUS
            let bytes = engine.stats.bytesIn
            let frames = engine.stats.videoFramesApplied
            defer { bwLastBytes = bytes; bwLastVideoFrames = frames; bwLastSampleUS = now }
            guard bwLastSampleUS > 0, now > bwLastSampleUS, bytes >= bwLastBytes else { return nil }
            let dt = Double(now - bwLastSampleUS) / 1_000_000
            let kbps = Double(bytes - bwLastBytes) * 8 / dt / 1000
            var line = kbps >= 1000
                ? String(format: "%.1f Mbps", kbps / 1000)
                : String(format: "%.0f Kbps", kbps)
            if let codec = engine.activeVideoCodec {
                let fps = Double(frames - bwLastVideoFrames) / dt
                line += String(format: " · %.0f fps (%@)", fps.rounded(), VideoCodec.name(codec))
            }
            switch engine.colorMode {
            case .p3HDR10: line += " · HDR"
            case .p3_10: line += " · 10-bit"
            case .sRGB8, .p3_8: break
            }
            return line
        }
    }

    /// Median glass-to-glass latency, once there are enough samples.
    public func glassToGlassMedianMS() -> Double? {
        g2gLock.lock()
        let sorted = g2gSamplesUS.sorted()
        g2gLock.unlock()
        guard sorted.count >= 20 else { return nil }
        return Double(sorted[sorted.count / 2]) / 1000.0
    }

    public func glassToGlassSummary() -> String? {
        g2gLock.lock()
        let sorted = g2gSamplesUS.sorted()
        g2gLock.unlock()
        guard sorted.count >= 20 else { return nil }
        let p50 = sorted[sorted.count / 2]
        let p95 = sorted[min(sorted.count - 1, sorted.count * 95 / 100)]
        return String(format: "glass-to-glass p50 %.1f ms  p95 %.1f ms  (n=%d)",
                      Double(p50) / 1000.0, Double(p95) / 1000.0, sorted.count)
    }

    // MARK: - Session log telemetry (main thread)

    /// Main thread: a landed present — its blit cost and blit→flip delay.
    public func recordPresent(blitUS: UInt64, flipDelayUS: UInt64) {
        telemetryBlits.append(blitUS)
        telemetryFlipDelays.append(flipDelayUS)
    }

    package var stallProbeTimerForTesting: Timer? { stallProbe }
    package var telemetryTimerForTesting: Timer? { telemetryTimer }
    package var telemetryStallMaxUSForTesting: UInt64 { telemetryStallMaxUS }
    package var telemetryLastStallFireForTesting: UInt64 { telemetryLastStallFire }

    private func startTelemetry() {
        telemetryLastStallFire = SurfacePresenter.uptimeUS()
        // Stall probe: a 20 ms main-runloop timer can't fire while main is
        // blocked, so its lateness is main-thread unresponsiveness. Scheduled in
        // `.common` modes so `.eventTracking` menu tracking and window drags keep
        // firing the probe instead of logging false multi-second `main_stall_max_ms`.
        let probe = Timer(timeInterval: 0.02, repeats: true) { [weak self] timer in
            guard let self else {
                timer.invalidate()
                return
            }
            let now = SurfacePresenter.uptimeUS()
            let late = now > self.telemetryLastStallFire + 20_000 ? now - self.telemetryLastStallFire - 20_000 : 0
            self.telemetryLastStallFire = now
            self.telemetryStallMaxUS = max(self.telemetryStallMaxUS, late)
            if late > 50_000 { self.telemetryStalls50 += 1 }
            if late > 250_000 { self.telemetryStalls250 += 1 }
        }
        RunLoop.main.add(probe, forMode: .common)
        #if os(macOS)
        RunLoop.main.add(probe, forMode: RunLoop.Mode(rawValue: "NSEventTrackingRunLoopMode"))
        #else
        RunLoop.main.add(probe, forMode: RunLoop.Mode(rawValue: "UITrackingRunLoopMode"))
        #endif
        stallProbe = probe

        let timer = Timer(timeInterval: 5, repeats: true) { [weak self] timer in
            guard let self else {
                timer.invalidate()
                return
            }
            self.writeTelemetryLine()
        }
        RunLoop.main.add(timer, forMode: .common)
        #if os(macOS)
        RunLoop.main.add(timer, forMode: RunLoop.Mode(rawValue: "NSEventTrackingRunLoopMode"))
        #else
        RunLoop.main.add(timer, forMode: RunLoop.Mode(rawValue: "UITrackingRunLoopMode"))
        #endif
        telemetryTimer = timer
        telemetryLastUS = SurfacePresenter.uptimeUS()
    }

    private func stopTelemetry(reason: String) {
        guard telemetryTimer != nil else { return }
        writeTelemetryLine()
        stallProbe?.invalidate(); stallProbe = nil
        telemetryTimer?.invalidate(); telemetryTimer = nil
        g2gLock.lock()
        let all = g2gSamplesUS
        g2gLock.unlock()
        let s = queue.sync { engine.stats } // once, at session end
        SessionLog.shared.write("session_end", "reason=\(reason)"
            + " rx_bytes=\(s.bytesIn) dgrams=\(s.datagramsReceived) records_applied=\(s.recordsApplied)"
            + " video_frames=\(s.videoFramesApplied) keyframes=\(s.keyframesApplied)"
            + " malformed=\(s.malformedDatagrams) records_nacked=\(s.recordsRejectedNacked)"
            + " " + (LatencySummary(all)?.fields("g2g_session") ?? "g2g_session_n=0"))
    }

    /// Main thread, every 5 s: engine deltas (snapshotted on the apply
    /// queue) + this interval's present / latency / stall numbers.
    private func writeTelemetryLine() {
        let now = SurfacePresenter.uptimeUS()
        let seconds = Double(now - telemetryLastUS) / 1_000_000
        telemetryLastUS = now
        let g2g = LatencySummary(telemetryG2G)?.fields("g2g") ?? "g2g_n=0"
        let blit = LatencySummary(telemetryBlits)?.fields("blit") ?? "blit_n=0"
        let flip = LatencySummary(telemetryFlipDelays)?.fields("blit_to_flip") ?? "blit_to_flip_n=0"
        let stall = String(format: "main_stall_max_ms=%.1f main_stalls_50ms=%d main_stalls_250ms=%d",
                           Double(telemetryStallMaxUS) / 1000, telemetryStalls50, telemetryStalls250)
        let presents = telemetryBlits.count
        telemetryG2G.removeAll(keepingCapacity: true)
        telemetryBlits.removeAll(keepingCapacity: true)
        telemetryFlipDelays.removeAll(keepingCapacity: true)
        telemetryStallMaxUS = 0; telemetryStalls50 = 0; telemetryStalls250 = 0
        let local = "presents=\(presents) \(g2g) \(blit) \(flip) \(stall)"
            + " occluded=\(occluded ? 1 : 0) paused=\(pausedNow ? 1 : 0) presented_scale_pct=\(lastSentScalePct)"
        let previous = telemetryPrevStats
        queue.async { [weak self] in
            guard let self else { return }
            let stats = self.engine.stats
            let offset = self.engine.hostClockOffsetEstimateUS.map { String(format: "%.1f", Double($0) / 1000) } ?? "na"
            let codec = self.engine.activeVideoCodec.map(VideoCodec.name) ?? "off"
            let grid = self.engine.grid.map { "\($0.width)x\($0.height)" } ?? "none"
            let engineFields = stats.intervalFields(since: previous ?? ViewerStats(), seconds: seconds)
            DispatchQueue.main.async {
                self.telemetryPrevStats = stats
                SessionLog.shared.write("stats", String(format: "interval_s=%.1f", seconds)
                    + " \(engineFields) \(local) codec=\(codec) canvas=\(grid) host_offset_ms=\(offset)")
            }
        }
    }

    /// Snapshot the current rendered picture and encode a compact JPEG thumbnail off the main
    /// thread (never called on the per-frame hot path). Delivers `nil` when no picture is ready
    /// or the frame is blank.
    public func captureThumbnail(completion: @escaping @Sendable @MainActor (Data?) -> Void) {
        let engine = self.engine
        queue.async {
            guard let frame = ScreenFrame.capture(engine) else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            DispatchQueue.global(qos: .utility).async {
                let jpeg = HostThumbnail.encodeJPEG(from: frame)
                DispatchQueue.main.async { completion(jpeg) }
            }
        }
    }
}

/// A device's clipboard as the session syncs it (main thread). The Mac's
/// leaves a password manager's concealed items out (§13); an iPad's shares
/// nothing outward, since reading the clipboard there asks the person
/// each time.
public protocol ViewerPasteboard: AnyObject {
    /// Bumped by every change, this app's own writes included.
    var changeCount: Int { get }
    /// The text to send the host, or nil: none, or not to be shared.
    func shareableText() -> String?
    /// The host's clipboard text, replacing this device's.
    func setText(_ text: String)
}
