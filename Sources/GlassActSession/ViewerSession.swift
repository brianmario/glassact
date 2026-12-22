public import CoreGraphics
public import Dispatch
import Foundation
#if os(macOS)
import SystemConfiguration
#endif
public import GlassActCore
public import GlassActTransport
public import Security
public import GlassActWire

/// One viewer's connection to a host: QUICTransport → ViewerEngine, the 4 ms
/// tick, the connect/liveness watchdog, and how the session ended. Shared by
/// the Viewer app (which adds presenting, telemetry and clipboard sync) and
/// the headless `glassact` agent daemon (which adds nothing visible at all).
///
/// Concurrency (§8): queue-confined, not actor-isolated. The engine lives on
/// `queue` (the transport callback queue doubles as the §5 applyQueue);
/// callbacks documented "main" hop there explicitly. `@unchecked Sendable`
/// so those hops compile under Swift 6 without actors in the apply path.
public final class ViewerSession: @unchecked Sendable {
    public struct Options: Sendable {
        /// Advertise WireCaps.cursor: the host sends the pointer as metadata
        /// instead of burning it into pixels.
        public var cursorMetadata: Bool
        /// Advertise video regions. Off, the host sends only lossless tiles —
        /// every settled pixel is exact (what an agent wants).
        public var video: Bool
        /// Opt into playback of the Host's system output. Off for headless sessions.
        public var systemAudio: Bool
        /// Maximum audio channel layout advertised to the Host (§3.8). Defaults to `.stereo`.
        public var audioChannelLayout: AudioChannelLayout
        /// User-selected Opus bitrate preset (scaled to negotiated channel layout).
        public var audioBitratePreset: AudioBitratePreset
        /// Preferred Opus packet frame duration (10 ms standard or 5 ms low-latency).
        public var audioFrameDuration: AudioFrameDuration
        /// Adaptive audio FEC mode (`.automatic` = 0 % tax on clean LAN).
        public var audioFECMode: AudioFECMode
        /// Optional explicit bitrate override in bits/sec (`0` uses `audioBitratePreset`).
        public var audioBitrateOverrideBPS: UInt32
        /// What video is decoded with and offered (§4.6): HEVC, and AV1 when
        /// the user opted in. The Host prefers AV1 whenever it's offered. The
        /// apps pass `ViewerVideoDecoders.glassAct(av1:)` (GlassActAV1Decode),
        /// with Glass Act's own AV1 decoder where VideoToolbox has none; this
        /// target doesn't link it.
        public var videoDecoders: ViewerVideoDecoders

        /// Sent to the host (VIEWER_INFO) so its approved-viewers list can
        /// name this computer. Empty = say nothing.
        public var deviceName: String

        /// Requested color capability bits (`WireCaps.colorP3`, `color10Bit`,
        /// `colorHDR`, §3.2 / §3.8). Default `0` (sRGB 8-bit) keeps headless
        /// sessions and agents on classic 8-bit BGRA sRGB.
        public var requestedColorCaps: UInt32

        public init(cursorMetadata: Bool = true, video: Bool = true, systemAudio: Bool = false,
                    audioChannelLayout: AudioChannelLayout = .stereo,
                    audioBitratePreset: AudioBitratePreset = .balanced,
                    audioFrameDuration: AudioFrameDuration = .ms10,
                    audioFECMode: AudioFECMode = .automatic,
                    audioBitrateOverrideBPS: UInt32 = 0,
                    videoDecoders: ViewerVideoDecoders = .videoToolbox(av1: false),
                    deviceName: String = ViewerSession.computerName,
                    requestedColorCaps: UInt32 = 0) {
            self.cursorMetadata = cursorMetadata
            self.video = video
            self.systemAudio = systemAudio
            self.audioChannelLayout = audioChannelLayout
            self.audioBitratePreset = audioBitratePreset
            self.audioFrameDuration = audioFrameDuration
            self.audioFECMode = audioFECMode
            self.audioBitrateOverrideBPS = audioBitrateOverrideBPS
            self.videoDecoders = videoDecoders
            self.deviceName = deviceName
            self.requestedColorCaps = requestedColorCaps
        }

        package var resolvedAudioConfig: AudioConfig {
            AudioConfig(
                bitrateBPS: audioBitrateOverrideBPS,
                frameDuration: audioFrameDuration,
                fecMode: audioFECMode
            )
        }
    }

    /// "Alex’s MacBook Air" — this Mac's name from Sharing settings. Empty
    /// on iPadOS, where the device's name is UIKit's (the app passes it).
    public static var computerName: String {
        #if os(macOS)
        (SCDynamicStoreCopyComputerName(nil, nil) as String?) ?? Host.current().localizedName ?? ""
        #else
        ""
        #endif
    }

    public let queue: DispatchQueue
    public let engine: ViewerEngine
    /// Shared A/V sync clock aligning audio playout onto active video presentation without stalling video.
    public let avSyncClock = AVSyncClock()
    private let audioPlayer: SystemAudioPlayer?

    /// Status lines for logs and UI. Called on `queue` or main.
    public var onStatus: @Sendable (String) -> Void = { _ in }
    /// `queue`: the transport came up (each dial).
    public var onTransportReady: (() -> Void)?
    /// `queue`: the transport ended (failed, cancelled, or stopped).
    public var onTransportEnded: (() -> Void)?
    /// Main: the dial or session was lost — the owner decides whether to redial.
    public var onConnectionFailed: (() -> Void)?
    /// Main: a pinned host presented a different key. The session is over;
    /// onConnectionFailed does NOT fire (redialing can't help).
    public var onHostKeyChanged: ((_ expected: String, _ presented: String) -> Void)?
    /// Main: the host's pickable-window snapshot.
    public var onWindowList: (([WireWindow]) -> Void)?
    /// The host's screen list (main thread).
    public var onDisplayList: (([WireDisplay]) -> Void)?
    /// The answer to each screen choice (main
    /// thread), in order. A choice still waiting when the connection ends is
    /// answered `.connectionLost`.
    public var onDisplaySelected: ((WireDisplaySelection) -> Void)?
    /// Overview snapshots (§4.10): one display's still (main thread).
    public var onDisplaySnapshot: ((WireDisplaySnapshot) -> Void)?
    /// Text focus (§4.10): where typing goes on the host (main thread).
    public var onTextFocus: ((WireTextFocus) -> Void)?
    /// Remote unlock (§4.10): UNLOCK_STATE (main thread).
    public var onUnlockState: ((UInt8) -> Void)?
    /// Host endpoint advertisement (`HOST_ENDPOINTS`, `0x25`, main thread).
    public var onHostEndpoints: (([WireHostEndpoint]) -> Void)?
    /// Main thread: the session runs (once a connection), with the host's caps.
    public var onRunning: ((_ hostCaps: UInt32) -> Void)?
    /// Main thread: the configured canvas received its first applied picture.
    public var onFirstPictureAvailable: (() -> Void)?
    /// `queue`: the choice sent and not yet answered, and the one waiting behind
    /// it (a newer one replaces an older waiting one). Selections are serialized.
    private var displaySelectInFlight: (id: UInt32, point: (x: Int32, y: Int32)?)?
    private var displaySelectQueued: (id: UInt32, point: (x: Int32, y: Int32)?)?
    /// Main: the host ended the session on purpose — show why, don't redial.
    public var onHostEndedSession: ((String) -> Void)?
    /// Main thread: the host runs a different build (its wire version);
    /// redialing can't help until one side updates.
    public var onIncompatibleHost: ((_ hostVersion: UInt8) -> Void)?
    /// Main: in-session geometry change (the canvas was reconfigured).
    public var onGeometryChanged: ((_ width: Int, _ height: Int) -> Void)?
    /// Main: negotiated color mode changed (on HELLO or in-session color fallback/upgrade).
    public var onColorModeChanged: ((ColorMode) -> Void)?
    /// Main: pointer position (canvas pixels) and visibility, metadata mode.
    public var onCursorPos: ((_ x: Int, _ y: Int, _ visible: Bool) -> Void)?
    /// Main: pointer image and hotspot (image pixels), metadata mode.
    /// `scale`: the image's pixels per point on the host (CURSOR_IMAGE's), so the pointer can be
    /// drawn at its own size.
    public var onCursorImage: ((_ image: CGImage, _ hotspot: CGPoint, _ scale: Int) -> Void)?
    /// Main: the host's clipboard changed (format 1 = UTF-8 text).
    public var onClipboard: ((_ format: UInt8, _ data: [UInt8]) -> Void)?

    /// Main, valid inside onConnectionFailed: why the dial ended, and whether
    /// it looked like a host waiting on its user to approve this viewer.
    public private(set) var lastFailureReason = ""
    public private(set) var lastFailureAwaitsApproval = false

    /// The host key this dial saw (trust on first use, changed-key reports).
    public var observedHostFingerprint: String? { transport.observedHostFingerprint }
    public let pinnedHostFingerprint: String
    public let viewerFingerprint: String
    public let target: String

    private let transport: any ViewerSessionTransport
    private let deliversOnQueue: Bool
    private var tickTimer: (any DispatchSourceTimer)?
    /// Connect deadline + host liveness. `queue`.
    private var watchdog = ViewerSessionWatchdog(dialStartUS: MonotonicClock.nowUS)
    // `queue`. `stopped` is set by a deliberate stop(), ahead of the
    // transport's own teardown block, so its `.cancelled` isn't mistaken for
    // a lost connection; `failureReported` makes onConnectionFailed fire once.
    private var stopped = false
    private var failureReported = false
    private var everReady = false
    private var connectTimedOut = false
    private var alreadyApproved = false
    /// Signalled when the transport reaches its terminal state.
    private let closed = DispatchSemaphore(value: 0)

    /// `identity`: this viewer's certificate (mutual TLS) — the host admits
    /// only fingerprints its user approved. `fingerprint` pins the host;
    /// empty = trust on first use.
    /// `datagramPort`: the host's datagram listener when it isn't `port + 1`
    /// (tests bind both to random ports).
    public convenience init(host: String, port: UInt16, fingerprint: String, identity: SecIdentity?,
                            datagramPort: UInt16? = nil, boundInterfaceIndex: UInt32 = 0,
                            options: Options = Options()) {
        let queue = DispatchQueue(label: "glassact.viewer.apply", qos: .userInteractive)
        let quic = QUICTransport.connect(host: host, port: port, fingerprint: fingerprint,
                                         datagramPort: datagramPort, identity: identity,
                                         boundInterfaceIndex: boundInterfaceIndex, queue: queue)
        let viewerFP = identity.flatMap { try? QUICIdentity.fingerprint(of: $0) } ?? ""
        self.init(transport: quic, queue: queue, deliversOnQueue: true,
                  target: "host=\(host) port=\(port)",
                  pinnedHostFingerprint: fingerprint, viewerFingerprint: viewerFP,
                  options: options)
    }

    /// Creates a viewer session over any `ViewerSessionTransport` (§6, #42),
    /// such as `InProcTransport` or an embedder's own channel (WebRTC, custom
    /// QUIC, SFU) without requiring Glass Act's TLS identity.
    ///
    /// - Parameter deliversOnQueue: Pass `true` only when `transport` guarantees
    ///   all inbound callbacks (`onControl`, `onDatagram`, `onVideo`,
    ///   `onVideoReset`, `onState`) already run on `queue` (avoids an extra
    ///   dispatch hop on the hot path). Default `false` hops onto `queue` safely.
    public init(transport: any ViewerSessionTransport,
                queue: DispatchQueue = DispatchQueue(label: "glassact.viewer.apply", qos: .userInteractive),
                deliversOnQueue: Bool = false,
                target: String = "custom",
                pinnedHostFingerprint: String = "",
                viewerFingerprint: String = "",
                options: Options = Options()) {
        self.queue = queue
        self.transport = transport
        self.deliversOnQueue = deliversOnQueue
        self.pinnedHostFingerprint = QUICIdentity.normalize(pinnedHostFingerprint)
        self.viewerFingerprint = viewerFingerprint
        self.target = target
        engine = ViewerEngine(transport: transport, videoDecoders: options.video ? options.videoDecoders : nil,
                              advertiseCursor: options.cursorMetadata,
                              advertiseLossyTiles: options.video)
        engine.deviceName = options.deviceName
        engine.requestedColorCaps = options.requestedColorCaps
        if options.systemAudio {
            let player = SystemAudioPlayer(
                channelLayout: options.audioChannelLayout,
                initialConfig: options.resolvedAudioConfig,
                initialBitratePreset: options.audioBitratePreset,
                adaptive: true,
                avSyncClock: avSyncClock
            )
            player.attach(to: engine, engineQueue: queue)
            audioPlayer = player
        } else {
            audioPlayer = nil
        }
    }

    /// Sends live `AUDIO_CONFIG` (`0x20`) to the Host without reconnecting.
    public func sendAudioConfig(_ config: AudioConfig) {
        queue.async { [engine] in
            engine.sendAudioConfig(config)
        }
    }

    /// Snapshot of active audio playout & FEC telemetry (`nil` if audio is disabled or inactive).
    public func audioTelemetry() -> AudioSessionTelemetry? {
        audioPlayer?.telemetrySnapshot()
    }

    /// The short code both screens show for this host/viewer pair, once the
    /// host's key is known.
    public func verificationCode() -> String? {
        let host = observedHostFingerprint ?? (pinnedHostFingerprint.isEmpty ? nil : pinnedHostFingerprint)
        guard let host, !viewerFingerprint.isEmpty else { return nil }
        return QUICIdentity.verificationCode(hostFingerprint: host, viewerFingerprint: viewerFingerprint)
    }

    public func transportFailReason() -> String { transport.lastFailReason }

    /// Current transport-level RTT estimate (`smoothedUS`, `minUS`), if available.
    public var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? { transport.transportRTT }

    /// Seamlessly migrates the active transport onto a verified direct-LAN endpoint (`host:port`),
    /// delivering `completion` on the main thread.
    public func migratePath(
        toHost host: String,
        port: UInt16,
        boundInterfaceIndex: UInt32 = 0,
        completion: @escaping @Sendable (Bool) -> Void
    ) {
        transport.migratePath(toHost: host, port: port, boundInterfaceIndex: boundInterfaceIndex) { ok in
            DispatchQueue.main.async { completion(ok) }
        }
    }

    public func start() {
        let engine = self.engine
        engine.onFailed = { [weak self] reason in
            // Terminal engine failure (engine queue): tear the transport
            // down; its terminal state drives the owner's reconnect.
            self?.onStatus("session failed — \(reason)")
            self?.closeTransport(bye: ViewerBye.sessionFailed)
        }
        engine.onCursorPos = { [weak self] x, y, visible in
            DispatchQueue.main.async { self?.onCursorPos?(x, y, visible) }
        }
        engine.onCursorImage = { [weak self] w, h, hx, hy, scale, bgra in
            var bytes = bgra
            let image: CGImage? = bytes.withUnsafeMutableBytes { buf in
                guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h,
                                          bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                            | CGBitmapInfo.byteOrder32Little.rawValue)
                else { return nil }
                return ctx.makeImage()
            }
            guard let image else { return }
            let box = UnsafeSendable(image)
            DispatchQueue.main.async { self?.onCursorImage?(box.value, CGPoint(x: hx, y: hy), max(1, scale)) }
        }
        engine.onClipboard = { [weak self] format, data in
            DispatchQueue.main.async { self?.onClipboard?(format, data) }
        }
        engine.onDisplayList = { [weak self] displays in
            DispatchQueue.main.async { self?.onDisplayList?(displays) }
        }
        engine.onDisplaySnapshot = { [weak self] snapshot in
            DispatchQueue.main.async { self?.onDisplaySnapshot?(snapshot) }
        }
        engine.onTextFocus = { [weak self] focus in
            DispatchQueue.main.async { self?.onTextFocus?(focus) }
        }
        engine.onUnlockState = { [weak self] state in
            DispatchQueue.main.async { self?.onUnlockState?(state) }
        }
        engine.onHostEndpoints = { [weak self] endpoints in
            DispatchQueue.main.async { self?.onHostEndpoints?(endpoints) }
        }
        engine.onRunning = { [weak self] caps in
            DispatchQueue.main.async { self?.onRunning?(caps) }
        }
        engine.onFirstPictureAvailable = { [weak self] in
            DispatchQueue.main.async { self?.onFirstPictureAvailable?() }
        }
        engine.onDisplaySelected = { [weak self] result in // engine queue = `queue`
            guard let self else { return }
            self.displaySelectInFlight = nil
            DispatchQueue.main.async { self.onDisplaySelected?(result) }
            if let next = self.displaySelectQueued {
                self.displaySelectQueued = nil
                self.sendDisplaySelectNow(next.id, next.point)
            }
        }
        engine.onWindowList = { [weak self] windows in
            DispatchQueue.main.async { self?.onWindowList?(windows) }
        }
        engine.onHostEndedSession = { [weak self] reason in
            DispatchQueue.main.async { self?.onHostEndedSession?(reason) }
        }
        engine.onIncompatibleHost = { [weak self] version in
            DispatchQueue.main.async { self?.onIncompatibleHost?(version) }
        }
        engine.onGeometryChanged = { [weak self] w, h in
            DispatchQueue.main.async { self?.onGeometryChanged?(w, h) }
        }
        engine.onColorModeChanged = { [weak self] mode in
            DispatchQueue.main.async { self?.onColorModeChanged?(mode) }
        }
        // Weak: the engine holds the transport, so strong captures here would
        // form an engine ↔ transport cycle that leaks a whole session (canvas,
        // cache, VT session) per reconnect. (The transport also drops its
        // callbacks at teardown.)
        if deliversOnQueue {
            transport.onControl = { [weak engine] data in
                engine?.handleControl(data, nowUS: MonotonicClock.nowUS)
            }
            transport.onDatagram = { [weak engine] data in
                engine?.handleDatagram(data, nowUS: MonotonicClock.nowUS)
            }
            transport.onVideo = { [weak engine] data in
                engine?.handleVideo(data, nowUS: MonotonicClock.nowUS)
            }
            transport.onVideoReset = { [weak engine] in
                engine?.resetVideoStream()
            }
            transport.onState = { [weak self] state in
                self?.handleTransportState(state)
            }
        } else {
            let q = queue
            transport.onControl = { [weak engine] data in
                let now = MonotonicClock.nowUS
                q.async { engine?.handleControl(data, nowUS: now) }
            }
            transport.onDatagram = { [weak engine] data in
                let now = MonotonicClock.nowUS
                q.async { engine?.handleDatagram(data, nowUS: now) }
            }
            transport.onVideo = { [weak engine] data in
                let now = MonotonicClock.nowUS
                q.async { engine?.handleVideo(data, nowUS: now) }
            }
            transport.onVideoReset = { [weak engine] in
                q.async { engine?.resetVideoStream() }
            }
            transport.onState = { [weak self] state in
                q.async { self?.handleTransportState(state) }
            }
        }
        transport.start()

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(4)) // ACK cadence resolution (§3.5)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let now = MonotonicClock.nowUS
            self.engine.tick(nowUS: now)
            // Each ends the dial/session via cancel → .cancelled → redial.
            switch self.watchdog.check(self.engine, nowUS: now) {
            case .ok:
                break
            case .connectTimedOut:
                self.connectTimedOut = true
                self.onStatus("connect timed out — retrying")
                self.transport.cancel()
            case .hostUnresponsive:
                self.onStatus("host unresponsive (nothing for "
                              + "\(ViewerSessionWatchdog.livenessTimeoutUS / 1_000_000) s) — reconnecting")
                self.closeTransport(bye: ViewerBye.hostUnresponsive)
            }
        }
        timer.resume()
        tickTimer = timer
    }

    /// `queue` only.
    private func handleTransportState(_ state: TransportState) {
        switch state {
        case .connecting:
            onStatus("connecting…")
        case .ready:
            watchdog.transportReady(nowUS: MonotonicClock.nowUS)
            everReady = true
            onTransportReady?()
            onStatus("connected — waiting for HELLO")
        case .failed, .cancelled:
            engine.stopAudio()
            closed.signal()
            tickTimer?.cancel()
            tickTimer = nil
            onTransportEnded?()
            failPendingDisplaySelects()
            guard !failureReported else { return }
            failureReported = true
            switch ViewerSessionEnd.classify(
                stopped: stopped, everReady: everReady,
                pinnedHostFingerprint: pinnedHostFingerprint,
                observedHostFingerprint: observedHostFingerprint,
                failReason: transportFailReason(), verificationCode: verificationCode(),
                connectTimedOut: connectTimedOut, alreadyApproved: alreadyApproved) {
            case .stopped:
                break
            case let .hostKeyChanged(expected, presented):
                onStatus("host key changed — expected \(expected.prefix(12))…, got \(presented.prefix(12))…")
                DispatchQueue.main.async { self.onHostKeyChanged?(expected, presented) }
            case let .lost(reason, hint):
                onStatus("connection failed" + (reason.isEmpty ? "" : " — \(reason)")
                              + (hint.map { " — \($0)" } ?? ""))
                DispatchQueue.main.async {
                    self.lastFailureReason = reason
                    self.lastFailureAwaitsApproval = hint != nil
                    self.onConnectionFailed?()
                }
            }
        }
    }

    /// Deliberate end of the session: no onConnectionFailed. Any thread.
    /// `bye`: why, for the host (`ViewerBye`) — its user left, not a drop.
    public func stop(bye: UInt8 = ViewerBye.disconnected) {
        queue.async { [self] in
            // Ordered ahead of the transport's teardown block (same queue),
            // so its .cancelled sees `stopped`.
            stopped = true
            engine.stopAudio()
            tickTimer?.cancel()
            tickTimer = nil
        }
        closeTransport(bye: bye)
    }

    /// Blocks until the connection has closed, at most `timeout` seconds:
    /// lets a quitting app's VIEWER_BYE reach the host. Not on `queue`.
    @discardableResult
    public func waitUntilClosed(timeout: Double) -> Bool {
        closed.wait(timeout: .now() + timeout) == .success
    }

    /// Tells the host why (VIEWER_BYE, the control stream's last message),
    /// then closes, giving the host a moment to hang up first.
    private func closeTransport(bye: UInt8) {
        transport.close(after: Data(ControlMessage.viewerBye(reason: bye).encoded()))
    }

    // MARK: - Viewer → host (any thread → engine queue)

    /// Remote input, canvas pixels (see ControlMessage.input).
    public func sendInput(kind: UInt8, x: Int, y: Int, a: Int, b: Int) {
        queue.async { [weak self] in
            self?.engine.sendInput(kind: kind, x: x, y: y, a: a, b: b)
        }
    }

    /// Handshake geometry — set BEFORE the HELLO lands.
    public func setRequestedGeometry(mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int) {
        queue.async { [weak self] in
            self?.engine.requestedGeometry = (mode, widthPoints, heightPoints, scale)
        }
    }

    /// Lazy handshake geometry resolver invoked on `queue` when a non-`geometryFinal` `HELLO`
    /// arrives, receiving `transport.observedHostFingerprint`.
    public func setRequestedGeometryResolver(
        _ resolver: (@Sendable (_ observedHostFingerprint: String?) -> (mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int)?)?
    ) {
        queue.async { [weak self] in
            guard let self else { return }
            if let resolver {
                let transport = self.transport
                self.engine.resolveRequestedGeometry = { [weak transport] in
                    resolver(transport?.observedHostFingerprint)
                }
            } else {
                self.engine.resolveRequestedGeometry = nil
            }
        }
    }

    /// Marks whether the host has already confirmed this viewer's identity is approved,
    /// suppressing misleading `"new viewer? Allow it on the host..."` hints on redial timeouts.
    public func setViewerAlreadyApproved(_ approved: Bool) {
        queue.async { [weak self] in
            self?.alreadyApproved = approved
        }
    }

    /// In-session RESIZE request.
    public func requestResize(mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int) {
        queue.async { [weak self] in
            self?.engine.requestResize(mode: mode, widthPoints: widthPoints,
                                       heightPoints: heightPoints, scale: scale)
        }
    }

    public func sendClipboard(format: UInt8, data: [UInt8]) {
        queue.async { [weak self] in self?.engine.sendClipboard(format: format, data: data) }
    }

    /// Ask the host to enumerate and send its window list.
    public func requestWindowList() {
        queue.async { [weak self] in self?.engine.sendWindowSelect(windowID: 0) }
    }

    /// Overview snapshots (§4.10): ask the host for a still of every offered display.
    public func requestDisplaySnapshots(maxSide: UInt16) {
        queue.async { [weak self] in self?.engine.sendDisplaySnapshotRequest(maxSide: maxSide) }
    }

    /// Remote unlock (§4.10): send the Mac password (typed only if on console and still locked).
    public func sendUnlockType(_ bytes: [UInt8]) {
        queue.async { [weak self] in self?.engine.sendUnlockType(bytes) }
    }

    /// Remote unlock (§4.10): send a `SecretBytes` password without intermediate `[UInt8]`
    /// copies, wiping `secret` in place once queued onto the transport.
    public func sendUnlockType(_ secret: SecretBytes) {
        queue.async { [weak self] in
            defer { secret.wipe() }
            self?.engine.sendUnlockType(secret)
        }
    }

    /// Share this screen (0 = just send the
    /// list); with a point, the host places the pointer there (global points).
    /// A real screen choice is serialized: while one waits for its
    /// DISPLAY_SELECTED, the next waits (only the newest), then goes.
    public func selectDisplay(_ id: UInt32, pointerAt point: (x: Int32, y: Int32)? = nil) {
        queue.async { [weak self] in
            guard let self else { return }
            if id == 0 {
                self.engine.sendDisplaySelect(displayID: 0)
            } else if let waiting = self.displaySelectInFlight {
                if let dropped = self.displaySelectQueued {
                    self.onStatus("screen choice \(dropped.id) replaced by \(id) while \(waiting.id) is pending")
                }
                self.displaySelectQueued = (id, point)
            } else {
                self.sendDisplaySelectNow(id, point)
            }
        }
    }

    /// `queue`.
    private func sendDisplaySelectNow(_ id: UInt32, _ point: (x: Int32, y: Int32)?) {
        guard engine.state == .running else {
            let result = WireDisplaySelection(requestedID: id, status: .connectionLost, displayID: 0)
            DispatchQueue.main.async { self.onDisplaySelected?(result) }
            return
        }
        displaySelectInFlight = (id, point)
        engine.sendDisplaySelect(displayID: id, placePointer: point != nil, x: point?.x ?? 0, y: point?.y ?? 0)
    }

    /// `queue`: the connection ended; answer what was waiting.
    private func failPendingDisplaySelects() {
        let ids = [displaySelectInFlight?.id, displaySelectQueued?.id].compactMap { $0 }
        displaySelectInFlight = nil
        displaySelectQueued = nil
        guard !ids.isEmpty else { return }
        DispatchQueue.main.async {
            for id in ids {
                self.onDisplaySelected?(WireDisplaySelection(requestedID: id, status: .connectionLost, displayID: 0))
            }
        }
    }

    /// True while a screen choice waits for its answer (`queue`-safe from any thread).
    public func displaySelectPending() -> Bool {
        queue.sync { displaySelectInFlight != nil || displaySelectQueued != nil }
    }

    public func hostSupportsDisplayList() -> Bool {
        queue.sync { engine.hostCaps & WireCaps.displayList != 0 }
    }

    /// Share one window (0 = back to the whole display).
    public func selectWindow(_ id: UInt32) {
        queue.async { [weak self] in self?.engine.sendWindowSelect(windowID: id) }
    }

    /// A window-chrome action (fullscreen / resize / endSession).
    public func windowControl(action: UInt8, width: Int = 0, height: Int = 0) {
        queue.async { [weak self] in
            self?.engine.sendWindowControl(action: action,
                                           width: UInt16(clamping: width),
                                           height: UInt16(clamping: height))
        }
    }

    // MARK: - Reads

    public func hostSupportsVirtualDisplay() -> Bool {
        queue.sync { engine.hostCaps & WireCaps.virtualDisplay != 0 }
    }

    public func hostSupportsWindowList() -> Bool {
        queue.sync { engine.hostCaps & WireCaps.windowList != 0 }
    }

    public func hostSupportsAV1() -> Bool {
        queue.sync { engine.hostCaps & (WireCaps.videoAV1 | WireCaps.videoAV1GlassAct) != 0 }
    }

    public func hostSupportsGSC4() -> Bool {
        queue.sync { engine.hostOfferedVideoCaps & WireCaps.videoGSC4 != 0 }
    }

    public func hostSupports10Bit() -> Bool {
        queue.sync { engine.hostOfferedColorCaps & (WireCaps.colorP3 | WireCaps.color10Bit) == (WireCaps.colorP3 | WireCaps.color10Bit) }
    }

    public func hostSupportsHDR() -> Bool {
        queue.sync { engine.hostOfferedColorCaps & WireCaps.colorAll == WireCaps.colorAll }
    }

    public func hostSupportsSurround51() -> Bool {
        queue.sync {
            let need = WireCaps.systemAudio | WireCaps.audioOpus51
            return engine.hostCaps & need == need
        }
    }

    public func hostSupportsSurround71() -> Bool {
        queue.sync {
            let need = WireCaps.systemAudio | WireCaps.audioOpus71
            return engine.hostCaps & need == need
        }
    }

    /// The negotiated canvas color mode, synchronously.
    public func configuredColorMode() -> ColorMode {
        queue.sync { engine.colorMode }
    }

    /// The configured canvas grid, synchronously — waits for the apply
    /// queue, so only for one-off events, never for polling.
    public func configuredGrid() -> TileGrid? {
        queue.sync { engine.grid }
    }

    /// Main-thread poll: non-nil once the HELLO has configured the canvas.
    /// Read on the apply queue, delivered on main.
    public func configuredGrid(_ done: @escaping @MainActor (TileGrid?) -> Void) {
        queue.async { [engine] in
            let grid = engine.grid
            DispatchQueue.main.async { MainActor.assumeIsolated { done(grid) } }
        }
    }

    /// Main-thread poll: true once real content (a tile, keyframe or video
    /// frame) has reached the current canvas grid, so a window shown now isn't
    /// black or a stale placeholder from before an in-session reconfigure.
    public func hasPicture(_ done: @escaping @MainActor (Bool) -> Void) {
        queue.async { [engine] in
            let ready = engine.hasCurrentPicture
            DispatchQueue.main.async { MainActor.assumeIsolated { done(ready) } }
        }
    }
}

/// Carries a non-Sendable value across a queue hop the code has proven safe
/// (immutable after the hop, single consumer).
struct UnsafeSendable<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
