import Accelerate
import Darwin
public import Foundation
public import GlassActWire
import GlassActCodec
public import GlassActTransport
import os

/// Connect-to-first-picture milestones for one session (engine-queue µs in
/// the transport's `nowUS` domain; 0 = not yet). The app logs them once, at
/// the first present that shows content (`first_picture`).
public struct SessionMilestones: Sendable {
    public var firstHelloUS: UInt64 = 0
    public var hellos = 0
    /// The HELLO the canvas was configured from (the geometry-final one when
    /// the viewer asked for a size).
    public var runningUS: UInt64 = 0
    public var videoStartUS: UInt64 = 0
    public var firstVideoRxUS: UInt64 = 0
    public var firstVideoBytes = 0
    public var firstVideoSync = false
    /// First video frame decoded and on the canvas/overlay.
    public var firstVideoAppliedUS: UInt64 = 0
    public var firstTileUS: UInt64 = 0
    public var firstKeyframeUS: UInt64 = 0
    /// Earliest visible content of any kind (0 = none yet).
    public var firstContentUS: UInt64 {
        [firstVideoAppliedUS, firstTileUS, firstKeyframeUS].filter { $0 != 0 }.min() ?? 0
    }
}

public struct ViewerStats: Sendable {
    public init() {}

    public var cacheStores = 0
    public var cacheRefsApplied = 0
    public var cacheRefMisses = 0
    public var scrollsApplied = 0
    public var datagramsReceived = 0
    public var malformedDatagrams = 0
    public var recordsApplied = 0
    public var recordsStale = 0
    public var recordsSkipped = 0
    /// Rejected records that would have won LWW, reported via DELTA_NACK.
    public var recordsRejectedNacked = 0
    /// Video frames a region decoder could not decode (see VideoRegionDecoder).
    public var videoDecodeFailures = 0
    /// Non-sync video frames skipped while awaiting a sync frame after a stream
    /// reset or prior decode failure (subset of `videoDecodeFailures`, §5).
    public var videoResyncDrops = 0
    /// Video decoder silent stalls detected (decode timeout, dropped frame,
    /// `noErr` with no image, or tick-polled stall watchdog — §5).
    public var videoDecoderStalls = 0
    /// SYNC_REQUESTs sent: an undecodable region asking the host for a
    /// sync frame instead of failing the session (§5).
    public var videoSyncRequests = 0
    public var acksSent = 0
    public var videoStarts = 0
    public var videoStops = 0
    public var videoFramesApplied = 0
    public var videoDropped = 0
    public var keyframesApplied = 0
    public var keyframesDropped = 0
    public var deltasApplied = 0
    public var deltaBaseMisses = 0
    public var reasmExpired = 0
    public var lossyPaintsApplied = 0
    /// Transient lossy VP8 tiles (`Opcode.webp`, #121) applied to the canvas.
    public var lossyTilesApplied = 0
    /// Total wire bytes received (control + datagrams + video stream) —
    /// the app samples this for the title-bar bandwidth readout.
    public var bytesIn = 0
}

/// §5 — viewer engine. The canvas is a grid of last-writer-wins registers:
/// datagrams may arrive late, out of order, duplicated, or never, and
/// correctness holds (INV-2). Canvas bytes are exactly as coded (INV-8).
///
/// Queue confinement: every method must be called from one serial context (the
/// app's `applyQueue`); `@unchecked Sendable` reflects confinement, not
/// locking. Time is always injected (`nowUS`) for deterministic replay.
public final class ViewerEngine: @unchecked Sendable {
    public enum EngineState: Equatable, Sendable {
        case awaitingHello
        case running
        case failed
    }

    /// Largest legitimate tile payload: one full RAW tile. LZ4 payloads are
    /// only chosen when strictly smaller. Anything larger is hostile.
    static let maxTilePayload = TileGrid.tileSize * TileGrid.tileSize * 4

    public private(set) var state: EngineState = .awaitingHello
    public private(set) var stats = ViewerStats()
    /// Viewer-clock minus host-clock (µs), sliding-window min-filtered over PINGs
    /// (30 s buckets so clock drift over multi-hour sessions stays tracked); nil until
    /// the first PING. Telemetry only (glass-to-glass across machines).
    private var clockOffsetEstimator = ClockOffsetEstimator()
    public var hostClockOffsetEstimateUS: Int64? { clockOffsetEstimator.estimateUS }
    /// Host caps from the last HELLO (e.g. WireCaps.windowList gates
    /// single-window mode on the viewer UI).
    public private(set) var hostCaps: UInt32 = 0
    /// Cumulative color capability bits advertised by the host across HELLO offers
    /// (pre-finalization HELLO advertises all host-supported tiers; finalized HELLO
    /// carries only the active `ColorMode.requiredCaps`).
    public private(set) var hostOfferedColorCaps: UInt32 = 0
    /// Cumulative video capability bits advertised by the host across HELLO offers
    /// (an initial 8-bit HELLO advertises `WireCaps.videoGSC4` even when the session
    /// subsequently upgrades to 10-bit/HDR on its finalized HELLO).
    public private(set) var hostOfferedVideoCaps: UInt32 = 0
    /// When the last RECEIVED report went (`WireCaps.deliveryReports`), and
    /// the byte count it carried.
    private var lastReceivedReportUS: UInt64 = 0
    private var lastReceivedReportBytes = -1
    /// Datagram and video-stream bytes received, for RECEIVED (§3.5). Not
    /// control: a PING alone mustn't make an idle session report (INV-10).
    private var deliveredBytes = 0
    /// Cursor as metadata (§5): fired on the engine's confining queue; the app
    /// composites at present time (canvas untouched — INV-8).
    public var onCursorPos: ((Int, Int, Bool) -> Void)?
    public var onCursorImage: ((_ width: Int, _ height: Int, _ hotspotX: Int,
                                _ hotspotY: Int, _ scale: Int, _ bgra: [UInt8]) -> Void)?
    /// Clipboard sync (bidirectional): fired on inbound; the app applies
    /// it to the local pasteboard (with an echo guard).
    public var onClipboard: ((_ format: UInt8, _ data: [UInt8]) -> Void)?
    public func sendClipboard(format: UInt8, data: [UInt8]) {
        guard state == .running, data.count <= ControlMessage.maxClipboardBytes else { return }
        sendControl(.clipboard(format: format, data: data))
    }

    /// Single-window mode: host → viewer, the pickable-window snapshot.
    /// The app shows the picker; the choice comes back via sendWindowSelect.
    public var onWindowList: ((_ windows: [WireWindow]) -> Void)?
    /// Host → viewer, the screen list.
    public var onDisplayList: ((_ displays: [WireDisplay]) -> Void)?
    /// Host → viewer, the answer to a DISPLAY_SELECT.
    public var onDisplaySelected: ((_ result: WireDisplaySelection) -> Void)?
    /// The handshake is done and the session runs (once, not for in-session re-HELLOs),
    /// with what the host offers.
    public var onRunning: ((_ hostCaps: UInt32) -> Void)?
    /// Fired once per canvas configuration when `hasCurrentPicture` first transitions
    /// from `false` to `true` (first applied video frame, tile record, or keyframe).
    public var onFirstPictureAvailable: (() -> Void)?
    /// Edge-triggered wakeup invoked on the engine's confining queue when `dirty`
    /// transitions from empty to non-empty (`presentWakeArmed` `false -> true`),
    /// re-armed on `drainDirtyTiles(into:)`. Nil on headless engines (`0` idle cost, `INV-7`/`INV-10`).
    package var onPresentNeeded: (@Sendable () -> Void)?
    package var onPresentNeededOwner: ObjectIdentifier?
    package private(set) var presentWakeArmed = false

    /// Playback is opt-in. Headless engines have no device or audio offer.
    package var audioCapabilities: UInt32 = 0
    package var initialAudioConfig: AudioConfig?
    /// Optional bitrate preset resolved against the negotiated channel layout once `HELLO` settles
    /// (used when `initialAudioConfig.bitrateBPS == 0` so e.g. 7.1→Stereo fallback gets Stereo's preset kbps).
    package var initialAudioBitratePreset: AudioBitratePreset = .balanced
    package var onAudioPacket: ((AudioDatagram, Data, UInt32, UInt64) -> Void)?
    package var onAudioWirePacket: ((AudioWirePacket, Data, UInt32, Bool, Bool, UInt64) -> Void)?
    package var onAudioReset: (() -> Void)?
    private var audioPaused = false
    private var audioBlocked = false
    private var commonAudio: UInt32 { WireCaps.commonAudio(audioCapabilities, hostCaps) }
    package var commonAudioEnhanced: Bool { WireCaps.commonAudioEnhanced(audioCapabilities, hostCaps) }
    package var commonAudioRedundancy: Bool { WireCaps.commonAudioRedundancy(audioCapabilities, hostCaps) }

    /// Sends live `AUDIO_CONFIG` (`0x20`) to the Host when system audio (`WireCaps.systemAudio` + `audioCodecs`) is negotiated.
    package func sendAudioConfig(_ config: AudioConfig) {
        initialAudioConfig = config
        guard state == .running, commonAudioEnhanced else { return }
        sendControl(.audioConfig(
            bitrateBPS: config.bitrateBPS,
            frameDuration: config.frameDuration.wireCode,
            fecMode: config.fecMode.wireCode
        ))
    }

    /// Sends `AUDIO_FEEDBACK` (`0x21`) to the Host when system audio (`WireCaps.systemAudio` + `audioCodecs`) is negotiated.
    package func sendAudioFeedback(_ feedback: AudioFeedback) {
        guard state == .running, commonAudioEnhanced else { return }
        sendControl(.audioFeedback(
            generation: feedback.generation,
            lossPermille: feedback.lossPermille,
            unrecoveredPermille: feedback.unrecoveredPermille,
            jitterUS: feedback.jitterUS,
            playoutDelayUS: feedback.playoutDelayUS
        ))
    }

    package func stopAudio() {
        audioCapabilities = 0
        initialAudioConfig = nil
        onAudioReset?()
        onAudioPacket = nil
        onAudioWirePacket = nil
        onAudioReset = nil
    }
    /// The host ended the session on purpose (someone at the Mac disconnected
    /// this viewer, or in single-window mode the shared window closed). The
    /// app shows why and does NOT redial.
    public var onHostEndedSession: ((_ reason: String) -> Void)?
    /// The engine entered `.failed` (terminal: incompatible or malformed
    /// peer, undecodable video). It sends nothing more; the app must tear
    /// the session down and reconnect. Fires on the engine queue, once.
    public var onFailed: ((_ reason: String) -> Void)?
    /// The host speaks another wire version (§3.2): the two ends are
    /// different builds. Fires on the engine queue just before `onFailed`,
    /// so the app can stop redialing and say which side to update.
    public var onIncompatibleHost: ((_ hostVersion: UInt8) -> Void)?
    /// Last time any control bytes arrived (the host PINGs at 1 Hz while
    /// running) — the app's liveness watchdog reads this. Engine queue.
    public private(set) var lastControlRxUS: UInt64 = 0
    /// In-session geometry change (§4.10): the canvas was reconfigured to new
    /// dimensions on the live connection (no reconnect). Fired on the engine
    /// queue AFTER the canvas is reallocated; the app rebuilds its present
    /// surfaces to the new grid. Not fired for the first HELLO.
    public var onGeometryChanged: ((_ width: Int, _ height: Int) -> Void)?
    /// Display choice (§4.10): viewer → host, share this display (0 = send the list),
    /// optionally placing the pointer at a global point as part of the switch.
    public func sendDisplaySelect(displayID: UInt32, placePointer: Bool = false, x: Int32 = 0, y: Int32 = 0) {
        guard state == .running else { return }
        sendControl(.displaySelect(displayID: displayID, placePointer: placePointer, pointerX: x, pointerY: y))
    }
    /// Overview snapshots (§4.10): one display's still arrived (DISPLAY_SNAPSHOT, 0x66).
    public var onDisplaySnapshot: ((WireDisplaySnapshot) -> Void)?
    /// Overview snapshots (§4.10): ask the host for a still of every offered display.
    public func sendDisplaySnapshotRequest(maxSide: UInt16) {
        guard state == .running else { return }
        sendControl(.displaySnapshotRequest(maxSide: maxSide))
    }
    /// Text focus (§4.10): where typing goes on the host (TEXT_FOCUS, 0x64).
    public var onTextFocus: ((WireTextFocus) -> Void)?
    /// Remote unlock (§4.10): UNLOCK_STATE (0x68).
    public var onUnlockState: ((UInt8) -> Void)?
    /// Remote unlock (§4.10): UNLOCK_TYPE (0x67) — typed by the host only if
    /// its session is on console and still locked. Encodes directly into a
    /// wiped raw buffer (no intermediate `[UInt8]` arrays). Returns false if
    /// the session is not running or `secret` is empty / exceeds
    /// `UnlockState.maxPasswordBytes`.
    @discardableResult
    public func sendUnlockType(_ secret: SecretBytes) -> Bool {
        guard state == .running else { return false }
        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: ControlFrames.maxUnlockTypeBytes, alignment: 1)
        defer {
            if let base = scratch.baseAddress {
                _ = memset_s(base, scratch.count, 0, scratch.count)
            }
            scratch.deallocate()
        }
        guard let n = ControlFrames.unlockType(password: secret, into: scratch) else { return false }
        transport.sendControl(Data(bytes: scratch.baseAddress!, count: n))
        return true
    }

    /// Convenience overload copying `[UInt8]` into a wiped `SecretBytes`.
    @discardableResult
    public func sendUnlockType(_ bytes: [UInt8]) -> Bool {
        guard state == .running, (1...UnlockState.maxPasswordBytes).contains(bytes.count) else { return false }
        let secret = SecretBytes(copying: bytes)
        defer { secret.wipe() }
        return sendUnlockType(secret)
    }

    /// Single-window mode: viewer → host, pick a window from the last
    /// WINDOW_LIST (0 reverts to full display).
    public func sendWindowSelect(windowID: UInt32) {
        guard state == .running else { return }
        sendControl(.windowSelect(windowID: windowID))
    }
    /// Single-window mode: viewer → host, a window-chrome action (see
    /// WindowAction). width/height are the target points for a resize; 0
    /// otherwise.
    public func sendWindowControl(action: UInt8, width: UInt16 = 0, height: UInt16 = 0) {
        guard state == .running else { return }
        sendControl(.windowControl(action: action, width: width, height: height))
    }

    // MARK: Agents

    /// The host understands agent messages (WireCaps.agentControl).
    public var hostSupportsAgents: Bool { state == .running && hostCaps & WireCaps.agentControl != 0 }
    /// Host → viewer: AGENT_SCOPE (engine queue).
    public var onAgentScope: ((_ control: Bool, _ reason: String) -> Void)?
    /// Host → viewer: UI_TREE (engine queue).
    public var onUITree: ((_ requestID: UInt32, _ status: UInt8, _ json: [UInt8]) -> Void)?

    /// Type `text` on the host, split into TEXT_INPUT messages at character
    /// boundaries (each ≤ maxTextInputBytes — the receiver's bound). False
    /// when the host can't take it.
    @discardableResult
    public func sendTextInput(_ text: String) -> Bool {
        guard hostSupportsAgents else { return false }
        for chunk in text.utf8Chunks(maxBytes: ControlMessage.maxTextInputBytes) {
            sendControl(.textInput(text: chunk))
        }
        return true
    }

    @discardableResult
    public func sendAgentState(active: Bool, label: String) -> Bool {
        guard hostSupportsAgents else { return false }
        sendControl(.agentState(active: active, label: String(label.utf8Prefix(ControlMessage.maxAgentLabelBytes))))
        return true
    }

    @discardableResult
    public func sendUITreeRequest(requestID: UInt32, windowID: UInt32, maxNodes: Int) -> Bool {
        guard hostSupportsAgents else { return false }
        sendControl(.uiTreeRequest(requestID: requestID, windowID: windowID,
                                   maxNodes: UInt16(clamping: max(1, maxNodes))))
        return true
    }

    /// The host stores viewer logs sent with VIEWER_LOG (WireCaps.logUpload).
    public var hostAcceptsLogs: Bool { state == .running && hostCaps & WireCaps.logUpload != 0 }
    /// Whether this Viewer advertises `WireCaps.diagnosticsBundle` when offered by the Host.
    public var advertiseDiagnosticsBundle = true
    /// Both peers negotiated `WireCaps.logUpload` and `WireCaps.diagnosticsBundle` (§13).
    public var hostSupportsDiagnosticsBundle: Bool {
        hostAcceptsLogs && advertiseDiagnosticsBundle && hostCaps & WireCaps.diagnosticsBundle != 0
    }
    /// Host → viewer (`DIAGNOSTICS_COLLECT`, `0x22`): upload fresh logs + snapshot and answer with `sendDiagnosticsBundle`.
    public var onDiagnosticsCollect: ((_ requestID: UInt32) -> Void)?
    /// Host → viewer (`DIAGNOSTICS_RESULT`, `0x24`): bundle assembly result on the Host.
    public var onDiagnosticsResult: ((_ requestID: UInt32, _ status: UInt8, _ message: String) -> Void)?
    /// Whether this Viewer advertises `WireCaps.hostEndpoints` when offered by the Host.
    public var advertiseHostEndpoints = true
    /// Both peers negotiated `WireCaps.hostEndpoints` (`1 << 25`).
    public var hostSupportsEndpoints: Bool {
        state == .running && advertiseHostEndpoints && hostCaps & WireCaps.hostEndpoints != 0
    }
    /// Host → viewer (`HOST_ENDPOINTS`, `0x25`): dialable LAN and Tailscale endpoints.
    public var onHostEndpoints: (([WireHostEndpoint]) -> Void)?

    /// One chunk of a log upload (see ControlMessage.viewerLog). False if the
    /// session can't take it (not running, host lacks the cap, bad chunk).
    @discardableResult
    public func sendViewerLogChunk(name: String, offset: UInt32, total: UInt32, data: [UInt8]) -> Bool {
        guard hostAcceptsLogs, ControlMessage.isSafeLogName(name),
              data.count <= ControlMessage.maxViewerLogChunk, total <= ControlMessage.maxViewerLogTotal,
              UInt64(offset) + UInt64(data.count) <= UInt64(total) else { return false }
        sendControl(.viewerLog(name: name, offset: offset, total: total, data: data))
        return true
    }

    /// Trigger or finalize a unified Host-assembled diagnostics bundle (`DIAGNOSTICS_BUNDLE`, `0x23`).
    @discardableResult
    public func sendDiagnosticsBundle(requestID: UInt32, files: [String]) -> Bool {
        guard hostSupportsDiagnosticsBundle else { return false }
        let safe = Array(files.filter(ControlMessage.isSafeLogName).prefix(ControlMessage.maxDiagnosticsBundleFiles))
        sendControl(.diagnosticsBundle(requestID: requestID, files: safe))
        return true
    }

    /// Client quality policy (viewer → host, QUALITY). Sent on connect and when
    /// the presented scale or the user's floor/preference changes. `floor`
    /// is a `QualityFloor` (0 = automatic, 1–3 = keep high/medium/low).
    /// `preferSmoothness` goes only to a host that understands it
    /// (`WireCaps.smoothnessPreference`); others reject it, and get 0.
    /// Sent as QUALITY the moment the session runs, right behind HELLO_OK, so
    /// the host has the viewer's floor and motion preference before its first
    /// video region forms: a region keeps its codec until it dissolves, and
    /// Prefer Smooth Motion's AV1 on a thin link needs it (§4.6). The scale
    /// isn't known until the window lays out, so 100 until the app's own
    /// `sendQualityPolicy`. nil = wait for the app.
    public var initialQualityPolicy: (floor: Int, preferSharpness: Bool, preferSmoothness: Bool)?

    public func sendQualityPolicy(presentedScalePct: Int, floor: Int, preferSharpness: Bool,
                                  preferSmoothness: Bool = false) {
        guard state == .running else { return }
        let smooth = preferSmoothness && hostCaps & WireCaps.smoothnessPreference != 0
        sendControl(.quality(presentedScalePct: UInt8(clamping: presentedScalePct),
                             floor: UInt8(clamping: min(max(floor, 0), Int(QualityFloor.maxKnown))),
                             preferSharpness: preferSharpness ? 1 : smooth ? 2 : 0))
    }
    public private(set) var grid: TileGrid?

    private let transport: any GlassActTransport
    private var deframer = ControlDeframer()
    private let lz4 = LZ4Codec()
    /// Dedicated single-owner Rust WebP decoder for the tile hot path:
    /// zero lock overhead, zero steady-state allocations (INV-7), and keeps
    /// 64×64 tile scratch separate from keyframe stripe scratch.
    private let webp = RustWebPDecoder()
    private var canvas: UnsafeMutableRawBufferPointer?
    private var tileSeq = ContiguousArray<UInt32>()
    // Video overlay: region video decodes here, never
    // into the canvas, which stays exactly-as-coded (INV-8). A tile shows
    // the overlay while it holds video newer than the canvas's record
    // (`overlayOn` and newer(overlaySeq, tileSeq)); a newer record, or the
    // host's STOP reveal, hands it back to the canvas. Canvas-sized,
    // allocated on the first overlay frame.
    private var overlay: UnsafeMutableRawBufferPointer?
    private var nativeFrames = [NativeVideoFrame?](repeating: nil, count: VideoRegionTable.nativeSlotCount)
    private var nativeCopied = [Bool](repeating: false, count: VideoRegionTable.nativeSlotCount)
    private var nativeStamps = [UInt32](repeating: 0, count: VideoRegionTable.nativeSlotCount)
    private var nativeQueue: DispatchQueue?
    private var pendingDecodes = [(any NativeVideoRegionDecoder)?](repeating: nil, count: VideoRegionTable.nativeSlotCount)
    private var deferredVideoMessage: VideoMessage?

    private var hasAnyPendingDecode: Bool {
        pendingDecodes.contains(where: { $0 != nil })
    }

    /// Enable native VT output for subsequent pinned/tandem regions. The caller
    /// provides this engine's own queue and drives tick() in uptime µs.
    /// Headless engines keep the synchronous, deterministic BGRA path.
    package func enableNativeVideo(on applyQueue: DispatchQueue) {
        nativeQueue = applyQueue
    }

    private var overlaySeq = ContiguousArray<UInt32>()
    private var overlayOn = ContiguousArray<Bool>()
    /// Per-tile owning region slot (`0..<slotCount`), with bit `0x80` set while
    /// the tile reads directly from `nativeFrames[slot]` instead of CPU `overlay`.
    private var overlayRegion = ContiguousArray<UInt8>()
    private var decodeScratch: UnsafeMutableRawBufferPointer
    private let lsbDecodeScratch: UnsafeMutableRawBufferPointer
    private var scrollWrites: ContiguousArray<Bool> = [] // SCROLL op: per-tile "this op writes it"
    private var scrollSkipped = ContiguousArray<UInt16>() // SCROLL_ACK report, capacity = tile count
    /// Encode buffer for the per-batch control frames (ACK, NACK, SCROLL_ACK,
    /// KEYFRAME_ACK, PONG — ControlFrames): sized for the largest ACK and a
    /// SCROLL_ACK listing every tile of the largest grid. The only
    /// allocation left per message is the Data the transport API takes.
    private let controlScratch: UnsafeMutableRawBufferPointer
    private var appliedCaptureTS = ContiguousArray<UInt64>()
    /// Host capture timestamp (µs) of the newest video region frame applied since the last present.
    private var latestAppliedVideoCaptureUS: UInt64 = 0
    // Components: values stored inline (no per-datagram ARC or indirection),
    // confined to this engine's queue like everything else here. Canvas,
    // tileSeq, stats and the control stream stay with the engine; components
    // get what they need as parameters and hand back outcomes.
    private var dirty = DirtyTiles()
    private var reassembler = TileReassembler()
    private var tileCache = ViewerTileCache()
    private var keyframes = KeyframeApplier()
    private var video: VideoRegionTable
    private var acks = AckTracker()
    /// Video caps for HELLO_OK: one bit per codec this viewer decodes (`ViewerVideoDecoders`),
    /// none without decoders (headless agents run video-less).
    private let videoCaps: UInt32
    private let videoCapsForSize: ((Int, Int, Bool) -> UInt32)?
    private var activeVideoCaps: UInt32
    /// Codec of the (first) active video region, nil when none is live.
    /// Engine-queue confined, like everything else here.
    public var activeVideoCodec: UInt8? {
        video.activeCodec
    }

    /// Number of currently active video regions on this Viewer.
    public var activeVideoRegionCount: Int {
        video.activeRegionCount
    }
    /// Fired on the engine queue when a video START lands (codec id) or the
    /// last region STOPs (nil) — status/log surface for the app.
    public var onVideoCodecChanged: ((UInt8?) -> Void)?
    /// Fired on the engine queue with a line for the app's log when a frame fails to decode
    /// (`video_failure`; not the frames then skipped until a sync frame) or the transport replaces
    /// the video stream (`video_stream_reset`). At most ten failures a second.
    public var onVideoLog: ((_ kind: String, _ fields: String) -> Void)?
    private var lastVideoFailureLogUS: UInt64 = 0
    private var videoFailuresUnlogged = 0
    /// The host's `HostNotice` changed (`HostNotice.none`: nothing to show).
    public var onHostNotice: ((UInt8) -> Void)?
    /// HOST_DISPLAY: the pixel size of the display the host shares (`WireCaps.hostDisplaySize`,
    /// which this viewer always asks for). Engine queue.
    public var onHostDisplay: ((_ width: Int, _ height: Int) -> Void)?
    /// Connect milestones (see SessionMilestones). Engine-queue.
    public private(set) var milestones = SessionMilestones()
    /// True once real content (a tile, keyframe or video frame) has arrived
    /// for the *current* canvas grid (reset to false on every `configure` /
    /// `reconfigure`, unlike `milestones` which records connect-to-first-picture
    /// once per session). Engine-queue confined.
    public private(set) var hasCurrentPicture = false
    /// `nowUS` of the datagram being applied (tile milestones).
    private var rxNowUS: UInt64 = 0
    private var videoDeframer = VideoDeframer()
    /// Incomplete ACK slots older than this are abandoned: the host has
    /// long since timed the batch out (its timeout is capped at a few s).
    public static let ackSlotExpiryUS: UInt64 = AckTracker.slotExpiryUS

    /// The computer this viewer runs on, sent once (VIEWER_INFO) after the
    /// first HELLO_OK so the host can name it. Empty = don't send.
    public var deviceName = ""
    private var sentViewerInfo = false

    /// Handshake geometry request: (mode, widthPoints, heightPoints, scale).
    /// Included in HELLO_OK when the host's HELLO geometry differs and the
    /// host hasn't marked it final — the host then HOLDS pixel data, applies,
    /// and re-offers. Nil = Native (accept whatever the host has).
    public var requestedGeometry: (mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int)?

    /// Optional lazy handshake geometry resolver invoked on an initial (non-`geometryFinal`)
    /// `HELLO` once the TLS handshake has revealed the host's certificate fingerprint, allowing
    /// unpinned or new-IP connections to look up a remembered `Scale Down` / `Virtual Display`
    /// window size and send it in the first `HELLO_OK`.
    public var resolveRequestedGeometry: (() -> (mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int)?)?

    /// Set before HELLO for an interactive display above 60 Hz. Headless
    /// sessions and unknown displays keep the legacy capture ceiling.
    public var requestHighRefresh = false

    /// Color capability bits this Viewer requests (`ColorPreference.requestedCaps(...)`).
    /// Zero by default (headless agents and legacy tests stay in sRGB 8-bit).
    public var requestedColorCaps: UInt32 = 0

    /// Active pixel format and color space of the current canvas (§3.2, §3.8).
    public private(set) var colorMode: ColorMode = .sRGB8

    /// Fired on `applyQueue` when the active color mode changes (at initial
    /// handshake or on an in-session re-HELLO).
    public var onColorModeChanged: ((ColorMode) -> Void)?

    /// Cursor as metadata: whether to advertise WireCaps.cursor. Client
    /// policy — metadata mode wins on pointer latency but can mis-report
    /// transient cursor shapes (drag badges); opting out keeps the host
    /// burning the pointer into pixels.
    private let advertiseCursor: Bool
    /// Whether to advertise `WireCaps.lossyTiles` (`Opcode.webp`, #121):
    /// interactive viewers enable it so video-less motion goes lossy-first;
    /// lossless-only headless agents (`video: false`) disable it.
    private let advertiseLossyTiles: Bool

    /// One decoder for every codec it offers: `supportedVideoCodecs`, one caps bit each
    /// (`WireCaps.bit(forVideoCodec:)`; the rig's mock codecs, and VideoToolbox's).
    public convenience init(transport: any GlassActTransport,
                            videoDecoderFactory: (() -> any VideoRegionDecoder)? = nil,
                            supportedVideoCodecs: [UInt8] = [VideoCodec.hevc],
                            advertiseCursor: Bool = true,
                            advertiseLossyTiles: Bool = true,
                            advertiseMultiRegion: Bool = false) {
        let caps = supportedVideoCodecs.reduce(UInt32(0)) { $0 | WireCaps.bit(forVideoCodec: $1) }
            | (advertiseMultiRegion ? WireCaps.videoMultiRegion : 0)
        self.init(transport: transport, videoCaps: videoDecoderFactory == nil ? 0 : caps,
                  decoders: videoDecoderFactory.map { f in { _ in f() } },
                  advertiseCursor: advertiseCursor, advertiseLossyTiles: advertiseLossyTiles)
    }

    /// A decoder a codec, and the caps `videoDecoders` offers (nil: no video).
    public convenience init(transport: any GlassActTransport, videoDecoders: ViewerVideoDecoders?,
                            advertiseCursor: Bool = true,
                            advertiseLossyTiles: Bool = true) {
        self.init(transport: transport, videoCaps: videoDecoders?.caps ?? 0,
                  videoCapsForSize: videoDecoders.map { d in { w, h, tenBit in d.caps(forWidth: w, height: h, tenBit: tenBit) } },
                  decoders: videoDecoders.map { d in { d.decoder(forCodec: $0) } },
                  advertiseCursor: advertiseCursor, advertiseLossyTiles: advertiseLossyTiles)
    }

    private init(transport: any GlassActTransport, videoCaps: UInt32,
                 videoCapsForSize: ((Int, Int, Bool) -> UInt32)? = nil,
                 decoders: ((UInt8) -> (any VideoRegionDecoder)?)?,
                 advertiseCursor: Bool, advertiseLossyTiles: Bool) {
        self.transport = transport
        self.advertiseCursor = advertiseCursor
        self.advertiseLossyTiles = advertiseLossyTiles
        self.video = VideoRegionTable(decoders: decoders)
        let baseVideoCaps = decoders == nil ? 0 : videoCaps
        self.videoCaps = baseVideoCaps
        self.videoCapsForSize = decoders == nil ? nil : videoCapsForSize
        self.activeVideoCaps = baseVideoCaps
        // One spare byte: the Compression framework returns dst.count for a
        // stream that decodes to MORE than fits, so with an exactly-sized
        // buffer an oversize LZ4/LZBITMAP payload would pass the `== tightLen`
        // checks with truncated content. With the spare byte it decodes to
        // tightLen + 1 and fails them.
        decodeScratch = .allocate(byteCount: Self.maxTilePayload + 1, alignment: 64)
        lsbDecodeScratch = .allocate(byteCount: WebPL10Codec.fullTileLsbBytes + 1, alignment: 64)
        let maxTiles = (TileGrid.maxDimension / TileGrid.tileSize) * (TileGrid.maxDimension / TileGrid.tileSize)
        controlScratch = .allocate(byteCount: max(ControlFrames.maxAckBytes,
                                                  ControlFrames.scrollAckBytes(skippedCount: maxTiles)),
                                   alignment: 16)
    }

    deinit {
        controlScratch.deallocate()
        lsbDecodeScratch.deallocate()
        decodeScratch.deallocate()
        canvas?.deallocate()
        overlay?.deallocate()
    }

    /// Tiles currently presenting video from the overlay (0 once a dissolve
    /// has fully settled).
    public var overlayVisibleTileCount: Int {
        var n = 0
        for t in 0..<overlayOn.count where overlayShows(t) { n += 1 }
        return n
    }

    @inline(__always)
    /// Whether tile `t` currently presents video (vs its canvas copy).
    public func tileShowsVideo(_ t: Int) -> Bool {
        t >= 0 && t < overlayOn.count && overlayShows(t)
    }

    private func overlayShows(_ t: Int) -> Bool {
        overlayOn[t] && Serial.newer(overlaySeq[t], than: tileSeq[t])
    }

    // MARK: - Control plane

    public func handleControl(_ data: Data, nowUS: UInt64) {
        guard state != .failed else { return }
        lastControlRxUS = nowUS
        stats.bytesIn += data.count
        deframer.append(data)
        while let event = deframer.next() {
            guard case let .message(message) = event else { continue }
            switch message {
            case let .hello(ver, width, height, tileSize, pixfmt, hostCaps):
                self.hostCaps = hostCaps
                hostOfferedColorCaps |= hostCaps & WireCaps.colorAll
                hostOfferedVideoCaps |= hostCaps
                    & (WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoGSC4)
                milestones.hellos += 1
                if milestones.firstHelloUS == 0 { milestones.firstHelloUS = max(nowUS, 1) }
                // In-session geometry change (§4.10): a HELLO while already running
                // is the host re-offering new capture dimensions on the SAME
                // connection (window resize / fullscreen / pick). Reconfigure
                // the canvas, ACK, and keep the session — no reconnect. The
                // host holds nextFrameSeq monotonic across its rebuild, so LWW
                // stays coherent even as tileSeq resets here.
                if state == .running {
                    guard WireVersion.isCompatible(ver),
                          tileSize == UInt8(TileGrid.tileSize),
                          let resolvedColor = ColorMode.fromHello(pixfmt: pixfmt, hostCaps: hostCaps,
                                                                  viewerRequestedCaps: requestedColorCaps),
                          width >= 1, height >= 1, width <= TileGrid.maxDimension, height <= TileGrid.maxDimension
                    else {
                        // Ignoring it would leave the host holding pixels for
                        // a HELLO_OK that never comes — a silent wedge. Fail
                        // loudly so the app reconnects.
                        enterFailed("in-session HELLO rejected (\(width)×\(height), ver \(ver), pixfmt \(pixfmt))")
                        return
                    }
                    // Every in-session HELLO comes from a freshly built HostEngine
                    // (even when the new target — e.g. a fullscreen window or a second
                    // identical display — has the same pixel dimensions as before).
                    // Reconfigure unconditionally so decoders, cache and picture-ready
                    // state reset with the host, and onGeometryChanged always fires.
                    if hasAnyPendingDecode || deferredVideoMessage != nil {
                        // Every complete message already queued is scoped to
                        // the old HELLO. Retain any partial TLV for framing.
                        deferredVideoMessage = nil
                        while videoDeframer.next() != nil {}
                        guard !videoDeframer.isMalformed else {
                            enterFailed("malformed video stream")
                            return
                        }
                    }
                    onAudioReset?()
                    let previousColor = colorMode
                    reconfigure(width: Int(width), height: Int(height), colorMode: resolvedColor)
                    if resolvedColor != previousColor { onColorModeChanged?(resolvedColor) }
                    onGeometryChanged?(Int(width), Int(height))
                    activeVideoCaps = resolvedVideoCaps(width: Int(width), height: Int(height),
                                                        tenBit: resolvedColor.is10Bit)
                    // Accept unconditionally in-session (geoMode 0): window mode
                    // is host-authoritative — no geometry to negotiate.
                    sendControl(.helloOK(ver: WireVersion.current,
                                         caps: helloOKCaps(videoCaps: activeVideoCaps),
                                         geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 0))
                    break
                }
                guard state == .awaitingHello else { break }
                // Handshake geometry: request a different session geometry IN
                // the HELLO_OK — the host holds pixel data until settled, so
                // nothing streams at a size we're about to reject. A host
                // that already applied its best effort marks the HELLO with
                // geometryFinal; accept whatever it offers then.
                // Explicit geometry every session (native included, mode 3):
                // the host holds pixels, applies deterministically, and
                // re-offers with geometryFinal — no reliance on inherited
                // host state. Sent whenever a preference is set and the host
                // hasn't already finalized this handshake.
                var geo: (mode: UInt8, w: Int, h: Int, s: Int)?
                if hostCaps & WireCaps.geometryFinal == 0, let resolved = resolveRequestedGeometry?() {
                    requestedGeometry = resolved
                }
                if let want = requestedGeometry, hostCaps & WireCaps.geometryFinal == 0 {
                    // A virtual display only from a host that offers one (a
                    // host without the virtual-display SPI can't make one);
                    // otherwise the closest thing, Client Resolution.
                    let mode = want.mode == GeometryMode.virtualDisplay && hostCaps & WireCaps.virtualDisplay == 0
                        ? GeometryMode.clientResolution : want.mode
                    geo = (mode, want.widthPoints, want.heightPoints, want.scale)
                }
                // Reply first so the host learns our version even on mismatch;
                // both sides then fail symmetrically.
                let negotiatedColor = ColorMode.negotiate(hostCaps: hostCaps, viewerCaps: requestedColorCaps)
                let offerVideoCaps = resolvedVideoCaps(width: Int(width), height: Int(height),
                                                       tenBit: negotiatedColor.is10Bit)
                if geo == nil {
                    activeVideoCaps = offerVideoCaps
                }
                sendControl(.helloOK(ver: WireVersion.current,
                                     caps: helloOKCaps(videoCaps: offerVideoCaps),
                                     geoMode: geo?.mode ?? GeometryMode.none,
                                     geoWidth: UInt16(clamping: geo?.w ?? 0),
                                     geoHeight: UInt16(clamping: geo?.h ?? 0),
                                     geoScale: UInt8(clamping: geo?.s ?? 0)))
                if !sentViewerInfo, !deviceName.isEmpty {
                    sentViewerInfo = true
                    let name = String(deviceName.utf8Prefix(ControlMessage.maxViewerNameBytes))
                    if !name.isEmpty { sendControl(.viewerInfo(name: name)) }
                }
                if geo != nil {
                    // Stay unconfigured: the host applies the request and
                    // re-offers HELLO with geometryFinal on this SAME
                    // connection (no reconnect); we configure from that one.
                    break
                }
                if !WireVersion.isCompatible(ver) { onIncompatibleHost?(ver) }
                guard WireVersion.isCompatible(ver),
                      tileSize == UInt8(TileGrid.tileSize),
                      let resolvedColor = ColorMode.fromHello(pixfmt: pixfmt, hostCaps: hostCaps,
                                                              viewerRequestedCaps: requestedColorCaps),
                      width >= 1, height >= 1, width <= TileGrid.maxDimension, height <= TileGrid.maxDimension // INV-6: bound canvas allocation
                else {
                    enterFailed("HELLO rejected (\(width)×\(height), ver \(ver), pixfmt \(pixfmt))")
                    return
                }
                colorMode = resolvedColor
                configure(width: Int(width), height: Int(height))
                state = .running
                milestones.runningUS = max(nowUS, 1)
                if let policy = initialQualityPolicy {
                    sendQualityPolicy(presentedScalePct: 100, floor: policy.floor,
                                      preferSharpness: policy.preferSharpness,
                                      preferSmoothness: policy.preferSmoothness)
                }
                if let audioCfg = initialAudioConfig, commonAudioEnhanced {
                    let effectiveBPS: UInt32
                    if audioCfg.bitrateBPS > 0 {
                        effectiveBPS = audioCfg.bitrateBPS
                    } else if initialAudioBitratePreset != .balanced,
                              let negotiatedLayout = AudioChannelLayout.highestSupported(in: commonAudio) {
                        effectiveBPS = initialAudioBitratePreset.bitrateBPS(for: negotiatedLayout)
                    } else {
                        effectiveBPS = 0
                    }
                    sendControl(.audioConfig(
                        bitrateBPS: effectiveBPS,
                        frameDuration: audioCfg.frameDuration.wireCode,
                        fecMode: audioCfg.fecMode.wireCode
                    ))
                }
                onColorModeChanged?(resolvedColor)
                onRunning?(hostCaps)
            case let .ping(nonce, tUS):
                // Cross-machine clock offset estimate for glass-to-glass
                // telemetry: (viewer now − host send time) = offset + one-way
                // delay; windowed minimum filters RTT spikes while tracking drift.
                clockOffsetEstimator.recordSample(viewerUS: nowUS, hostUS: tUS)
                sendFrame { ControlFrames.pong(nonce: nonce, tUS: tUS, recvTUS: nowUS, into: $0) }
            case let .scroll(frameSeq, x, y, width, height, dx, dy):
                applyScroll(seq: frameSeq, x: Int(x), y: Int(y),
                            rectW: Int(width), rectH: Int(height),
                            dx: Int(dx), dy: Int(dy))
            case let .cursorPos(x, y, visible):
                onCursorPos?(Int(x), Int(y), visible)
            case let .cursorImage(width, height, hotspotX, hotspotY, scale, bgra):
                onCursorImage?(Int(width), Int(height), Int(hotspotX), Int(hotspotY), Int(scale), bgra)
            case let .clipboard(format, data):
                onClipboard?(format, data)
            case let .windowList(windows):
                onWindowList?(windows)
            case let .displayList(displays):
                onDisplayList?(displays)
            case let .displaySelected(result):
                onDisplaySelected?(result)
            case let .displaySnapshot(snapshot):
                onDisplaySnapshot?(snapshot)
            case let .windowControl(action, _, _):
                // Host → viewer endSession: the session is over, not interrupted —
                // someone at the Mac disconnected this viewer, or the shared window
                // is gone (closed, or its app quit). Older hosts send it only for
                // the window.
                if action == WindowAction.endSession {
                    stopAudio()
                    onHostEndedSession?("it was disconnected at the Mac, or the shared window closed")
                }
            case let .agentScope(control, reason):
                onAgentScope?(control, reason)
            case let .uiTree(requestID, status, json):
                onUITree?(requestID, status, json)
            case let .hostNotice(code):
                audioBlocked = code != HostNotice.none
                if audioBlocked { onAudioReset?() }
                onHostNotice?(code)
            case let .hostDisplay(width, height):
                onHostDisplay?(Int(width), Int(height))
            case let .textFocus(focus):
                onTextFocus?(focus)
            case let .unlockState(state):
                onUnlockState?(state)
            case let .diagnosticsCollect(requestID):
                guard hostSupportsDiagnosticsBundle else { break }
                onDiagnosticsCollect?(requestID)
            case let .diagnosticsResult(requestID, status, message):
                guard hostSupportsDiagnosticsBundle else { break }
                onDiagnosticsResult?(requestID, status, message)
            case let .hostEndpoints(endpoints):
                guard hostSupportsEndpoints else { break }
                onHostEndpoints?(endpoints)
            case .helloOK, .ack, .pong, .scrollAck, .pauseHint, .keyframeAck, .deltaNack,
                 .resize, .input, .quality, .windowSelect, .viewerLog, .textInput, .agentState, .uiTreeRequest,
                 .viewerInfo, .syncRequest, .received, .viewerBye, .displaySelect, .displaySnapshotRequest,
                 .unlockType, .audioConfig, .audioFeedback, .diagnosticsBundle:
                break // viewer-originated / not addressed to the viewer
            }
        }
        if deframer.isMalformed {
            enterFailed("malformed control stream")
        }
        notifyPresentIfDirty()
    }

    private func enterFailed(_ reason: String) {
        guard state != .failed else { return }
        state = .failed
        stopAudio()
        onFailed?(reason)
    }

    // MARK: - Video stream (§3.7, §5)

    public func handleVideo(_ data: Data, nowUS: UInt64) {
        // No factory guard here: keyframes decode via in-tree VP8L; the
        // region cases check the factory themselves.
        guard state == .running else { return }
        stats.bytesIn += data.count
        deliveredBytes += data.count
        // While VT is busy, leave later messages (especially REVEAL
        // and STOP) in stream order in the existing deframer. Bound that
        // backlog independently of the per-message cap (INV-6).
        let backlogLimit = 2 * (Int(VideoDeframer.maxBodyLength) + 5)
        if nativeQueue != nil, data.count > backlogLimit - videoDeframer.bufferedByteCount {
            enterFailed("video decode backlog exceeded")
            return
        }
        videoDeframer.append(data)
        drainVideo(nowUS: nowUS)
    }

    private func drainVideo(nowUS: UInt64) {
        // `state` re-checked per message: a region escalating to .failed
        // mid-chunk must not let a later keyframe apply and ACK.
        // Multiple native slots (`0..<nativeSlotCount`) may decode in parallel
        // (e.g. half-5K HEVC + half-5K AV1 on separate hardware media engines),
        // while every region's own START/FRAME/REVEAL/STOP stays strictly ordered.
        while state == .running {
            let message: VideoMessage
            if let deferred = deferredVideoMessage {
                message = deferred
            } else {
                guard let event = videoDeframer.next() else { break }
                guard case let .message(nextMessage) = event else { continue }
                message = nextMessage
            }
            let blocked: Bool
            switch message {
            case let .start(region, _, _, _, _, _, _, _),
                 let .frame(region, _, _, _, _, _, _),
                 let .stop(region, _, _),
                 let .reveal(region, _, _):
                let r = Int(region)
                blocked = r < pendingDecodes.count ? pendingDecodes[r] != nil : hasAnyPendingDecode
            case .keyframe:
                blocked = hasAnyPendingDecode
            }
            if blocked {
                deferredVideoMessage = message
                break
            }
            deferredVideoMessage = nil
            switch message {
            case let .start(region, generation, x, y, w, h, codec, config):
                if milestones.videoStartUS == 0 { milestones.videoStartUS = max(nowUS, 1) }
                applyVideoStart(region: Int(region), generation: generation,
                                x: Int(x), y: Int(y), w: Int(w), h: Int(h),
                                codec: codec, config: config)
            case let .frame(region, generation, seq, sync, captureUS, claims, frameData):
                if milestones.firstVideoRxUS == 0 {
                    milestones.firstVideoRxUS = max(nowUS, 1)
                    milestones.firstVideoBytes = frameData.count
                    milestones.firstVideoSync = sync
                }
                applyVideoFrame(region: Int(region), generation: generation,
                                stamp: seq, sync: sync, captureUS: captureUS, claims: claims,
                                data: frameData, nowUS: nowUS)
            case let .stop(region, generation, reveal):
                applyVideoStop(region: Int(region), generation: generation, reveal: reveal)
            case let .reveal(region, generation, tiles):
                applyVideoReveal(region: Int(region), generation: generation, tiles: tiles)
            case let .keyframe(seq, x, y, w, h, codec, stripes):
                let painted = stats.keyframesApplied + stats.lossyPaintsApplied
                applyKeyframe(seq: seq, x: Int(x), y: Int(y), w: Int(w), h: Int(h),
                              codec: codec, stripes: stripes)
                if stats.keyframesApplied + stats.lossyPaintsApplied > painted {
                    notePictureAvailable()
                    if milestones.firstKeyframeUS == 0 {
                        milestones.firstKeyframeUS = max(nowUS, 1)
                    }
                }
            }
        }
        // A malformed video stream is unrecoverable in-session (the byte
        // stream has lost framing), and ignoring it would freeze every region
        // — the whole screen, in pinned mode — while motion lasts. The canvas
        // is still LWW-correct, but only a reconnect restores video.
        if videoDeframer.isMalformed {
            enterFailed("malformed video stream")
        }
        notifyPresentIfDirty()
    }

    /// The transport replaced or lost the video stream (see QUICTransport
    /// `onVideoReset`): discard any partial TLV so the new stream's bytes
    /// frame from scratch. Regions resynchronize from the host's next START,
    /// or in place from a sync frame: frames of a live region that predict
    /// from ones lost with the old stream aren't shown (`awaitSyncAll`).
    public func resetVideoStream() {
        onVideoLog?("video_stream_reset", "decoding=\(hasAnyPendingDecode ? 1 : 0)")
        videoDeframer = VideoDeframer()
        deferredVideoMessage = nil
        for i in 0..<pendingDecodes.count { pendingDecodes[i] = nil }
        video.awaitSyncAll()
    }

    /// Lossless keyframe apply (§4.7, see KeyframeApplier); the ACK goes out only on
    /// successful lossless application.
    private func applyKeyframe(seq: UInt32, x: Int, y: Int, w: Int, h: Int,
                               codec: UInt8, stripes: [[UInt8]]) {
        guard let grid, let canvas,
              !(codec == KeyframeCodec.webpLossyStriped && colorMode.is10Bit) else {
            stats.keyframesDropped += 1
            return
        }
        switch keyframes.apply(seq: seq, x: x, y: y, w: w, h: h, codec: codec, stripes: stripes,
                               colorMode: colorMode,
                               canvas: canvas, grid: grid, tileSeq: &tileSeq, dirty: &dirty) {
        case .dropped:
            stats.keyframesDropped += 1
        case .appliedTransient:
            stats.lossyPaintsApplied += 1
        case .applied:
            stats.keyframesApplied += 1
            sendFrame { ControlFrames.keyframeAck(seq: seq, into: $0) }
        }
    }

    private func applyVideoStart(region: Int, generation: UInt32,
                                 x: Int, y: Int, w: Int, h: Int,
                                 codec: UInt8, config: [UInt8]) {
        // Only a codec this viewer offered in HELLO_OK: a host can't wake a
        // decoder (hardware AV1, say) the person never opted into. AV1 under
        // either AV1 bit (§3.8): the decoders pick VideoToolbox's or Glass
        // Act's by what they offered.
        guard let grid, activeVideoCaps & WireCaps.viewerBits(forVideoCodec: codec, glassActAV1: true) != 0,
              (!colorMode.is10Bit || codec != VideoCodec.gsc4),
              video.start(region: region, generation: generation, x: x, y: y, w: w, h: h,
                          codec: codec, config: config, grid: grid, native: nativeQueue != nil,
                          colorMode: colorMode) else {
            stats.videoDropped += 1
            return
        }
        stats.videoStarts += 1
        onVideoCodecChanged?(codec)
    }

    private func applyVideoFrame(region: Int, generation: UInt32, stamp: UInt32,
                                 sync: Bool, captureUS: UInt64, claims: VideoClaims,
                                 data: [UInt8], nowUS: UInt64) {
        guard let grid, video.isCurrent(region: region, generation: generation) else {
            stats.videoDropped += 1
            return
        }
        if let nativeQueue, region < pendingDecodes.count,
           let decoder = video.nativeDecoder(region: region, generation: generation) {
            if !sync && (decoder.isAwaitingSync || video.isAwaitingSync(region: region, generation: generation)) {
                finishNative(nil, region: region, generation: generation, stamp: stamp, claims: claims,
                             captureUS: captureUS, stalled: false, blockedByResync: true, nowUS: nowUS)
                return
            }
            let submitted = decoder.submitNative(data, sync: sync, nowUS: nowUS, callbackQueue: nativeQueue) {
                [weak self] frame in
                guard let self, state == .running, let pending = pendingDecodes[region], pending === decoder else { return }
                pendingDecodes[region] = nil
                let now = MonotonicClock.nowUS
                finishNative(frame, region: region, generation: generation, stamp: stamp, claims: claims,
                             captureUS: captureUS, stalled: decoder.lastDecodeStalled, nowUS: now)
                drainVideo(nowUS: now)
                notifyPresentIfDirty()
            }
            if submitted {
                pendingDecodes[region] = decoder
            } else {
                finishNative(nil, region: region, generation: generation, stamp: stamp, claims: claims,
                             captureUS: captureUS, stalled: false, nowUS: nowUS)
            }
            return
        }
        // On a codec/region transition the first BGRA frame may only
        // partially cover this slot's prior image. Preserve it without
        // disturbing any other active native slot.
        ensureOverlay()
        if region < nativeFrames.count, nativeFrames[region] != nil {
            guard materializeNativeSlot(region) else {
                enterFailed("could not read video overlay")
                return
            }
        }
        let result = video.applyFrame(region: region, generation: generation, stamp: stamp,
                                      sync: sync, claims: claims, data: data, nowUS: nowUS,
                                      overlay: overlay!, grid: grid, tileSeq: tileSeq, dirty: &dirty,
                                      overlaySeq: &overlaySeq, overlayOn: &overlayOn,
                                      overlayRegion: &overlayRegion)
        recordVideo(result, region: region, generation: generation, stamp: stamp, captureUS: captureUS,
                    nowUS: nowUS)
    }

    private func finishNative(_ frame: NativeVideoFrame?, region: Int, generation: UInt32, stamp: UInt32,
                              claims: VideoClaims, captureUS: UInt64, stalled: Bool,
                              blockedByResync: Bool = false, nowUS: UInt64) {
        guard let grid else { return }
        if let frame, region < nativeFrames.count, let old = nativeFrames[region],
           (old.x != frame.x || old.y != frame.y || old.width != frame.width || old.height != frame.height) {
            // Slot rect changed (e.g. tandem <-> full-screen): preserve any visible
            // tiles still backed by `old` outside the new frame's bounds.
            let nativeTag = VideoRegionTable.overlayRegionNativeBit | UInt8(region)
            var hasOutside = false
            for t in 0..<grid.count where overlayShows(t) && overlayRegion[t] == nativeTag {
                let (tx, ty, _, _) = grid.rect(of: t)
                if tx < frame.x || ty < frame.y || tx >= frame.x + frame.width || ty >= frame.y + frame.height {
                    hasOutside = true
                    break
                }
            }
            if hasOutside, !materializeNativeSlot(region) {
                enterFailed("could not read video overlay")
                return
            }
        }
        let result = video.finishNative(region: region, generation: generation, stamp: stamp, claims: claims,
                                        decoded: frame != nil, stalled: stalled, blockedByResync: blockedByResync,
                                        nowUS: nowUS, grid: grid,
                                        tileSeq: tileSeq, dirty: &dirty, overlaySeq: &overlaySeq, overlayOn: &overlayOn,
                                        overlayRegion: &overlayRegion)
        if result.blits > 0, region < nativeFrames.count {
            nativeFrames[region] = frame
            nativeCopied[region] = false
            nativeStamps[region] = stamp
        }
        recordVideo(result, region: region, generation: generation, stamp: stamp, captureUS: captureUS,
                    nowUS: nowUS)
    }

    /// `why` is nil when the decoder doesn't say. `stamp` is the failed frame's `frame_seq`.
    private func logVideoFailure(region: Int, generation: UInt32, stamp: UInt32, why: String?, nowUS: UInt64) {
        guard let onVideoLog else { return }
        guard lastVideoFailureLogUS == 0 || nowUS >= lastVideoFailureLogUS &+ 100_000 else {
            videoFailuresUnlogged += 1
            return
        }
        onVideoLog("video_failure", "region=\(region) generation=\(generation) stamp=\(stamp) "
            + "unlogged=\(videoFailuresUnlogged) \(why ?? "reason=\"unknown\"")")
        lastVideoFailureLogUS = max(nowUS, 1)
        videoFailuresUnlogged = 0
    }

    private func recordVideo(_ result: VideoRegionTable.FrameResult, region: Int, generation: UInt32,
                             stamp: UInt32, captureUS: UInt64, nowUS: UInt64) {
        guard !result.dropped else {
            stats.videoDropped += 1
            return
        }
        if result.blits > 0 {
            notePictureAvailable()
            if milestones.firstVideoAppliedUS == 0 {
                milestones.firstVideoAppliedUS = max(nowUS, 1)
            }
        }
        for _ in 0..<result.blits {
            stats.videoFramesApplied += 1
            // Video-path glass-to-glass: the frame is on the overlay; feed the
            // capture_ts to the same telemetry the tile path uses (present
            // stamps the on-glass time and the app corrects the host offset).
            if captureUS > 0 {
                if appliedCaptureTS.count < 8192 {
                    appliedCaptureTS.append(captureUS)
                }
                if captureUS > latestAppliedVideoCaptureUS {
                    latestAppliedVideoCaptureUS = captureUS
                }
            }
        }
        if !result.decoded {
            stats.videoDecodeFailures += 1
            if result.blockedByResync {
                stats.videoResyncDrops += 1
            } else {
                logVideoFailure(region: region, generation: generation, stamp: stamp,
                                why: video.lastDecodeFailure(region: region), nowUS: nowUS)
            }
            if result.stalled { stats.videoDecoderStalls += 1 }
            if result.undecodableTooLong {
                // Last resort: the sync frames asked for below never got
                // the region decoding again.
                enterFailed("video region undecodable for > \(VideoRegionTable.undecodableLimitUS / 1000) ms")
            } else if result.requestSync {
                // Recover in place: a fresh sync frame resynchronizes the
                // decoder (VTRegionDecoder drops everything until one).
                stats.videoSyncRequests += 1
                sendControl(.syncRequest(region: UInt8(region), generation: generation))
            }
        }
    }

    /// REVEAL: the host handed these tiles back to their exact canvas copy
    /// while the region keeps running (see VideoMessage.reveal).
    private func applyVideoReveal(region: Int, generation: UInt32, tiles: [UInt8]) {
        guard video.isCurrent(region: region, generation: generation) else { return }
        let reg = UInt8(region)
        for t in 0..<min(overlayOn.count, tiles.count * 8)
        where overlayOn[t] && (overlayRegion[t] & VideoRegionTable.overlayRegionMask) == reg
            && tiles[t >> 3] & (1 << UInt8(t & 7)) != 0 {
            overlayOn[t] = false
            dirty.mark(t)
        }
    }

    private func applyVideoStop(region: Int, generation: UInt32, reveal: [UInt8]) {
        guard video.stop(region: region, generation: generation) else { return }
        // Tiles the host says are unchanged under the video show the canvas
        // again now; the rest keep the last video frame until their (newer)
        // repaint record lands.
        let reg = UInt8(region)
        for t in 0..<min(overlayOn.count, reveal.count * 8)
        where overlayOn[t] && (overlayRegion[t] & VideoRegionTable.overlayRegionMask) == reg
            && reveal[t >> 3] & (1 << UInt8(t & 7)) != 0 {
            overlayOn[t] = false
            dirty.mark(t)
        }
        stats.videoStops += 1
        onVideoCodecChanged?(activeVideoCodec)
    }

    private func configure(width: Int, height: Int) {
        let g = TileGrid(width: width, height: height)
        grid = g
        let byteCount = width * height * 4
        let c = UnsafeMutableRawBufferPointer.allocate(byteCount: byteCount, alignment: 16_384) // page-aligned (§5)
        c.baseAddress!.initializeMemory(as: UInt8.self, repeating: 0, count: byteCount)
        canvas = c
        tileSeq = ContiguousArray(repeating: 0, count: g.count)
        overlaySeq = ContiguousArray(repeating: 0, count: g.count)
        overlayOn = ContiguousArray(repeating: false, count: g.count)
        overlayRegion = ContiguousArray(repeating: 0, count: g.count)
        dirty.reset(tileCount: g.count)
        presentWakeArmed = false
        reassembler.reset(tileCount: g.count)
        scrollWrites = ContiguousArray(repeating: false, count: g.count)
        scrollSkipped.removeAll(keepingCapacity: true)
        scrollSkipped.reserveCapacity(g.count)
        tileCache.reset()
        hasCurrentPicture = false
    }

    /// In-session canvas resize (re-HELLO on the live connection, §4.10). Frees
    /// the dim-scoped buffers, reallocates at the new size via `configure`, and
    /// resets all transient state so the fresh cold-start applies cleanly.
    /// Engine-queue confined. Correctness rests on the host keeping
    /// nextFrameSeq monotonic across its rebuild: tileSeq resets to 0 here, so
    /// every new record (larger seq) wins, and the host re-sends every tile.
    private func reconfigure(width: Int, height: Int, colorMode newColorMode: ColorMode) {
        let oldColorMode = colorMode
        // Live video regions are old-canvas scoped — stop their decoders.
        video.stopAll()
        deferredVideoMessage = nil
        for i in 0..<pendingDecodes.count { pendingDecodes[i] = nil }
        let haveOverlay = copyNativeOverlay()
        for i in 0..<nativeFrames.count {
            nativeFrames[i] = nil
            nativeCopied[i] = false
            nativeStamps[i] = 0
        }
        // Free everything configure() reallocates (else the pointers leak);
        // the old canvas first seeds the new one.
        let old = canvas, oldGrid = grid
        if haveOverlay, let old, let oldGrid, let overlay {
            // Seed from what was on screen: video, where it showed. A session
            // that just connected shows mostly the pinned region's video, and
            // the canvas under it may still be black (live, 2026-10-26: the
            // canvas-only seed still flashed black on plane Wi-Fi).
            for t in 0..<oldGrid.count where overlayShows(t) {
                let (x, y, tw, th) = oldGrid.rect(of: t)
                for row in 0..<th {
                    let o = ((y + row) * oldGrid.width + x) * 4
                    old.baseAddress!.advanced(by: o).copyMemory(from: overlay.baseAddress!.advanced(by: o), byteCount: tw * 4)
                }
            }
        }
        overlay?.deallocate()
        overlay = nil
        keyframes.releaseScratch()
        colorMode = newColorMode
        configure(width: width, height: height)
        if let old, let oldGrid, let canvas, let grid, oldColorMode.is10Bit == newColorMode.is10Bit {
            // Until the host's re-sent tiles land, show the old picture scaled
            // to the new size rather than black: on a thin link the re-send
            // takes seconds (auto-scale halves the capture mid-session). The
            // host rebuilt its engine and re-sends every tile, and nothing
            // references these pixels: DELTA checks the base's hash, the tile
            // cache is reset, and SCROLL needs acked tiles.
            if newColorMode.is10Bit {
                // Packed 10-bit RGB10A2 cannot use 8-bit ARGB8888 interpolation.
                let srcWords = old.bindMemory(to: UInt32.self)
                let dstWords = canvas.bindMemory(to: UInt32.self)
                for y in 0..<grid.height {
                    let sy = y * oldGrid.height / grid.height
                    let srcRow = sy * oldGrid.width
                    let dstRow = y * grid.width
                    for x in 0..<grid.width {
                        dstWords[dstRow + x] = srcWords[srcRow + (x * oldGrid.width / grid.width)]
                    }
                }
                for t in 0..<grid.count { dirty.mark(t) }
            } else {
                var src = vImage_Buffer(data: old.baseAddress!, height: vImagePixelCount(oldGrid.height),
                                        width: vImagePixelCount(oldGrid.width), rowBytes: oldGrid.width * 4)
                var dst = vImage_Buffer(data: canvas.baseAddress!, height: vImagePixelCount(grid.height),
                                        width: vImagePixelCount(grid.width), rowBytes: grid.width * 4)
                if vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageNoFlags)) == kvImageNoError {
                    for t in 0..<grid.count { dirty.mark(t) }
                }
            }
        }
        old?.deallocate()
        appliedCaptureTS.removeAll(keepingCapacity: true)
        latestAppliedVideoCaptureUS = 0
        acks.reset()
        // NB: the video stream is reliable + ordered and spans the engine swap
        // continuously — do NOT reset videoDeframer here (that
        // could misframe trailing bytes). Stale frames are dropped by the
        // region generation guard now that the slots are cleared above.
    }

    // MARK: - SCROLL op (§4.8)

    /// Applies a reliable scroll op: each destination pixel in the (clamped)
    /// rect takes the pre-op content at `+ (dx, dy)`. Gated per tile by
    /// `newer(seq, tileSeq)` — a residual record of the following batch that
    /// arrived *before* this op leaves its tile untouched here, and either
    /// ordering converges to the same canvas. Row spans whose source falls
    /// outside the canvas are skipped (the host invalidates and re-sends those
    /// tiles as residuals).
    private func applyScroll(seq: UInt32, x: Int, y: Int, rectW: Int, rectH: Int, dx: Int, dy: Int) {
        guard state == .running, let grid, let canvas else { return }
        let width = grid.width
        let height = grid.height
        let x0 = max(0, x)
        let y0 = max(0, y)
        let x1 = min(width, x + rectW)
        let y1 = min(height, y + rectH)
        guard x0 < x1, y0 < y1 else { return }
        let base = canvas.baseAddress!
        let tileSize = TileGrid.tileSize
        let tr0 = y0 / tileSize, tr1 = (y1 - 1) / tileSize
        let tc0 = x0 / tileSize, tc1 = (x1 - 1) / tileSize
        scrollSkipped.removeAll(keepingCapacity: true)
        var digest: UInt64 = 0

        // Which rect tiles this op writes (LWW); skipped ones keep their
        // content and still serve as pre-op sources.
        for tr in tr0...tr1 {
            for tc in tc0...tc1 {
                let idx = tr * grid.cols + tc
                scrollWrites[idx] = Serial.newer(seq, than: tileSeq[idx])
                if !scrollWrites[idx] {
                    traceTile(idx, "viewer scroll-SKIP seq=\(seq) tileSeq=\(tileSeq[idx])")
                }
            }
        }

        // In place, no snapshot (that would be a full-canvas copy — 59 MB at
        // 5K — per scroll op). Every destination must read PRE-op content, so rows
        // are visited moving away from their sources: dy > 0 reads rows below
        // → ascending; dy < 0 → descending. Source rows are then always
        // untouched when read. Within one row (dy == 0) the spans are visited
        // in the direction of dx and moved with memmove.
        let rowStride = width * 4
        let colsForward = dx >= 0
        func copyRow(_ row: Int) {
            let srcRow = row + dy
            guard srcRow >= 0, srcRow < height else { return }
            let tr = row / tileSize
            for step in 0...(tc1 - tc0) {
                let tc = colsForward ? tc0 + step : tc1 - step
                let idx = tr * grid.cols + tc
                guard scrollWrites[idx] else { continue }
                let spanX0 = max(tc * tileSize, x0)
                let spanX1 = min(tc * tileSize + tileSize, x1, width)
                guard spanX0 < spanX1, spanX0 + dx >= 0, spanX1 + dx <= width else { continue }
                memmove(base.advanced(by: row * rowStride + spanX0 * 4),
                        base.advanced(by: srcRow * rowStride + (spanX0 + dx) * 4),
                        (spanX1 - spanX0) * 4)
            }
        }
        if dy > 0 {
            for row in y0..<y1 { copyRow(row) }
        } else {
            for row in stride(from: y1 - 1, through: y0, by: -1) { copyRow(row) }
        }

        for tr in tr0...tr1 {
            for tc in tc0...tc1 {
                let idx = tr * grid.cols + tc
                guard scrollWrites[idx] else { continue }
                scrollWrites[idx] = false
                let (tx, ty, tw, th) = grid.rect(of: idx)
                guard max(tx, x0) < min(tx + tw, x1), max(ty, y0) < min(ty + th, y1) else { continue }
                tileSeq[idx] = seq
                // Verified scroll promotion: fold the actual written result so
                // the host can check its optimistic mirror marks.
                let h = XXH64.hashRows(frame: UnsafeRawBufferPointer(canvas),
                                       bytesPerRow: rowStride, x: tx, y: ty, tw: tw, th: th)
                digest ^= scrollDigestMix(tile: idx, hash: h)
                traceTile(idx, "viewer scroll-write seq=\(seq) dy=\(dy) resultHash=\(String(h, radix: 16))")
                dirty.mark(idx)
            }
        }
        stats.scrollsApplied += 1
        // Contamination report: ANY tile already carrying a seq ≥ this scroll's
        // (a record from this-or-a-later batch beat the TLV) may have polluted
        // the pre-scroll snapshot — including tiles OUTSIDE the rect that
        // in-rect destinations sourced from (otherwise the real-trace golden
        // diverges). In-rect such tiles were LWW-skipped above; out-of-rect
        // ones are collected here.
        for idx in 0..<tileSeq.count where !Serial.newer(seq, than: tileSeq[idx]) && tileSeq[idx] != seq {
            scrollSkipped.append(UInt16(idx))
        }
        // Always sent: the digest verifies the host's optimistic promotion
        // even when nothing was LWW-skipped.
        scrollSkipped.withUnsafeBufferPointer { skipped in
            sendFrame { ControlFrames.scrollAck(frameSeq: seq, skipped: skipped, digest: digest, into: $0) }
        }
    }

    // MARK: - Datagram apply (§5)

    public func handleDatagram(_ data: Data, nowUS: UInt64) {
        rxNowUS = nowUS
        guard state == .running else { return }
        // A tile can also have reserved flags set. Require the complete
        // audio header, including the zero count, before diverting it.
        if let wireAudio = data.withUnsafeBytes({ AudioWirePacket.parse($0) }) {
            let codecs = commonAudio & WireCaps.audioCodecs
            let enhanced = commonAudioEnhanced
            let redundancy = commonAudioRedundancy
            if codecs != 0 && !audioPaused && !audioBlocked {
                if let onAudioWirePacket {
                    if !wireAudio.isEnhanced || enhanced {
                        onAudioWirePacket(wireAudio, data, codecs, enhanced, redundancy, nowUS)
                    }
                } else if case let .legacy(audio) = wireAudio {
                    onAudioPacket?(audio, data, codecs, nowUS)
                }
            }
            return
        }
        let signpostState = Signposts.viewer.beginInterval("apply", id: Signposts.viewer.makeSignpostID())
        defer { Signposts.viewer.endInterval("apply", signpostState) }
        stats.datagramsReceived += 1
        stats.bytesIn += data.count
        deliveredBytes += data.count
        let ok = data.withUnsafeBytes { buf -> Bool in
            var headerReader = ByteReader(buf)
            guard let header = DatagramHeader.parse(&headerReader) else { return false }
            guard Datagram.parse(buf, { [self] h, record in
                processRecord(h, record, nowUS: nowUS)
            }) else { return false }
            acks.note(header, nowUS: nowUS) { sendAck(frameSeq: $0, dgramCnt: $1, bitmap: $2) }
            return true
        }
        if !ok {
            stats.malformedDatagrams += 1 // INV-6: reject atomically, never crash
        }
        notifyPresentIfDirty()
    }

    /// ACK cadence (§3.5) + reassembly expiry + decoder silent-stall watchdog (§5).
    /// Call regularly (~1 ms in tests, 4 ms in ViewerSession).
    public func tick(nowUS: UInt64) {
        guard state == .running else { return }
        let stalledTooLong = video.checkStalls(
            nowUS: nowUS,
            onStall: { stats.videoDecoderStalls += 1 },
            onSyncRequest: { region, generation in
                stats.videoSyncRequests += 1
                sendControl(.syncRequest(region: UInt8(region), generation: generation))
            }
        )
        if stalledTooLong {
            enterFailed("video region stalled for > \(VideoRegionTable.undecodableLimitUS / 1000) ms")
            return
        }
        var unblockedNative = false
        for slot in 0..<pendingDecodes.count {
            if let pending = pendingDecodes[slot], !pending.hasPendingDecode {
                // checkStalls abandoned the box, so its completion cannot run.
                pendingDecodes[slot] = nil
                stats.videoDecodeFailures += 1
                onVideoLog?("video_failure", "region=\(slot) reason=\"stalled\"")
                unblockedNative = true
            }
        }
        if unblockedNative {
            drainVideo(nowUS: nowUS)
            guard state == .running else { return }
        }
        // What the link delivered, for the host's link estimate (§4.9). Only
        // when pixels arrived since the last report: idle sends nothing
        // (INV-10).
        if hostCaps & WireCaps.deliveryReports != 0, deliveredBytes != lastReceivedReportBytes,
           nowUS &- lastReceivedReportUS >= 250_000 {
            lastReceivedReportUS = nowUS
            lastReceivedReportBytes = deliveredBytes
            sendControl(.received(bytes: UInt64(deliveredBytes), tUS: nowUS))
        }
        acks.tick(nowUS: nowUS) { sendAck(frameSeq: $0, dgramCnt: $1, bitmap: $2) }
        reassembler.expire(nowUS: nowUS) { tile, seq in
            stats.reasmExpired += 1
            // Received ≠ applied (the DELTA_NACK principle, third instance):
            // this partial's datagrams may all have been delivered and ACKed
            // — spread past the expiry window by queuing/reorder — in which
            // case the host has promoted a tile this canvas never applied,
            // and static content then never re-qualifies: a permanent stale
            // square. Report it so the host demotes and re-sends.
            sendFrame { ControlFrames.deltaNack(frameSeq: seq, tile: UInt16(tile), into: $0) }
        }
    }

    /// Received ≠ applied (the DELTA_NACK principle, general form): the
    /// datagram carrying this record will be ACKed, and on that ACK the host
    /// promotes the tile as delivered. If the record would have won the LWW
    /// gate but could not be applied (malformed, undecodable, reassembly
    /// rejected), the canvas keeps stale pixels the host believes are
    /// current — and static content never re-qualifies. NACK so the host
    /// demotes the tile and re-sends it absolute. (NACKs precede the batch
    /// ACK: records are processed before `acks.note`, on the ordered control
    /// stream.) A record that lost LWW needs no NACK — the newer send owns
    /// the host's in-flight slot, so this one's ACK is stale there anyway.
    private func rejectRecord(tile: Int, seq: UInt32) {
        stats.recordsSkipped += 1
        guard Serial.newer(seq, than: tileSeq[tile]) else { return }
        stats.recordsRejectedNacked += 1
        sendFrame { ControlFrames.deltaNack(frameSeq: seq, tile: UInt16(tile), into: $0) }
    }

    private func processRecord(_ header: DatagramHeader, _ record: TileRecord, nowUS: UInt64) {
        guard let grid, Int(record.tileIdx) < grid.count else {
            stats.recordsSkipped += 1
            return
        }
        let tile = Int(record.tileIdx)
        guard record.payload.count <= Self.maxTilePayload + 16 else {
            rejectRecord(tile: tile, seq: header.frameSeq)
            return
        }
        // INV-2: per-tile LWW — never drop a whole batch as stale. Cache
        // records bypass this pre-gate: a canvas-stale STORE must still store
        // (receipt ⇒ stored); applyCacheRecord re-applies the canvas gate.
        guard Serial.newer(header.frameSeq, than: tileSeq[tile]) || record.opcode == Opcode.cache else {
            stats.recordsStale += 1
            traceTile(tile, "viewer stale-block seq=\(header.frameSeq) tileSeq=\(tileSeq[tile])")
            return
        }
        if record.fragCnt == 1 {
            applyPayload(tile: tile, seq: header.frameSeq, opcode: record.opcode,
                         payload: record.payload, captureTimestampUS: header.captureTimestampUS)
        } else {
            switch reassembler.reassemble(tile: tile, opcode: record.opcode,
                                          fragIdx: record.fragIdx, fragCnt: record.fragCnt,
                                          payload: record.payload, seq: header.frameSeq,
                                          captureTimestampUS: header.captureTimestampUS, nowUS: nowUS) {
            case .pending, .ignored:
                break
            case .rejected:
                rejectRecord(tile: tile, seq: header.frameSeq)
            case let .complete(opcode, seq, captureTimestampUS, payload):
                // Re-check LWW: a newer unfragmented record may have applied
                // meanwhile. Cache records pass through — their store must
                // proceed regardless, and applyCacheRecord re-gates the
                // canvas write.
                guard Serial.newer(seq, than: tileSeq[tile]) || opcode == Opcode.cache else {
                    stats.recordsStale += 1
                    return
                }
                applyPayload(tile: tile, seq: seq, opcode: opcode, payload: payload,
                             captureTimestampUS: captureTimestampUS)
            }
        }
    }

    /// Hash-pinned DELTA (§4.8): verify the canvas tile hashes to the pinned
    /// base, then apply XOR (mode 0) or blit the absolute sub-rect (mode 1).
    /// A base mismatch is a clean drop (expected count: zero — quiescent-
    /// acked discipline makes the base provable; the stat exists so any
    /// unforeseen desync is loud in telemetry rather than silent).
    private func applyDelta(tile: Int, seq: UInt32,
                            payload: UnsafeRawBufferPointer, captureTimestampUS: UInt64) {
        guard let grid, let canvas else { return }
        let (x, y, tw, th) = grid.rect(of: tile)
        guard let delta = DeltaPayload.parse(payload, tileWidth: tw, tileHeight: th),
              let source = decodeInner(delta.innerOpcode, delta.inner, width: delta.width, height: delta.height)
        else {
            rejectRecord(tile: tile, seq: seq)
            return
        }
        guard Serial.newer(seq, than: tileSeq[tile]) else {
            stats.recordsStale += 1
            return
        }
        // Pin: the canvas tile must be exactly the base the host diffed against.
        let current = XXH64.hashRows(frame: UnsafeRawBufferPointer(canvas),
                                     bytesPerRow: grid.width * 4, x: x, y: y, tw: tw, th: th)
        guard current == delta.baseHash else {
            stats.deltaBaseMisses += 1
            traceTile(tile, "viewer DELTA base-miss seq=\(seq)")
            // Received ≠ applied for a hash-pinned residual: the host's
            // bitmap ACK would otherwise promote this record's target hash
            // as acked and every later delta would pin to a base this canvas
            // never had (a measured permanent-divergence spiral). Report it
            // so the host demotes the tile and heals with an absolute record.
            sendFrame { ControlFrames.deltaNack(frameSeq: seq, tile: UInt16(tile), into: $0) }
            return
        }
        if delta.mode == 0 {
            // `source` may point into the datagram at any byte offset: read
            // it unaligned (binding it as UInt32 would be undefined behaviour).
            for row in 0..<th {
                let canvasRow = canvas.baseAddress!
                    .advanced(by: ((y + row) * grid.width + x) * 4)
                    .assumingMemoryBound(to: UInt32.self)
                for col in 0..<tw {
                    canvasRow[col] ^= source.loadUnaligned(fromByteOffset: (row * tw + col) * 4,
                                                           as: UInt32.self)
                }
            }
        } else {
            for row in 0..<delta.height {
                canvas.baseAddress!
                    .advanced(by: ((y + delta.y + row) * grid.width + x + delta.x) * 4)
                    .copyMemory(from: source.baseAddress!.advanced(by: row * delta.width * 4),
                                byteCount: delta.width * 4)
            }
        }
        commitTile(tile, seq: seq, captureTimestampUS: captureTimestampUS)
        stats.deltasApplied += 1
        traceTile(tile, "viewer DELTA apply seq=\(seq) mode=\(delta.mode)")
    }

    private func applyPayload(tile: Int, seq: UInt32, opcode: UInt8,
                              payload: UnsafeRawBufferPointer, captureTimestampUS: UInt64) {
        guard let grid, let canvas else { return }
        if opcode == Opcode.cache {
            applyCacheRecord(tile: tile, seq: seq, payload: payload,
                             captureTimestampUS: captureTimestampUS)
            return
        }
        if opcode == Opcode.delta {
            applyDelta(tile: tile, seq: seq, payload: payload,
                       captureTimestampUS: captureTimestampUS)
            return
        }
        // Non-cache records reach here only when LWW-newer (pre-gated).
        guard Serial.newer(seq, than: tileSeq[tile]) else {
            stats.recordsStale += 1
            return
        }
        let (x, y, tw, th) = grid.rect(of: tile)
        // Reserved/unknown opcodes land in decodeInner's default: skip, never crash.
        guard let source = decodeInner(opcode, payload, width: tw, height: th) else {
            rejectRecord(tile: tile, seq: seq)
            return
        }
        // INV-8: straight into the canvas rect, exactly as coded.
        TileOps.apply(tight: source, into: canvas, canvasWidth: grid.width, x: x, y: y, tw: tw, th: th)
        if opcode == Opcode.webp { stats.lossyTilesApplied += 1 }
        traceTile(tile, "viewer apply seq=\(seq) hash=\(String(XXH64.hash([UInt8](source)), radix: 16))")
        commitTile(tile, seq: seq, captureTimestampUS: captureTimestampUS)
    }

    private func resolvedVideoCaps(width: Int, height: Int, tenBit: Bool) -> UInt32 {
        videoCapsForSize?(width, height, tenBit) ?? (tenBit ? (videoCaps & ~WireCaps.videoGSC4) : videoCaps)
    }

    private func helloOKCaps(videoCaps: UInt32) -> UInt32 {
        let negotiatedColor = ColorMode.negotiate(hostCaps: hostCaps, viewerCaps: requestedColorCaps)
        return (advertiseCursor ? WireCaps.cursor : 0)
            | (advertiseLossyTiles ? WireCaps.lossyTiles : 0)
            | (requestHighRefresh ? hostCaps & WireCaps.highRefresh : 0)
            | negotiatedColor.requiredCaps
            | commonAudio
            | videoCaps
            | WireCaps.hostDisplaySize
            | (advertiseDiagnosticsBundle ? hostCaps & WireCaps.diagnosticsBundle : 0)
            | (advertiseHostEndpoints ? hostCaps & WireCaps.hostEndpoints : 0)
    }

    /// Decodes an absolute-codec payload (RAW / LZ4 / LZBITMAP / VP8L / VP8 / WEBPL10) of
    /// a `width × height` rect; nil unless it decodes to exactly that
    /// many bytes. RAW is returned in place; the rest land in `decodeScratch`
    /// (valid until the next decode).
    private func decodeInner(_ opcode: UInt8, _ payload: UnsafeRawBufferPointer,
                             width: Int, height: Int) -> UnsafeRawBufferPointer? {
        let expected = width * height * 4
        let decoded: Int
        switch opcode {
        case Opcode.raw:
            return payload.count == expected ? payload : nil
        case Opcode.lz4:
            decoded = lz4.decode(src: payload, dst: decodeScratch)
        case Opcode.lzbitmap:
            decoded = lz4.decodeBitmap(src: payload, dst: decodeScratch)
        case Opcode.webpl:
            decoded = webp.decodeLossless(src: payload, width: width, height: height, dst: decodeScratch)
        case Opcode.webp:
            guard !colorMode.is10Bit else { return nil }
            decoded = webp.decodeBGRA(src: payload, width: width, height: height, dst: decodeScratch)
        case Opcode.webpl10:
            guard colorMode.is10Bit else { return nil }
            decoded = WebPL10Codec.decode(
                payload: payload, width: width, height: height,
                webp: webp, lz4: lz4, lsbScratch: lsbDecodeScratch, into: decodeScratch
            )
        default:
            return nil
        }
        return decoded == expected ? UnsafeRawBufferPointer(rebasing: decodeScratch[0..<expected]) : nil
    }

    /// A record won LWW and its pixels are on the canvas: advance the tile's
    /// seq, queue it for present, and feed glass-to-glass telemetry.
    private func commitTile(_ tile: Int, seq: UInt32, captureTimestampUS: UInt64) {
        tileSeq[tile] = seq
        dirty.mark(tile)
        if appliedCaptureTS.count < 8192 { // glass-to-glass telemetry (§3.3 capture_ts)
            appliedCaptureTS.append(captureTimestampUS)
        }
        stats.recordsApplied += 1
        notePictureAvailable()
        if milestones.firstTileUS == 0 { milestones.firstTileUS = max(rxNowUS, 1) }
    }

    @inline(__always)
    private func notePictureAvailable() {
        if !hasCurrentPicture {
            hasCurrentPicture = true
            onFirstPictureAvailable?()
        }
    }


    // MARK: - Session tile cache (§4.8)

    private func applyCacheRecord(tile: Int, seq: UInt32,
                                  payload: UnsafeRawBufferPointer, captureTimestampUS: UInt64) {
        guard let grid, let canvas else { return }
        let (x, y, tw, th) = grid.rect(of: tile)
        guard tw == TileGrid.tileSize, th == TileGrid.tileSize,  // cache ops are full-tile only
              let op = CachePayload.parse(payload) else {
            rejectRecord(tile: tile, seq: seq)
            return
        }
        switch op {
        case let .storeApply(slotU16, innerOpcode, inner):
            guard Int(slotU16) < ViewerTileCache.slotCount,
                  let source = decodeInner(innerOpcode, inner, width: tw, height: th) else {
                rejectRecord(tile: tile, seq: seq)
                return
            }
            let slot = Int(slotU16)
            traceTile(tile, "viewer STORE decode inner=\(innerOpcode) payloadLen=\(inner.count)")
            // Store on receipt — independent of the canvas LWW gate, but
            // slot-LWW-gated by store seq (see ViewerTileCache.slotSeq).
            if tileCache.store(slot: slot, seq: seq, tile: source) {
                stats.cacheStores += 1
                traceTile(tile, "viewer STORE seq=\(seq) slot=\(slot)")
            } else {
                traceTile(tile, "viewer STORE slot-stale seq=\(seq) slot=\(slot) slotSeq=\(tileCache.storedSeq(slot))")
            }
            // Canvas apply, LWW-gated.
            if Serial.newer(seq, than: tileSeq[tile]) {
                traceTile(tile, "viewer STORE canvas-apply seq=\(seq) was=\(tileSeq[tile]) srcHash=\(String(XXH64.hash([UInt8](source)), radix: 16))")
                TileOps.apply(tight: source, into: canvas, canvasWidth: grid.width,
                              x: x, y: y, tw: tw, th: th)
                commitTile(tile, seq: seq, captureTimestampUS: captureTimestampUS)
            } else {
                stats.recordsStale += 1
            }
        case let .ref(slotU16, expected):
            guard Int(slotU16) < ViewerTileCache.slotCount else {
                rejectRecord(tile: tile, seq: seq)
                return
            }
            let slot = Int(slotU16)
            guard Serial.newer(seq, than: tileSeq[tile]) else {
                traceTile(tile, "viewer REF lww-stale seq=\(seq)")
                stats.recordsStale += 1
                return
            }
            guard let entry = tileCache.lookup(slot: slot, expectedHash: expected) else {
                traceTile(tile, "viewer REF MISS seq=\(seq) slot=\(slot) valid=\(tileCache.isValid(slot))")
                stats.cacheRefMisses += 1
                // Received ≠ applied: the host would promote this tile on
                // the ACK. The NACK also tells it this slot is unusable, so
                // the resend can't REF the same slot and miss again.
                sendFrame { ControlFrames.deltaNack(frameSeq: seq, tile: UInt16(tile), into: $0) }
                return
            }
            traceTile(tile, "viewer REF apply seq=\(seq) slot=\(slot)")
            TileOps.apply(tight: entry, into: canvas, canvasWidth: grid.width,
                          x: x, y: y, tw: tw, th: th)
            commitTile(tile, seq: seq, captureTimestampUS: captureTimestampUS)
            stats.cacheRefsApplied += 1
        }
    }

    // MARK: - ACK generation (§3.5)

    /// Every ACK the tracker emits goes out here, counted once.
    private func sendAck(frameSeq: UInt32, dgramCnt: UInt16, bitmap: UnsafeRawBufferPointer) {
        sendFrame { ControlFrames.ack(frameSeq: frameSeq, dgramCnt: dgramCnt, bitmap: bitmap, into: $0) }
        stats.acksSent += 1
    }

    /// Per-batch control frames: encoded into `controlScratch`, no
    /// intermediate arrays (§8.1). Silent once .failed, like sendControl.
    private func sendFrame(_ write: (UnsafeMutableRawBufferPointer) -> Int) {
        guard state != .failed else { return }
        let n = write(controlScratch)
        transport.sendControl(Data(bytes: controlScratch.baseAddress!, count: n))
    }

    private func sendControl(_ message: ControlMessage) {
        // .failed is terminal and silent (onFailed's contract), whatever
        // path a late send comes from.
        guard state != .failed else { return }
        // An oversize body would make the host tear the stream down.
        guard let bytes = message.encodedForSend() else { return }
        transport.sendControl(Data(bytes))
    }

    // MARK: - Canvas access

    /// RESIZE request (§3.5): ask the host for a session geometry. The host
    /// applies it in session and re-HELLOs on the same connection (§4.10).
    public func requestResize(mode: UInt8, widthPoints: Int, heightPoints: Int, scale: Int) {
        guard state == .running else { return }
        sendControl(.resize(mode: mode, width: UInt16(clamping: widthPoints),
                            height: UInt16(clamping: heightPoints),
                            scale: UInt8(clamping: scale)))
    }

    /// Remote input (viewer → host, reliable). Canvas-pixel coordinates.
    public func sendInput(kind: UInt8, x: Int, y: Int, a: Int, b: Int) {
        guard state == .running else { return }
        sendControl(.input(kind: kind, x: UInt16(clamping: x), y: UInt16(clamping: y),
                           a: Int32(clamping: a), b: Int32(clamping: b)))
    }

    /// Pause content entirely (keep-alives only — the viewer can't be seen)
    /// or resume it. Call on the engine's confining queue.
    public func setContentPaused(_ paused: Bool) {
        guard state == .running else { return }
        audioPaused = paused
        if paused { onAudioReset?() }
        sendControl(.pauseHint(paused: paused))
    }

    /// Read access to the canvas (tests, and the present blit).
    public func withCanvas<R>(_ body: (UnsafeRawBufferPointer) -> R) -> R? {
        guard let canvas else { return nil }
        return body(UnsafeRawBufferPointer(canvas))
    }

    private func ensureOverlay() {
        guard overlay == nil, let canvas else { return }
        let o = UnsafeMutableRawBufferPointer.allocate(byteCount: canvas.count, alignment: 16_384)
        o.baseAddress!.initializeMemory(as: UInt8.self, repeating: 0, count: canvas.count)
        overlay = o
    }

    private func materializeNativeSlot(_ slot: Int) -> Bool {
        guard slot < nativeFrames.count, let frame = nativeFrames[slot], let grid else { return true }
        if !nativeCopied[slot] {
            ensureOverlay()
            guard let overlay else { return false }
            guard frame.copyPixels(into: overlay, grid: grid, colorMode: colorMode) else { return false }
            nativeCopied[slot] = true
        }
        nativeFrames[slot] = nil
        nativeCopied[slot] = false
        let nativeTag = VideoRegionTable.overlayRegionNativeBit | UInt8(slot)
        for t in 0..<grid.count where overlayRegion[t] == nativeTag {
            overlayRegion[t] = UInt8(slot)
            if overlayShows(t) { dirty.mark(t) }
        }
        return true
    }

    private func copyNativeOverlay() -> Bool {
        guard let grid else { return true }
        let hasUncopied = (0..<nativeFrames.count).contains { nativeFrames[$0] != nil && !nativeCopied[$0] }
        guard hasUncopied else { return true }
        ensureOverlay()
        guard let overlay else { return false }
        // Copy older-stamped slot before newer-stamped slot so any hypothetical
        // overlapping rect preserves the newer slot's pixels.
        let order: [Int]
        if nativeFrames.count == 2, nativeFrames[0] != nil, nativeFrames[1] != nil,
           Serial.newer(nativeStamps[0], than: nativeStamps[1]) {
            order = [1, 0]
        } else {
            order = Array(0..<nativeFrames.count)
        }
        for slot in order {
            guard let frame = nativeFrames[slot], !nativeCopied[slot] else { continue }
            guard frame.copyPixels(into: overlay, grid: grid, colorMode: colorMode) else { return false }
            nativeCopied[slot] = true
        }
        return true
    }

    /// Tile source classification for `MetalCanvasRenderer`:
    /// `0` = lossless canvas, `1` = native slot 0, `2` = native slot 1, `3` = CPU overlay.
    @inline(__always)
    private func metalTileSource(_ t: Int) -> UInt8 {
        guard overlayShows(t) else { return 0 }
        let reg = overlayRegion[t]
        if reg & VideoRegionTable.overlayRegionNativeBit != 0 {
            let slot = Int(reg & VideoRegionTable.overlayRegionMask)
            if slot < nativeFrames.count, nativeFrames[slot] != nil {
                return UInt8(slot + 1)
            }
        }
        return 3
    }

    /// Same gate as withPresentSources, without converting native video.
    /// Hands out up to two concurrent native frames (slots 0 & 1) and per-tile source selection.
    func withMetalSources<R>(_ body: (UnsafeRawBufferPointer, UnsafeRawBufferPointer?,
                                      NativeVideoFrame?, NativeVideoFrame?, (Int) -> UInt8) -> R) -> R? {
        guard let canvas else { return nil }
        return body(UnsafeRawBufferPointer(canvas), overlay.map(UnsafeRawBufferPointer.init),
                    nativeFrames[0], nativeFrames[1], metalTileSource)
    }

    /// Present: the buffer each tile shows from — the overlay while it holds
    /// newer video, else the canvas.
    public func withPresentSources<R>(_ body: (_ canvas: UnsafeRawBufferPointer,
                                               _ overlay: UnsafeRawBufferPointer?,
                                               _ showsOverlay: (Int) -> Bool) -> R) -> R? {
        guard let canvas else { return nil }
        guard copyNativeOverlay() else { return nil }
        guard let overlay else { return body(UnsafeRawBufferPointer(canvas), nil, { _ in false }) }
        return body(UnsafeRawBufferPointer(canvas), UnsafeRawBufferPointer(overlay)) { self.overlayShows($0) }
    }

    /// Drains the capture timestamps of records applied since the last call —
    /// consumed by the present path to compute glass-to-glass latency
    /// (capture_ts → present; same-machine loopback only, §10.1).
    public func drainAppliedCaptureTimestamps(into out: inout [UInt64]) {
        out.removeAll(keepingCapacity: true)
        out.append(contentsOf: appliedCaptureTS)
        appliedCaptureTS.removeAll(keepingCapacity: true)
    }

    /// Consumes the Host capture timestamp (µs) of the newest video region frame
    /// applied since the last present (`0` if no video frame was applied).
    public func takeLatestAppliedVideoCaptureUS() -> UInt64 {
        let v = latestAppliedVideoCaptureUS
        latestAppliedVideoCaptureUS = 0
        return v
    }

    /// Changes on every canvas or overlay write — compare two reads to tell
    /// whether the picture moved in between (without consuming the present
    /// path's dirty set). Engine queue.
    public var contentVersion: UInt64 { dirty.version }

    /// How many tiles changed after `contentVersion` was `since`, and of how many.
    public func tilesChanged(since: UInt64) -> (changed: Int, total: Int) {
        (dirty.changed(since: since), dirty.tileCount)
    }

    /// Whether the picture changed after `contentVersion` was `since`: anywhere,
    /// or in the tiles touching a rect of canvas pixels.
    public func contentChanged(since: UInt64, x: Int = 0, y: Int = 0, width: Int? = nil, height: Int? = nil) -> Bool {
        guard let grid, width != nil || height != nil else { return since != dirty.version }
        let tile = TileGrid.tileSize
        let x0 = max(0, x), y0 = max(0, y)
        let x1 = min(grid.width, x + (width ?? grid.width)), y1 = min(grid.height, y + (height ?? grid.height))
        guard x1 > x0, y1 > y0 else { return false }
        return dirty.anyChanged(since: since, rows: (y0 / tile)..<((y1 + tile - 1) / tile),
                                columns: (x0 / tile)..<((x1 + tile - 1) / tile),
                                stride: (grid.width + tile - 1) / tile)
    }

    @inline(__always)
    private func notifyPresentIfDirty() {
        if !presentWakeArmed, state == .running, dirty.count > 0, let onPresentNeeded {
            presentWakeArmed = true
            onPresentNeeded()
        }
    }

    /// Drains the dirty-tile set (present-side consumption).
    public func drainDirtyTiles(into out: inout [Int]) {
        presentWakeArmed = false
        dirty.drain(into: &out)
    }
}
