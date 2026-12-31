public import Foundation
public import GlassActWire
import GlassActCodec
public import GlassActTransport
import os

public struct HostStats: Sendable {
    public init() {}
    public var cacheStoresSent = 0
    public var cacheRefsSent = 0
    public var scrollsSent = 0
    public var scrollSatisfiedTiles = 0
    public var bytesOut = 0
    public var datagramsSent = 0
    public var tilesSent = 0
    public var batchesSent = 0
    public var batchesDropped = 0
    public var lastTickQualifiedTiles = 0
    public var acksReceived = 0
    public var webpProbes = 0
    public var webpProbesSkipped = 0
    /// Number of large ticks whose full 64×64 VP8L batch ran on the Apple-silicon Metal GPU.
    public var metalWebpBatches = 0
    /// Total 64×64 tiles encoded via the Metal GPU VP8L path.
    public var metalWebpTiles = 0
    public var videoRegionsFormed = 0
    public var videoRegionsDissolved = 0
    /// Re-sharpening keyframes: the region went quiet after a large change.
    public var videoRefreshes = 0
    /// Region tiles handed back to their exact canvas copy while the region
    /// kept running: by REVEAL (the canvas already held them) and by a
    /// confirmed lossless record.
    public var overlayHandoffReveals = 0
    public var overlayHandoffRecords = 0
    public var videoFramesSent = 0
    public var videoBytesSent = 0
    /// Of `videoBytesSent`, the sync frames' (a region's first picture,
    /// re-sharpens, answered sync requests).
    public var videoSyncBytesSent = 0
    public var videoBacklogSkips = 0
    /// Video frames skipped by self-imposed pacing (token bucket or estimated
    /// in-flight async encoder bytes), while real transport backlog was under
    /// `queueLimitBytes`.
    public var videoPacingSkips = 0
    /// Frames the gate skipped because the encoder still had its
    /// `maxPendingFrames` in flight: the encoder, not the link, is
    /// behind.
    public var videoEncoderFullSkips = 0
    /// Sessions' video given up because a frame stayed in the encoder past
    /// `HostEngine.videoEncoderStallUS` (0 or 1 per engine).
    public var videoEncoderStalls = 0
    /// Input → update latency (`noteUpdateSent`): from a viewer's key,
    /// click, scroll or text arriving to the first update that leaves after
    /// it (tile datagrams or a video frame). The host's share of
    /// responsiveness; the round trip is the rest. Sum, count, session max.
    public var inputUpdateUSSum: UInt64 = 0
    public var inputUpdateCount = 0
    public var inputUpdateMaxUS: UInt64 = 0
    /// Regions formed on another codec because the link had no room for the
    /// preferred AV1 (`LinkRoomPolicy`).
    public var videoRegionsWithoutAV1 = 0
    /// Live regions moved to a codec the link came to allow ahead of theirs
    /// (`upgradeRegionCodec`: AV1 once the link has room or its encoder is ready).
    public var videoCodecUpgrades = 0
    /// Live `GSC4` regions stepped down hitlessly to `AV1` / `HEVC` (or tandem) after
    /// sustained Tier-2 GPU compute overload (`stepDownOverloadedGSC4`, §4.6).
    public var videoCodecStepDowns = 0
    /// Live regions moved between `GSC4` and HEVC by what is on screen (`followContentCodec`).
    public var videoContentSwaps = 0
    /// Live encoders restarted in place to follow a changed latency preference
    /// (`followEncoderSettings`).
    public var videoLatencyRestarts = 0
    /// The same, to follow a changed frame-QP ceiling alone.
    public var videoCeilingRestarts = 0
    /// Submit → delivery time of encoded frames, summed (with `clock`;
    /// virtual-time rigs record 0), and how many.
    public var videoEncodeUSSum: UInt64 = 0
    public var videoEncodeCount = 0
    /// Tiles a dissolve revealed for free (unchanged under the video)
    /// instead of repainting.
    public var overlayTilesRevealed = 0
    /// Encode ticks skipped because the viewer paused content.
    public var ticksPaused = 0
    public var keyframesSent = 0
    public var keyframeBytesSent = 0
    public var keyframeFallbacks = 0
    public var deltasSent = 0
    public var deltaNacksRepaired = 0
    public var scrollDigestRepairs = 0
    public var qualityDowngrades = 0
    public var qualityUpgrades = 0
    /// Prefer sharpness: times the sharper frame-QP ceiling went on, and
    /// times bandwidth pressure took it off again (§4.6).
    public var sharpCeilingOn = 0
    public var sharpCeilingOff = 0
    public var smoothFloorOn = 0
    public var smoothFloorOff = 0
    /// LAN lossless-first motion gate (§4.6): churning ticks kept on the
    /// lossless tile path instead of forming video, and times sustained heavy
    /// churn handed off to video.
    public var crispTicksHeldLossless = 0
    public var crispVideoFormations = 0
    public var crispFormBytes = 0
    public var crispFormTiles = 0
    public var crispFormEncode = 0
    public var crispFormBackpressure = 0
    public var governorDeferredTiles = 0
    /// Cache slots dropped after a viewer REF miss (DELTA_NACK on a REF).
    public var cacheSlotsPoisoned = 0
    /// Scrolls dropped from the SCROLL_ACK repair list before their ACK.
    public var scrollsEvictedUnacked = 0
    /// Regions dissolved because the encoder kept delivering nothing.
    public var videoEncoderFailures = 0
    /// Regions dissolved because the transport lost the video stream.
    public var videoChannelResets = 0
    /// Host-initiated `RESET_STREAM` truncations when a video flight blows its delivery time budget (§3.7, §4.6).
    public var videoStreamAborts = 0
    /// Rung 1 compact sync-frame recoveries attempted on a replacement `'V'` stream.
    public var videoRung1Recoveries = 0
    /// Video flights that stalled on a path proven fast since the last abort: restarted with an
    /// ordinary sync frame in the same codec instead of a Rung 1 compact one (§4.6).
    public var videoStallRestarts = 0
    /// Rung 2 video aborts that dissolved the region to governed `64×64` tiles.
    public var videoRung2Fallbacks = 0
    /// SYNC_REQUESTs for the live region (§4.6), sync frames sent in answer
    /// (requests coalesce: at most one every `syncRequestMinIntervalUS`), and
    /// requests ignored (no live region, or a stale generation).
    public var videoSyncRequests = 0
    public var videoSyncRequestSyncs = 0
    public var videoSyncRequestsIgnored = 0
    /// Qualified tiles deferred because the batch reached its datagram cap.
    public var batchCapDeferredTiles = 0
    public var tileBytesOut = 0 // datagram (tile-record) bytes only — the governed path
    public var lossyFirstPaintsSent = 0
    /// Churning tiles encoded with transient lossy VP8 (`Opcode.webp`) when no
    /// video region can form (#121).
    public var lossyTilesSent = 0
    /// The governor's current refill rate (bytes/s) under the rate policy.
    public var governorRate = 0
    /// The governor's decreases so far, by cause (§4.9): a building queue
    /// (> 60 ms), a severe one (> 200 ms), a loss event.
    public var governorQueueCuts = 0
    public var governorSevereCuts = 0
    public var governorLossCuts = 0
    /// Building-queue readings it held as not its own (app-limited, #143).
    public var governorQueueHolds = 0
    /// The governor's standing-queue estimate at its last decision (µs).
    public var governorQueueUS: UInt64 = 0
    /// Encode time as a share of the capture interval (EWMA, %; 0 when the
    /// host doesn't measure it) — Auto's headroom bound.
    public var encodeDutyPercent = 0
    /// Adaptive datagram pace (bytes/s) and how often it moved.
    public var datagramPaceRate = PaceController.initialRate
    public var paceDecreases = 0
    public var paceIncreases = 0
    /// Ticks skipped because the transport's pacer was backlogged (also
    /// counted in batchesDropped).
    public var pacerBacklogSkips = 0
    public var videoColdStarts = 0
    /// Number of `GSC4` region dissolves scored per-`64×64`-tile on the Metal GPU (`k_enc_score_tiles_64`).
    public var perceptualSettlesScored = 0
    /// Post-dissolve repaint tiles scheduled in Tier 1 (`score > 24`, visible repair).
    public var perceptualTier1TilesScheduled = 0
    /// Post-dissolve repaint tiles scheduled in Tier 2 (`score <= 24`, perceptually transparent / exact).
    public var perceptualTier2TilesScheduled = 0
    /// Subset of `perceptualTier2TilesScheduled` whose `GSC4` overlay was already RGB bit-exact (`score == 0`).
    public var perceptualOverlayExactTilesScheduled = 0
    /// Progressive `q = 1` lossless settle inter slices sent on a persistent `GSC4` stream (§4.6).
    public var gscLosslessSettleFrames = 0
    /// Times a persistent `GSC4` stream reached `q = 1` with `sb_non_exact == 0` (`INV-8`).
    public var gscLosslessSettlesCompleted = 0
}

/// §4 — host engine.
///
/// Queue confinement: every method must be called from one serial context (the
/// app's `encodeQueue`); `@unchecked Sendable` reflects confinement, not
/// internal locking. No actors/await in the pixel path (§2, §8.8). Time is
/// always injected (`nowUS`) so the trace/replay rig is deterministic.
public final class HostEngine: @unchecked Sendable {
    public enum EngineState: Equatable, Sendable {
        case idle
        case helloSent
        case running
        case failed
    }

    struct BatchTile {
        var tileIdx: UInt16
        var hash: UInt64
        var firstDgram: Int32
        var lastDgram: Int32
        /// Tile-cache involvement: 0 none, 1 this send STOREs into cacheSlot,
        /// 2 this send is a REF to cacheSlot.
        var cacheKind: UInt8 = 0
        /// True when this send carries transient lossy VP8 (`Opcode.webp`, #121).
        var lossy: Bool = false
        var cacheSlot: UInt16 = 0
        /// Unconfirmed datagrams still carrying fragments of this tile. The
        /// tile's send is ACK-confirmed only when this reaches zero — for a
        /// fragmented tile, *every* datagram carrying one of its fragments
        /// must be confirmed, else the viewer cannot have applied it (its
        /// reassembly is all-or-nothing) and marking it acked would diverge.
        var remaining: Int32
    }

    struct OpenBatch {
        var active = false
        var frameSeq: UInt32 = 0
        var sendTimeUS: UInt64 = 0
        /// Time for this batch's last datagram to leave the host: its own
        /// bytes plus whatever the transport's pacer still held at send
        /// time, at the pace in effect then. The timeout's serialization
        /// allowance.
        var serializationUS: UInt64 = 0
        /// The same split for path-delay samples: time for what the pacer
        /// held ahead of this batch, and for the batch's own bytes.
        var aheadUS: UInt64 = 0
        var ownUS: UInt64 = 0
        /// The adaptive pace this batch was sent at (0 = transport doesn't
        /// pace), and its own bytes — the controller's input on resolution.
        var paceRate = 0
        var byteSize = 0
        var dgramCnt = 0
        var confirmed: [Bool] = []
        var confirmedCnt = 0
        var tiles: [BatchTile] = []
        /// Per datagram, the first tile entry it carries a record for (tiles
        /// are packed in order and each spans consecutive datagrams, so a
        /// datagram's tiles are the contiguous run starting here). Lets an
        /// ACK touch only the tiles in newly confirmed datagrams — a full scan
        /// would be O(datagrams × tiles), ~47M steps for a 16 MB batch.
        var dgramFirstTile: [Int32] = []
    }

    public let grid: TileGrid
    public private(set) var state: EngineState = .idle
    public internal(set) var stats = HostStats()
    public internal(set) var srttUS: UInt64 = 0
    /// The latest PING round trip, unsmoothed, when it came back, and the
    /// best seen: a queueing reading that's at most a second old.
    var pingRTTLatestUS: UInt64 = 0
    var pingRTTAtUS: UInt64 = 0
    var pingRTTMinUS: UInt64 = .max
    /// The video gate also cuts on the latest PING's queue reading, not only
    /// the transport's smoothed one (`videoPingQueueUS`). Off only to
    /// measure against (the bench).
    public var freshQueueSignal = true
    /// What the link delivers, from the viewer's RECEIVED reports, which
    /// this host asks for in HELLO (`WireCaps.deliveryReports`). Off only to
    /// measure against (the bench).
    public var requestDeliveryReports = true
    var linkEstimate = LinkEstimate()
    /// When the host last held back something it had to send, and when the
    /// stretch of that it's in began (`hostLimited`).
    var lastLimitedUS: UInt64 = 0
    var limitedSinceUS: UInt64 = 0
    public var linkDeliveredBytesPerSecond: Int {
        linkEstimate.deliveredBytesPerSecond(nowUS: max(lastEncodeNowUS, latestEngineNowUS))
    }
    /// Viewer-reported link capacity (queued spans over ~60 s), never under
    /// what the link delivered in the last ~10 s (matching `thinLinkEvidence`):
    /// a stale or momentary low queued sample must not pin `videoRate` below
    /// recent delivered throughput. 0 with no queued reading.
    public var linkCapacityBytesPerSecond: Int {
        let nowUS = max(lastEncodeNowUS, latestEngineNowUS)
        let capacity = linkEstimate.capacityBytesPerSecond(nowUS: nowUS)
        return capacity == 0 ? 0 : max(capacity, linkEstimate.deliveredBytesPerSecond(nowUS: nowUS))
    }
    public var linkReports: Int { linkEstimate.reports }

    let transport: any GlassActTransport
    /// §4.2 per-tile bookkeeping + owed-send queues (TileLedger).
    var ledger: TileLedger
    var batches = [OpenBatch(), OpenBatch()]
    var nextFrameSeq: UInt32 = 1
    private var deframer = ControlDeframer()
    /// Reused decode buffers for per-batch ACK / SCROLL_ACK / DELTA_NACK
    /// frames so host-side control parsing allocates nothing in steady state
    /// (INV-7, #28).
    private var ackBitmapScratch: [UInt8] = []
    private var controlTilesScratch: [UInt16] = []
    let tileScratch: UnsafeMutableRawBufferPointer
    private let lz4Out: UnsafeMutableRawBufferPointer
    private let bitmapOut: UnsafeMutableRawBufferPointer
    private let encodeOut: UnsafeMutableRawBufferPointer
    struct EncodedMeta {
        var opcode: UInt8 = 0
        var length: Int32 = 0
        /// Best payload length among cheap full-tile codecs (RAW / LZ4 / LZBITMAP)
        /// before VP8L and DELTA, used to evaluate VP8L decisiveness consistently
        /// whether full-tile VP8L ran on CPU workers or asynchronously on Metal GPU.
        var cheapLength: Int32 = 0
        /// VP8L probe result for routing memory: 0 = not attempted,
        /// 1 = won decisively (≥ 1/16 below the cheap best — worth the probe
        /// time), 2 = lost, failed the smaller-than-RAW gate, or won by a
        /// margin too thin to buy its ~240 µs (photographic tiles: LZBITMAP
        /// lands within tenths of a percent of VP8L, measured on the video
        /// synth — a hair-thin win still routes the position away).
        var webpOutcome: UInt8 = 0
    }
    var encodeMeta: ContiguousArray<EncodedMeta>
    var qualTiles = ContiguousArray<Int32>()
    private var qualHashes = ContiguousArray<UInt64>()
    // Codec routing memory (positional; design from BENCHMARKS "Codec
    // routing measurement"): no cheap static signal separates AA text
    // (LZ4-hostile, VP8L-friendly) from photographic content (hostile to
    // both), but content *class* is positionally coherent even when exact
    // pixels churn — so the expensive codec's own outcome, remembered per
    // tile position, is the classifier.
    // A tile whose VP8L probe fails to win *decisively* (photographic tiles:
    // LZBITMAP lands within tenths of a percent of VP8L, so a strict win can
    // still be worthless) skips VP8L for `webpBackoff` subsequent probes
    // (8, doubling to 64 on repeated failure); a decisive win clears the
    // backoff. Byte regret is bounded by one backoff window
    // after a class change; on photographic churn ≥ 87 % of probe time is
    // avoided.
    private var webpSkips: ContiguousArray<UInt8>
    private var webpBackoff: ContiguousArray<UInt8>
    private var webpTryFlags: ContiguousArray<UInt8>
    /// Lossy-first churning tiles when no video region can form (#121):
    /// per-tile last change timestamp (µs), consecutive churn count within
    /// `lossyChurnWindowUS`, and per-qualifying-tile lossy encode flags.
    private var tileChangedUS: ContiguousArray<UInt64>
    private var tileChurnCount: ContiguousArray<UInt8>
    private var lossyTryFlags: ContiguousArray<UInt8>
    /// Negotiated from the viewer's HELLO_OK `WireCaps.lossyTiles` bit.
    public private(set) var lossyTilesNegotiated = false
    /// Negotiated from the viewer's HELLO_OK `WireCaps.color10Bit` bit in 10-bit/HDR sessions
    /// (unless disabled via `webpl10Enabled` for A/B benchmarks or tests).
    public private(set) var webpl10Negotiated = false
    /// Test / bench knob: disable 8+2 bit-split VP8L in 10-bit sessions for A/B comparison.
    public var webpl10Enabled = true
    /// Enable lossy-first churning tiles when no video region can form (#121).
    /// Off only for A/B benchmarking (`--no-lossy-tiles`) or tests.
    public var lossyTilesEnabled = true
    /// How long a lossy tile must hold still before settling to exact lossless
    /// (matches video's `defaultHandoffStillUS`, 1 s).
    public var lossySettleStillUS: UInt64 = HostEngine.defaultLossySettleStillUS
    /// Lossy VP8 quality (0–100) for churning tiles.
    public var lossyTileQuality: Float = HostEngine.defaultLossyTileQuality
    public static let lossyChurnWindowUS: UInt64 = 500_000
    /// Consecutive repeat changes within `lossyChurnWindowUS` before a tile
    /// enters lossy-first mode (`2` = 3rd change, keeping 1–2 frame UI switches
    /// lossless while sustained 60 Hz motion enters lossy in ~50 ms).
    public static let lossyChurnMinRepeats: UInt8 = 2
    /// Minimum churning tiles on a tick before lossy-first engages (mirrors
    /// video's `pinnedFormMinTiles = 32` so typing, carets, and small spinners
    /// stay 100 % lossless).
    public static let lossyChurnMinTiles = HostEngine.pinnedFormMinTiles
    public static let defaultLossySettleStillUS: UInt64 = 1_000_000
    public static let defaultLossyTileQuality: Float = 65
    /// True when churning tiles should go lossy-first: viewer supports
    /// `Opcode.webp`, feature is enabled, and no video region can form.
    var lossyTileModeActive: Bool {
        lossyTilesEnabled && lossyTilesNegotiated
            && (!videoNegotiated || videoStalled || isVideoSuppressedByRung2)
            && !regionActive
    }
    /// Tiles currently showing (or awaiting ACK of) transient lossy pixels that
    /// still owe an exact lossless settle (`INV-8`).
    public var pendingLossyTiles: Int { ledger.lossyPendingCount }
    /// Per-tile compressed 6-bit LSB metadata written by CPU workers while Metal GPU
    /// encodes the MSB8 VP8L batch for 10-bit/HDR ticks (`>= metalWebpMinTiles`).
    struct MetalLsbMeta {
        var mode: UInt8 = WebPL10LSBMode.msbTop2
        var constByte: UInt8 = 0
        var length: UInt16 = 0
    }
    #if os(macOS)
    /// Apple-silicon Metal VP8L 64×64 tile encoder for large bursts & settles (`>= metalWebpMinTiles`),
    /// overlapping GPU VP8L with CPU `extract + LZ4 + LZBITMAP + DELTA` (`INV-7`: grow-only buffers).
    private var metalVP8L: MetalVP8LTileEncoder?
    private var metalTileXY = ContiguousArray<(x: Int, y: Int)>()
    private var metalTileSlots = ContiguousArray<Int32>()
    /// Lazily allocated only in 10-bit/HDR sessions when `metalVP8L != nil` (`INV-7`).
    private var metalLsbOut: UnsafeMutableRawBufferPointer?
    private var metalLsbMeta = ContiguousArray<MetalLsbMeta>()
    static let metalWebpEnabled: Bool = {
        ProcessInfo.processInfo.environment["GLASSACT_NO_METAL_WEBP"] != "1"
            && MetalVP8LTileEncoder.hasCapableGPU
    }()
    #endif
    // DELTA (§4.8) — per-qualifying-tile ACKed base hash (0 = delta ineligible). A
    // tile qualifies for a delta only when quiescent-acked: the viewer's
    // content is then provably the ACKed shadow, which the encoder holds
    // pixel-for-pixel.
    private var deltaBases: ContiguousArray<UInt64>
    static let webpBackoffInitial: UInt8 = 8
    static let webpBackoffMax: UInt8 = 64

    // Video (§4.6): pinned full-screen HEVC on the dedicated video
    // stream, drawn by the viewer as an overlay above the canvas. The only
    // multi-frame state in the system.
    //
    // Lifecycle: churn on ≥ `pinnedFormMinTiles` tiles forms one full-screen
    // region (generation++, encoder session, VIDEO_START once config
    // arrives). While active, region tiles are excluded from candidates —
    // no records, no scroll, no cache — except still tiles owed a handoff
    // record; the region ships encoder frames, paced newest-wins by encoder
    // backlog and transport backlog. Quiescence (`regionQuietLimit` quiet
    // ticks, or the matching wall time) dissolves it: VIDEO_STOP reveals the
    // tiles the canvas already holds, and the rest go back through the
    // lossless path. Exactness is restored at settle; the golden bar holds.
    //
    // Codecs: the factory is codec-keyed (a hardware AV1 encoder can slot in
    // beside HEVC). The host's preference order is intersected with the
    // viewer's caps to form `negotiatedVideoCodecs`; a region starts on the
    // first of them whose encoder starts, and VIDEO_START carries its id.
    let videoEncoderFactory: ((UInt8) -> any VideoRegionEncoder?)?
    private let videoCodecPreference: [UInt8]
    /// The factory's AV1 is Glass Act's encoder (the hybrid), not libaom's:
    /// it goes to a viewer offering `videoAV1` or `videoAV1GlassAct`, and
    /// HELLO says so (§3.8). libaom's only to `videoAV1`.
    let videoAV1FromGlassAct: Bool
    var negotiatedVideoCodecs: [UInt8] = []
    // Adaptive quality (bandwidth pressure): level 0 = best; raise on
    // bandwidth pressure (backlog high while the ENCODER keeps up —
    // network-bound, not CPU-bound), lower when healthy.
    var qualityLevel = 0
    var qualityWindowAttempts = 0
    var qualityWindowPressure = 0
    var qualityWindowStartUS: UInt64 = 0
    var qualityHealthyStreak = 0
    // Client quality policy (§3.5 QUALITY TLV): bounds the bandwidth loop.
    var policyScaleLevel = 0      // floor from presented scale (<100% → shed detail)
    var policyMaxLevel = 3        // cap from the client's quality floor (QualityFloor)
    var policyPreferSharpness = false // freeze quality, let framerate absorb pressure
    /// The QUALITY the policy came from, for an in-session rebuild to hand
    /// on (`continueSession`): the viewer sends it on connect and when its
    /// scale or preferences change, never on a re-HELLO.
    var clientQuality: (scalePct: Int, floor: UInt8, preferSharpness: Bool, preferSmoothness: Bool)?
    /// Prefer sharpness, on a link with headroom: the encoder runs under
    /// `sharpMaxFrameQP` instead of the default ceiling. Earned by
    /// `sharpHealthyNeeded` pressure-free quality windows in a row; any
    /// pressured window drops it and doubles what the next try needs.
    var sharpCeiling = false
    var sharpHealthyStreak = 0
    var sharpHealthyNeeded = HostEngine.sharpHealthyWindowsMin
    static let sharpMaxFrameQP = 28
    /// Prefer smooth motion, on a thin link: the encoder runs under
    /// `smoothMaxFrameQP` instead of the default ceiling while `linkRoom`
    /// says there's no room (BENCHMARKS "Prefer smooth motion"), with its own
    /// smooth trade on top (`setSmoothMotion`); AV1 is allowed on a thin link
    /// too (`allowedVideoCodecs`).
    var policyPreferSmoothness = false
    var smoothFloor = false
    static let smoothMaxFrameQP = 38
    static let sharpHealthyWindowsMin = 4
    static let sharpHealthyWindowsMax = 64
    static let maxQualityLevel = 3
    static let videoQualityWindow = 30       // frames per evaluation
    static let videoQualityHealthyWindows = 4 // sustained-healthy windows to recover a level
    private(set) var videoNegotiated = false
    // Last hash observed per tile position (any diff tick, acked or not) —
    // the formation rule's churn signal (`churningCandidateCount`). It must
    // key on the content actually CHANGING between observations:
    // `h != ackedHash` conflates "changed" with "not yet ACKed", and on a
    // slow link (~1 s RTT) a dissolve repaint's cold static tiles then read
    // as churn for the whole ACK round trip — the region re-forms from its
    // own repaint, dissolves, re-colds, and the session livelocks.
    var lastObservedHash: ContiguousArray<UInt64>
    var inRegion: ContiguousArray<Bool>
    // Repaint tiles volunteered into THIS tick's worklist (the drain empties
    // the ledger's repaint queue, so the settle-drain probe widening below
    // needs the per-tick snapshot).
    private var tickSettleVolunteers = 0
    struct VideoRegionSlot {
        var id: UInt8
        var active = false
        var generation: UInt32 = 0
        var tileBox = (c0: 0, r0: 0, c1: 0, r1: 0)
        var pixelRect = (x: 0, y: 0, w: 0, h: 0)
        var encoder: (any VideoRegionEncoder)?
        var codec: UInt8 = 0
        var startSent = false
        var shownGeneration: UInt32?
        var frameSeq: UInt32 = 0
        var changesKnown = false
        var framesPending = 0
        var pendingSyncs = 0
        var pendingSinceUS: UInt64 = 0
        var submitUS = [UInt64](repeating: 0, count: HostEngine.videoPendingFramesCap)
        var submitCaptureUS = [UInt64](repeating: 0, count: HostEngine.videoPendingFramesCap)
        var lastPixelsCaptureUS: UInt64 = 0
        var submitSync = [Bool](repeating: false, count: HostEngine.videoPendingFramesCap)
        var submitIsLosslessSettle = [Bool](repeating: false, count: HostEngine.videoPendingFramesCap)
        var submitChangedFraction = [Double](repeating: 1.0, count: HostEngine.videoPendingFramesCap)
        var submitHead = 0
        var frameBytesEWMA = 0.0
        var lastInterFrameBytes = 0.0
        var frameChangedFracEWMA = 1.0
        var syncBytesEWMA = 0.0
        var lastFrameEstimateCodec: UInt8 = 0
        var emptyDeliveries = 0
        var emptySinceUS: UInt64 = 0
        var syncRequestPending = false
        var lastRequestedSyncUS: UInt64 = 0
        var refreshDamagePixels = 0
        var refreshQuietSinceUS: UInt64 = 0
        var lastRegionSyncUS: UInt64 = 0
        var capAtLastSync = 0
        var lastAppliedBitrateCap: Int?
        var hasAppliedBitrateCap = false
        var lastSubmitUS: UInt64 = 0
        var lastLargeMotionUS: UInt64 = 0
        var lastAnyChangeUS: UInt64 = 0
        var lastLosslessSettleSubmitUS: UInt64 = 0
        /// The last frame sent only to refine a still screen.
        var lastRefineSubmitUS: UInt64 = 0
        var lastLosslessSettleSB32Budget = 0
        var estimatedLosslessBytesPerSB32 = 640
        var overlayExact = false
        var unsubmittedChanges = false
        var unsubmittedSinceUS: UInt64 = 0
        var claimPendingTiles = ContiguousArray<Int32>()
        var claimsInFlight: [ContiguousArray<Int32>] = []
        var claimBufferPool: [ContiguousArray<Int32>] = []
        var pixelByteOffset = 0
        var changedOffset = 0
        var changedCount = 0

        init(id: UInt8) {
            self.id = id
        }

        var pendingVideoBytes: Int {
            guard framesPending > 0 else { return 0 }
            let syncEst = syncBytesEWMA > 0 ? syncBytesEWMA : frameBytesEWMA
            let refFrac = max(0.05, frameChangedFracEWMA)
            var total = 0.0
            let count = min(framesPending, HostEngine.videoPendingFramesCap)
            for i in 0..<count {
                let idx = (submitHead + i) % HostEngine.videoPendingFramesCap
                if submitSync[idx] {
                    total += syncEst
                } else if submitIsLosslessSettle[idx] {
                    let budget = max(1, lastLosslessSettleSB32Budget)
                    total += Double(budget * max(96, estimatedLosslessBytesPerSB32))
                } else {
                    let scale = min(1.0, max(0.20, submitChangedFraction[idx] / refFrac))
                    total += frameBytesEWMA * scale
                }
            }
            return Int(total)
        }
    }

    /// Number of active video regions (`0` = none, `1` = single pinned, `2` = spatial tandem).
    var regionActiveCount = 0
    var regionActive: Bool { regionActiveCount > 0 }
    var tandemActive: Bool { regionActiveCount == 2 }
    /// Monotonic generation counter shared across region slots so every START is globally unique.
    var regionGeneration: UInt32 = 0
    /// Overall video-covered tile box and pixel rect (union of active slots).
    var regionTileBox = (c0: 0, r0: 0, c1: 0, r1: 0)
    var regionPixelRect = (x: 0, y: 0, w: 0, h: 0)
    /// Tile row splitting slot 0 (`r < splitRow`) and slot 1 (`r >= splitRow`) when `tandemActive`.
    var regionSplitRow = 0
    var regionSlots = [VideoRegionSlot(id: 0), VideoRegionSlot(id: 1)]
    /// Shared full-region pixel buffer; in tandem mode, slot 0 owns `[0..<splitByte]`
    /// and slot 1 owns `[splitByte..<total]` with zero extra copies or allocations.
    var regionPixels: UnsafeMutableRawBufferPointer?
    var regionPixelsCapacity = 0
    /// Capture timestamp (`captureTimestampUS`) of the pixels most recently written into `regionPixels`.
    var regionPixelsCaptureUS: UInt64 = 0
    /// Per 64×64 of the overall region's frame (raster, `(w + 63) / 64` a row): changed since
    /// the owning slot's last submitted frame, from `diffAndUpdateRegion` (exact, not dirty rects).
    var regionChanged: UnsafeMutableBufferPointer<UInt8>?
    var regionChangedCapacity = 0
    /// When the oldest input not yet followed by an update arrived; 0 none.
    var inputPendingSinceUS: UInt64 = 0
    static let inputUpdateGiveUpUS: UInt64 = 5_000_000
    /// Every negotiated codec's encoder stopped answering this session
    /// (`checkEncoderStall`): no more regions form; lossless tiles carry
    /// everything.
    var videoStalled = false
    /// Codecs whose encoder stopped answering this session, dropped from
    /// `negotiatedVideoCodecs`: regions form on the next codec instead.
    var stalledVideoCodecs: [UInt8] = []
    /// The live region tried to move to a better codec (or tandem) and an encoder
    /// wouldn't start (`upgradeRegionCodec`): no more tries until the next region.
    var regionUpgradeFailed = false
    /// Cooldown (`60 s`) after a Tier-2 compute-overload step-down (`stepDownOverloadedGSC4`)
    /// before `formRegion` retries `VideoCodec.gsc4` on a newly formed region so transient
    /// background GPU contention does not permanently disable `GSC4` for the session.
    public static let gsc4StepDownCooldownUS: UInt64 = 60_000_000
    /// True once `VideoCodec.gsc4` refused `start(width:height:)` on this engine's
    /// grid (e.g. 5K working-set guard on an 8 GB Mac) or latched Tier-2 compute
    /// overload (`stepDownOverloadedGSC4`), dropping `GSC4` from `allowedVideoCodecs`
    /// for this grid and unlocking 2-region spatial tandem.
    package internal(set) var gsc4UnavailableForCurrentGrid = false
    /// Which of `GSC4` and HEVC the content on screen calls for (Prefer Smooth Motion, §4.6).
    var contentCodec = ContentCodecPolicy()
    /// Engine timestamp (`nowUS`) when `stepDownOverloadedGSC4` last marked `GSC4` unavailable
    /// (`0` = none, or `start(width:height:)` permanently refused this grid's working set).
    package internal(set) var gsc4StepDownAtUS: UInt64 = 0
    /// True once `VideoCodec.av1` latched Tier-2 compute overload (`stepDownOverloadedAV1`),
    /// dropping `AV1` from `allowedVideoCodecs` for this grid so `upgradeRegionCodec` does not
    /// bounce the live `HEVC` fallback back onto `AV1`.
    package internal(set) var av1UnavailableForCurrentGrid = false
    /// Experiment (the bench's `--no-codec-upgrade`): false keeps a live region's codec until it
    /// dissolves, as before 26.11.3.
    public var upgradesLiveRegions = true
    /// Experiment (the bench's `--no-stall-restart`): false takes Rung 1's compact sync frame for
    /// every blown delivery budget, as through 26.12.8-rc10.
    public var restartsStalledVideo = true
    /// Minimum region pixel count (`4.50 MP`, above 13" M1 Retina `2560×1600` `4.10 MP` and QHD
    /// `2560×1440` `3.69 MP`) at which a base `Apple7` (`7/8`-core M1) Host routes video regions
    /// directly to the dedicated Apple Media Engine (`VTHEVCRegionEncoder`) without prewarming or
    /// allocating a `GSC4` DPB. Below `4.50 MP` (`1080p`, 24" iMac `2240×1260` `2.82 MP`, `2560×1440`
    /// `3.69 MP`, `2560×1600` `4.10 MP`), base `Apple7` runs `GSC4` Tier 2 with 2-slot GPU/rANS
    /// overlap (`48–51 fps` scroll, `< 8 %` `4:4:4` UI, persistent `q = 1` lossless settle) and
    /// steps down to hardware `HEVC` (with `60 s` cooldown retry) only on sustained continuous
    /// overload or `fitsWorkingSet` refusal; at `>= 4.50 MP` (`4K` `8.29 MP`, `3682×2380` `8.76 MP`,
    /// `5K` `14.75 MP`), hardware `HEVC` sustains `55–57 fps` directly from frame 0.
    public static let baseApple7HEVCPreferredPixels = 4_500_000
    /// True when this Host runs on a base `Apple7` GPU (`7/8`-core M1 with `<= 4` P-cores).
    public var hostIsBaseApple7GPU = false

    /// True when this session negotiated 8-bit `GSC4`, is not currently running an active `GSC4`
    /// stream, and is eligible to select `GSC4` at `(width, height)` (skipping default HEVC-only
    /// Viewers, 10-bit/HDR sessions, and `>= 4.50 MP` base-`Apple7` hardware-`HEVC` sessions).
    public func wantsGSC4Prewarm(width: Int, height: Int) -> Bool {
        guard !colorMode.is10Bit,
              !videoStalled,
              !stalledVideoCodecs.contains(VideoCodec.gsc4) else {
            return false
        }
        if sessionOpen {
            guard negotiatedVideoCodecs.contains(VideoCodec.gsc4) else { return false }
        } else {
            guard videoCodecPreference.contains(VideoCodec.gsc4) else { return false }
        }
        if regionActive {
            for i in 0..<regionActiveCount where regionSlots[i].active && regionSlots[i].codec == VideoCodec.gsc4 {
                return false
            }
        }
        let evenW = width & ~1
        let evenH = height & ~1
        let hevcAvailable = sessionOpen
            ? negotiatedVideoCodecs.contains(VideoCodec.hevc)
            : videoCodecPreference.contains(VideoCodec.hevc)
        if hostIsBaseApple7GPU,
           hevcAvailable,
           (evenW * evenH >= Self.baseApple7HEVCPreferredPixels || gsc4UnavailableForCurrentGrid) {
            return false
        }
        return true
    }
    /// An encoder stopped answering (engine queue): its codec, and whether
    /// video goes on with another (false: lossless tiles from now on).
    public var onVideoEncoderStalled: ((_ codec: UInt8, _ videoContinues: Bool) -> Void)?
    /// A video flight blew its delivery budget (§4.6): what the engine did, and the readings it
    /// judged by.
    public struct VideoRecovery: Sendable, Equatable {
        public enum Action: String, Sendable { case restart, compactSync, tiles }
        public var action: Action
        /// The codec that stalled.
        public var codec: UInt8
        public var elapsedUS: UInt64
        public var offeredBytes: Int
        public var inFlightBytes: Int
        public var backlogBytes: Int
        public var rttUS: UInt64
        public var minRTTUS: UInt64
        /// Bytes/s: what drained during the flight, and the most the path delivered since the
        /// last abort.
        public var drainedRate: Int
        public var provenRate: Int
    }
    /// Engine queue, once per blown budget.
    public var onVideoRecovery: ((VideoRecovery) -> Void)?
    /// Whether the link has room for AV1, judged once a second.
    var linkRoom = LinkRoomPolicy()
    /// When a settle slice last left much to send (`smoothSettleRetryUS`); 0 once a picture is exact.
    var settleLeftMuchUS: UInt64 = 0
    /// Spatial tandem (2-region VT HEVC + Hybrid AV1) for large high-refresh displays (§4.6).
    static let tandemEnvEnabled: Bool = {
        ProcessInfo.processInfo.environment["GLASSACT_NO_TANDEM"] != "1"
    }()
    public var tandemEnabled = HostEngine.tandemEnvEnabled
    /// Minimum pixel area to split into 2 tandem regions (4K+ = 8,294,400 px; 1080p/3K stay single).
    public static let defaultTandemMinPixels = 8_000_000
    var tandemMinPixels = HostEngine.defaultTandemMinPixels
    /// Minimum link rate (20 Mbit/s) for tandem; thin links keep single-region AV1.
    static let tandemMinLinkBytesPerSecond = 2_500_000
    /// Maximum handshake SRTT (15 ms, LAN class) for immediate unmeasured cold-start tandem.
    /// Higher-RTT paths start on single-region AV1 and upgrade in place once proven >= 20 Mbit/s.
    static let tandemColdStartMaxSrttUS: UInt64 = 15_000
    public private(set) var multiRegionNegotiated = false
    // Re-sharpen (engine queue): VideoToolbox never re-codes content that
    // stops changing, so whatever a large change got coded at — the startup
    // cap, a thin moment, the frame after a blank first capture — is what
    // the viewer sees for as long as the region lives (e.g. minutes of soft
    // text while a 704×1024 strip animates; BENCHMARKS 'Soft video for
    // minutes: capture-time PTS, QP 34 floor, re-sharpen'). One keyframe
    // once things settle re-codes it at the budget the gap earned.
    // Per-tile handoff inside a live region (engine queue). A tile that
    // stops changing goes back to its exact canvas copy while the region
    // keeps running — REVEAL when the canvas already holds its content, else
    // an ordinary lossless record newer than the frame that last claimed it
    // (VideoClaims). Grid-sized.
    /// When each region tile last changed between region frames.
    var regionTileChangedUS = ContiguousArray<UInt64>()
    /// The viewer shows video on the tile (a delivered frame claimed it),
    /// and no lossless record at least as new has been confirmed since.
    var videoShown = ContiguousArray<Bool>()
    /// Stamp of the frame that last claimed the tile.
    var videoClaimSeq = ContiguousArray<UInt32>()
    /// Still and owed a lossless record: the tile path may send it although
    /// it lies in the region.
    var handoffDue = ContiguousArray<Bool>()
    /// The tile's content hash, taken once it went still (0 = not yet).
    var stillHash = ContiguousArray<UInt64>()
    /// When a lossless record last handed the tile back (0 = not recently),
    /// and how long it must now be still before the next record handoff: a
    /// tile video reclaims soon after (a slideshow, a page that keeps
    /// changing) doubles it — the record was bytes thrown away.
    var recordHandoffUS = ContiguousArray<UInt64>()
    var handoffBackoffUS = ContiguousArray<UInt64>()
    /// Changed since the owning slot's last submitted frame: claims ride the next one.
    var claimPending = ContiguousArray<Bool>()
    /// Preallocated per-tile changed flags and per-row-band counts for parallel `diffAndUpdateRegion` (INV-7).
    var regionTileChangedBuf = ContiguousArray<UInt8>()
    var regionBandCounts = ContiguousArray<Int>()
    /// Per-tile handoff inside live regions (default on). Off only for
    /// bench comparisons: every frame then claims the whole region.
    public var overlayHandoff = true
    var handoffActive: Bool { overlayHandoff }
    static let handoffHashesPerTick = 256
    /// Reclaimed within this of a record handoff → that tile's record
    /// threshold doubles, up to the max.
    static let handoffRechurnWindowUS: UInt64 = 10_000_000
    static let handoffMaxBackoffUS: UInt64 = 16_000_000
    /// Record handoffs wait until the region has had no large update (¼ of
    /// its area) for this long: during scrolls, drags and slideshows a
    /// lossless copy of a tile is soon overwritten — and photographic tiles
    /// are the most expensive to encode and send (measured ungated: photos
    /// 38 → 95 MB, host encode p95 5 → 20 ms; BENCHMARKS 'Per-tile handoff
    /// inside a live video region'). A small animating
    /// panel doesn't count as large, so the still rest of the screen still
    /// gets its records. REVEAL (free) isn't gated.
    static let handoffRecordQuietUS: UInt64 = 2_000_000
    /// …and only while the region is kept alive by a change this recent.
    static let handoffRecordActiveUS: UInt64 = 1_000_000
    /// Minimum pause after large high-`Q` `GSC4` motion before emitting one compact
    /// inter settle-refinement frame (`k_enc_wake_refine_sbs`, §4.6).
    public static let gscSettleRefineUS: UInt64 = 180_000
    /// The same after a brief animation on a link with room to spare (`refinesSoonAfterMotion`).
    public static let gscBriefMotionRefineUS: UInt64 = 80_000
    /// Quiet period (`700 ms`, after `+180 ms` perceptual refine) before a persistent `GSC4`
    /// stream begins progressive `q = 1` bit-exact lossless inter settle slices (§4.6).
    public static let gscLosslessSettleQuietUS: UInt64 = 700_000
    /// Minimum spacing (`120 ms`) between progressive `q = 1` lossless settle slices (§4.6).
    public static let gscLosslessSettleSliceIntervalUS: UInt64 = 120_000
    /// Prefer Smooth Motion settles sooner (§4.6): the first exact slice after this much stillness, and
    /// slices this far apart. Motion there is coded for speed, so the picture has further to go.
    static let smoothSettleQuietUS: UInt64 = 300_000
    static let smoothSettleSliceIntervalUS: UInt64 = 60_000
    /// A slice that leaves more than this many still to come puts off the next early one, for this long:
    /// paging through photos would throw away a slice a page.
    static let smoothSettleSoonSlices = 2
    static let smoothSettleRetryUS: UInt64 = 4_000_000
    /// Target wire serialization window (`160 ms` of effective video rate cap) per progressive
    /// `q = 1` lossless settle slice so resumed motion preempts within a single short flight.
    public static let gscLosslessSettleSliceTargetUS: UInt64 = 160_000
    /// See `defaultHandoffStillUS` (a bench knob).
    public var handoffStillUS = HostEngine.defaultHandoffStillUS
    /// Consecutive empty encoder deliveries on slot 0 (read by unit tests).
    var regionEmptyDeliveries: Int { regionSlots[0].emptyDeliveries }
    public static let videoMaxEmptyDeliveries = 30 // ~0.5 s of failed encodes at 60 Hz
    var regionFormedAtUS: UInt64 = 0
    var regionLastChangeUS: UInt64 = 0
    var regionQuietTicks = 0
    /// Bounded hold before quiescence may dissolve a region whose initial `VIDEO_START` has not yet been sent.
    public static let videoStartGraceUS: UInt64 = 3_000_000
    /// Bounded hold allowing an in-flight async encode to deliver before `VIDEO_STOP`.
    public static let videoTrailingDrainGraceUS: UInt64 = 1_500_000
    /// Maximum age of trailing `unsubmittedChanges` after a slot's last pixel change (or initial
    /// `VIDEO_START` delivery) before yielding to quiescence dissolve + lossless tile repaint.
    public static let videoUnsubmittedMaxAgeUS: UInt64 = 1_250_000
    /// Size of the most recent cold-start `sendLossyFirstPaint` still draining ahead of the initial sync frame.
    var lastLossyFirstPaintBytes = 0
    /// A full-screen region is media browsing until proven otherwise: it
    /// starts with gap-surviving patience (measured: starting at a 30-tick
    /// limit leaves ~800 MB of uncovered transitions on the photos trace
    /// while it learns through dissolve/repaint cycles).
    static let videoQuietTicksLimit = 90
    /// Paging anti-thrash: a region re-formed shortly after its predecessor
    /// dissolved means the quiet limit was shorter than the workload's gaps
    /// (Photos pages every ~2 s; each dissolve costs a lossless repaint of
    /// whatever changed). A quick re-form triples the limit to this; a
    /// re-form that wasn't quick resets it.
    static let videoQuietTicksMax = 270
    static let videoReformWindowTicks = 120 // ~6 s at 20 fps
    var regionQuietLimit = HostEngine.videoQuietTicksLimit
    var videoTickCounter = 0
    var lastDissolveTick = Int.min / 2
    /// Last dissolve of a motion-formed (non-cold-start) region, for
    /// `videoReformWindowTicks` anti-thrash escalation.
    var lastMotionDissolveTick = Int.min / 2
    // A variable-rate capture may supply 120 ticks one second and none
    // the next. Preserve the old tick thresholds for legacy sessions.
    static let videoReformDelayUS: UInt64 = 50_000
    static let videoReformWindowUS: UInt64 = 2_000_000
    static let videoQualityWindowUS: UInt64 = 500_000
    static let videoEmptyLimitUS: UInt64 = 500_000
    var lastDissolveUS: UInt64?
    var lastMotionDissolveUS: UInt64?
    /// True while the active region came from cold start and hasn't yet seen
    /// sustained heavy motion (dissolves faster on quiet LAN).
    var regionFromColdStart = false
    var regionColdStartHeavyStreak = 0
    /// Self-regulating LAN lossless-first motion gate (§4.6).
    static let crispLANEnvEnabled: Bool = {
        ProcessInfo.processInfo.environment["GLASSACT_NO_CRISP_LAN"] != "1"
    }()
    public var crispLANMotionGating = HostEngine.crispLANEnvEnabled
    /// Two-tier perceptual post-dissolve settle for `GSC4` (§4.6, §4.9).
    static let perceptualSettleEnvEnabled: Bool = {
        ProcessInfo.processInfo.environment["GLASSACT_NO_PERCEPTUAL_SETTLE"] != "1"
    }()
    public var perceptualSettleEnabled = HostEngine.perceptualSettleEnvEnabled
    /// Keep healthy single-region 8-bit SDR `GSC4` pinned across quiescence and settle to
    /// bit-exact `q = 1` in-stream (§4.6). Off only via `GLASSACT_NO_PERSISTENT_GSC4=1` for A/B.
    static let persistentGSC4EnvEnabled: Bool = {
        ProcessInfo.processInfo.environment["GLASSACT_NO_PERSISTENT_GSC4"] != "1"
    }()
    public var persistentGSC4Enabled = HostEngine.persistentGSC4EnvEnabled
    var crispGate = CrispMotionGate()
    /// Wall-time quiet limit at `videoQuietTicksLimit`, scaled with the
    /// adaptive limit (captures may stop entirely on a static screen).
    static let videoQuietUSLimit: UInt64 = 2_100_000
    /// Frames waiting in a region's encoder before the engine skips new ones, unless the encoder
    /// says otherwise (`VideoRegionEncoder.maxPendingFrames`, at most `videoPendingFramesCap`).
    public static let videoMaxPendingFrames = 2
    public static let videoPendingFramesCap = 4
    /// Video send gate + encoder bitrate cap from the measured drain rate.
    public internal(set) var videoRate = VideoRateController()
    /// Ultra-thin `< 350 kbps` regime & delivery time-budget constants (§3.7, §4.6).
    public static let ultraThinVideoCapBps = 350_000
    public static let ultraThinFrameIntervalUS: UInt64 = 72_000
    public static let ultraThinVideoQuietUS: UInt64 = 200_000
    public static let ultraThinVideoQuietTicks = 12
    public static let videoDeliveryBaseBudgetUS: UInt64 = 1_200_000
    public static let videoDeliveryMinBudgetUS: UInt64 = 1_500_000
    public static let videoDeliveryMaxBudgetUS: UInt64 = 3_000_000
    public static let videoDeliveryFinishGraceUS: UInt64 = 650_000
    /// Maximum measured drain rate (`1.0 Mbit/s` = `125 KB/s`) at which the delivery
    /// budget watchdog truncates a stream via `RESET_STREAM`: links draining at or above
    /// `1.0 Mbit/s` let the active frame finish and adapt via `VideoRateController`.
    public static let videoDeliveryAbortMaxDrainBytesPerSecond = 125_000
    /// Minimum undelivered initial-flight bytes required to trigger a Rung 1 `RESET_STREAM`
    /// when `transport.videoBacklogBytes == 0`: aborting `< 16 KB` on the wire to transmit
    /// a `~15–20 KB` compact sync keyframe sends more bytes than letting the flight finish
    /// and prevents app-limited sparse `< 125 KB/s` UI streaming from false-tripping Rung 1.
    public static let videoDeliveryMinRung1RemainingBytes = 16_384
    public static let videoRung2SuppressUS: UInt64 = 8_000_000
    /// Delivered rate (`6 Mbit/s`, where `GSC4` keeps full chroma) a `< 10 ms` path must have
    /// shown since the last abort for a blown delivery budget to count as a stall, not a thin link.
    public static let videoStallRestartMinBytesPerSecond = 750_000
    public static let cursorFoveaTileRadius = 4

    /// Latest engine timestamp observed across `encodeTick`, `handleControl`, and `tick`.
    var latestEngineNowUS: UInt64 = 0
    /// True after a valid `HELLO_OK` deferred `sessionOpen` to rebuild capture geometry or color mode.
    var awaitingHandshakeRebuild = false
    /// `AGENT_STATE` received while a post-`HELLO_OK` color/geometry rebuild is in flight, replayed once `sessionOpen` opens.
    var pendingPostHelloAgentState: (active: Bool, label: String)?
    /// Latest known pointer tile `(col, row)` for cursor-foveated owed-tile settle (§4.9).
    public internal(set) var cursorTile: (col: Int, row: Int)?
    /// Active video flight delivery time-budget tracking (FIFO stream turnover).
    var videoFlightStartUS: UInt64 = 0
    var videoFlightTargetDrain = 0
    var videoFlightSentAfterStart = 0
    /// Cold-start initial sync flight tracking for delivery-confirmed WAN startup probing.
    var videoInitialSyncBytes = 0
    var videoInitialSyncSentUS: UInt64 = 0
    /// Most recent effective datagram pacing rate pushed to `transport.setDatagramPaceRate`.
    var lastAppliedTransportPaceRate = DatagramPacing.bytesPerSecond
    /// Engine timestamp when the most recent `VideoMessage` was handed to the transport.
    var lastVideoSentUS: UInt64 = 0
    /// True once the active region's initial sync flight has drained on the wire.
    var regionInitialSyncDrained = false
    /// Two-rung thin-link recovery state (`0` = normal, `1` = compact sync on replacement `'V'`, `2` = tile fallback).
    public internal(set) var videoRecoveryRung = 0
    var videoRung1FramesSentAtEntry = 0
    /// Engine time of the last `abortVideoStream()` (0: none this session).
    var lastVideoAbortUS: UInt64 = 0
    var videoSuppressedUntilUS: UInt64 = 0
    var isVideoSuppressedByRung2: Bool {
        videoSuppressedUntilUS != 0 && latestEngineNowUS < videoSuppressedUntilUS
    }

    public var activeVideoRegionCount: Int { regionActiveCount }
    public var isVideoTandem: Bool { tandemActive }
    public var activeVideoRegionRect: (x: Int, y: Int, width: Int, height: Int)? {
        regionActive
            ? (regionPixelRect.x, regionPixelRect.y, regionPixelRect.w, regionPixelRect.h)
            : nil
    }
    /// Codec id currently carrying the active region (0 = no region; in tandem, AV1).
    public var activeVideoCodec: UInt8 {
        guard regionActive else { return 0 }
        return tandemActive ? regionSlots[1].codec : (regionSlots[0].encoder?.codecID ?? 0)
    }
    /// Current runtime-adaptive effort tier across active video encoders (0 = standard, > 0 = faster).
    public var activeVideoEffortTier: Int {
        var tier = 0
        for s in 0..<regionActiveCount {
            tier = max(tier, regionSlots[s].encoder?.adaptiveEffortTier ?? 0)
        }
        return tier
    }
    /// Tiles owed a lossless send that dirty rects won't volunteer (dissolve
    /// repaint, timeout invalidation). The settle loop must drain this to
    /// zero before declaring convergence.
    public var pendingRepaintTiles: Int { ledger.pendingRepaintCount }
    /// True when the engine holds pending post-dissolve repaints on an uncongested `< 10 ms` LAN
    /// and can drain static frames at 100 Hz instead of the 30 Hz idle synthetic cadence.
    public var isFastStaticRepaintDrainEligible: Bool {
        state == .running
            && !contentPaused
            && !regionActive
            && ledger.pendingRepaintCount > 0
            && openBatchCount < 2
            && isLowRTTLANPath
            && governor.queueDelayUS < SendGovernor.queueHealthyUS
    }

    /// True while the engine has deliverable tile work or in-flight batches
    /// that a static drain tick should service when captures go quiet.
    public var hasPendingWork: Bool {
        !firstBatchSent
            || stats.lastTickQualifiedTiles > 0
            || ledger.pendingRepaintCount > 0
            || ledger.carryCount > 0
            || !missedDirtyTiles.isEmpty
            || missedScanAll
            || openBatchCount > 0
    }
    /// Per-worker codec state for the parallel payload-encode phase.
    final class EncodeWorker {
        let codec = LZ4Codec()
        let webp = RustWebPEncoder()
        let scratch: UnsafeMutableRawBufferPointer
        // DELTA: per-tick budget for VP8L trials on delta sub-rects, in pixels
        // (worker-local ⇒ deterministic under the strided assignment). Reset
        // by the engine before each job.
        var webpSubPixelBudget = 0
        // DELTA scratch: ACKed-base extraction, XOR image, sub-rect, and
        // inner-encode output.
        let base: UnsafeMutableRawBufferPointer
        let delta: UnsafeMutableRawBufferPointer
        let sub: UnsafeMutableRawBufferPointer
        let inner: UnsafeMutableRawBufferPointer
        // 10-bit 8+2 bit-split VP8L scratch (MSB8 VP8L + packed6 raw/LZ4/LZBITMAP).
        let msbScratch: UnsafeMutableRawBufferPointer
        let lsbRaw: UnsafeMutableRawBufferPointer
        let lsbLz4: UnsafeMutableRawBufferPointer
        let lsbBm: UnsafeMutableRawBufferPointer
        init() {
            scratch = .allocate(byteCount: HostEngine.tileBytes, alignment: 64)
            base = .allocate(byteCount: HostEngine.tileBytes, alignment: 64)
            delta = .allocate(byteCount: HostEngine.tileBytes, alignment: 64)
            sub = .allocate(byteCount: HostEngine.tileBytes, alignment: 64)
            // Two full-tile halves: mode-0 inner at [0, tileBytes),
            // mode-1 inner at [tileBytes, 2×tileBytes).
            inner = .allocate(byteCount: 2 * HostEngine.tileBytes, alignment: 64)
            msbScratch = .allocate(byteCount: HostEngine.tileBytes, alignment: 64)
            lsbRaw = .allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
            lsbLz4 = .allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
            lsbBm = .allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        }
        deinit {
            scratch.deallocate()
            base.deallocate()
            delta.deallocate()
            sub.deallocate()
            inner.deallocate()
            msbScratch.deallocate()
            lsbRaw.deallocate()
            lsbLz4.deallocate()
            lsbBm.deallocate()
        }
    }
    private let encodeWorkers: [EncodeWorker]
    private var packer: DatagramPacker
    var worklist = ContiguousArray<Int32>()
    /// worklist[0..<worklistFresh] came from this tick's dirty rects (or a
    /// full scan); the rest are owed tiles (carry, repaint) volunteered by
    /// the ledger. Admission serves fresh first (see encodeTick).
    var worklistFresh = 0
    var hashResults: ContiguousArray<UInt64>
    var candidateMark: ContiguousArray<UInt32>
    var candidateEpoch: UInt32 = 0
    /// Pre-allocated per-tile `GSC4` perceptual distortion scores and Pass 0 pre-hashed slot map (`INV-7`).
    var perceptualTileScores: ContiguousArray<UInt16>
    private var prehashedSlot: ContiguousArray<Int32>
    private var prehashedTiles = ContiguousArray<Int32>()
    /// Dirty tiles of captures whose tick returned before collecting
    /// candidates (INV-4 skip, pause). Dirty rects
    /// are deltas against the PREVIOUS capture: drop a tick's rects and the
    /// tiles changed in that capture are never hashed again unless they
    /// change again — stale on the viewer indefinitely (capture drops run
    /// at up to 47 per 2 s; BENCHMARKS 'Stale tiles: damage from skipped
    /// captures is carried forward'). "The pixels re-qualify next tick"
    /// (INV-4) holds only if next tick looks at them; this is what makes it
    /// look.
    var missedDirty: ContiguousArray<Bool>
    var missedDirtyTiles = ContiguousArray<Int32>()
    /// A skipped tick had no usable rects: the next tick scans every tile.
    var missedScanAll = false
    /// This tick's candidates included skipped ticks' damage (read by the
    /// region service, which runs after candidates are collected).
    var tickMissedDamage = false
    var firstBatchSent = false
    // ACKed shadow canvas (§4.2): the viewer's canvas in pixels as far as
    // ACKs prove it (INV-3 — only ACKed content is ever referenced; scroll,
    // DELTA and the cache read it), a snapshot scratch for shifting it, and
    // per-batch retention of sent tile pixels so ACKs can promote them into
    // the shadow. Sized for the worst case once, at init (§8.1: never per
    // frame) — at 5K that is ~59 MB for the shadow and twice that for the
    // two retention slots.
    static let tileBytes = TileGrid.tileSize * TileGrid.tileSize * 4
    let shadow: UnsafeMutableRawBufferPointer
    /// emitScroll scratch, per rect tile: 0 = no span, 1 = shifted but its
    /// post-scroll content is unknown, 2 = shifted and known (promote).
    var scrollPlan: ContiguousArray<UInt8>
    var retention: [UnsafeMutableRawBufferPointer] = []
    var scrollSatisfied = ContiguousArray<Bool>()
    var scrollQualified = ContiguousArray<Bool>()
    struct RecentScroll {
        var frameSeq: UInt32
        var dx: Int
        var dy: Int
        // Verified scroll promotion: the rect and the emit-time post-mirror tile
        // hashes (every rect tile, KNOWN or not). At SCROLL_ACK time the host
        // folds these over rect ∖ skipped and compares the viewer's digest —
        // mismatch demotes the whole rect. Snapshotted because the live
        // shadow/acked state may legitimately move on before the ACK arrives.
        var rectX: Int
        var rectY: Int
        var rectW: Int
        var rectH: Int
        /// Post-mirror hash per rect tile, row-major over the rect's tiles
        /// (not the whole grid — retained until the SCROLL_ACK).
        var marks: ContiguousArray<UInt64>
    }
    // Scrolls awaiting their SCROLL_ACK (reliable control stream: every
    // applied scroll is ACKed). Entries leave on ACK. The cap only bounds a
    // stalled viewer; an entry evicted unACKed can never be verified, so its
    // rect is demoted (see emitScroll). A fixed ring of 8 would silently drop
    // the repair for scrolls older than the 8 most recent — > 8 scrolls per
    // RTT is ~130 ms RTT at 60 Hz, and scroll ticks with no residual tiles
    // open no batch, so INV-4 doesn't slow them.
    var recentScrolls: [RecentScroll] = []
    public static let recentScrollCap = 32
    /// Marks buffers of resolved or evicted scrolls, each with capacity for
    /// the whole grid, reused by the next emitScroll (INV-7).
    var scrollMarksPool: [ContiguousArray<UInt64>] = []
    /// Scroll detection and repair scratch (§4.8, INV-7), sized at init.
    let scrollScratch: ScrollScratch
    /// Wire limit on datagrams per batch (u16 dgram_cnt).
    public static let wireMaxBatchDatagrams = 65_535
    /// This engine's per-batch datagram cap (the wire limit; tests lower it).
    private let maxBatchDatagrams: Int

    // Session tile cache (§4.8; host mirror, see HostTileCache).
    var cache = HostTileCache()
    /// PAUSE_HINT: the viewer can't be seen — ship no content at all
    /// (keep-alives only). Skipped captures are the INV-4 principle again:
    /// changed pixels re-qualify on the first tick after resume. The active
    /// region is kept (not dissolved) so resume is a plain P-frame
    /// continuation and no settle repaint burns CPU for a window nobody can
    /// see.
    public private(set) var contentPaused = false
    /// Known before the geometry callback, so a requested virtual display
    /// can use the negotiated rate even on the first HELLO_OK.
    public private(set) var highRefreshNegotiated = false
    /// Active pixel format and color space of frames fed into this engine (§3.2, §3.8).
    public let colorMode: ColorMode
    /// Color capability bits advertised on the initial pre-finalization `HELLO`
    /// (`pixfmt = 1`). Once `geometryFinal` is set (or when 0), `colorMode.requiredCaps`
    /// is advertised instead so `HELLO` unambiguously identifies the active color mode.
    public var offeredColorCaps: UInt32 = 0
    /// Highest color mode mutually supported by the Host's offer and the Viewer's `HELLO_OK`.
    public private(set) var negotiatedColorMode: ColorMode
    /// Fired on `encodeQueue` when a Viewer's `HELLO_OK` (`geoMode == none`) negotiates
    /// a different `ColorMode` than this engine's active capture format. While set,
    /// streaming is held until the app restarts capture and re-offers the final `HELLO`.
    public var onColorModeRequested: ((ColorMode) -> Void)?
    package private(set) var negotiatedAudioCodecs: UInt32 = 0
    package private(set) var negotiatedAudioEnhanced = false
    package private(set) var negotiatedAudioRedundancy = false
    /// Most recent `AUDIO_CONFIG` received from the Viewer (carried across `continueSession` rebuilds).
    package private(set) var clientAudioConfig: AudioConfig?
    /// Fired on `encodeQueue` when the Viewer sends `AUDIO_CONFIG` (`0x20`).
    package var onAudioConfig: ((AudioConfig) -> Void)?
    /// Fired on `encodeQueue` when the Viewer sends `AUDIO_FEEDBACK` (`0x21`).
    package var onAudioFeedback: ((AudioFeedback) -> Void)?
    public var captureFramesPerSecond: Int {
        contentPaused ? 1 : (highRefreshNegotiated ? 120 : 60)
    }
    /// Set by `revokeMedia()` when the session is being disconnected/forgotten
    /// locally: stops all outbound pixels, video, cursor updates, and ticks
    /// immediately while allowing a final close notice to drain.
    public private(set) var mediaRevoked = false

    /// Immediately stops media production for a retiring/revoked session while
    /// keeping the control path open so a final close notice can drain.
    public func revokeMedia() {
        mediaRevoked = true
        resetVideoFlightTracking()
        deframer.wipeBuffer()
        for s in 0..<regionSlots.count {
            regionSlots[s].encoder?.stop()
            regionSlots[s].encoder = nil
            regionSlots[s].active = false
            regionSlots[s].syncRequestPending = false
        }
        regionActiveCount = 0
    }
    /// Fired on the engine queue when the viewer pauses or resumes — the
    /// app can drop the capture rate itself (SCK reconfigure), which is
    /// where most of the host-side battery lives.
    public var onPausedChanged: ((_ paused: Bool) -> Void)?
    /// RESIZE (viewer → host): (mode, widthPoints, heightPoints, scale).
    /// The app owns display switching / capture scaling + session reset.
    public var onResizeRequested: ((Int, Int, Int, Int) -> Void)?
    /// Remote input (viewer → host): (kind, canvasX, canvasY, a, b). The app
    /// maps canvas→display and injects CGEvents (needs Accessibility TCC).
    public var onInput: ((Int, Int, Int, Int, Int) -> Void)?
    /// Clipboard sync (bidirectional): fired on inbound; the app applies.
    public var onClipboard: ((_ format: UInt8, _ data: [UInt8]) -> Void)?
    public func sendClipboard(format: UInt8, data: [UInt8]) {
        guard state == .running, data.count <= ControlMessage.maxClipboardBytes else { return }
        sendControl(.clipboard(format: format, data: data))
    }
    /// Active video codec changed: region formed (codec id), or region
    /// dissolved (nil = back to lossless tiles). Status/log surface for the
    /// app; fires on the engine's confining queue.
    public var onVideoCodecChanged: ((UInt8?) -> Void)?
    /// Once per engine: the first video frame went to the transport —
    /// its size, whether it is a sync frame, and submit → delivery time (µs).
    public var onFirstVideoFrame: ((_ bytes: Int, _ sync: Bool, _ encodeUS: UInt64) -> Void)?
    var firstVideoSubmitUS: UInt64 = 0
    /// Single-window mode (§4.10): the viewer picked a window (0 = revert to full
    /// display). The app rebuilds its SCK capture filter around that window.
    public var onWindowSelect: ((_ windowID: UInt32) -> Void)?
    /// DISPLAY_SELECT — share this screen
    /// (0 = send the list), optionally placing the pointer (global points).
    public var onDisplaySelect: ((_ displayID: UInt32, _ placePointer: Bool, _ x: Int32, _ y: Int32) -> Void)?
    /// Overview snapshots (§4.10): DISPLAY_SNAPSHOT_REQUEST — send a still of every offered display.
    public var onDisplaySnapshotRequest: ((_ maxSide: UInt16) -> Void)?
    /// Remote unlock (§4.10): when true, `UNLOCK_STATE(available)` is sent
    /// after each handshake. Set only for approved controlling human viewers.
    public var unlockAvailable = false
    /// Remote unlock (§4.10): UNLOCK_TYPE — UTF-8 password bytes in a
    /// non-COW, `memset_s`-wiped `SecretBytes` owner. Never log.
    public var onUnlockType: ((SecretBytes) -> Void)?
    /// Whether this engine is in `.running` state (the Host skips Accessibility
    /// focus queries otherwise).
    public var isRunning: Bool { state == .running }
    /// Whether this engine was created on `other` — the only transport whose
    /// delivered control bytes and resets it may read (`HostControlDelivery`).
    public func isBound(to other: AnyObject) -> Bool { transport === other }

    /// Single-window mode: the viewer issued a window-chrome action (see
    /// WindowAction). The app drives the host window via Accessibility
    /// (fullscreen / resize) or ends the single-window session.
    public var onWindowControl: ((_ action: UInt8, _ width: UInt16, _ height: UInt16) -> Void)?
    /// A chunk of an uploaded viewer log (VIEWER_LOG): the app stores it.
    /// Engine queue; validated by the parser (safe name, bounded sizes).
    public var onViewerLog: ((_ name: String, _ offset: UInt32, _ total: UInt32, _ data: [UInt8]) -> Void)?
    /// Viewer → host (`DIAGNOSTICS_BUNDLE`, `0x23`, §13): assemble a unified diagnostics
    /// `.zip` bundle incorporating `files` (`requestID == 0` when initiated by Viewer;
    /// `requestID >= 1` when answering `sendDiagnosticsCollect`).
    public var onDiagnosticsBundle: ((_ requestID: UInt32, _ files: [String]) -> Void)?
    /// True once both peers negotiated `WireCaps.diagnosticsBundle` (`1 << 23`).
    public private(set) var diagnosticsBundleNegotiated = false
    /// True once both peers negotiated `WireCaps.hostEndpoints` (`1 << 25`).
    public private(set) var hostEndpointsNegotiated = false
    private var hostEndpoints: [WireHostEndpoint] = []
    private var lastSentHostEndpoints: [WireHostEndpoint]?
    /// Agents: TEXT_INPUT — type this text (the app posts Unicode key events).
    public var onTextInput: ((_ text: String) -> Void)?
    /// Agents: AGENT_STATE — an agent started or stopped driving this session.
    public var onAgentState: ((_ active: Bool, _ label: String) -> Void)?
    /// VIEWER_INFO: the computer the viewer runs on (display only).
    public var onViewerInfo: ((_ name: String) -> Void)?
    /// VIEWER_BYE: the viewer is closing the session, and why (`ViewerBye`).
    public var onViewerBye: ((_ reason: UInt8) -> Void)?
    /// What the viewer is told about the host (`HostNotice`), kept so a
    /// viewer that connects while one is in force hears it too.
    private var hostNotice = HostNotice.none
    private var audioNoticePendingClear = false
    /// Last text-focus notice (`TEXT_FOCUS`, 0x64) owned by the engine so
    /// in-session rebuilds and handshakes stay in sync with the viewer.
    private var textFocus = WireTextFocus.none
    /// True when `textFocus` changed while not `.running` (e.g. cleared to
    /// `.none` during an in-session rebuild) and must flush on `HELLO_OK`.
    private var textFocusDirty = false
    /// Terminal `UNLOCK_STATE` (`.typed`/`.failed`/`.notLocked`) buffered if
    /// an unlock finishes while an in-session rebuild is mid-`HELLO_OK`.
    private var pendingUnlockState: UInt8?
    /// Ask a `WireCaps.diagnosticsBundle` Viewer to flush and upload its logs,
    /// crash reports, and live snapshot, then answer with `DIAGNOSTICS_BUNDLE`.
    @discardableResult
    public func sendDiagnosticsCollect(requestID: UInt32) -> Bool {
        guard state == .running, diagnosticsBundleNegotiated, requestID >= 1 else { return false }
        sendControl(.diagnosticsCollect(requestID: requestID))
        return true
    }

    /// Report completion of a unified diagnostics bundle (`DIAGNOSTICS_RESULT`, `0x24`)
    /// to a `WireCaps.diagnosticsBundle` Viewer.
    @discardableResult
    public func sendDiagnosticsResult(requestID: UInt32, status: UInt8, message: String) -> Bool {
        guard state == .running, diagnosticsBundleNegotiated else { return false }
        let clipped = String(message.utf8Prefix(ControlMessage.maxDiagnosticsMessageBytes))
        sendControl(.diagnosticsResult(requestID: requestID, status: status, message: clipped))
        return true
    }

    /// Agents: UI_TREE_REQUEST — the app answers with `sendUITree`.
    public var onUITreeRequest: ((_ requestID: UInt32, _ windowID: UInt32, _ maxNodes: Int) -> Void)?
    /// Agents: answer a UI_TREE_REQUEST. A tree too big for one control
    /// message goes back as `UITreeStatus.tooLarge` instead of killing the stream.
    public func sendUITree(requestID: UInt32, status: UInt8, json: [UInt8]) {
        guard state == .running else { return }
        if json.count + 5 > Int(ControlMessage.maxBodyLength) {
            sendControl(.uiTree(requestID: requestID, status: UITreeStatus.tooLarge, json: []))
        } else {
            sendControl(.uiTree(requestID: requestID, status: status, json: json))
        }
    }
    /// Agents: tell the viewer whether agent input is accepted right now.
    public func sendAgentScope(control: Bool, reason: String) {
        guard state == .running else { return }
        sendControl(.agentScope(control: control, reason: String(reason.utf8Prefix(ControlMessage.maxAgentReasonBytes))))
    }
    /// Single-window mode: push the pickable-window snapshot to the viewer (host must hold
    /// Screen Recording to have enumerated them). Bounded so the TLV stays
    /// under maxBodyLength — the app caps count and thumbnail size.
    /// Single-window mode, host → viewer: the shared window is gone, the session is over
    /// (WINDOW_CONTROL endSession, the viewer's own close message, reversed).
    /// HOST_DISPLAY (`WireCaps.hostDisplaySize`): the shared display's pixel size, and whether
    /// this session's viewer asked for it.
    private var hostDisplaySize: (width: UInt16, height: UInt16)?
    private var hostDisplayNegotiated = false
    /// The pixel size of the display this session shares (its current mode's), or nil (single-window
    /// mode, or unknown): the viewer shows it beside its picture's when they differ. Sent on a
    /// change, and at the handshake, to a viewer that asked (`WireCaps.hostDisplaySize`).
    public func setHostDisplaySize(width: Int, height: Int) {
        let d = width > 0 && height > 0 ? (width: UInt16(clamping: width), height: UInt16(clamping: height)) : nil
        guard d?.width != hostDisplaySize?.width || d?.height != hostDisplaySize?.height else { return }
        hostDisplaySize = d
        guard let d, state == .running, hostDisplayNegotiated else { return }
        sendControl(.hostDisplay(width: d.width, height: d.height))
    }

    /// Update the Host's dialable LAN and Tailscale endpoints (`HOST_ENDPOINTS`, `0x25`).
    /// Deduplicates and bounds entries to `ControlMessage.maxHostEndpoints`, sending only
    /// when the list changed and both peers negotiated `WireCaps.hostEndpoints` (INV-10).
    public func setHostEndpoints(_ endpoints: [WireHostEndpoint]) {
        var sanitized: [WireHostEndpoint] = []
        sanitized.reserveCapacity(min(endpoints.count, ControlMessage.maxHostEndpoints))
        var seen = Set<WireHostEndpoint>()
        for ep in endpoints where ep.port > 0 && ControlMessage.isSafeEndpointHost(ep.host) {
            if seen.insert(ep).inserted {
                sanitized.append(ep)
                if sanitized.count >= ControlMessage.maxHostEndpoints { break }
            }
        }
        hostEndpoints = sanitized
        guard state == .running, hostEndpointsNegotiated, lastSentHostEndpoints != sanitized else { return }
        lastSentHostEndpoints = sanitized
        sendControl(.hostEndpoints(endpoints: sanitized))
    }

    /// Tell the viewer (now, and any that connects later) a `HostNotice`.
    /// Sent only on a change: an unchanged notice costs nothing (INV-10).
    public func setHostNotice(_ code: UInt8) {
        guard code != hostNotice else { return }
        hostNotice = code
        guard state == .running else { return }
        sendControl(.hostNotice(code: code))
    }

    public func sendSharedWindowClosed() {
        sendControl(.windowControl(action: WindowAction.endSession, width: 0, height: 0))
    }

    /// Push the screen list (DISPLAY_LIST).
    /// Dropped, not sent, if it would exceed maxBodyLength (sendControl's bound).
    public func sendDisplayList(_ displays: [WireDisplay]) {
        guard state == .running else { return }
        sendControl(.displayList(displays: displays))
    }

    /// Push one display's overview snapshot (DISPLAY_SNAPSHOT, 0x66).
    public func sendDisplaySnapshot(_ snapshot: WireDisplaySnapshot) {
        guard state == .running else { return }
        sendControl(.displaySnapshot(snapshot))
    }

    /// Update text-focus geometry (TEXT_FOCUS, 0x64). Numbers only. Stored on
    /// the engine so in-session rebuilds never drop a transition or leave the
    /// viewer with a stale focus rect.
    public func setTextFocus(_ focus: WireTextFocus) {
        guard focus != textFocus else { return }
        textFocus = focus
        if state == .running {
            textFocusDirty = false
            sendControl(.textFocus(focus))
        } else {
            textFocusDirty = true
        }
    }

    /// Push text-focus geometry (TEXT_FOCUS, 0x64). Numbers only.
    public func sendTextFocus(_ focus: WireTextFocus) {
        setTextFocus(focus)
    }

    /// Push remote unlock status (UNLOCK_STATE, 0x68). Terminal outcomes
    /// (`.typed`, `.failed`, `.notLocked`) arriving while an in-session
    /// rebuild awaits `HELLO_OK` are retained and flushed once `.running`.
    public func sendUnlockState(_ unlockState: UInt8) {
        if state == .running {
            sendControl(.unlockState(state: unlockState))
        } else if state == .helloSent, unlockState != UnlockState.available {
            pendingUnlockState = unlockState
        }
    }

    /// Answer one DISPLAY_SELECT (DISPLAY_SELECTED).
    public func sendDisplaySelected(_ result: WireDisplaySelection) {
        guard state == .running else { return }
        sendControl(.displaySelected(result))
    }

    public func sendWindowList(_ windows: [WireWindow]) {
        guard state == .running else { return }
        sendControl(.windowList(windows: windows))
    }
    // Lossless region keyframes (§4.7; striped VP8L on the video stream).
    // One whole-rect image instead of N tile records: the encoder's window
    // spans tiles (measured 1.1–3× smaller), and the cold start needs no
    // datagram flood (the blob rides the reliable stream). A
    // keyframe is a batch of one giant record: seq-stamped, per-tile LWW at
    // the viewer, confirmed by KEYFRAME_ACK, promoted into acked/shadow
    // exactly like a datagram batch. One in flight at a time.
    //
    // Tests only: the cold-start keyframe and DELTA records are always on
    // (every viewer decodes them); these switch them off so a test can
    // watch the plain tile path.
    var coldStartKeyframes = true
    var deltaRecords = true
    var kfActive = false
    var kfSeq: UInt32 = 0
    var kfSentUS: UInt64 = 0
    var kfSentBytes = 0
    var kfBox = (c0: 0, r0: 0, c1: 0, r1: 0)
    var kfRect = (x: 0, y: 0, w: 0, h: 0)
    var kfHashes: [UInt64] = []
    var kfPixels: UnsafeMutableRawBufferPointer? // retained until resolution (shadow promotion)
    var kfPixelsCapacity = 0
    var kfOut: UnsafeMutableRawBufferPointer?
    var kfOutCapacity = 0
    /// Grow-only per-stripe Rust VP8L encoders so parallel keyframe stripes
    /// share zero locks and reuse their scratch buffers (`INV-7`).
    var kfWebpEncoders: [RustWebPEncoder] = []
    /// Grow-only per-stripe `LZ4Codec` instances for 10-bit striped lossless keyframes.
    var kfLZ4Codecs: [LZ4Codec] = []
    static let keyframeStripes = 8
    static let keyframeMaxBytes = 7 << 20 // fits the 8 MB video-TLV bound with headroom
    public var keyframeInFlight: Bool { kfActive }
    private var helloSentUS: UInt64 = 0
    /// `continueSession` carried the link's readings over: the re-HELLO's
    /// round trip doesn't seed SRTT or the governor.
    private var linkCarriedOver = false
    private var lastPingUS: UInt64 = 0
    var currentCaptureUS: UInt64 = 0 // capture_ts of the frame being processed (video g2g)
    /// Liveness: time of the last PONG (0 until the first). PINGs go out 1/s;
    /// a running session with no PONG for many seconds is a dead peer the
    /// transport hasn't noticed (otherwise a host can stream video into a
    /// torn-down viewer for 30+ s).
    public private(set) var lastPongUS: UInt64 = 0
    private var pingNonce: UInt64 = 0
    private var budget: Int
    /// Real time (µs, the same domain callers pass as `nowUS`), read at the
    /// moment a batch, keyframe, HELLO or PING is handed to the transport
    /// (everything whose age later becomes an RTT/ACK-delay sample or a
    /// timeout). `nowUS` is the
    /// tick's START: stamped with it, a slow tick (a 2048² noise cold start
    /// takes 2.3 s to encode) would date its batch that much in the past, so
    /// the next tick would time it out before the viewer could ACK it —
    /// every tile re-sent, and the adaptive pace reading the phantom loss
    /// and halving itself. Nil (virtual-time tests) stamps with `nowUS`.
    let clock: (@Sendable () -> UInt64)?
    /// Real time (µs, any monotonic domain — only differences are used) for
    /// measuring encode duty, which bounds Auto's growth (SendGovernor).
    /// Defaults to `clock`; nil (virtual-time tests, deterministic replays)
    /// disables the bound. The bench passes one to measure it.
    let encodeTimer: (@Sendable () -> UInt64)?
    var lastEncodeNowUS: UInt64 = 0
    private var outgoingDatagrams: [Data] = [] // per-batch handoff, capacity reused
    /// CACHE record prefix (STORE_APPLY 4 B / REF 11 B), reused per tile.
    private let cachePrefix = UnsafeMutableRawBufferPointer.allocate(byteCount: 16, alignment: 8)

    public var openBatchCount: Int {
        (batches[0].active ? 1 : 0) + (batches[1].active ? 1 : 0)
    }

    /// The next batch seq the encoder will emit. Read before an
    /// in-session geometry rebuild and fed to the replacement engine's
    /// `startFrameSeq` so the LWW domain stays monotonic across the swap (the
    /// viewer resets tileSeq to 0, so continuity is what keeps new records
    /// winning over in-flight old-geometry stragglers).
    public var currentFrameSeq: UInt32 { nextFrameSeq }

    public init(width: Int, height: Int, transport: any GlassActTransport,
                videoEncoderFactory: ((UInt8) -> any VideoRegionEncoder?)? = nil,
                videoCodecPreference: [UInt8] = [VideoCodec.hevc],
                videoAV1FromGlassAct: Bool = false,
                colorMode: ColorMode = .sRGB8,
                startFrameSeq: UInt32 = 1,
                maxBatchDatagrams: Int = HostEngine.wireMaxBatchDatagrams,
                clock: (@Sendable () -> UInt64)? = nil,
                encodeTimer: (@Sendable () -> UInt64)? = nil) {
        precondition(maxBatchDatagrams > 256 && maxBatchDatagrams <= Self.wireMaxBatchDatagrams)
        self.maxBatchDatagrams = maxBatchDatagrams
        self.clock = clock
        self.encodeTimer = encodeTimer ?? clock
        self.colorMode = colorMode
        self.negotiatedColorMode = colorMode
        grid = TileGrid(width: width, height: height)
        nextFrameSeq = startFrameSeq == 0 ? 1 : startFrameSeq
        self.transport = transport
        self.videoEncoderFactory = videoEncoderFactory
        self.videoCodecPreference = videoCodecPreference
        self.videoAV1FromGlassAct = videoAV1FromGlassAct
        ledger = TileLedger(count: grid.count)
        hashResults = ContiguousArray(repeating: 0, count: grid.count)
        candidateMark = ContiguousArray(repeating: 0, count: grid.count)
        perceptualTileScores = ContiguousArray(repeating: 0, count: grid.count)
        prehashedSlot = ContiguousArray(repeating: -1, count: grid.count)
        prehashedTiles.reserveCapacity(grid.count)
        missedDirty = ContiguousArray(repeating: false, count: grid.count)
        missedDirtyTiles.reserveCapacity(grid.count)
        let tileBytes = TileGrid.tileSize * TileGrid.tileSize * 4
        tileScratch = .allocate(byteCount: tileBytes, alignment: 64)
        lz4Out = .allocate(byteCount: tileBytes, alignment: 64)
        bitmapOut = .allocate(byteCount: tileBytes, alignment: 64)
        encodeOut = .allocate(byteCount: grid.count * tileBytes, alignment: 64)
        encodeMeta = ContiguousArray(repeating: EncodedMeta(), count: grid.count)
        webpSkips = ContiguousArray(repeating: 0, count: grid.count)
        webpBackoff = ContiguousArray(repeating: 0, count: grid.count)
        webpTryFlags = ContiguousArray(repeating: 0, count: grid.count)
        tileChangedUS = ContiguousArray(repeating: 0, count: grid.count)
        tileChurnCount = ContiguousArray(repeating: 0, count: grid.count)
        lossyTryFlags = ContiguousArray(repeating: 0, count: grid.count)
        deltaBases = ContiguousArray(repeating: 0, count: grid.count)
        lastObservedHash = ContiguousArray(repeating: 0, count: grid.count)
        inRegion = ContiguousArray(repeating: false, count: grid.count)
        regionTileChangedUS = ContiguousArray(repeating: 0, count: grid.count)
        videoShown = ContiguousArray(repeating: false, count: grid.count)
        videoClaimSeq = ContiguousArray(repeating: 0, count: grid.count)
        handoffDue = ContiguousArray(repeating: false, count: grid.count)
        stillHash = ContiguousArray(repeating: 0, count: grid.count)
        recordHandoffUS = ContiguousArray(repeating: 0, count: grid.count)
        handoffBackoffUS = ContiguousArray(repeating: 0, count: grid.count)
        claimPending = ContiguousArray(repeating: false, count: grid.count)
        for s in 0..<regionSlots.count {
            regionSlots[s].claimPendingTiles.reserveCapacity(grid.count)
        }
        regionTileChangedBuf = ContiguousArray(repeating: 0, count: grid.count)
        regionBandCounts = ContiguousArray(repeating: 0, count: grid.rows)
        encodeWorkers = (0..<max(2, min(12, ProcessInfo.processInfo.activeProcessorCount - 2))).map { _ in EncodeWorker() }
        #if os(macOS)
        if grid.count >= Self.baseApple7MetalWebpMinTiles && Self.metalWebpEnabled {
            metalVP8L = MetalVP8LTileEncoder(initialCapacity: 0)
            if metalVP8L != nil {
                metalTileXY.reserveCapacity(grid.count)
                metalTileSlots.reserveCapacity(grid.count)
                if colorMode.is10Bit {
                    metalLsbOut = .allocate(byteCount: grid.count * WebPL10Codec.fullTileLsbBytes, alignment: 64)
                    metalLsbMeta = ContiguousArray(repeating: MetalLsbMeta(), count: grid.count)
                }
            }
        }
        #endif
        qualTiles.reserveCapacity(grid.count)
        qualHashes.reserveCapacity(grid.count)
        // §3.3: budget queried from the transport at runtime.
        precondition(width <= TileGrid.maxDimension && height <= TileGrid.maxDimension,
                     "capture \(width)×\(height) exceeds TileGrid.maxDimension — the app must clamp")
        budget = Self.datagramBudget(forTransportMax: transport.maxDatagramSize) ?? 1168
        // Worst case: every tile RAW plus record/fragment overhead plus headers.
        packer = DatagramPacker(capacity: grid.count * (tileBytes + 512) + 65_536)
        let canvasBytes = width * height * 4
        shadow = .allocate(byteCount: canvasBytes, alignment: 16_384)
        shadow.baseAddress!.initializeMemory(as: UInt8.self, repeating: 0, count: canvasBytes)
        scrollPlan = ContiguousArray(repeating: 0, count: grid.count)
        retention = [
            .allocate(byteCount: grid.count * Self.tileBytes, alignment: 64),
            .allocate(byteCount: grid.count * Self.tileBytes, alignment: 64),
        ]
        scrollSatisfied = ContiguousArray(repeating: false, count: grid.count)
        scrollQualified = ContiguousArray(repeating: false, count: grid.count)
        scrollScratch = ScrollScratch(grid: grid)
        recentScrolls.reserveCapacity(Self.recentScrollCap + 1)
        scrollMarksPool.reserveCapacity(Self.recentScrollCap + 1)
        worklist.reserveCapacity(grid.count)
        outgoingDatagrams.reserveCapacity(4096)
        for i in 0..<batches.count {
            batches[i].tiles.reserveCapacity(grid.count)
            batches[i].confirmed.reserveCapacity(4096)
            batches[i].dgramFirstTile.reserveCapacity(4096)
        }
    }

    deinit {
        deframer.wipeBuffer()
        cachePrefix.deallocate()
        scrollScratch.deallocate()
        tileScratch.deallocate()
        lz4Out.deallocate()
        bitmapOut.deallocate()
        encodeOut.deallocate()
        shadow.deallocate()
        for r in retention { r.deallocate() }
        regionChanged?.deallocate()
        regionPixels?.deallocate()
        kfPixels?.deallocate()
        kfOut?.deallocate()
        #if os(macOS)
        metalLsbOut?.deallocate()
        #endif
    }

    // MARK: - Control plane

    private var helloColorCaps: UInt32 {
        (extraHelloCaps & WireCaps.geometryFinal != 0 || offeredColorCaps == 0)
            ? colorMode.requiredCaps
            : offeredColorCaps
    }

    public func start(nowUS: UInt64) {
        guard state == .idle else { return }
        state = .helloSent
        helloSentUS = sendStampUS(nowUS)
        sendControl(.hello(ver: WireVersion.current,
                           width: UInt16(grid.width), height: UInt16(grid.height),
                           tileSize: UInt8(TileGrid.tileSize),
                           pixfmt: colorMode.pixelFormat,
                           caps: (extraHelloCaps & ~WireCaps.colorAll) | helloColorCaps | videoCaps
                               | deliveryReportsCaps | WireCaps.smoothnessPreference))
    }

    private enum DecodedControl {
        case ack(frameSeq: UInt32, dgramCnt: UInt16)
        case scrollAck(frameSeq: UInt32, digest: UInt64)
        case deltaNack(frameSeq: UInt32)
        case message(ControlMessage)
        case skipped
    }

    private func nextControl() -> DecodedControl? {
        var decoded: DecodedControl?
        let consumed = deframer.nextRaw { type, body in
            switch type {
            case 0x03:
                guard let (seq, cnt) = ControlFrames.decodeAck(body, bitmap: &ackBitmapScratch) else {
                    return .malformed
                }
                decoded = .ack(frameSeq: seq, dgramCnt: cnt)
                return .handled
            case 0x07:
                guard let (seq, digest) = ControlFrames.decodeScrollAck(body, skipped: &controlTilesScratch) else {
                    return .malformed
                }
                decoded = .scrollAck(frameSeq: seq, digest: digest)
                return .handled
            case 0x0A:
                guard let seq = ControlFrames.decodeDeltaNack(body, tiles: &controlTilesScratch) else {
                    return .malformed
                }
                decoded = .deltaNack(frameSeq: seq)
                return .handled
            default:
                if let message = ControlMessage.parseBody(type: type, body) {
                    decoded = .message(message)
                    return .handled
                }
                if ControlMessage.isKnownType(type) {
                    return .malformed
                }
                decoded = .skipped
                return .handled
            }
        }
        return consumed ? decoded : nil
    }

    public func handleControl(_ data: Data, nowUS: UInt64) {
        guard state != .failed, !mediaRevoked else { return }
        deframer.append(data)
        while let item = nextControl() {
            switch item {
            case let .ack(frameSeq, dgramCnt):
                lastControlNowUS = nowUS
                applyAck(frameSeq: frameSeq, dgramCnt: dgramCnt, bitmap: ackBitmapScratch)
            case let .scrollAck(frameSeq, digest):
                repairAfterScrollAck(frameSeq: frameSeq, skipped: controlTilesScratch, digest: digest)
            case let .deltaNack(frameSeq):
                repairAfterDeltaNack(frameSeq: frameSeq, tiles: controlTilesScratch)
            case .skipped:
                continue
            case let .message(parsed):
                dispatchControlMessage(parsed, nowUS: nowUS)
                if state == .failed { return }
            }
        }
        if deframer.isMalformed {
            enterFailed("malformed control stream")
        }
    }

    /// Delivers an already-parsed, sandbox-validated control message directly
    /// into the engine without running `ControlStreamDeframer` on raw untrusted
    /// network bytes in the privileged Host process (#35).
    public func handleControlMessage(_ message: ControlMessage, nowUS: UInt64) {
        guard state != .failed, !mediaRevoked else { return }
        latestEngineNowUS = max(latestEngineNowUS, nowUS)
        dispatchControlMessage(message, nowUS: nowUS)
    }

    /// Signals that the sandboxed network process detected a malformed inbound
    /// control stream and is closing the session (#35).
    public func handleControlStreamMalformed() {
        guard state != .failed, !mediaRevoked else { return }
        enterFailed("malformed control stream")
    }

    private func dispatchControlMessage(_ message: ControlMessage, nowUS: UInt64) {
        latestEngineNowUS = max(latestEngineNowUS, nowUS)
        // Input and the changes like it wait for the handshake (§13):
        // the app loads this session's policy (View Only, agent access)
        // as the session comes up, and a viewer sends none of these
        // before its HELLO_OK. When a color upgrade (`geoMode == none`)
        // puts the Viewer into `.running` on the initial `HELLO` while the
        // Host rebuilds capture before opening `sessionOpen`, preserve any
        // `AGENT_STATE` sent right after `HELLO_OK` so it fires once open.
        if !sessionOpen && Self.waitsForHandshake(message) {
            if awaitingHandshakeRebuild, case let .agentState(active, label) = message {
                pendingPostHelloAgentState = (active, label)
            }
            return
        }
        switch message {
            case let .helloOK(ver, caps, geoMode, geoWidth, geoHeight, geoScale):
                guard state == .helloSent else { break }
                guard WireVersion.isCompatible(ver) else {
                    enterFailed("incompatible viewer version \(ver)")
                    return
                }
                highRefreshNegotiated = extraHelloCaps & caps & WireCaps.highRefresh != 0
                diagnosticsBundleNegotiated = extraHelloCaps & caps & WireCaps.diagnosticsBundle != 0
                hostEndpointsNegotiated = extraHelloCaps & caps & WireCaps.hostEndpoints != 0
                negotiatedColorMode = ColorMode.negotiate(hostCaps: helloColorCaps, viewerCaps: caps)
                // Seed SRTT and the tile governor from the initial handshake round trip
                // (preferring QUIC's wire-level `transportRTT.minUS` when already sampled)
                // BEFORE any geometry/color rebuild breaks out to create a virtual display:
                // `continueSession` then carries this baseline across the rebuild so the
                // re-offered `geometryFinal` HELLO (which waits on WindowServer mode switch
                // and Viewer canvas allocation) never inflates SRTT to 150–250 ms on a LAN.
                seedInitialHandshakeRTT(nowUS: nowUS)
                if geoMode != GeometryMode.none {
                    awaitingHandshakeRebuild = true
                    // Geometry requested in the handshake: hold ALL pixel
                    // data (never enter .running), surface to the app — it
                    // applies (display switch / capture scale) and resets the
                    // session; the re-offered HELLO carries geometryFinal.
                    // A switch/scale request with nonsense dimensions (the
                    // parser only bounds the mode) is answered as native
                    // (mode 3) — the viewer still gets its final HELLO, and
                    // the app never computes a 0×0 capture from it.
                    let sane = geoWidth >= 1 && geoHeight >= 1 && (1...4).contains(geoScale)
                    let resizes = geoMode == GeometryMode.clientResolution || geoMode == GeometryMode.scale
                    let mode = resizes && !sane ? GeometryMode.native : geoMode
                    onResizeRequested?(Int(mode), Int(geoWidth), Int(geoHeight), Int(geoScale))
                    break
                }
                if negotiatedColorMode != colorMode, let onColorModeRequested {
                    awaitingHandshakeRebuild = true
                    // Viewer requested a color upgrade without a geometry change:
                    // hold pixel data until capture switches and re-offers HELLO.
                    onColorModeRequested(negotiatedColorMode)
                    break
                }
                if state == .helloSent {
                    awaitingHandshakeRebuild = false
                    state = .running
                    sessionOpen = true
                    negotiatedAudioCodecs = WireCaps.commonAudio(extraHelloCaps, caps) & WireCaps.audioCodecs
                    negotiatedAudioEnhanced = WireCaps.commonAudioEnhanced(extraHelloCaps, caps)
                    negotiatedAudioRedundancy = WireCaps.commonAudioRedundancy(extraHelloCaps, caps)
                    negotiatedVideoCodecs = videoEncoderFactory == nil ? []
                        : videoCodecPreference.filter {
                            let av1Allowed = !colorMode.is10Bit
                                || (videoAV1FromGlassAct && caps & WireCaps.color10Bit != 0)
                            let gsc4Allowed = !colorMode.is10Bit
                            return ($0 != VideoCodec.av1 || av1Allowed)
                                && ($0 != VideoCodec.gsc4 || gsc4Allowed)
                                && caps & WireCaps.viewerBits(forVideoCodec: $0, glassActAV1: videoAV1FromGlassAct) != 0
                                && !stalledVideoCodecs.contains($0)
                        }
                    videoNegotiated = !negotiatedVideoCodecs.isEmpty
                    cursorNegotiated = caps & WireCaps.cursor != 0
                    reducedFramesNegotiated = !colorMode.is10Bit && videoAV1FromGlassAct && caps & WireCaps.videoReducedFrames != 0
                    multiRegionNegotiated = tandemEnabled && videoCaps & caps & WireCaps.videoMultiRegion != 0
                    lossyTilesNegotiated = !colorMode.is10Bit && caps & WireCaps.lossyTiles != 0
                    webpl10Negotiated = colorMode.is10Bit && webpl10Enabled && caps & WireCaps.color10Bit != 0
                    updateVideoRateBounds()
                    // The handshake round trip seeds SRTT so the first batch
                    // timeout and tile-governor start are already RTT-aware.
                    // (An arrival stamp can predate a re-offered HELLO's
                    // stamp only for a stale reply; no sample beats a
                    // wrapped one.)
                    // (Not after an in-session rebuild: `continueSession` kept the
                    // session's readings, and this exchange waited on the Viewer
                    // rebuilding its canvas.)
                    seedInitialHandshakeRTT(nowUS: nowUS)
                    lastPingUS = nowUS
                    // The Viewer mutes on a lock/off-screen notice. Its
                    // clear can race a rebuild while control waits for HELLO_OK.
                    if hostNotice != HostNotice.none || (audioNoticePendingClear && negotiatedAudioCodecs != 0) {
                        sendControl(.hostNotice(code: hostNotice))
                    }
                    audioNoticePendingClear = false
                    hostDisplayNegotiated = caps & WireCaps.hostDisplaySize != 0
                    if hostDisplayNegotiated, let d = hostDisplaySize { sendControl(.hostDisplay(width: d.width, height: d.height)) }
                    if textFocusDirty || textFocus.hasText {
                        textFocusDirty = false
                        sendControl(.textFocus(textFocus))
                    }
                    if unlockAvailable { sendControl(.unlockState(state: UnlockState.available)) }
                    if let pending = pendingUnlockState {
                        pendingUnlockState = nil
                        sendControl(.unlockState(state: pending))
                    }
                    if hostEndpointsNegotiated,
                       lastSentHostEndpoints != hostEndpoints,
                       (!hostEndpoints.isEmpty || lastSentHostEndpoints != nil) {
                        lastSentHostEndpoints = hostEndpoints
                        sendControl(.hostEndpoints(endpoints: hostEndpoints))
                    }
                    if let pendingAgent = pendingPostHelloAgentState {
                        pendingPostHelloAgentState = nil
                        onAgentState?(pendingAgent.active, pendingAgent.label)
                    }
                }
            case let .ack(frameSeq, dgramCnt, bitmap):
                lastControlNowUS = nowUS
                applyAck(frameSeq: frameSeq, dgramCnt: dgramCnt, bitmap: bitmap)
            case let .pong(_, tUS, _):
                lastPongUS = nowUS
                if nowUS > tUS {
                    updateSRTT(sample: nowUS - tUS)
                    pingRTTLatestUS = nowUS - tUS
                    pingRTTAtUS = nowUS
                    pingRTTMinUS = min(pingRTTMinUS, pingRTTLatestUS)
                }
            case let .ping(nonce, tUS):
                sendControl(.pong(nonce: nonce, tUS: tUS, recvTUS: nowUS))
            case let .scrollAck(frameSeq, skipped, digest):
                repairAfterScrollAck(frameSeq: frameSeq, skipped: skipped, digest: digest)
            case let .deltaNack(frameSeq, tiles):
                repairAfterDeltaNack(frameSeq: frameSeq, tiles: tiles)
            case let .keyframeAck(seq):
                commitKeyframeAck(seq: seq)
            case let .pauseHint(paused):
                guard paused != contentPaused else { break }
                contentPaused = paused
                // The resolution rung starts over either way (§4.9): what
                // the paused stretch read is no evidence about the link.
                scalePressure.restart()
                if !paused && regionActive {
                    // Quiet accumulated while paused must not dissolve the
                    // region the instant we resume.
                    regionLastChangeUS = nowUS
                    if highRefreshNegotiated {
                        qualityWindowAttempts = 0
                        qualityWindowPressure = 0
                        for s in 0..<regionActiveCount {
                            regionSlots[s].emptyDeliveries = 0
                        }
                    }
                }
                onPausedChanged?(paused)
            case let .resize(mode, width, height, scale):
                onResizeRequested?(Int(mode), Int(width), Int(height), Int(scale))
            case let .input(kind, x, y, a, b):
                // Moves don't count: the viewer draws the pointer itself.
                // Downs, scrolls and key-downs are what change the screen.
                switch kind & 0x7F {
                case 1, 3:
                    updateCursorTile(pixelX: Int(x), pixelY: Int(y))
                case 2, 4, 7:
                    updateCursorTile(pixelX: Int(x), pixelY: Int(y))
                    noteInputArrived(nowUS: nowUS)
                case 5:
                    noteInputArrived(nowUS: nowUS)
                default:
                    break
                }
                onInput?(Int(kind), Int(x), Int(y), Int(a), Int(b))
            case let .clipboard(format, data):
                onClipboard?(format, data)
            case let .quality(scale, floor, pref):
                applyQualityPolicy(scalePct: Int(scale), floor: floor, preferSharpness: pref == 1,
                                   preferSmoothness: pref == 2)
            case let .windowSelect(windowID):
                onWindowSelect?(windowID)
            case let .displaySelect(displayID, place, x, y):
                onDisplaySelect?(displayID, place, x, y)
            case let .displaySnapshotRequest(maxSide):
                onDisplaySnapshotRequest?(maxSide)
            case let .unlockType(password):
                guard unlockAvailable else {
                    password.wipe()
                    sendUnlockState(UnlockState.failed)
                    break
                }
                onUnlockType?(password)
            case let .windowControl(action, width, height):
                onWindowControl?(action, width, height)
            case let .viewerLog(name, offset, total, data):
                onViewerLog?(name, offset, total, data)
            case let .diagnosticsBundle(requestID, files):
                guard diagnosticsBundleNegotiated else { break }
                onDiagnosticsBundle?(requestID, files)
            case let .textInput(text):
                noteInputArrived(nowUS: nowUS)
                onTextInput?(text)
            case let .agentState(active, label):
                onAgentState?(active, label)
            case let .uiTreeRequest(requestID, windowID, maxNodes):
                onUITreeRequest?(requestID, windowID, Int(maxNodes))
            case let .viewerInfo(name):
                onViewerInfo?(name)
            case let .viewerBye(reason):
                onViewerBye?(reason)
            case let .received(bytes, tUS):
                // The smoothed reading: a PING between bursts reads empty
                // while the link is full. Its lag after a burst only marks
                // slow spans, which the max filter passes over.
                // Queued: a standing queue on the path, and the host holding
                // back what it had to send (§4.9, #144).
                if transport.videoBacklogBytes > 0 { noteLimited(nowUS: nowUS) }
                let queued = isPathQueuedForLinkEstimate(nowUS: nowUS) && hostLimited(nowUS: nowUS)
                linkEstimate.noteReceived(bytes: bytes, viewerTUS: tUS, nowUS: nowUS, queued: queued,
                                          limitedSinceUS: limitedSinceUS)
            case let .syncRequest(region, generation):
                noteSyncRequest(region: region, generation: generation)
            case let .audioConfig(bitrateBPS, frameDuration, fecMode):
                let cfg = AudioConfig(
                    bitrateBPS: bitrateBPS,
                    frameDuration: AudioFrameDuration.from(wireCode: frameDuration),
                    fecMode: AudioFECMode.from(wireCode: fecMode)
                )
                clientAudioConfig = cfg
                onAudioConfig?(cfg)
            case let .audioFeedback(generation, lossPermille, unrecoveredPermille, jitterUS, playoutDelayUS):
                let fb = AudioFeedback(
                    generation: generation,
                    lossPermille: lossPermille,
                    unrecoveredPermille: unrecoveredPermille,
                    jitterUS: jitterUS,
                    playoutDelayUS: playoutDelayUS
                )
                onAudioFeedback?(fb)
            case .hello, .scroll, .cursorPos, .cursorImage, .windowList, .uiTree, .agentScope, .hostNotice, .hostDisplay, .displayList, .displaySelected, .displaySnapshot, .textFocus, .unlockState, .diagnosticsCollect, .diagnosticsResult, .hostEndpoints:
                break // host-originated / not addressed to the host
        }
    }

    /// True once this session's handshake completed: only then are input
    /// and the changes like it acted on. An in-session rebuild (§4.10)
    /// carries it over from the engine it replaces (`continueSession`), so
    /// input keeps flowing through the re-HELLO.
    public var sessionOpen = false

    /// An in-session rebuild (§4.10): this engine replaces `previous` on the
    /// same connection, before `start`. It keeps what the session already
    /// settled: that it's open, and the viewer's quality policy, which the
    /// viewer won't send again. Live 2026-10-29 on a plane, a rebuild for
    /// auto-scale dropped Prefer Smooth Motion for the rest of the session:
    /// the next region formed on HEVC, and the one after on AV1 at its
    /// default ceiling, on a 0.3–0.8 Mbit/s link.
    ///
    /// It keeps what it learned of the link, too: the round trip (SRTT and the
    /// PING readings), the tile governor, the datagram pacer, and what the
    /// link delivered. The link didn't change, only the picture did, and the
    /// re-HELLO's round trip is no reading of it: the Viewer rebuilds its
    /// canvas before it answers. Seeded from that exchange (205 ms live on a LAN
    /// at ~10 ms, #165), SRTT took ~20 s to decay, and the governor started over
    /// at a rate set by it (2.0 → 0.2 MB/s), so a resize's repaint took ~10 s.
    public func continueSession(from previous: HostEngine) {
        sessionOpen = previous.sessionOpen
        deframer = previous.deframer
        previous.deframer = ControlDeframer()
        contentPaused = previous.contentPaused
        audioNoticePendingClear = previous.audioNoticePendingClear || previous.hostNotice != HostNotice.none
        highRefreshNegotiated = previous.highRefreshNegotiated && extraHelloCaps & WireCaps.highRefresh != 0
        diagnosticsBundleNegotiated = previous.diagnosticsBundleNegotiated && extraHelloCaps & WireCaps.diagnosticsBundle != 0
        hostEndpointsNegotiated = previous.hostEndpointsNegotiated && extraHelloCaps & WireCaps.hostEndpoints != 0
        hostEndpoints = previous.hostEndpoints
        lastSentHostEndpoints = previous.lastSentHostEndpoints
        mediaRevoked = previous.mediaRevoked
        textFocus = previous.textFocus
        textFocusDirty = previous.textFocusDirty
        unlockAvailable = previous.unlockAvailable
        pendingUnlockState = previous.pendingUnlockState
        if previous.sessionOpen || previous.srttUS > 0 {
            latestEngineNowUS = max(latestEngineNowUS, max(previous.lastEncodeNowUS, previous.latestEngineNowUS))
            srttUS = previous.srttUS
            pingRTTLatestUS = previous.pingRTTLatestUS
            pingRTTAtUS = previous.pingRTTAtUS
            pingRTTMinUS = previous.pingRTTMinUS
            governor = previous.governor
            pace = previous.pace
            lastAppliedTransportPaceRate = previous.lastAppliedTransportPaceRate
            linkEstimate = previous.linkEstimate
            linkRoom = previous.linkRoom
            videoRate = previous.videoRate
            videoRate.resetWindowForRebuild()
            videoSuppressedUntilUS = previous.videoSuppressedUntilUS
            videoRecoveryRung = previous.videoRecoveryRung == 2 ? 2 : 0
            cursorTile = previous.cursorTile
            linkCarriedOver = true
        }
        // (an encoder that stopped answering stays given up: a resize doesn't revive it)
        stalledVideoCodecs = previous.stalledVideoCodecs
        videoStalled = previous.videoStalled
        lossyTilesEnabled = previous.lossyTilesEnabled
        lossySettleStillUS = previous.lossySettleStillUS
        lossyTileQuality = previous.lossyTileQuality
        webpl10Enabled = previous.webpl10Enabled
        tandemEnabled = previous.tandemEnabled
        tandemMinPixels = previous.tandemMinPixels
        perceptualSettleEnabled = previous.perceptualSettleEnabled
        persistentGSC4Enabled = previous.persistentGSC4Enabled
        hostIsBaseApple7GPU = previous.hostIsBaseApple7GPU
        if let q = previous.clientQuality {
            applyQualityPolicy(scalePct: q.scalePct, floor: q.floor, preferSharpness: q.preferSharpness,
                               preferSmoothness: q.preferSmoothness)
        }
        clientAudioConfig = previous.clientAudioConfig
        awaitingHandshakeRebuild = previous.awaitingHandshakeRebuild
        if pendingPostHelloAgentState == nil {
            pendingPostHelloAgentState = previous.pendingPostHelloAgentState
        }
    }

    /// Messages that act on this Mac, held back until `sessionOpen`.
    /// Releases pass, so nothing held down stays down.
    static func waitsForHandshake(_ message: ControlMessage) -> Bool {
        switch message {
        case let .input(kind, _, _, _, _):
            let k = kind & 0x7F
            return k != 3 && k != 6 // mouse-up, key-up
        case .clipboard, .textInput, .windowSelect, .windowControl, .uiTreeRequest,
             .agentState, .resize, .displaySelect, .displaySnapshotRequest,
             .viewerLog, .diagnosticsBundle, .unlockType:
            return true
        default:
            return false
        }
    }

    /// `.failed` is terminal — no pixels, no PINGs — so the app must hear
    /// about it: its PONG liveness check only runs while `.running`, and a
    /// silently failed engine otherwise wedges the session until the viewer
    /// gives up.
    private func enterFailed(_ reason: String) {
        guard state != .failed else { return }
        deframer.wipeBuffer()
        state = .failed
        onFailed?(reason)
    }

    /// The transport lost the video stream (QUICTransport `onVideoReset`):
    /// frames and keyframes in flight are gone, and the viewer has discarded
    /// any partial message. A live region can't continue — its decoder is
    /// missing references and its encoder emits config only once — so it
    /// dissolves (lossless repaint) and re-forms later with a fresh START
    /// and sync frame. A keyframe in flight times out into the tile path.
    public func videoChannelReset() {
        guard state == .running else { return }
        stats.videoChannelResets += 1
        resetVideoFlightTracking()
        videoRecoveryRung = 0
        dissolveRegion(revealUnchanged: false)
    }

    /// Timeout resolution + PING cadence (1/s). Call regularly.
    public func tick(nowUS: UInt64) {
        guard !mediaRevoked else { return }
        latestEngineNowUS = max(latestEngineNowUS, nowUS)
        updateRung2Suppression(nowUS: nowUS)
        resolveTimeouts(nowUS: nowUS)
        // An input nothing followed (it changed nothing on screen).
        if inputPendingSinceUS != 0, nowUS &- inputPendingSinceUS > Self.inputUpdateGiveUpUS { inputPendingSinceUS = 0 }
        checkEncoderStall(nowUS: nowUS)
        checkVideoDeliveryBudget(nowUS: nowUS)
        stepDownOverloadedGSC4(nowUS: nowUS)
        stepDownOverloadedAV1(nowUS: nowUS)
        followContentCodec(nowUS: nowUS)
        // Video: captures may stop entirely (video paused on an otherwise-static
        // screen) — quiescence dissolve must not depend on encode ticks.
        // Scaled by the same adaptive patience as the tick-based limit: an
        // unscaled 700 ms would fire in every Photos page gap (~2 s between
        // pages) and silently bypass the anti-thrash escalation.
        if regionActive, !contentPaused {
            let init0 = regionActiveCount >= 1 && !regionSlots[0].changesKnown && regionSlots[0].framesPending == 0
            let init1 = regionActiveCount >= 2 && !regionSlots[1].changesKnown && regionSlots[1].framesPending == 0
            let syncReq0 = !init0
                && keepsPersistentGSC4AcrossQuiescence
                && !isSlotEncoderFull(0)
                && syncRequestDue(slotIndex: 0)
                && videoRate.frameGate(backlogBytes: transport.videoBacklogBytes, pendingBytes: pendingVideoBytes) == .allow
            let flush0 = !init0 && !syncReq0 && canFlushUnsubmittedOnTimer(slotIndex: 0, nowUS: nowUS)
            let flush1 = !init1 && canFlushUnsubmittedOnTimer(slotIndex: 1, nowUS: nowUS)
            let refine0 = !init0 && !syncReq0 && !flush0 && regionActiveCount >= 1
                && settleRefineDue(slotIndex: 0, nowUS: nowUS)
            let refine1 = !init1 && !flush1 && regionActiveCount >= 2
                && settleRefineDue(slotIndex: 1, nowUS: nowUS)
            let lossless0 = !init0 && !syncReq0 && !flush0 && !refine0 && regionActiveCount >= 1
                && progressiveLosslessSettleDue(slotIndex: 0, nowUS: nowUS)
            if init0 || init1 || syncReq0 || flush0 || flush1 || refine0 || refine1 || lossless0 {
                _ = submitTickFrames(
                    want0: init0 || syncReq0 || flush0 || refine0 || lossless0,
                    sync0: init0 || syncReq0,
                    staticHeal0: (syncReq0 || refine0 || lossless0) && !init0 && !flush0,
                    losslessSettle0: lossless0,
                    want1: init1 || flush1 || refine1,
                    sync1: init1,
                    staticHeal1: refine1 && !init1 && !flush1
                )
            }
        }
        let quietUS = effectiveRegionQuietUSLimit(nowUS: nowUS)
        // contentPaused: quiet is expected (nothing is fed to the encoder) —
        // dissolving would queue a settle repaint for a window nobody sees.
        if canDissolveForQuiescence(nowUS: nowUS) && Self.elapsedUS(nowUS, since: regionLastChangeUS) >= quietUS {
            dissolveRegion(nowUS: nowUS)
        }
        // Lossy tiles (#121): captures may stop while lossy tiles wait out their
        // stillness timer — promote settled lossy tiles into pendingRepaint here
        // so the host app's static drain (`pendingRepaintTiles > 0`) fires and
        // settles them back to exact lossless (INV-8).
        promoteLossySettles(nowUS: nowUS)
        // No application keepalive datagrams (INV-10 holds exactly): QUIC's
        // own keepalive on both tunnels (QUICTransport.keepAliveS) keeps an
        // idle flow — pinned mode can idle it for minutes — alive through
        // idle timers and middleboxes; `silentSessionOutlivesTheIdleTimeout`
        // proves it.
        if state == .running && nowUS &- lastPingUS >= 1_000_000 {
            pingNonce &+= 1
            sendControl(.ping(nonce: pingNonce, tUS: sendStampUS(nowUS)))
            lastPingUS = nowUS
            evaluateScalePressure(nowUS: nowUS)
            evaluateScaleRecovery(nowUS: nowUS)
            // The next region forms on what this allows (`allowedVideoCodecs`).
            if linkRoom.noteSecond(deliveredBytesPerSecond: linkEstimate.deliveredBytesPerSecond(nowUS: nowUS),
                                   recentCapacityBytesPerSecond: linkEstimate.recentCapacityBytesPerSecond(nowUS: nowUS),
                                   reports: linkReports) {
                updateSmoothFloor()
            }
            // A region that formed before AV1 was allowed (a session starts without room) or
            // ready (its kernels compiling) moves to it: a moving screen never dissolves.
            upgradeRegionCodec(nowUS: nowUS)
            // (after it: an encoder it just replaced has the settings already)
            followEncoderSettings(nowUS: nowUS)
        }
    }

    // MARK: - Auto-scale pressure (thin links)

    /// Resolution is the adaptive ladder's rung below quality: when the
    /// link's ack-delay sits above the severe threshold for a sustained
    /// window (and quality has nowhere left to go), the app should downscale
    /// the capture — fewer pixels shrink video bitrate and settle size at
    /// once. Latched for the session: native restores
    /// on disconnect (the app's captureModified path), never mid-session —
    /// a healthy-streak swap-back would cost a renegotiation blink and invite
    /// an immediate return trip on an intermittently-healthy link.
    /// Fires at most once; evaluated on the 1 Hz PING cadence, from fresh
    /// readings only (`ScalePressure`).
    public var onScalePressureConstrained: (() -> Void)?
    /// The engine entered `.failed` (terminal). Engine queue, once.
    public var onFailed: ((_ reason: String) -> Void)?
    public static let autoScaleSevereSeconds = ScalePressure.severeSeconds
    public static let autoScaleThinVideoSeconds = ScalePressure.thinVideoSeconds
    private var scalePressure = ScalePressure()

    func noteInputArrived(nowUS: UInt64) {
        if inputPendingSinceUS == 0 { inputPendingSinceUS = max(nowUS, 1) }
    }

    /// An update left: close the input → update measurement, if one is open.
    func noteUpdateSent(nowUS: UInt64) {
        guard inputPendingSinceUS != 0 else { return }
        let latency = nowUS &- inputPendingSinceUS
        inputPendingSinceUS = 0
        guard latency < Self.inputUpdateGiveUpUS else { return }
        stats.inputUpdateUSSum &+= latency
        stats.inputUpdateCount += 1
        stats.inputUpdateMaxUS = max(stats.inputUpdateMaxUS, latency)
    }

    /// The viewer-reported link for the resolution rung: the recent queued
    /// capacity, but never under what the link delivered in the last ~10 s
    /// (a lower bound on it). A stall queues data while almost nothing
    /// arrives, so on its own it reads as a very thin link: in the lounge, a
    /// few seconds' stall right after 5.4 Mbit/s fired the rung. 0 without a
    /// queued reading.
    func thinLinkEvidence(nowUS: UInt64) -> Int {
        let capacity = linkEstimate.recentCapacityBytesPerSecond(nowUS: nowUS)
        return capacity == 0 ? 0 : max(capacity, linkEstimate.deliveredBytesPerSecond(nowUS: nowUS))
    }

    /// The host had more to send than went (§4.9): within the last
    /// `limitedHoldUS` the tile governor deferred tiles, a tick waited on
    /// the pacer, the video gate skipped a frame, or video waited in the
    /// transport. Otherwise it is app-limited, sending well
    /// under its budget: what arrives is what it chose to send, whatever the
    /// path's queue reads, and it says nothing about the link (#144).
    func hostLimited(nowUS: UInt64) -> Bool {
        lastLimitedUS != 0 && Self.elapsedUS(nowUS, since: lastLimitedUS) <= Self.limitedHoldUS
    }
    static let limitedHoldUS: UInt64 = 1_000_000
    /// Maximum minimum-observed RTT (`10 ms`) classifying a local LAN / Wi-Fi hop.
    static let lanMaxMinRTTUS: UInt64 = 10_000

    /// True once either `PING`/`PONG` or `transportRTT` proves a `< 10 ms` local path.
    var isLowRTTLANPath: Bool {
        let minRTT = min(pingRTTMinUS, transport.transportRTT?.minUS ?? .max)
        return minRTT > 0 && minRTT < Self.lanMaxMinRTTUS
    }

    private func seedInitialHandshakeRTT(nowUS: UInt64) {
        guard !linkCarriedOver, srttUS == 0 else { return }
        let helloRTT = nowUS > helloSentUS ? (nowUS - helloSentUS) : 0
        let transportMin = transport.transportRTT?.minUS ?? 0
        let sample: UInt64
        if helloRTT > 0 && transportMin > 0 {
            sample = min(helloRTT, transportMin)
        } else {
            sample = helloRTT > 0 ? helloRTT : transportMin
        }
        guard sample > 0 else { return }
        updateSRTT(sample: sample)
        governor.start(roundTripUS: sample, nowUS: nowUS)
    }

    /// Effective `LinkEstimate` ceiling (bytes/s) for pacing `VideoRateController` and
    /// post-dissolve repaints. On a `< 10 ms` `minRTT` LAN whose outbound buffers are
    /// completely empty and whose live network queue is `< 15 ms` (`queueLowUS / 2`),
    /// withholds a stale cached ceiling so `VideoRateController` can probe out of a
    /// brief Wi-Fi scan dip instead of deadlocking at `0.9 × capacity` for 60 s (if a
    /// real low-rate local shaper is present, ~3 packets restore `>= 15 ms` queue and
    /// re-engage the ceiling immediately).
    func effectiveVideoLinkCapacity(nowUS: UInt64) -> Int {
        let cap = linkCapacityBytesPerSecond
        guard cap > 0 else { return 0 }
        if transport.videoBacklogBytes == 0,
           transport.queuedDatagramBytes == 0,
           (videoNetworkQueueUS ?? .max) < VideoRateController.queueLowUS / 2 {
            if isLowRTTLANPath {
                return 0
            }
            if transport.videoInFlightBytes == 0,
               videoRate.rate == 0,
               videoRate.backoffs == 0,
               videoRate.linkMeasurements == 0,
               governor.queueDelayUS < SendGovernor.queueHealthyUS / 2,
               !governor.isInLossHold(nowUS: nowUS) {
                return 0
            }
        }
        return cap
    }

    /// True when the network path holds a standing queue suitable for latching a
    /// `LinkEstimate` capacity ceiling. On `< 10 ms` LAN paths, always requires live
    /// corroboration from `videoNetworkQueueUS` (`min(smoothed, fresh PING)`) so a
    /// decaying QUIC `srtt` EWMA tail after a brief Wi-Fi scan cannot latch sub-Mbps
    /// capacity for 60 s; when outbound transport buffers are empty, also requires
    /// active tile-path delay (or a `>= 60 ms` standing live video queue).
    func isPathQueuedForLinkEstimate(nowUS: UInt64) -> Bool {
        guard (videoSmoothedQueueUS ?? 0) >= VideoRateController.queueLowUS else {
            return false
        }
        guard isLowRTTLANPath else {
            return true
        }
        guard (videoNetworkQueueUS ?? 0) >= VideoRateController.queueLowUS else {
            return false
        }
        guard transport.videoBacklogBytes == 0,
              transport.queuedDatagramBytes == 0 else {
            return true
        }
        if !regionActive {
            return governor.queueDelayUS >= SendGovernor.queueHealthyUS
                || ackDelayUS >= VideoRateController.queueHighUS
        }
        let allEncodersFull = (0..<regionActiveCount).allSatisfy { isSlotEncoderFull($0) }
        return !allEncodersFull
            && videoRate.linkMeasurements > 0
            && (videoNetworkQueueUS ?? 0) >= VideoRateController.queueHighUS
    }

    /// Effective datagram pacer rate (bytes/s): keeps `pace.rate` (`50 MB/s`) on LAN and low-RTT
    /// paths while matching real QUIC WAN (`srttUS > 15 ms`) bursts to `1.35 × governor + video`
    /// so post-dissolve multi-fragment VP8L batches never micro-burst at 400 Mbps into Tailscale
    /// `utun` or ISP uplinks.
    func effectiveDatagramPaceRate(nowUS: UInt64) -> Int {
        guard transport.pacesDatagrams else { return DatagramPacing.bytesPerSecond }
        guard transport.tracksVideoInFlight,
              transport.transportRTT != nil,
              !isLowRTTLANPath,
              srttUS > Self.tandemColdStartMaxSrttUS else {
            return pace.rate
        }
        let govBytes = governor.rate(rateLimit)
        if govBytes >= SendGovernor.maxAutoRate {
            return pace.rate
        }
        let videoBytes = concurrentVideoBytesPerSecond(nowUS: nowUS)
        let target = Int(Double(govBytes) * 1.35) + videoBytes
        // Floor automatic WAN pacer shaping at 2.5 MB/s (20 Mbps): fast enough that < 15 Mbps
        // links still build an observable bottleneck queue on batch d = 0 during SendGovernor
        // slow-start probes, while eliminating 50 MB/s (400 Mbps) utun/uplink micro-bursts.
        return min(pace.rate, max(2_500_000, target))
    }

    func syncTransportDatagramPaceRate(nowUS: UInt64) -> Int {
        let target = effectiveDatagramPaceRate(nowUS: nowUS)
        guard transport.pacesDatagrams else {
            stats.datagramPaceRate = pace.rate
            return DatagramPacing.bytesPerSecond
        }
        if target != lastAppliedTransportPaceRate {
            let prev = max(1, lastAppliedTransportPaceRate)
            let delta = target >= prev ? target - prev : prev - target
            let boundaryTransition = target == pace.rate
                || lastAppliedTransportPaceRate == pace.rate
                || target == 2_500_000
            if boundaryTransition || delta * 20 >= prev {
                lastAppliedTransportPaceRate = target
                transport.setDatagramPaceRate(bytesPerSecond: target)
            }
        }
        stats.datagramPaceRate = pace.rate
        return lastAppliedTransportPaceRate
    }
    /// The host held something back just now: extends the limited stretch,
    /// or starts one after a break longer than `limitedHoldUS`.
    func noteLimited(nowUS: UInt64) {
        let t = max(nowUS, 1)
        if !hostLimited(nowUS: t) { limitedSinceUS = t }
        lastLimitedUS = max(lastLimitedUS, t)
    }

    /// Why the resolution rung last moved, with the numbers behind it, for
    /// the app's log. Set just before `onScalePressureConstrained` or
    /// `onLinkRoomForFullResolution` fires (engine queue).
    public private(set) var scaleReason = ""

    /// The viewer-reported link (`LinkEstimate`, bytes/s; 0 = no reading):
    /// the most it delivered in ~10 s (a lower bound), and what arrived
    /// while the path was queued in ~10 s and ~60 s (its capacity).
    public struct LinkReading: Sendable {
        public var reports: Int
        public var delivered: Int
        public var recentCapacity: Int
        public var capacity: Int
    }

    public func linkReading(nowUS: UInt64) -> LinkReading {
        LinkReading(reports: linkEstimate.reports,
                    delivered: linkEstimate.deliveredBytesPerSecond(nowUS: nowUS),
                    recentCapacity: linkEstimate.recentCapacityBytesPerSecond(nowUS: nowUS),
                    capacity: linkEstimate.capacityBytesPerSecond(nowUS: nowUS))
    }

    private static func mbit(_ bytesPerSecond: Int) -> String {
        String(format: "%.1f Mbit/s", Double(bytesPerSecond) * 8 / 1e6)
    }

    private var scaleRecovery: ScaleRecovery?
    /// Time to try the full capture again: the link hasn't shown it's too
    /// thin (`armScaleRecovery`). Engine queue, once.
    public var onLinkRoomForFullResolution: (() -> Void)?

    /// This engine runs a capture the resolution rung halved: try
    /// `fullPixels` again unless the link shows it's too thin (§4.9,
    /// `ScaleRecovery`), no sooner than `holdUS` from now.
    public func armScaleRecovery(fullPixels: Int, holdUS: UInt64) {
        scaleRecovery = ScaleRecovery(fullPixels: fullPixels, holdUS: holdUS)
    }

    private func evaluateScaleRecovery(nowUS: UInt64) {
        // (nor is a paused second evidence of room: the count holds)
        guard var recovery = scaleRecovery, !contentPaused else { return }
        let liveQueueUS = isLowRTTLANPath ? videoNetworkQueueUS : videoSmoothedQueueUS
        let queued = (liveQueueUS ?? 0) >= VideoRateController.queueLowUS
        let capacity = effectiveVideoLinkCapacity(nowUS: nowUS)
        if recovery.noteSecond(nowUS: nowUS, linkCapacityBytesPerSecond: capacity, queued: queued) {
            let room = ScaleRecovery.roomFactor * ScalePressure.thinBitsPerSecond(pixels: recovery.fullPixels) / 8
            scaleReason = "\(ScaleRecovery.roomySeconds) s without a queue after a \(recovery.holdUS / 1_000_000) s hold; "
                + "capacity " + (capacity == 0 ? "unmeasured" : Self.mbit(capacity))
                + " (room for the full capture: \(Self.mbit(room)))"
            onLinkRoomForFullResolution?()
        }
        scaleRecovery = recovery
    }

    private func evaluateScalePressure(nowUS: UInt64) {
        // Paused (the viewer can't be seen): the host sends nothing, and
        // nothing it reads is evidence (#144).
        guard !contentPaused else { return }
        let uncongestedLAN = isLowRTTLANPath
            && transport.videoBacklogBytes == 0
            && transport.queuedDatagramBytes == 0
            && (videoNetworkQueueUS ?? 0) < VideoRateController.queueLowUS
            && governor.queueDelayUS < SendGovernor.queueBuildingUS
            && ackDelayUS < Self.governorSevereAckDelayUS / 2
        var evidence = thinLinkEvidence(nowUS: nowUS)
        if uncongestedLAN {
            // On an uncongested `< 10 ms` LAN (`0` send backlog and clean live RTT/queue),
            // a cached low `LinkEstimate` or brief Wi-Fi scan hiccup is not evidence of a
            // sub-4 Mbit/s bottleneck and must not halve a Retina capture. Once the path has
            // been free of video link pressure for >= 1.5 s, clear any partial transient streak
            // so isolated 1–3 s Wi-Fi scans spaced minutes apart never accumulate to 5.
            evidence = 0
            if (videoNetworkQueueUS ?? .max) < VideoRateController.queueLowUS / 2,
               !videoRate.wasRecentlyLinkPressured(nowUS: nowUS, withinUS: 1_500_000) {
                scalePressure.resetTransientStreaks(
                    ackSampleUS: ackDelaySampleUS,
                    videoLinkMeasurements: videoRate.linkMeasurements
                )
            } else {
                scalePressure.holdTransientVideoMeasurement(
                    videoLinkMeasurements: videoRate.linkMeasurements
                )
            }
        }
        let pixels = grid.width * grid.height
        guard scalePressure.noteSecond(ackSampleUS: ackDelaySampleUS, ackDelayUS: ackDelayUS,
                                       severeAckDelayUS: Self.governorSevereAckDelayUS,
                                       videoLinkMeasurements: videoRate.linkMeasurements,
                                       videoRateBytesPerSecond: videoRate.rate,
                                       videoLastDrainBytesPerSecond: videoRate.lastLinkDrain,
                                       linkCapacityBytesPerSecond: evidence, pixels: pixels)
        else { return }
        let bar = Self.mbit(ScalePressure.thinBitsPerSecond(pixels: pixels) / 8)
        switch scalePressure.firedBy {
        case .thinLink?:
            scaleReason = "the viewer received \(Self.mbit(evidence)) while the path was queued, "
                + "under the \(bar) bar, \(ScalePressure.thinVideoSeconds) s in a row"
        case .thinVideo?:
            scaleReason = "video drained \(Self.mbit(max(videoRate.rate, videoRate.lastLinkDrain))), "
                + "under the \(bar) bar, \(ScalePressure.thinVideoSeconds) s in a row"
        case .slowAcks?, nil:
            scaleReason = "tile ACK delay \(ackDelayUS / 1000) ms, over \(Self.governorSevereAckDelayUS / 1000) ms, "
                + "\(ScalePressure.severeSeconds) s in a row"
        }
        onScalePressureConstrained?()
    }

    // MARK: - Encode tick (§4.3)

    /// §3.3 budget: `min(transport max − 32, 1200)`. Nil below 1024 — no QUIC
    /// path is that small (Initial packets need 1200-byte UDP payloads), and
    /// the arena's per-tile record/header headroom assumes it.
    static func datagramBudget(forTransportMax max: Int) -> Int? {
        let b = min(max - 32, 1200)
        return b >= 1024 ? b : nil
    }

    public func encodeTick(
        frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        dirtyRects: [DirtyRect]?,
        captureTimestampUS: UInt64,
        nowUS: UInt64
    ) {
        // Encode duty (Auto's headroom bound): this tick's real encode time
        // over the capture interval since the previous tick (`nowUS` — real
        // in the app, trace time in a replay).
        let encodeStartUS = encodeTimer?()
        let encodeIntervalUS = lastEncodeNowUS == 0 ? 0 : Self.elapsedUS(nowUS, since: lastEncodeNowUS)
        lastEncodeNowUS = nowUS
        latestEngineNowUS = max(latestEngineNowUS, nowUS)
        updateRung2Suppression(nowUS: nowUS)
        defer {
            if let encodeStartUS, let encodeTimer {
                governor.noteEncode(durationUS: Self.elapsedUS(encodeTimer(), since: encodeStartUS),
                                    intervalUS: encodeIntervalUS)
            }
        }
        // Re-read every tick: QUIC reports the path's usable datagram size
        // only once the flow is ready — after this engine was built — and a
        // budget above it makes every full datagram fail to send, looping
        // the same tiles through timeout forever.
        if let live = Self.datagramBudget(forTransportMax: transport.maxDatagramSize), live != budget {
            budget = live
        }
        resolveTimeouts(nowUS: nowUS)
        guard state == .running, !mediaRevoked else { return }
        // Paused: viewer invisible — ship nothing at all. Changed pixels
        // still differ from the ACKed map and re-qualify on resume (INV-4's
        // argument); the active region idles un-dissolved.
        if contentPaused {
            stats.ticksPaused += 1
            noteSkippedRects(dirtyRects)
            return
        }
        currentCaptureUS = captureTimestampUS
        // INV-4: newest wins, never queue. Changed pixels still differ from the
        // ACKed map and re-qualify on the next allowed tick.
        //
        // The same holds for the transport's pacer: a batch encoded behind a
        // deep backlog only waits there, and an overflowing pacer queue
        // drops the OLDEST datagrams — the ones about to leave. Measured at
        // cold start (2048² over QUIC) without this wait: the first batch
        // (~14.6k datagrams) plus the second open batch overflow the queue,
        // 1,431 datagrams die on the host, and the adaptive pace reads them
        // as viewer loss and halves itself. Waiting for the backlog to drain
        // sends fresher pixels no later.
        let activePaceRate = syncTransportDatagramPaceRate(nowUS: nowUS)
        let pacerBacklogLimitBytes = max(
            budget * 2,
            Int(UInt64(max(1, activePaceRate)) &* UInt64(Self.pacerBacklogLimitUS) / 1_000_000)
        )
        let pacerBacklogged = transport.pacesDatagrams
            && transport.queuedDatagramBytes > pacerBacklogLimitBytes
        guard openBatchCount < 2 && !pacerBacklogged else {
            stats.batchesDropped += 1
            if pacerBacklogged {
                stats.pacerBacklogSkips += 1
                if governor.queueDelayUS >= SendGovernor.queueHealthyUS
                    || (videoNetworkQueueUS ?? 0) >= VideoRateController.queueLowUS {
                    noteLimited(nowUS: nowUS)
                }
            }
            noteSkippedRects(dirtyRects)
            // Video: the path is exempt from record-pipeline saturation —
            // an active region keeps streaming (its frames don't ride
            // batches). Without hashes there is no churn evidence, so a
            // saturated tick never forms a region.
            if videoNegotiated {
                videoSaturatedTick(frame: frame, bytesPerRow: bytesPerRow,
                                   dirtyRects: dirtyRects, nowUS: nowUS)
            }
            return
        }
        precondition(bytesPerRow >= grid.width * 4, "bytesPerRow too small")
        precondition(frame.count >= (grid.height - 1) * bytesPerRow + grid.width * 4, "frame too small")

        let signpostState = Signposts.host.beginInterval("encode", id: Signposts.host.makeSignpostID())
        defer { Signposts.host.endInterval("encode", signpostState) }

        promoteLossySettles(nowUS: nowUS)
        collectCandidates(dirtyRects: dirtyRects)

        let slot = batches[0].active ? 1 : 0
        batches[slot].tiles.removeAll(keepingCapacity: true)
        packer.reset()
        var qualified = 0
        let maxFragPayload = budget - DatagramHeader.byteSize - 8

        // Hash candidates in place (no copies; §4.5 canonical
        // row order via XXH64.hashRows). Read-only over the frame and disjoint
        // writes per candidate, so wide candidate sets fan out across cores;
        // encodeTick itself stays synchronous on the encode queue (§8.8 —
        // this is data parallelism, not actors/await).
        hashCandidates(frame: frame, bytesPerRow: bytesPerRow)

        // Cold start with video (§4.3 step 3): the first paint
        // IS the video stream — form the full-screen region on the very
        // first tick and let the encoder's sync frame carry the picture. Wire cost is one streaming-sized frame
        // instead of the striped WebP pair (lossy paint + lossless keyframe
        // is ~MBs of reliable-stream data at 5K — tens of seconds on a
        // residential uplink). Every tile stays cold (ackedHash = 0), so the
        // usual dissolve → pendingRepaint → governed tile path performs the
        // lossless settle behind the already-presented picture.
        //
        // In Prefer Sharpness on an eligible low-RTT LAN, try lossy VP8 first
        // paint + striped VP8L keyframe directly (~200 ms to exact, 0 % video
        // from frame 0), falling back to cold-start video if the frame is too
        // incompressible for the keyframe budget.
        var attemptedColdStartKeyframe = false
        if !firstBatchSent && videoNegotiated && !regionActive && !isVideoSuppressedByRung2 {
            let preferCrispKeyframe = policyPreferSharpness && coldStartKeyframes && !kfActive
                && crispLANMotionGating && crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS))
            var formNowUS = nowUS
            if preferCrispKeyframe {
                attemptedColdStartKeyframe = true
                sendLossyFirstPaint(c0: 0, r0: 0, c1: grid.cols - 1, r1: grid.rows - 1,
                                    frame: frame, bytesPerRow: bytesPerRow)
                if sendKeyframe(c0: 0, r0: 0, c1: grid.cols - 1, r1: grid.rows - 1,
                                frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS) {
                    firstBatchSent = true
                    stats.lastTickQualifiedTiles = 0
                    return
                }
                stats.keyframeFallbacks += 1
                let coldNowUS = sendStampUS(nowUS)
                formNowUS = coldNowUS
                lastEncodeNowUS = max(lastEncodeNowUS, coldNowUS)
                latestEngineNowUS = max(latestEngineNowUS, coldNowUS)
            }
            formRegion(frame: frame, bytesPerRow: bytesPerRow, nowUS: formNowUS, coldStart: true)
            if regionActive {
                firstBatchSent = true
                stats.videoColdStarts += 1
                stats.lastTickQualifiedTiles = 0
                return
            }
            // Encoder refused to start — fall through to the keyframe path.
        }

        // Cold start without video (§4.3 step 3, §4.7) — a video-less
        // session, or the encoder refused to start: the entire first frame as one striped
        // VP8L keyframe on the reliable stream — 2–3× smaller than the tile
        // flood and immune to datagram loss. Falls through to the normal
        // path when the frame is too incompressible to fit the budget.
        // A lossy q90 first paint goes out ahead of it on the same
        // ordered stream — a full picture in a blink, transient by
        // construction (see KeyframeCodec.webpLossyStriped).
        if !firstBatchSent && coldStartKeyframes && !kfActive && !attemptedColdStartKeyframe {
            sendLossyFirstPaint(c0: 0, r0: 0, c1: grid.cols - 1, r1: grid.rows - 1,
                                frame: frame, bytesPerRow: bytesPerRow)
            if sendKeyframe(c0: 0, r0: 0, c1: grid.cols - 1, r1: grid.rows - 1,
                            frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS) {
                firstBatchSent = true
                stats.lastTickQualifiedTiles = 0
                return
            }
            stats.keyframeFallbacks += 1
        }

        // Scroll detection (§4.3 step 4, §4.8): if the tick is heavy, try to
        // explain it as a shift of ACKed content (vertical, horizontal or a
        // 2-D drag); on success the SCROLL op ships via control, the
        // shadow/acked maps shift, and qualification sees most tiles already
        // satisfied.
        let scrollsBefore = stats.scrollsSent
        maybeEmitScroll(frame: frame, bytesPerRow: bytesPerRow)
        let scrolledThisTick = stats.scrollsSent > scrollsBefore

        var formedThisTick = false
        var attemptedFormThisTick = false
        var crispEvaluatedThisTick = false
        if videoNegotiated {
            videoTickCounter += 1
        }

        // Lossy-first churn tracking (#121): run AFTER scroll detection. If a
        // SCROLL was emitted this tick, keep the exposed residual strip lossless
        // (`ackedHash` stays exact so the next scroll frame can shift it via
        // 16-byte SCROLL instead of falling out of scroll detection). Also gate
        // on `lossyChurnMinTiles` (32, matching `pinnedFormMinTiles`) so typing,
        // streamed terminal output, and small spinners stay 100 % lossless.
        let churningCount = lossyTileModeActive
            ? updateTileChurn(nowUS: nowUS, scrolled: scrolledThisTick) : 0
        let lossyMode = lossyTileModeActive && !scrolledThisTick
            && churningCount >= Self.lossyChurnMinTiles

        // The batch seq is claimed AFTER any scroll emission: the scroll
        // consumes a seq of its own, and the residual batch must be strictly
        // newer or the viewer's LWW gate (tileSeq = scrollSeq) blocks every
        // same-tick residual (a same-seq collision diverges the real-trace
        // golden).
        let frameSeq = nextFrameSeq

        // Qualify (§4.3 step 5; serial, cheap): send iff changed vs ACKed AND
        // not identical to what is already in flight (skip-if-identical-in-
        // flight covers the ACK round trip).
        //
        // Send governor (§4.9): qualification is where the global send-rate cap
        // lives. A deferred tile is NOT queued — it simply fails to qualify
        // this tick and re-qualifies next tick against the CURRENT frame, so
        // pacing degrades temporal resolution under overload, never
        // freshness (the INV-4 property, applied per tile). Deferrals still
        // count as pending work (lastTickQualifiedTiles) so settle knows the
        // canvas hasn't converged.
        governor.adapt(nowUS: nowUS,
                       ceiling: transport.pacesDatagrams ? pace.rate : SendGovernor.maxAutoRate,
                       concurrentBytesPerSecond: concurrentVideoBytesPerSecond(nowUS: nowUS))
        if crispLANMotionGating,
           isLowRTTLANPath,
           !regionActive,
           videoRecoveryRung == 0,
           !isVideoRecentlyLinkPressured(nowUS: nowUS) {
            let longCap = linkEstimate.capacityBytesPerSecond(nowUS: nowUS)
            let knownCap = longCap == 0 ? 0 : max(longCap, linkEstimate.deliveredBytesPerSecond(nowUS: nowUS))
            if knownCap == 0 || knownCap >= CrispMotionGate.minLinkBytesPerSecond {
                governor.rearmUncongestedLANSlowStartIfNeeded(
                    minCrispBytesPerSecond: CrispMotionGate.minLinkBytesPerSecond,
                    nowUS: nowUS
                )
            }
        }
        governor.refill(nowUS: nowUS, limit: rateLimit)
        stats.governorRate = governor.rate(rateLimit)
        stats.governorQueueCuts = governor.queueCuts
        stats.governorSevereCuts = governor.severeCuts
        stats.governorLossCuts = governor.lossCuts
        stats.governorQueueHolds = governor.queueHolds
        stats.governorQueueUS = governor.queueDelayUS
        stats.encodeDutyPercent = Int((governor.encodeDuty ?? 0) * 100)

        // Pre-pack video formation, Point 1 (before Step 5 qualification & Step 6 VP8L):
        // when `CrispMotionGate` is disabled or ineligible (`> 15 ms` WAN, `< 50 Mbps`
        // out-of-slow-start link, `Prefer Smooth Motion`, standing queue/loss), form the
        // region immediately so zero covered tiles are qualified, encoded, or sent.
        if videoNegotiated,
           !regionActive,
           canReformVideo(nowUS: nowUS),
           (!crispLANMotionGating || !crispGate.isEligible(crispLinkSnapshot(nowUS: nowUS))),
           preStep5ChurnReady() {
            if crispLANMotionGating {
                crispGate.reset()
            }
            attemptedFormThisTick = true
            formRegion(frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS, coldStart: false)
            if regionActive {
                formedThisTick = true
                var keep = 0
                for i in 0..<worklistFresh {
                    let idx = Int(worklist[i])
                    guard !videoHolds(idx) else { continue }
                    if keep != i {
                        worklist[keep] = worklist[i]
                        hashResults[keep] = hashResults[i]
                    }
                    keep += 1
                }
                if keep < worklist.count {
                    worklist.removeSubrange(keep..<worklist.count)
                }
                worklistFresh = keep
            }
        }

        var governorBudget = governor.tokens
        var governorDeferred = 0
        var freshDeferred = 0
        let estimate = governor.admissionEstimate
        qualTiles.removeAll(keepingCapacity: true)
        qualHashes.removeAll(keepingCapacity: true)
        // Fresh before owed: admitted in the same rotation as what the user
        // just typed, a dissolve's repaint — hundreds of owed tiles — would
        // queue a keystroke behind up to 1.8 s of catch-up on a 150 ms
        // tether (BENCHMARKS 'Fresh-before-owed admission; video cap on an
        // unmeasured queue'). Pass 0 admits this tick's dirty rects; pass 1
        // pulls owed tiles from `ledger` lazily, bounded to the remaining
        // budget (`min(governorBudget, owedCap)`), so a 2,200–3,600 tile
        // post-dissolve backlog on a thin link hashes only the handful of
        // tiles admitted this tick instead of the entire screen every 16–33 ms.
        var exhaustedAt = -1
        let owedCap = max(estimate, governor.rate(rateLimit) * Self.owedBurstUS / 1_000_000)
        var owedSpent = 0
        let multiTierSettle = !regionActive && firstBatchSent && ledger.hasMultiTierRepaints

        if multiTierSettle {
            defer {
                for t in prehashedTiles { prehashedSlot[Int(t)] = -1 }
                prehashedTiles.removeAll(keepingCapacity: true)
            }

            // Pass 0 (two-tier perceptual settle): admit genuinely fresh changes immediately
            // ahead of owed repaints; stash unchanged qualifying repaint candidates in
            // `prehashedSlot` so Pass 1 drains them strictly in 5-bucket perceptual order
            // (`4 -> 3 -> 2` Tier 1 ahead of `1 -> 0` Tier 2) with zero re-hashing.
            if worklistFresh > 0 {
                var start = 0
                if governor.rotor > 0 {
                    while start < worklistFresh && Int(worklist[start]) < governor.rotor { start += 1 }
                    if start == worklistFresh { start = 0 }
                }
                for n in 0..<worklistFresh {
                    let i = (start + n) % worklistFresh
                    let idx = Int(worklist[i])
                    let h = hashResults[i]
                    let isRepaint = ledger.isPendingRepaint(idx)
                    if isRepaint && h == lastObservedHash[idx] {
                        if ledger.qualifies(idx, hash: h, allowLossy: false) {
                            prehashedSlot[idx] = Int32(i)
                            prehashedTiles.append(Int32(idx))
                        } else {
                            ledger.clearOwed(idx)
                        }
                        continue
                    }
                    if isRepaint {
                        // Host pixels changed after dissolve: the Viewer's frozen overlay on this
                        // tile is now stale, so promote it to top priority even if deferred below.
                        ledger.promoteRepaintToDefault(idx)
                        tickSettleVolunteers += 1
                    }
                    let allowLossy = lossyMode
                        && tileChurnCount[idx] >= Self.lossyChurnMinRepeats
                        && Self.elapsedUS(nowUS, since: tileChangedUS[idx]) < lossySettleStillUS
                    if ledger.qualifies(idx, hash: h, allowLossy: allowLossy) {
                        guard governorBudget > 0 else {
                            governorDeferred += 1
                            freshDeferred += 1
                            if exhaustedAt < 0 { exhaustedAt = idx }
                            deferQualifiedTile(idx)
                            continue
                        }
                        governorBudget -= estimate
                        ledger.clearOwed(idx)
                        lossyTryFlags[qualTiles.count] = allowLossy ? 1 : 0
                        qualTiles.append(worklist[i])
                        qualHashes.append(h)
                    } else if !allowLossy || h == ledger[idx].ackedHash {
                        ledger.clearOwed(idx)
                    }
                }
            }

            let capUnchangedRepaints = !governor.isFastLinkStart && !governor.slowStart
            let repaintCap = capUnchangedRepaints ? owedCap : Int.max

            var owedRotor = exhaustedAt >= 0 ? exhaustedAt : governor.rotor

            // Pass 1a: warm deferred `carry` tiles ahead of cold `pendingRepaint` buckets.
            while ledger.carryCount > 0 {
                let owedBudget = min(governorBudget, repaintCap - owedSpent)
                guard owedBudget > 0 else { break }
                let need = (owedBudget + estimate - 1) / estimate
                let batchStart = worklist.count
                var popped = 0
                if let cursor = cursorTile {
                    let fovea = ledger.popCarryAround(
                        col: cursor.col,
                        row: cursor.row,
                        cols: grid.cols,
                        rows: grid.rows,
                        radius: Self.cursorFoveaTileRadius,
                        limit: need,
                        skip: { candidateMark[$0] == candidateEpoch },
                        drop: { videoHolds($0) },
                        into: { idx in
                            candidateMark[idx] = candidateEpoch
                            worklist.append(Int32(idx))
                        }
                    )
                    popped += fovea.popped
                    tickSettleVolunteers += fovea.settlePopped
                }
                if popped < need && ledger.carryCount > 0 {
                    let rest = ledger.popCarry(
                        limit: need - popped,
                        from: owedRotor,
                        skip: { candidateMark[$0] == candidateEpoch },
                        drop: { videoHolds($0) },
                        into: { idx in
                            candidateMark[idx] = candidateEpoch
                            worklist.append(Int32(idx))
                        }
                    )
                    popped += rest.popped
                    tickSettleVolunteers += rest.settlePopped
                    owedRotor = rest.nextRotor
                }
                guard popped > 0 else { break }
                hashCandidates(frame: frame, bytesPerRow: bytesPerRow, from: batchStart)
                for i in batchStart..<worklist.count {
                    let idx = Int(worklist[i])
                    let h = hashResults[i]
                    if ledger.qualifies(idx, hash: h, allowLossy: false) {
                        guard governorBudget > 0, owedSpent < repaintCap else {
                            governorDeferred += 1
                            if exhaustedAt < 0 { exhaustedAt = idx }
                            deferQualifiedTile(idx)
                            continue
                        }
                        governorBudget -= estimate
                        owedSpent += estimate
                        lossyTryFlags[qualTiles.count] = 0
                        qualTiles.append(worklist[i])
                        qualHashes.append(h)
                    }
                }
            }

            // Pass 1b: perceptual `pendingRepaint` buckets 4 -> 3 -> 2 (Tier 1) -> 1 -> 0 (Tier 2).
            // Bucket 0 (`score == 0`, already exact on the `GSC4` overlay) consists predominantly
            // of solid/palette/IBC UI chrome (`CACHE REF` or compact `VP8L`/`LZ4`); halving its
            // per-tile admission estimate (`max(512, estimate / 2)`) keeps Tier 1's dense-tile
            // `tileEstimate` EWMA from dribbling compact chrome out slowly without overshooting
            // cold-cache `STORE_APPLY` batches, while `governor.settle(batchBytes:)` still charges
            // exact packed bytes to `tokens`.
            var p = Int(TileLedger.priorityDefault)
            while p >= 0 {
                let bucket = UInt8(p)
                p -= 1
                let bucketEst = bucket == TileLedger.priorityOverlayExact
                    ? max(512, estimate / 2)
                    : estimate
                while ledger.repaintBucketCount(bucket) > 0 {
                    let owedBudget = min(governorBudget, repaintCap - owedSpent)
                    guard owedBudget > 0 else { break }
                    let need = (owedBudget + bucketEst - 1) / bucketEst
                    let batchStart = worklist.count
                    var popped = 0
                    if let cursor = cursorTile {
                        popped += ledger.popRepaintAround(
                            bucket: bucket,
                            col: cursor.col,
                            row: cursor.row,
                            cols: grid.cols,
                            rows: grid.rows,
                            radius: Self.cursorFoveaTileRadius,
                            limit: need,
                            skip: { candidateMark[$0] == candidateEpoch && prehashedSlot[$0] < 0 },
                            drop: { videoHolds($0) },
                            into: { idx in
                                let pre = prehashedSlot[idx]
                                if pre >= 0 {
                                    prehashedSlot[idx] = -1
                                    let h = hashResults[Int(pre)]
                                    governorBudget -= bucketEst
                                    owedSpent += bucketEst
                                    lossyTryFlags[qualTiles.count] = 0
                                    qualTiles.append(Int32(idx))
                                    qualHashes.append(h)
                                } else {
                                    candidateMark[idx] = candidateEpoch
                                    worklist.append(Int32(idx))
                                }
                            }
                        )
                    }
                    if popped < need && ledger.repaintBucketCount(bucket) > 0 {
                        let rest = ledger.popRepaint(
                            bucket: bucket,
                            limit: need - popped,
                            from: owedRotor,
                            skip: { candidateMark[$0] == candidateEpoch && prehashedSlot[$0] < 0 },
                            drop: { videoHolds($0) },
                            into: { idx in
                                let pre = prehashedSlot[idx]
                                if pre >= 0 {
                                    prehashedSlot[idx] = -1
                                    let h = hashResults[Int(pre)]
                                    governorBudget -= bucketEst
                                    owedSpent += bucketEst
                                    lossyTryFlags[qualTiles.count] = 0
                                    qualTiles.append(Int32(idx))
                                    qualHashes.append(h)
                                } else {
                                    candidateMark[idx] = candidateEpoch
                                    worklist.append(Int32(idx))
                                }
                            }
                        )
                        popped += rest.popped
                        owedRotor = rest.nextRotor
                    }
                    tickSettleVolunteers += popped
                    guard popped > 0 else { break }
                    if worklist.count > batchStart {
                        hashCandidates(frame: frame, bytesPerRow: bytesPerRow, from: batchStart)
                        for i in batchStart..<worklist.count {
                            let idx = Int(worklist[i])
                            let h = hashResults[i]
                            if ledger.qualifies(idx, hash: h, allowLossy: false) {
                                guard governorBudget > 0, owedSpent < repaintCap else {
                                    governorDeferred += 1
                                    if exhaustedAt < 0 { exhaustedAt = idx }
                                    deferQualifiedTile(idx)
                                    continue
                                }
                                governorBudget -= bucketEst
                                owedSpent += bucketEst
                                lossyTryFlags[qualTiles.count] = 0
                                qualTiles.append(worklist[i])
                                qualHashes.append(h)
                            }
                        }
                    }
                }
            }

            if ledger.hasOwed {
                let (remaining, firstRemaining) = ledger.countRemainingOwed(
                    from: owedRotor,
                    skip: { candidateMark[$0] == candidateEpoch && prehashedSlot[$0] < 0 },
                    drop: { videoHolds($0) }
                )
                if remaining > 0 {
                    governorDeferred += remaining
                    if exhaustedAt < 0 { exhaustedAt = firstRemaining }
                }
            }
        } else {
            // Pass 0: fresh dirty-rect (or full-scan) tiles in `worklist[0..<worklistFresh]`.
            if worklistFresh > 0 {
                var start = 0
                if governor.rotor > 0 {
                    while start < worklistFresh && Int(worklist[start]) < governor.rotor { start += 1 }
                    if start == worklistFresh { start = 0 }
                }
                for n in 0..<worklistFresh {
                    let i = (start + n) % worklistFresh
                    let idx = Int(worklist[i])
                    let h = hashResults[i]
                    let isRepaint = ledger.isPendingRepaint(idx)
                    if isRepaint { tickSettleVolunteers += 1 }
                    let unchangedRepaint = isRepaint && !governor.isFastLinkStart && !governor.slowStart
                        && firstBatchSent && h == lastObservedHash[idx]
                    let allowLossy = lossyMode
                        && tileChurnCount[idx] >= Self.lossyChurnMinRepeats
                        && Self.elapsedUS(nowUS, since: tileChangedUS[idx]) < lossySettleStillUS
                    if ledger.qualifies(idx, hash: h, allowLossy: allowLossy) {
                        guard governorBudget > 0 && (!unchangedRepaint || owedSpent < owedCap) else {
                            governorDeferred += 1
                            if !unchangedRepaint { freshDeferred += 1 }
                            if exhaustedAt < 0 { exhaustedAt = idx }
                            // A deferred tile is owed a send that dirty rects may
                            // never volunteer again: capture only reports tiles whose
                            // pixels CHANGE, and "qualified" means "differs from the
                            // ACKed copy", not "still changing" — a tile that changed
                            // once and lost the budget would otherwise sit stale for
                            // as long as captures stay busy elsewhere. COLD tiles
                            // (cold start, dissolve repaint, timeout, NACK) re-arm
                            // pendingRepaint — they are settle work. WARM tiles ride
                            // the separate carry mask, which re-volunteers them
                            // without counting as settle volunteers.
                            deferQualifiedTile(idx)
                            continue
                        }
                        governorBudget -= estimate
                        if unchangedRepaint { owedSpent += estimate }
                        ledger.clearOwed(idx)
                        lossyTryFlags[qualTiles.count] = allowLossy ? 1 : 0
                        qualTiles.append(worklist[i])
                        qualHashes.append(h)
                    } else if !allowLossy || h == ledger[idx].ackedHash {
                        ledger.clearOwed(idx)
                    }
                }
            }

            // Pass 1: owed tiles (carry, then pendingRepaint), popped and hashed
            // in bounded batches matching the remaining budget. If any popped tile
            // reverted to its ACKed copy (doesn't qualify), it drops out and the
            // loop pulls another small batch until budget or owed queues empty.
            var owedRotor = exhaustedAt >= 0 ? exhaustedAt : governor.rotor
            while ledger.hasOwed {
                let owedBudget = min(governorBudget, owedCap - owedSpent)
                guard owedBudget > 0 else { break }
                let need = (owedBudget + estimate - 1) / estimate
                let batchStart = worklist.count
                var popped = 0
                var settlePopped = 0
                if let cursor = cursorTile {
                    let fovea = ledger.popOwedAround(
                        col: cursor.col,
                        row: cursor.row,
                        cols: grid.cols,
                        rows: grid.rows,
                        radius: Self.cursorFoveaTileRadius,
                        limit: need,
                        skip: { candidateMark[$0] == candidateEpoch },
                        drop: { videoHolds($0) },
                        into: { idx in
                            candidateMark[idx] = candidateEpoch
                            worklist.append(Int32(idx))
                        }
                    )
                    popped += fovea.popped
                    settlePopped += fovea.settlePopped
                }
                if popped < need && ledger.hasOwed {
                    let rest = ledger.popOwed(
                        limit: need - popped,
                        from: owedRotor,
                        skip: { candidateMark[$0] == candidateEpoch },
                        drop: { videoHolds($0) },
                        into: { idx in
                            candidateMark[idx] = candidateEpoch
                            worklist.append(Int32(idx))
                        }
                    )
                    popped += rest.popped
                    settlePopped += rest.settlePopped
                    owedRotor = rest.nextRotor
                }
                tickSettleVolunteers += settlePopped
                guard popped > 0 else { break }
                hashCandidates(frame: frame, bytesPerRow: bytesPerRow, from: batchStart)
                for i in batchStart..<worklist.count {
                    let idx = Int(worklist[i])
                    let h = hashResults[i]
                    if ledger.qualifies(idx, hash: h, allowLossy: false) {
                        guard governorBudget > 0, owedSpent < owedCap else {
                            governorDeferred += 1
                            if exhaustedAt < 0 { exhaustedAt = idx }
                            deferQualifiedTile(idx)
                            continue
                        }
                        governorBudget -= estimate
                        owedSpent += estimate
                        lossyTryFlags[qualTiles.count] = 0
                        qualTiles.append(worklist[i])
                        qualHashes.append(h)
                    }
                }
            }
            if ledger.hasOwed {
                let (remaining, firstRemaining) = ledger.countRemainingOwed(
                    from: owedRotor,
                    skip: { candidateMark[$0] == candidateEpoch },
                    drop: { videoHolds($0) }
                )
                if remaining > 0 {
                    governorDeferred += remaining
                    if exhaustedAt < 0 { exhaustedAt = firstRemaining }
                }
            }
        }
        governor.rotor = exhaustedAt >= 0 ? exhaustedAt : 0

        // Pre-pack video formation, Point 2 (between Step 5 qualification & Step 6 VP8L):
        // when `CrispMotionGate` triggers `.backpressure` from governor deferrals or recent
        // INV-4 capture drops, form before per-tile VP8L encoding runs.
        if videoNegotiated,
           !formedThisTick,
           !attemptedFormThisTick,
           !regionActive,
           crispLANMotionGating,
           (qualTiles.count + governorDeferred) >= Self.pinnedFormMinTiles,
           canReformVideo(nowUS: nowUS),
           churningCandidateCount(atLeast: Self.pinnedFormMinTiles) {
            let linkSnap = crispLinkSnapshot(nowUS: nowUS)
            if crispGate.wouldFormOnBackpressure(link: linkSnap, nowUS: nowUS, deferredTiles: freshDeferred) {
                let decision = crispGate.evaluate(
                    link: linkSnap,
                    tick: CrispMotionGate.TickMetrics(
                        nowUS: nowUS,
                        packedBytes: 0,
                        heavyTiles: 0,
                        deferredTiles: freshDeferred,
                        encodeDurationUS: 0,
                        droppedBatchesSinceLastCheck: 0
                    )
                )
                crispEvaluatedThisTick = true
                if case let .formVideo(reason) = decision {
                    attemptedFormThisTick = true
                    formRegion(frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS, coldStart: false)
                    if regionActive {
                        formedThisTick = true
                        recordCrispFormation(reason)
                        var keep = 0
                        for q in 0..<qualTiles.count {
                            let idx = Int(qualTiles[q])
                            guard !inRegion[idx] else { continue }
                            if keep != q {
                                qualTiles[keep] = qualTiles[q]
                                qualHashes[keep] = qualHashes[q]
                                lossyTryFlags[keep] = lossyTryFlags[q]
                            }
                            keep += 1
                        }
                        if keep < qualTiles.count {
                            qualTiles.removeSubrange(keep..<qualTiles.count)
                            qualHashes.removeSubrange(keep..<qualHashes.count)
                        }
                        let rem = ledger.hasOwed
                            ? ledger.countRemainingOwed(from: 0, skip: { _ in false }, drop: { videoHolds($0) })
                            : (0, -1)
                        governorDeferred = rem.0
                        governor.rotor = rem.0 > 0 && rem.1 >= 0 ? rem.1 : 0
                    }
                }
            }
        }

        if governorDeferred > 0 {
            governor.noteDeferred()
            // Only mark the host link-limited when the governor is pacing for
            // the network — not when CPU/encode duty or an explicit user
            // bandwidth cap held tiles back (otherwise LinkEstimate reads our
            // CPU-limited send rate as the link's capacity).
            let userCapped: Bool
            if case let .capped(cap) = rateLimit { userCapped = cap < governor.autoRate } else { userCapped = false }
            let selfShapedCleanPath = (governor.isRecoveringFromLossOrClamp || governor.isPostDissolveSelfCapped)
                && transport.queuedDatagramBytes == 0
                && transport.videoBacklogBytes == 0
                && governor.queueDelayUS < SendGovernor.queueHealthyUS
            if !governor.isEncodeBound && !userCapped && !selfShapedCleanPath {
                noteLimited(nowUS: nowUS)
            }
        }
        stats.governorDeferredTiles += governorDeferred
        var qualCount = qualTiles.count

        // Per-tile codec choice (§4.3 step 6): parallel per-tile payload
        // encode. Each qualifying tile is extracted into its retention slot
        // (which doubles as the RAW payload and the shadow-promotion source)
        // and compressed best-of:
        // RAW/LZ4 always; LZBITMAP when the tile is not already probing VP8L;
        // WEBPL (VP8L) when the tick fits the VP8L limit.
        // On Apple silicon with `metalVP8L` active (and no explicit CPU effort
        // override), active bursts widen to `webpTileLimitSettleCap` (4096)
        // alongside settle drains — Metal handles large bursts (`>= 768` full
        // tiles) in 12–15 ms while CPU `tryDelta` sub-rects stay bounded by
        // `deltaWebpPixelBudgetPerWorker`. On CPU-only / Intel hosts, active
        // ticks stay capped at `webpTileLimit` (320) while settle drains widen
        // to 4096 so post-dissolve repaints still compress with VP8L.
        let settleDrain = !regionActive && tickSettleVolunteers > 0
        let metalActiveBurst: Bool
        #if os(macOS)
        let minMetalTiles = effectiveMetalWebpMinTiles
        metalActiveBurst = metalVP8L != nil && vp8lEffort == nil && grid.count >= minMetalTiles
        #else
        metalActiveBurst = false
        #endif
        let webpLimit = (settleDrain || metalActiveBurst) ? Self.webpTileLimitSettleCap : Self.webpTileLimit
        // 8-bit uses `Opcode.webpl` (0x0A); 10-bit/HDR uses 8+2 bit-split `Opcode.webpl10` (0x0D)
        // negotiated with `WireCaps.color10Bit` (unless disabled via `webpl10Enabled` for A/B).
        let useWebPL = !colorMode.is10Bit || webpl10Negotiated
        let tryWebP = useWebPL && qualCount > 0 && qualCount <= webpLimit
        if qualCount > 0 {
            // Routing memory gate: even inside the global time budget, tiles
            // whose recent VP8L probes lost sit out until their backoff
            // countdown re-probes them. Countdown ticks only when the global
            // gate is open (a heavy tick probes nobody and teaches nothing).
            #if os(macOS)
            var webpCandidateCount = 0
            #endif
            for q in 0..<qualCount {
                let idx = Int(qualTiles[q])
                if lossyTryFlags[q] != 0 {
                    deltaBases[q] = 0
                    webpTryFlags[q] = 0
                    continue
                }
                deltaBases[q] = deltaRecords && ledger[idx].inflightSeq == 0
                    ? ledger[idx].ackedHash : 0
                if tryWebP {
                    if webpSkips[idx] > 0 {
                        webpSkips[idx] -= 1
                        webpTryFlags[q] = 0
                        stats.webpProbesSkipped += 1
                    } else {
                        webpTryFlags[q] = 1
                        #if os(macOS)
                        webpCandidateCount += 1
                        #endif
                        stats.webpProbes += 1
                    }
                } else {
                    webpTryFlags[q] = 0
                }
            }

            // On Apple Silicon, offload large batches (`>= metalWebpMinTiles`) of full 64×64
            // VP8L tiles asynchronously to the Metal GPU so GPU VP8L overlaps with CPU
            // `extract + LZ4 + LZBITMAP + DELTA` (and 6-bit LSB extraction in 10-bit/HDR mode).
            // Partial edge tiles stay on CPU `RustWebPEncoder`.
            #if os(macOS)
            var metalPending: MetalVP8LTileEncoder.PendingBatch?
            if let metal = metalVP8L, vp8lEffort == nil, webpCandidateCount >= minMetalTiles {
                metalTileXY.removeAll(keepingCapacity: true)
                metalTileSlots.removeAll(keepingCapacity: true)
                for q in 0..<qualCount where webpTryFlags[q] == 1 {
                    let (x, y, tw, th) = grid.rect(of: Int(qualTiles[q]))
                    if tw == TileGrid.tileSize && th == TileGrid.tileSize {
                        metalTileXY.append((x: x, y: y))
                        metalTileSlots.append(Int32(q))
                    }
                }
                if metalTileXY.count >= minMetalTiles {
                    let pixelFmt: MetalVP8LTileEncoder.PixelInputFormat = colorMode.is10Bit ? .rgb10a2 : .bgra8
                    metalPending = metalTileXY.withUnsafeBufferPointer { xyBuf in
                        metal.beginBatchStrided(frame: frame, bytesPerRow: bytesPerRow,
                                                tileXY: xyBuf, pixelFormat: pixelFmt)
                    }
                    if metalPending != nil {
                        stats.metalWebpBatches += 1
                        stats.metalWebpTiles += metalTileSlots.count
                        for slotIdx in metalTileSlots {
                            webpTryFlags[Int(slotIdx)] = 2 // handled by Metal GPU batch
                        }
                    }
                }
            }
            #endif

            let runPayloadEncode: (UnsafeMutableRawPointer?, UnsafeMutableBufferPointer<MetalLsbMeta>?) -> Void = {
                metalLsbOutBase, metalLsbMetaBuf in
                self.qualTiles.withUnsafeBufferPointer { tilesBuf in
                    self.encodeMeta.withUnsafeMutableBufferPointer { metaBuf in
                        self.webpTryFlags.withUnsafeBufferPointer { flagsBuf in
                            self.lossyTryFlags.withUnsafeBufferPointer { lossyBuf in
                                for worker in self.encodeWorkers {
                                    worker.webpSubPixelBudget = Self.deltaWebpPixelBudgetPerWorker
                                }
                                self.deltaBases.withUnsafeBufferPointer { basesBuf in
                                    let job = PayloadEncodeJob(
                                        frame: frame, bytesPerRow: bytesPerRow, grid: self.grid,
                                        tiles: tilesBuf,
                                        retentionBase: self.retention[slot].baseAddress!,
                                        outBase: self.encodeOut.baseAddress!,
                                        meta: metaBuf,
                                        count: qualCount, workers: self.encodeWorkers, webpTry: flagsBuf,
                                        lossyTry: lossyBuf,
                                        deltaBases: basesBuf,
                                        shadow: UnsafeRawBufferPointer(self.shadow), canvasWidth: self.grid.width,
                                        vp8lEffort: self.tileEffort(qualifiedTiles: qualCount),
                                        lossyQuality: self.lossyTileQuality,
                                        allowVP8L: !self.colorMode.is10Bit,
                                        allowWebPL10: self.webpl10Negotiated,
                                        metalLsbOut: metalLsbOutBase,
                                        metalLsbMeta: metalLsbMetaBuf)
                                    if qualCount >= 8 {
                                        DispatchQueue.concurrentPerform(iterations: self.encodeWorkers.count) { job.run($0) }
                                    } else {
                                        job.runSerially()
                                    }
                                }
                            }
                        }
                    }
                }
            }
            #if os(macOS)
            if webpl10Negotiated, metalPending != nil, let lsbOut = metalLsbOut {
                metalLsbMeta.withUnsafeMutableBufferPointer { lsbMetaBuf in
                    runPayloadEncode(lsbOut.baseAddress!, lsbMetaBuf)
                }
            } else {
                runPayloadEncode(nil, nil)
            }
            #else
            runPayloadEncode(nil, nil)
            #endif

            #if os(macOS)
            if let pending = metalPending, let metal = metalVP8L {
                if let batch = metal.finish(pending) {
                    let outBase = encodeOut.baseAddress!
                    if webpl10Negotiated, let lsbOutBase = metalLsbOut?.baseAddress {
                        for bi in 0..<metalTileSlots.count {
                            let q = Int(metalTileSlots[bi])
                            let cheapLen = Int(encodeMeta[q].cheapLength)
                            let curBestLen = Int(encodeMeta[q].length)
                            if let msbPayload = batch.payload(at: bi) {
                                let lm = metalLsbMeta[q]
                                let lsb = WebPL10Codec.CompressedLSB(
                                    mode: lm.mode,
                                    ptr: lm.length > 0 && lm.mode != WebPL10LSBMode.const
                                        ? UnsafeRawPointer(lsbOutBase.advanced(by: q * WebPL10Codec.fullTileLsbBytes))
                                        : nil,
                                    length: Int(lm.length),
                                    constByte: lm.constByte
                                )
                                let totalLen = WebPL10Payload.headerBytes(msbLen: msbPayload.count)
                                    + msbPayload.count + lsb.length
                                if totalLen < cheapLen {
                                    encodeMeta[q].webpOutcome =
                                        (totalLen + max(cheapLen >> 4, 32) <= cheapLen) ? 1 : 2
                                } else {
                                    encodeMeta[q].webpOutcome = 2
                                }
                                if totalLen < curBestLen && totalLen < Self.tileBytes {
                                    let dst = UnsafeMutableRawBufferPointer(
                                        start: outBase.advanced(by: q * Self.tileBytes),
                                        count: Self.tileBytes
                                    )
                                    let written = WebPL10Codec.assemble(
                                        msb: msbPayload, lsb: lsb, into: dst, maxTotal: Self.tileBytes - 1
                                    )
                                    if written > 0 {
                                        encodeMeta[q].opcode = Opcode.webpl10
                                        encodeMeta[q].length = Int32(written)
                                    }
                                }
                            } else {
                                encodeMeta[q].webpOutcome = 2
                            }
                        }
                    } else {
                        for bi in 0..<metalTileSlots.count {
                            let q = Int(metalTileSlots[bi])
                            let cheapLen = Int(encodeMeta[q].cheapLength)
                            let curBestLen = Int(encodeMeta[q].length)
                            if let payload = batch.payload(at: bi) {
                                let webpLen = payload.count
                                if webpLen < cheapLen {
                                    encodeMeta[q].webpOutcome =
                                        (webpLen + max(cheapLen >> 4, 32) <= cheapLen) ? 1 : 2
                                } else {
                                    encodeMeta[q].webpOutcome = 2
                                }
                                if webpLen < curBestLen {
                                    outBase.advanced(by: q * Self.tileBytes)
                                        .copyMemory(from: payload.baseAddress!, byteCount: webpLen)
                                    encodeMeta[q].opcode = Opcode.webpl
                                    encodeMeta[q].length = Int32(webpLen)
                                }
                            } else {
                                encodeMeta[q].webpOutcome = 2
                            }
                        }
                    }
                } else {
                    // Rare GPU command-buffer failure: mark probes unsuccessful (CPU cheap/DELTA already valid!).
                    for bi in 0..<metalTileSlots.count {
                        encodeMeta[Int(metalTileSlots[bi])].webpOutcome = 2
                    }
                }
            }
            #endif

            for q in 0..<qualCount where encodeMeta[q].webpOutcome != 0 {
                let idx = Int(qualTiles[q])
                if encodeMeta[q].webpOutcome == 1 {
                    webpBackoff[idx] = 0
                } else {
                    let next = webpBackoff[idx] == 0
                        ? Self.webpBackoffInitial
                        : min(webpBackoff[idx] &* 2, Self.webpBackoffMax)
                    webpBackoff[idx] = next
                    webpSkips[idx] = next
                }
            }
        }

        // Pre-pack video formation, Point 3 (between Step 6 scratch encode & Step 7 pack):
        // evaluate `CrispMotionGate` byte/tile/encode budgets before `cache.pinRef`/`beginStore`
        // or `ledger.markInflight` mutate state (`INV-1`/`INV-9`).
        if videoNegotiated,
           !formedThisTick,
           !attemptedFormThisTick,
           !crispEvaluatedThisTick,
           !regionActive,
           (qualCount + governorDeferred) >= Self.pinnedFormMinTiles,
           canReformVideo(nowUS: nowUS),
           churningCandidateCount(atLeast: Self.pinnedFormMinTiles) {
            var shouldForm = true
            var formedReason: CrispMotionGate.FormReason?
            if crispLANMotionGating {
                var estBytes = 0
                var estHeavyTiles = 0
                for q in 0..<qualCount {
                    let idx = Int(qualTiles[q])
                    let hash = qualHashes[q]
                    let meta = encodeMeta[q]
                    let (_, _, tw, th) = grid.rect(of: idx)
                    let tight = UnsafeRawBufferPointer(
                        start: retention[slot].baseAddress!.advanced(by: q * Self.tileBytes),
                        count: tw * th * 4
                    )
                    if tw == TileGrid.tileSize && th == TileGrid.tileSize,
                       cache.lookup(hash: hash, tight: tight) != nil {
                        estBytes += 11
                    } else {
                        let storePrefix = (tw == TileGrid.tileSize && th == TileGrid.tileSize
                            && meta.opcode != Opcode.delta && meta.opcode != Opcode.webp) ? 4 : 0
                        estBytes += storePrefix + Int(meta.length)
                        if meta.opcode == Opcode.webpl || meta.opcode == Opcode.webpl10 {
                            estHeavyTiles += 1
                        }
                    }
                }
                let tickEncodeUS: UInt64
                if let encodeStartUS, let encodeTimer {
                    tickEncodeUS = Self.elapsedUS(encodeTimer(), since: encodeStartUS)
                } else {
                    tickEncodeUS = 0
                }
                let decision = crispGate.evaluate(
                    link: crispLinkSnapshot(nowUS: nowUS),
                    tick: CrispMotionGate.TickMetrics(
                        nowUS: nowUS,
                        packedBytes: estBytes,
                        heavyTiles: estHeavyTiles,
                        deferredTiles: freshDeferred,
                        encodeDurationUS: tickEncodeUS,
                        droppedBatchesSinceLastCheck: 0
                    )
                )
                crispEvaluatedThisTick = true
                switch decision {
                case .stayLossless:
                    stats.crispTicksHeldLossless += 1
                    shouldForm = false
                case let .formVideo(reason):
                    shouldForm = true
                    formedReason = reason
                }
            }
            if shouldForm {
                attemptedFormThisTick = true
                formRegion(frame: frame, bytesPerRow: bytesPerRow, nowUS: nowUS, coldStart: false)
                if regionActive {
                    formedThisTick = true
                    if let reason = formedReason {
                        recordCrispFormation(reason)
                    }
                    var keep = 0
                    for q in 0..<qualCount {
                        let idx = Int(qualTiles[q])
                        guard !inRegion[idx] else { continue }
                        if keep != q {
                            qualTiles[keep] = qualTiles[q]
                            qualHashes[keep] = qualHashes[q]
                            encodeMeta[keep] = encodeMeta[q]
                            lossyTryFlags[keep] = lossyTryFlags[q]
                            retention[slot].baseAddress!.advanced(by: keep * Self.tileBytes)
                                .copyMemory(
                                    from: retention[slot].baseAddress!.advanced(by: q * Self.tileBytes),
                                    byteCount: Self.tileBytes
                                )
                            if encodeMeta[keep].opcode != Opcode.raw && encodeMeta[keep].length > 0 {
                                encodeOut.baseAddress!.advanced(by: keep * Self.tileBytes)
                                    .copyMemory(
                                        from: encodeOut.baseAddress!.advanced(by: q * Self.tileBytes),
                                        byteCount: Int(encodeMeta[keep].length)
                                    )
                            }
                        }
                        keep += 1
                    }
                    if keep < qualTiles.count {
                        qualTiles.removeSubrange(keep..<qualTiles.count)
                        qualHashes.removeSubrange(keep..<qualHashes.count)
                    }
                    qualCount = keep
                    let rem = ledger.hasOwed
                        ? ledger.countRemainingOwed(from: 0, skip: { _ in false }, drop: { videoHolds($0) })
                        : (0, -1)
                    governorDeferred = rem.0
                    governor.rotor = rem.0 > 0 && rem.1 >= 0 ? rem.1 : 0
                }
            }
        }

        // Pack (§4.3 step 7): serial fragmentation + packing (arena order matters).
        var capDeferred = 0
        for q in 0..<qualCount {
            // dgram_cnt is a u16 and one tile can span up to 255 datagrams:
            // stop admitting before the count could overflow (a 6K/8K screen
            // of incompressible RAW tiles can pass the governor's estimate and
            // would trip the precondition below). The rest ship next tick.
            if packer.closedCount > maxBatchDatagrams - 256 {
                for rest in q..<qualCount { deferQualifiedTile(Int(qualTiles[rest])) }
                capDeferred = qualCount - q
                stats.batchCapDeferredTiles += capDeferred
                break
            }
            let idx = Int(qualTiles[q])
            let hash = qualHashes[q]
            let meta = encodeMeta[q]
            let (_, _, tw, th) = grid.rect(of: idx)
            let tight = UnsafeRawBufferPointer(
                start: retention[slot].baseAddress!.advanced(by: q * Self.tileBytes),
                count: tw * th * 4)

            // Tile-cache decision (full 64×64 tiles only): a verified hit ships
            // an 11-byte REF; a miss with an allocatable slot wraps the payload
            // in STORE_APPLY so the content seeds the cache.
            //
            // A REF (11 B) beats every encoding, DELTA included — only the
            // STORE is barred for DELTA-coded tiles (a STORE wraps absolute
            // content). Skipping the lookup for DELTA tiles too would make a
            // revert to cached content (blink, window switch-back) always
            // ship the larger DELTA.
            var cacheKind: UInt8 = 0
            var cacheSlot: UInt16 = 0
            if tw == TileGrid.tileSize && th == TileGrid.tileSize {
                if let hit = cache.lookup(hash: hash, tight: tight) {
                    cacheKind = 2
                    cacheSlot = UInt16(hit)
                    cache.pinRef(hit)
                    stats.cacheRefsSent += 1
                } else if meta.opcode != Opcode.delta && meta.opcode != Opcode.webp,
                          let slot = cache.beginStore(hash: hash) {
                    cacheKind = 1
                    cacheSlot = UInt16(slot)
                    stats.cacheStoresSent += 1
                }
            }

            let opcode: UInt8
            let body: UnsafeRawBufferPointer
            var prefixLen = 0
            switch cacheKind {
            case 2: // REF: the whole payload is the prefix
                opcode = Opcode.cache
                prefixLen = CachePayload.writeRef(slot: cacheSlot, contentHash: hash, into: cachePrefix)
                body = UnsafeRawBufferPointer(start: nil, count: 0)
            case 1: // STORE_APPLY prefix ++ the tile's own payload
                opcode = Opcode.cache
                prefixLen = CachePayload.writeStoreApplyPrefix(slot: cacheSlot, innerOpcode: meta.opcode,
                                                               into: cachePrefix)
                body = UnsafeRawBufferPointer(
                    start: meta.opcode == Opcode.raw
                        ? retention[slot].baseAddress!.advanced(by: q * Self.tileBytes)
                        : encodeOut.baseAddress!.advanced(by: q * Self.tileBytes),
                    count: Int(meta.length))
            default:
                opcode = meta.opcode
                if opcode == Opcode.delta { stats.deltasSent += 1 }
                body = UnsafeRawBufferPointer(
                    start: meta.opcode == Opcode.raw
                        ? retention[slot].baseAddress!.advanced(by: q * Self.tileBytes)
                        : encodeOut.baseAddress!.advanced(by: q * Self.tileBytes),
                    count: Int(meta.length))
            }

            let logicalLen = prefixLen + body.count
            let fragCnt = max(1, (logicalLen + maxFragPayload - 1) / maxFragPayload)
            precondition(fragCnt <= 255, "tile payload cannot exceed 255 fragments")
            var firstDgram = Int32(-1)
            var lastDgram = Int32(-1)
            var offset = 0
            for frag in 0..<fragCnt {
                let fragLen = min(maxFragPayload, logicalLen - offset)
                let dgramIdx = packer.append(
                    opcode: opcode, tileIdx: UInt16(idx), fragIdx: UInt8(frag), fragCnt: UInt8(fragCnt),
                    prefix: UnsafeRawBufferPointer(start: cachePrefix.baseAddress, count: prefixLen),
                    body: body, logicalOffset: offset, length: fragLen, budget: budget)
                if firstDgram < 0 { firstDgram = dgramIdx }
                lastDgram = dgramIdx
                offset += fragLen
            }

            let isLossy = cacheKind == 0 && opcode == Opcode.webp
            if isLossy { stats.lossyTilesSent += 1 }
            batches[slot].tiles.append(BatchTile(tileIdx: UInt16(idx), hash: hash,
                                                 firstDgram: firstDgram, lastDgram: lastDgram,
                                                 cacheKind: cacheKind, lossy: isLossy,
                                                 cacheSlot: cacheSlot, remaining: 0))
            // INV-9: one in-flight slot per tile — overwrites any prior send;
            // ACKs for the overwritten send are ignored by the seq guard.
            ledger.markInflight(idx, hash: hash, seq: frameSeq, lossy: isLossy)
            traceTile(idx, "host send seq=\(frameSeq) hash=\(String(hash, radix: 16)) op=\(opcode)\(isLossy ? " lossy" : "")")
            qualified += 1
            stats.tilesSent += 1
        }

        // Video (§4.6): region service (extract/diff/submit) and dissolve.
        // Formation ran pre-pack (Points 1–3) so covered tiles never pack obsolete datagrams.
        if videoNegotiated {
            serviceActiveVideoAfterPack(
                frame: frame,
                bytesPerRow: bytesPerRow,
                dirtyRects: dirtyRects,
                formedThisTick: formedThisTick,
                nowUS: nowUS
            )
        }

        stats.lastTickQualifiedTiles = qualified + governorDeferred + capDeferred
        guard qualified > 0 else { return } // INV-10: idle = zero bytes

        let dgramCnt = packer.finish(frameSeq: frameSeq, captureTimestampUS: captureTimestampUS)
        precondition(dgramCnt >= 1 && dgramCnt <= maxBatchDatagrams)

        for i in 0..<batches[slot].tiles.count {
            batches[slot].tiles[i].remaining =
                batches[slot].tiles[i].lastDgram - batches[slot].tiles[i].firstDgram + 1
        }

        var batchBytes = 0
        outgoingDatagrams.removeAll(keepingCapacity: true)
        for i in 0..<dgramCnt {
            let datagram = packer.datagram(i)
            let size = datagram.count
            outgoingDatagrams.append(Data(datagram))
            stats.datagramsSent += 1
            if i == 0 { noteUpdateSent(nowUS: lastEncodeNowUS) }
            stats.bytesOut += size
            stats.tileBytesOut += size
            batchBytes += size
        }
        let serializationRate = syncTransportDatagramPaceRate(nowUS: nowUS)
        let queuedAhead = transport.queuedDatagramBytes
        transport.sendDatagrams(outgoingDatagrams) // one handoff per batch
        outgoingDatagrams.removeAll(keepingCapacity: true)

        governor.settle(batchBytes: batchBytes, tilesSent: qualified)

        batches[slot].active = true
        batches[slot].frameSeq = frameSeq
        batches[slot].sendTimeUS = sendStampUS(nowUS)
        batches[slot].aheadUS = UInt64(queuedAhead) &* 1_000_000 / UInt64(max(1, serializationRate))
        batches[slot].ownUS = UInt64(batchBytes) &* 1_000_000 / UInt64(max(1, serializationRate))
        batches[slot].serializationUS = batches[slot].aheadUS &+ batches[slot].ownUS
        batches[slot].paceRate = transport.pacesDatagrams ? serializationRate : 0
        batches[slot].byteSize = batchBytes
        batches[slot].dgramCnt = dgramCnt
        batches[slot].confirmed.removeAll(keepingCapacity: true)
        batches[slot].confirmed.append(contentsOf: repeatElement(false, count: dgramCnt))
        batches[slot].confirmedCnt = 0
        batches[slot].dgramFirstTile.removeAll(keepingCapacity: true)
        batches[slot].dgramFirstTile.append(contentsOf: repeatElement(-1, count: dgramCnt))
        for t in stride(from: batches[slot].tiles.count - 1, through: 0, by: -1) {
            let tile = batches[slot].tiles[t]
            for d in Int(tile.firstDgram)...Int(tile.lastDgram) {
                batches[slot].dgramFirstTile[d] = Int32(t) // descending: ends at the lowest
            }
        }
        stats.batchesSent += 1
        firstBatchSent = true
        nextFrameSeq &+= 1
        if nextFrameSeq == 0 { nextFrameSeq = 1 }
    }

    // The tile-path send governor (SendGovernor, §4.9); constants public
    // for tests and telemetry.
    var governor = SendGovernor()

    /// Tests only: start the send governor as if the link were already
    /// known fast (fast-link start: 8.4 MB/s, full 16 MB burst) — for tests of
    /// scroll/encoder logic that assume one tick ships a whole frame.
    public func assumeFastLinkForTests() {
        governor = SendGovernor(fastLinkStart: true)
    }
    /// The tile path's send-rate policy (the host app's Bandwidth setting).
    /// Engine queue.
    public var rateLimit: RateLimit = .auto
    /// VP8L lossless effort (0–9) overrides; nil = the measured policy
    /// below (BENCHMARKS "VP8L effort sweep"). Engine queue.
    public var vp8lEffort: Int32?
    public var keyframeEffort: Int32?
    /// Per-tile VP8L (and DELTA sub-rects): small ticks keep effort 4 —
    /// bytes matter there and CPU is noise (typing: effort 1 costs +5 %
    /// steady bytes for nothing); ticks past `vp8lBurstTiles` drop to 1,
    /// which costs 0.4–1.5 % bytes for 23–40 % less encode CPU on scroll /
    /// drag traces. 3 ≈ 4 and 5–6 buy only CPU.
    static let vp8lSmallTickEffort: Int32 = 4
    static let vp8lBurstEffort: Int32 = 1
    static let vp8lBurstTiles = 32
    /// Keyframes: time to exact ≈ encode + bytes / rate. With `rust/webp`
    /// Pass 2, effort 0 encodes a 5K cold start in ~107–126 ms vs ~192–230 ms
    /// at effort 1 for only +2.7–5.2 % bytes (crossover 1.6–2.2 MB/s, avg
    /// ~1.8 MB/s — below `SendGovernor.initialAutoRate` of 2.0 MB/s so fast /
    /// LAN cold starts use effort 0 while thin/high-RTT links keep effort 1).
    static let keyframeFastEffort: Int32 = 0
    static let keyframeSlowEffort: Int32 = 1
    static let keyframeFastRateBytesPerSecond = 1_800_000

    /// This tick's tile effort.
    func tileEffort(qualifiedTiles: Int) -> Int32 {
        vp8lEffort ?? (qualifiedTiles > Self.vp8lBurstTiles ? Self.vp8lBurstEffort : Self.vp8lSmallTickEffort)
    }

    /// The effort for a keyframe sent now.
    var currentKeyframeEffort: Int32 {
        keyframeEffort ?? (governor.rate(rateLimit) >= Self.keyframeFastRateBytesPerSecond
                           ? Self.keyframeFastEffort : Self.keyframeSlowEffort)
    }
    public static let governorSevereAckDelayUS = SendGovernor.severeAckDelayUS
    public static let governorBucketCap = SendGovernor.bucketCap
    public internal(set) var ackDelayUS: UInt64 = 0
    /// When ackDelayUS last took a sample (0 = never) — lets consumers tell
    /// a fresh congestion reading from a value frozen since the last batch.
    var ackDelaySampleUS: UInt64 = 0
    var lastControlNowUS: UInt64 = 0
    var pace = PaceController()
    /// Encode ticks are skipped while the pacer holds more than this much
    /// sending time (at the current pace) — a new batch waits ≤ ~20 ms.
    static let pacerBacklogLimitUS = 20_000
    /// Extra caps bits for the outgoing HELLO (the app sets geometryFinal
    /// after applying a handshake geometry request).
    public var extraHelloCaps: UInt32 = 0

    /// Handshake fast path: the viewer requested a geometry the host already
    /// satisfies (e.g. native when already native). Re-send HELLO with
    /// geometryFinal on the SAME connection so the viewer proceeds without a
    /// reconnect. Valid only while still in the handshake.
    public func reofferHelloFinal(nowUS: UInt64) {
        guard state == .helloSent else { return }
        extraHelloCaps |= WireCaps.geometryFinal
        // The SRTT seed is THIS exchange's round trip. Left at start()'s
        // stamp, the seed would span the whole negotiation (the app's display
        // switch takes seconds): SRTT, and 3 × SRTT batch timeouts, would run
        // seconds long until PINGs decayed it (~20 s at α = 1/8, 1 Hz).
        helloSentUS = sendStampUS(nowUS)
        sendControl(.hello(ver: WireVersion.current,
                           width: UInt16(grid.width), height: UInt16(grid.height),
                           tileSize: UInt8(TileGrid.tileSize),
                           pixfmt: colorMode.pixelFormat,
                           caps: (extraHelloCaps & ~WireCaps.colorAll) | colorMode.requiredCaps | videoCaps
                               | deliveryReportsCaps | WireCaps.smoothnessPreference))
    }
    private var deliveryReportsCaps: UInt32 { requestDeliveryReports ? WireCaps.deliveryReports : 0 }

    /// Video caps for HELLO: one bit per codec the encoder factory may be
    /// asked for (none without a factory — `GLASSACT_TILE_ONLY`, agents),
    /// and `videoAV1GlassAct` beside `videoAV1` when the AV1 is Glass Act's
    /// (which also supports 10-bit Main Profile on `color10Bit` sessions).
    private var videoCaps: UInt32 {
        guard videoEncoderFactory != nil else { return 0 }
        let av1TenBit = videoAV1FromGlassAct && videoCodecPreference.contains(VideoCodec.av1)
        let codecs = colorMode.is10Bit
            ? videoCodecPreference.filter { $0 != VideoCodec.gsc4 && ($0 != VideoCodec.av1 || av1TenBit) }
            : videoCodecPreference
        let av1Reduced = !colorMode.is10Bit && av1TenBit
        let multiRegion = tandemEnabled && av1TenBit && videoCodecPreference.contains(VideoCodec.hevc)
        return codecs.reduce(0) { $0 | WireCaps.viewerBits(forVideoCodec: $1, glassActAV1: videoAV1FromGlassAct) }
            | (av1Reduced ? WireCaps.videoReducedFrames : 0)
            | (multiRegion ? WireCaps.videoMultiRegion : 0)
    }
    /// Reduced frames (§4.6): the Viewer shows them and the AV1 is Glass Act's, so its regions may
    /// code video smaller than the region (`VideoRegionEncoder.setReducedFrames`).
    public private(set) var reducedFramesNegotiated = false
    /// Cursor as metadata: the viewer composites the pointer from control messages; while
    /// negotiated the host should capture with showsCursor = false.
    public private(set) var cursorNegotiated = false

    @inline(__always)
    func updateCursorTile(pixelX x: Int, pixelY y: Int) {
        guard grid.cols > 0, grid.rows > 0 else { return }
        let col = min(max(0, x / TileGrid.tileSize), grid.cols - 1)
        let row = min(max(0, y / TileGrid.tileSize), grid.rows - 1)
        cursorTile = (col, row)
    }

    /// Cursor as metadata: publish pointer state (encodeQueue-confined, like everything).
    /// No-ops until negotiated; the app polls position and calls on change.
    public func publishCursor(x: Int, y: Int, visible: Bool) {
        if visible {
            updateCursorTile(pixelX: x, pixelY: y)
        }
        guard state == .running, !mediaRevoked, cursorNegotiated else { return }
        sendControl(.cursorPos(x: UInt16(clamping: x), y: UInt16(clamping: y), visible: visible))
    }

    public func publishCursorImage(width: Int, height: Int, hotspotX: Int, hotspotY: Int,
                                   scale: Int, bgra: [UInt8]) {
        guard state == .running, !mediaRevoked, cursorNegotiated,
              width >= 1, height >= 1,
              width <= ControlMessage.maxCursorDimension,
              height <= ControlMessage.maxCursorDimension,
              scale >= 1, scale <= ControlMessage.maxCursorScale,
              bgra.count == width * height * 4,
              bgra.count <= ControlMessage.maxCursorImageBytes else { return }
        sendControl(.cursorImage(width: UInt16(width), height: UInt16(height),
                                 hotspotX: UInt16(clamping: hotspotX),
                                 hotspotY: UInt16(clamping: hotspotY),
                                 scale: UInt8(scale), bgra: bgra))
    }
    /// Formation: this many tiles churning in one tick form the region; a
    /// frame touching fewer counts as quiet (typing returns to tiles).
    static let pinnedFormMinTiles = 32
    /// Re-sharpen once the region has been quiet this long…
    public static let refreshQuietUS: UInt64 = 1_000_000
    /// …at most this often (a keyframe costs a second or two of a thin link)…
    public static let refreshMinIntervalUS: UInt64 = 5_000_000
    /// SYNC_REQUEST answers: at most one sync frame this often. A sync
    /// frame is the most expensive frame there is, and the request comes
    /// from the peer: a viewer asking every frame must not turn the region
    /// into all-keyframe video. Requests inside the window aren't dropped —
    /// they coalesce into one sync when it ends.
    public static let syncRequestMinIntervalUS: UInt64 = 500_000
    /// A region tile still this long goes back to its exact canvas copy.
    public static let defaultHandoffStillUS: UInt64 = 1_000_000
    /// …when large changes since the last keyframe covered ≥ 1/this of the
    /// region, or the cap grew this many times over since it.
    static let refreshDamageDivisor = 10
    static let refreshCapGrowth = 2
    /// An update under 1/this of the region's area is "small" (a caret, a
    /// spinner, one animating panel) and doesn't hold off the re-sharpen.
    static let refreshSmallUpdateDivisor = 4
    /// Owed tiles (repaint, carry) admitted per tick: at most this much of
    /// the send rate's time — they trickle; fresh changes get the bucket.
    static let owedBurstUS = 50_000

    // MARK: - Candidate selection

    private func collectCandidates(dirtyRects: [DirtyRect]?) {
        worklist.removeAll(keepingCapacity: true)
        candidateEpoch &+= 1
        if candidateEpoch == 0 {
            candidateEpoch = 1
            for i in 0..<candidateMark.count { candidateMark[i] = 0 }
        }
        // First frame after connect scans all tiles (cold start; ackedHash == 0
        // guarantees send). Dirty rects are hints and only trusted after that.
        // Skipped ticks' damage is this tick's damage too (missedDirty).
        tickSettleVolunteers = 0
        let scanAll = missedScanAll
        missedScanAll = false
        tickMissedDamage = scanAll || !missedDirtyTiles.isEmpty
        guard let rects = dirtyRects, firstBatchSent, !scanAll else {
            clearMissedDirty()
            for i in 0..<grid.count where !videoHolds(i) {
                candidateMark[i] = candidateEpoch
                worklist.append(Int32(i))
            }
            worklistFresh = worklist.count
            return
        }
        let ts = TileGrid.tileSize
        for r in rects {
            guard r.width > 0 && r.height > 0 else { continue }
            let c0 = max(0, r.x) / ts
            let c1 = min(grid.width - 1, r.x + r.width - 1) / ts
            let r0 = max(0, r.y) / ts
            let r1 = min(grid.height - 1, r.y + r.height - 1) / ts
            guard c0 <= c1 && r0 <= r1 && c0 < grid.cols && r0 < grid.rows else { continue }
            for row in r0...r1 {
                for col in c0...c1 {
                    let idx = row * grid.cols + col
                    if candidateMark[idx] != candidateEpoch && !videoHolds(idx) {
                        candidateMark[idx] = candidateEpoch
                        worklist.append(Int32(idx))
                    }
                }
            }
        }
        for t in missedDirtyTiles {
            let idx = Int(t)
            missedDirty[idx] = false
            if candidateMark[idx] != candidateEpoch && !videoHolds(idx) {
                candidateMark[idx] = candidateEpoch
                worklist.append(t)
            }
        }
        missedDirtyTiles.removeAll(keepingCapacity: true)
        worklistFresh = worklist.count
    }

    /// A tick is returning before `collectCandidates`: keep its damage for
    /// the next tick that runs (see `missedDirty`). No rects (or not yet
    /// trusted) → that tick scans everything.
    private func noteSkippedRects(_ dirtyRects: [DirtyRect]?) {
        guard !missedScanAll else { return }
        guard let rects = dirtyRects, firstBatchSent else {
            missedScanAll = true
            clearMissedDirty()
            return
        }
        let ts = TileGrid.tileSize
        for r in rects {
            guard r.width > 0 && r.height > 0 else { continue }
            let c0 = max(0, r.x) / ts
            let c1 = min(grid.width - 1, r.x + r.width - 1) / ts
            let r0 = max(0, r.y) / ts
            let r1 = min(grid.height - 1, r.y + r.height - 1) / ts
            guard c0 <= c1 && r0 <= r1 && c0 < grid.cols && r0 < grid.rows else { continue }
            for row in r0...r1 {
                for col in c0...c1 {
                    let idx = row * grid.cols + col
                    if !missedDirty[idx] {
                        missedDirty[idx] = true
                        missedDirtyTiles.append(Int32(idx))
                    }
                }
            }
        }
    }

    private func clearMissedDirty() {
        for t in missedDirtyTiles { missedDirty[Int(t)] = false }
        missedDirtyTiles.removeAll(keepingCapacity: true)
    }

    /// Updates per-tile churn tracking (`lastObservedHash`, `tileChangedUS`,
    /// `tileChurnCount`) when lossy-first tile mode is active (#121), returning
    /// how many tiles on this tick are actively churning. A tile enters churn
    /// after `lossyChurnMinRepeats` repeat changes within `lossyChurnWindowUS`,
    /// keeping one-shot / 2-frame UI edits on the lossless path. When a SCROLL
    /// op was emitted this tick, churn streaks reset so newly exposed scroll
    /// strips stay lossless and scroll-eligible.
    private func updateTileChurn(nowUS: UInt64, scrolled: Bool) -> Int {
        let stamp = max(nowUS, 1)
        let still = lossySettleStillUS
        var churning = 0
        for i in 0..<worklist.count {
            let idx = Int(worklist[i])
            let h = hashResults[i]
            let prev = lastObservedHash[idx]
            if scrolled {
                lastObservedHash[idx] = h
                tileChurnCount[idx] = 0
                if prev != 0 && h != prev { tileChangedUS[idx] = stamp }
                continue
            }
            if prev == 0 {
                lastObservedHash[idx] = h
                tileChangedUS[idx] = 0
                tileChurnCount[idx] = 0
            } else if h != prev {
                lastObservedHash[idx] = h
                if tileChangedUS[idx] != 0 && Self.elapsedUS(stamp, since: tileChangedUS[idx]) <= Self.lossyChurnWindowUS {
                    tileChurnCount[idx] = tileChurnCount[idx] == .max ? .max : tileChurnCount[idx] + 1
                } else {
                    tileChurnCount[idx] = 0
                }
                tileChangedUS[idx] = stamp
            }
            if tileChurnCount[idx] >= Self.lossyChurnMinRepeats
                && Self.elapsedUS(stamp, since: tileChangedUS[idx]) < still {
                churning += 1
            }
        }
        return churning
    }

    /// Schedules exact lossless settle repaints for lossy tiles that have held
    /// still for `lossySettleStillUS` (or if lossy tile mode turned off),
    /// ensuring no tile is ever stranded lossy once motion stops (INV-8, #121).
    func promoteLossySettles(nowUS: UInt64) {
        guard ledger.lossyPendingCount > 0, !contentPaused else { return }
        let still = lossySettleStillUS
        let modeActive = lossyTileModeActive
        for idx in 0..<grid.count where ledger.lossyPending[idx] && !videoHolds(idx) {
            // Skip tiles that already have an exact lossless settle in flight.
            if ledger[idx].inflightSeq != 0 && !ledger[idx].inflightLossy { continue }
            if !modeActive || Self.elapsedUS(nowUS, since: tileChangedUS[idx]) >= still {
                tileChurnCount[idx] = 0
                ledger.scheduleRepaint(idx)
            }
        }
    }

    /// The region's video owns this tile: the lossless path keeps out of it,
    /// unless the tile is still and owed its handoff record.
    @inline(__always)
    func videoHolds(_ idx: Int) -> Bool {
        inRegion[idx] && !handoffDue[idx]
    }

    /// A tile that qualified but won't ship this tick (governor budget, batch
    /// cap) re-volunteers next tick without needing a dirty rect.
    @inline(__always)
    private func deferQualifiedTile(_ idx: Int) {
        ledger.deferTile(idx)
    }

    func sendControl(_ message: ControlMessage) {
        // An oversize message would kill the control stream: not sent.
        guard let bytes = message.encodedForSend() else { return }
        transport.sendControl(Data(bytes))
    }

    // MARK: - Test hooks

    public func ackedHash(forTile idx: Int) -> UInt64 {
        ledger[idx].ackedHash
    }

    public func inflight(forTile idx: Int) -> (hash: UInt64, seq: UInt32) {
        (ledger[idx].inflightHash, ledger[idx].inflightSeq)
    }

    /// Arena identity — INV-7 smoke check (full allocation validation is a
    /// bench/Instruments job).
    public var debugArenaBase: UInt {
        packer.arenaAddress
    }

    /// Forensics: hash of the host's ACKed-shadow pixels for a tile.
    public func debugShadowHash(forTile idx: Int) -> UInt64 {
        let (x, y, tw, th) = grid.rect(of: idx)
        return XXH64.hashRows(frame: UnsafeRawBufferPointer(shadow),
                              bytesPerRow: grid.width * 4, x: x, y: y, tw: tw, th: th)
    }
}
