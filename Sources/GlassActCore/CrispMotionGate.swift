/// Self-regulating LAN lossless-first motion gate (§4.6).
///
/// On LAN / Wi-Fi 6E paths (low RTT, healthy standing queue, no low bandwidth
/// cap, and not in `Prefer Smooth Motion`), discrete UI transitions (`tabs`,
/// `app-switch`), `SCROLL`-assisted code/web scrolling (`ide`, `scroll-win`),
/// and moderate window moves (`cursor-drag`, `window-open-close`) stay 100 %
/// pixel-exact lossless via `SCROLL` + `CACHE` + `DELTA` + `MetalVP8L` instead
/// of immediately forming a 4:2:0 video region on the first 32-tile change.
///
/// Sustained heavy lossless churn (`maps`, `photos`, `images-scroll`, `movie`,
/// or a low-RTT thin link that backpressures) breaches one of four physical
/// budgets — wire byte rate, tile decode rate, host encode time, or
/// governor/INV-4 backpressure — and immediately hands off to the video
/// overlay within ~60–100 ms.
///
/// Plain value type confined to `HostEngine`'s encode queue (`INV-7`: preallocated
/// ring, zero per-tick allocations).
struct CrispMotionGate {
    /// Link conditions measured by `HostEngine` / `SendGovernor`.
    struct LinkSnapshot {
        /// Handshake/PING EWMA round trip in µs (0 = unmeasured / zero-latency mock).
        let srttUS: UInt64
        /// Standing path queue over baseline in µs (`SendGovernor.queueDelayUS`).
        let queueDelayUS: UInt64
        /// Effective tile send rate (`governor.rate(rateLimit)`), bytes/s.
        let governorRate: Int
        /// Explicit user bandwidth cap (`RateLimit.capped`), bytes/s, or nil.
        let rateCap: Int?
        /// Viewer-reported recent queued link capacity (`LinkEstimate`), bytes/s (0 = unqueued/unknown).
        let linkCapacityBytesPerSecond: Int
        /// True while `SendGovernor` is still in initial slow start (no queue/loss backoff yet).
        let inSlowStart: Bool
        /// True while `SendGovernor` is in post-loss backoff hold.
        let inLossHold: Bool
        /// True while `SendGovernor` sees host encode duty throttling.
        let encodeBound: Bool
        /// Viewer `QUALITY` preference flags.
        let preferSharpness: Bool
        let preferSmoothness: Bool
    }

    /// Measured lossless cost of the current churning tick (already encoded/packed).
    struct TickMetrics {
        let nowUS: UInt64
        let packedBytes: Int
        /// Heavy (VP8L-coded) tiles encoded this tick (excludes 11-byte CACHE REFs and cheap LZ4/DELTA).
        let heavyTiles: Int
        let deferredTiles: Int
        let encodeDurationUS: UInt64
        let droppedBatchesSinceLastCheck: Int
    }

    enum FormReason: Equatable {
        case ineligibleLink
        case sustainedBytes
        case sustainedTiles
        case sustainedEncodeTime
        case backpressure
    }

    enum Decision: Equatable {
        case stayLossless
        case formVideo(FormReason)
    }

    // MARK: - Eligibility thresholds

    /// Maximum RTT for LAN / Wi-Fi 6E / local-fiber eligibility (15 ms).
    /// Excludes WAN / cellular / plane Wi-Fi and zero-latency mock tests (`srttUS == 0`).
    static let maxRTTUS: UInt64 = 15_000
    /// Standing queue must remain in `SendGovernor`'s healthy band (< 20 ms).
    static let maxQueueUS: UInt64 = SendGovernor.queueHealthyUS
    /// Minimum governor rate: `SendGovernor.initialAutoRate` (2 MB/s). If a
    /// low-RTT thin link backs off even once below slow-start, eligibility drops immediately.
    static let minGovernorRate: Int = SendGovernor.initialAutoRate
    /// Minimum explicit cap or proven queued bottleneck capacity (50 Mbit/s).
    static let minLinkBytesPerSecond: Int = 6_250_000

    // MARK: - Physical budgets (500 ms sliding window)

    static let windowUS: UInt64 = 500_000

    /// Minimum churning ticks inside `windowUS` before bytes/tiles/encode trigger video.
    /// Discrete 1–3 frame UI switches/fades (`tabs`, `app-switch`, progressive page paints)
    /// stay below this, while continuous 60 Hz motion hits it in ~67–83 ms.
    static let balancedMinChurnTicks = 4
    static let sharpMinChurnTicks = 5

    /// Sustained lossless wire budget over `windowUS`:
    /// - Balanced: 3.5 MB / 0.5 s = 7.0 MB/s (56 Mbit/s)
    /// - Prefer Sharpness: 5.0 MB / 0.5 s = 10.0 MB/s (80 Mbit/s)
    static let balancedMaxWindowBytes = 3_500_000
    static let sharpMaxWindowBytes = 5_000_000

    /// Sustained heavy (VP8L) tile budget over `windowUS` (bounds Viewer serial VP8L decode):
    /// - Balanced: 5,000 VP8L tiles / 0.5 s (~57 ms / 0.5 s ≈ 11 % of 1 Viewer core)
    /// - Prefer Sharpness: 7,500 VP8L tiles / 0.5 s (~85 ms / 0.5 s ≈ 17 % of 1 Viewer core)
    static let balancedMaxWindowTiles = 5_000
    static let sharpMaxWindowTiles = 7_500

    /// Per-tick encode duration above which a churning frame counts as slow (20 ms).
    static let slowEncodeUS: UInt64 = 20_000

    /// Deferrals on a single churning tick indicating the governor/bucket cannot keep up.
    /// While `inSlowStart && queueDelayUS == 0`, tolerate up to `maxSlowStartDeferredTicks`
    /// so discrete 1–3 frame LAN bursts let `SendGovernor` double, while continuous full-screen
    /// motion (`images-scroll`, `photos`) still hands off to video on frame 4.
    static let heavyDeferredTiles = 256
    static let maxDeferredTicksInWindow = 2
    static let maxSlowStartDeferredTicksInWindow = 4
    static let maxDroppedBatchesInWindow = 2

    // MARK: - Cold-start LAN dissolve tuning (Balanced)

    /// Calm cold-start region quiet limits on eligible LAN (400 ms / 20 ticks vs 2.1 s / 90 ticks).
    static let coldStartQuietUS: UInt64 = 400_000
    static let coldStartQuietTicks = 20
    /// Consecutive heavy ticks needed during cold start to promote it to a full-patience motion region.
    static let coldStartPromoteStreak = 3

    // MARK: - Preallocated ring (INV-7)

    private struct Sample {
        var timeUS: UInt64 = 0
        var bytes = 0
        var tiles = 0
        var deferred = 0
        var slowStartDeferred = false
        var encodeUS: UInt64 = 0
        var dropped = 0
    }

    private var ring = ContiguousArray<Sample>(repeating: Sample(), count: 64)
    private var next = 0
    private var dropTimes = ContiguousArray<UInt64>(repeating: 0, count: 32)
    private var dropNext = 0

    /// Records an INV-4 saturated capture drop during active (non-repaint) lossless streaming.
    mutating func noteDroppedBatch(nowUS: UInt64) {
        dropTimes[dropNext] = max(nowUS, 1)
        dropNext = (dropNext + 1) % dropTimes.count
    }

    /// True when the link and user policy permit lossless-first motion gating.
    func isEligible(_ link: LinkSnapshot) -> Bool {
        guard !link.preferSmoothness,
              link.srttUS > 0 && link.srttUS <= Self.maxRTTUS,
              link.queueDelayUS < Self.maxQueueUS,
              !link.inLossHold,
              link.governorRate >= Self.minGovernorRate
        else { return false }
        if let cap = link.rateCap, cap < Self.minLinkBytesPerSecond { return false }
        if !link.inSlowStart && !link.encodeBound && link.governorRate < Self.minLinkBytesPerSecond {
            return false
        }
        // Only treat a Viewer-reported queued capacity as a thin-link bottleneck once
        // the governor has actually seen congestion (`!inSlowStart`); a one-off cold-start
        // keyframe burst on a 200 Mbit/s LAN otherwise reads ~12 Mbit/s over a 1 s span.
        if !link.inSlowStart,
           link.linkCapacityBytesPerSecond > 0,
           link.linkCapacityBytesPerSecond < Self.minLinkBytesPerSecond {
            return false
        }
        return true
    }

    /// Non-mutating pre-check after qualification (Step 5) and before per-tile payload
    /// encoding (Step 6): returns `true` when `evaluate` will trigger `.formVideo(.backpressure)`
    /// from governor deferrals or recent INV-4 batch drops, avoiding wasted tile VP8L work.
    func wouldFormOnBackpressure(link: LinkSnapshot, nowUS: UInt64, deferredTiles: Int) -> Bool {
        guard isEligible(link) else { return false }
        let stamp = max(nowUS, 1)
        let unqueuedSlowStart = link.inSlowStart && link.queueDelayUS == 0
        var deferredTicks = (!unqueuedSlowStart && deferredTiles >= Self.heavyDeferredTiles) ? 1 : 0
        var slowStartDeferredTicks = (unqueuedSlowStart && deferredTiles >= Self.heavyDeferredTiles) ? 1 : 0
        var droppedBatches = 0

        for i in 0..<ring.count {
            let s = ring[i]
            guard s.timeUS != 0, stamp >= s.timeUS, stamp &- s.timeUS <= Self.windowUS else { continue }
            if s.deferred >= Self.heavyDeferredTiles { deferredTicks += 1 }
            if s.slowStartDeferred { slowStartDeferredTicks += 1 }
            droppedBatches += s.dropped
        }
        for i in 0..<dropTimes.count {
            let dt = dropTimes[i]
            if dt != 0, stamp >= dt, stamp &- dt <= Self.windowUS {
                droppedBatches += 1
            }
        }
        return deferredTicks >= Self.maxDeferredTicksInWindow
            || slowStartDeferredTicks >= Self.maxSlowStartDeferredTicksInWindow
            || droppedBatches >= Self.maxDroppedBatchesInWindow
    }

    /// Evaluates a churning tick (`demandCount >= pinnedFormMinTiles` and fresh churn confirmed)
    /// while no video region is active.
    mutating func evaluate(link: LinkSnapshot, tick: TickMetrics) -> Decision {
        guard isEligible(link) else {
            reset()
            return .formVideo(.ineligibleLink)
        }
        let stamp = max(tick.nowUS, 1)
        let unqueuedSlowStart = link.inSlowStart && link.queueDelayUS == 0
        ring[next] = Sample(
            timeUS: stamp,
            bytes: tick.packedBytes,
            tiles: tick.heavyTiles,
            deferred: unqueuedSlowStart ? 0 : tick.deferredTiles,
            slowStartDeferred: unqueuedSlowStart && tick.deferredTiles >= Self.heavyDeferredTiles,
            encodeUS: tick.encodeDurationUS,
            dropped: tick.droppedBatchesSinceLastCheck
        )
        next = (next + 1) % ring.count

        var churnTicks = 0
        var windowBytes = 0
        var windowTiles = 0
        var slowEncodeTicks = 0
        var deferredTicks = 0
        var slowStartDeferredTicks = 0
        var droppedBatches = 0

        for i in 0..<ring.count {
            let s = ring[i]
            guard s.timeUS != 0, stamp >= s.timeUS, stamp &- s.timeUS <= Self.windowUS else { continue }
            churnTicks += 1
            windowBytes += s.bytes
            windowTiles += s.tiles
            if s.encodeUS >= Self.slowEncodeUS { slowEncodeTicks += 1 }
            if s.deferred >= Self.heavyDeferredTiles { deferredTicks += 1 }
            if s.slowStartDeferred { slowStartDeferredTicks += 1 }
            droppedBatches += s.dropped
        }
        for i in 0..<dropTimes.count {
            let dt = dropTimes[i]
            if dt != 0, stamp >= dt, stamp &- dt <= Self.windowUS {
                droppedBatches += 1
            }
        }

        let minTicks = link.preferSharpness ? Self.sharpMinChurnTicks : Self.balancedMinChurnTicks
        let maxBytes = link.preferSharpness ? Self.sharpMaxWindowBytes : Self.balancedMaxWindowBytes
        let maxTiles = link.preferSharpness ? Self.sharpMaxWindowTiles : Self.balancedMaxWindowTiles

        if deferredTicks >= Self.maxDeferredTicksInWindow
            || slowStartDeferredTicks >= Self.maxSlowStartDeferredTicksInWindow
            || droppedBatches >= Self.maxDroppedBatchesInWindow {
            return .formVideo(.backpressure)
        }
        if churnTicks >= 2 && windowBytes >= maxBytes {
            return .formVideo(.sustainedBytes)
        }
        guard churnTicks >= minTicks else { return .stayLossless }
        if windowTiles >= maxTiles { return .formVideo(.sustainedTiles) }
        if slowEncodeTicks >= minTicks || link.encodeBound { return .formVideo(.sustainedEncodeTime) }
        return .stayLossless
    }

    /// Clears the sliding window when a region forms or dissolves.
    mutating func reset() {
        for i in 0..<ring.count { ring[i] = Sample() }
        next = 0
        for i in 0..<dropTimes.count { dropTimes[i] = 0 }
        dropNext = 0
    }
}
