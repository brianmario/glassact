/// The tile path's send-rate policy: follow the link, or never exceed a cap.
public enum RateLimit: Equatable, Sendable {
    /// Send as fast as the path delivers without building a queue.
    case auto
    /// Never exceed this average rate (bytes/s) — a bandwidth budget.
    case capped(bytesPerSecond: Int)

    /// "Limit to N Mbit/s".
    public static func megabits(_ mbit: Int) -> RateLimit {
        .capped(bytesPerSecond: mbit * 125_000)
    }
}

/// Global tile-record send governor (§4.9): a token bucket whose refill rate
/// is the tile path's average send rate. The bucket absorbs bursts in
/// proportion to that rate, up to a full-screen change on a fast path;
/// the transport paces each burst onto the wire
/// (`DatagramPacing`, `PaceController`).
///
/// Admission happens where tiles qualify (HostEngine.encodeTick): a tile
/// that finds the budget spent is NOT queued — it simply fails to qualify
/// this tick and re-qualifies next tick against the CURRENT frame, so
/// overload degrades temporal resolution, never freshness.
///
/// The rate (`RateLimit.auto`) follows the path: a fixed 2.8 MB/s rate
/// (even boosted ×3 on a prompt path) would cap every LAN session — a 17 MB
/// full-screen change would take 1–5 s to settle on loopback. Auto starts
/// low (slow start, below) and then:
///  - grows ×1.25 while the governor is actually limiting (tiles deferred)
///    and the path shows no queue (< 20 ms over its baseline);
///  - drops to 0.9 × the measured delivery rate once a queue builds
///    (> 60 ms) — the bottleneck's own rate is what it just delivered
///    (below: app-limited, it holds unless it's feeding the queue);
///  - halves under a severe queue (> 200 ms) so it drains.
/// "Queue" is STANDING path delay: the minimum path delay (a confirmed
/// datagram's ACK time minus its estimated departure from the transport's
/// pacer) over the last ~200–400 ms, above its 10–20 s minimum. On a long
/// path the handshake seeds that minimum before tiles can queue. A short-
/// window minimum rejects jitter — if even the fastest recent datagram was
/// late, a queue stands; a mean would read 20–80 ms of random latency as
/// 30–60 ms of "queue" and collapse the rate. The per-batch ACK delay can't serve
/// either: measured from hand-off, it grows with our own pacing of a big
/// batch.
/// Encode headroom bounds it too: every byte admitted is a tile encoded,
/// and on a fast link an unbounded Auto stops subsampling heavy churn — an
/// encode-only replay of a 5K scroll trace would send 359–392 MB instead of
/// 55 MB, needing 3–14 cores of encode time. Growth requires encode duty
/// (encode time / capture interval, measured only when the host injects a
/// timer) under 50 %; above 75 % the rate shrinks ×0.85 per decision even
/// without a network signal, but not below `encodeBoundFloor` (2.8 MB/s).
/// Loss is a signal too (e.g. plane Wi-Fi): once a deep buffer holds
/// seconds of datagrams, every ACK lands after its batch timed out
/// (timeouts follow PING SRTT, which rides the uncongested control
/// connection) and is ignored — the delay signal goes silent at exactly
/// the worst moment and, on delay alone, the rate would never move. A
/// sizable batch that times out mostly unconfirmed halves the rate (at most
/// once per `lossHoldUS`), path sample or not.
/// Floor 32 KB/s (256 kbps) and a bucket of a quarter-second of the rate,
/// with room for at least one RAW tile (16 KB). A 64 KB minimum burst alone
/// takes 1.75 s on a 0.3 Mbit/s link. A 1 MB/s floor and fixed 16 MB burst
/// would sit 4× above a 2 Mbps link.
/// Delivery rate only bounds the rate when the governor was limiting: an
/// app-limited sender's delivery rate is just what it sent (draining to it
/// would spiral the rate to the floor). So it's measured only over the
/// governor's limited stretch, the last second at most
/// (`limitedDeliveryRate`), never over a ring of samples that can span
/// minutes of a quiet screen (#143). App-limited, a building queue backs
/// off gently (×0.9) only while the host delivered at least half the rate
/// in the last second; under that the queue isn't ours and the rate holds.
/// The tester's jittery LAN (#143) cut per reading and sat at 0.0–0.2 MB/s
/// for minutes.
///
/// Stored inline in `HostEngine` and confined to its encode queue.
struct SendGovernor {
    /// ACK-delay threshold (send → first confirmation, queue included).
    /// Not the governor's signal (that is standing path delay, above); it
    /// drives auto-scale, which wants the delay the user actually
    /// experiences.
    static let severeAckDelayUS: UInt64 = 700_000
    /// 16 MB, not 2 MB: measured at 5K, a single full-screen transition is
    /// 10–25 MB coded — a 2 MB bucket would turn every window switch into a
    /// multi-second mixed-generation mosaic while the backlog trickles.
    /// Burst ceiling; the live bucket is `bucketSeconds` of the rate,
    /// between `minBucket` and this.
    static let bucketCap = 16_777_216
    static let bucketSeconds = 0.25
    static let minBucket = 16_384
    /// A timed-out batch this large, this unconfirmed, is a loss event.
    static let lossMinDatagrams = 8
    static let lossFraction = 0.5
    static let lossHoldUS: UInt64 = 200_000
    /// No growth until this long after the last loss event: ×1.25 per
    /// 25 ms decision outruns a halving per 200 ms (measured: the rate
    /// climbed straight back to 7.5 MB/s on a 250 KB/s link).
    static let growthQuietAfterLossUS: UInt64 = 1_000_000
    /// The control loop can't outrun its own sensor: the queue estimate is
    /// a 200–400 ms minimum, so growth waits that long between steps and a
    /// decrease is held that long for its effect to show. Growth also waits
    /// at least the measured path delay; 200 ms steps outrun a long RTT.
    /// At one step per 25 ms decision the rate would go 40 KB/s → 900 KB/s
    /// before a 250 KB/s link's queue registered, then halve to the floor
    /// while it drained.
    static let growthIntervalUS: UInt64 = 200_000
    static let decreaseHoldUS: UInt64 = 400_000

    /// Slow start: 2 MB/s, doubling per growth step until the first
    /// backoff, then ×`growthFactor`. Starting at 8.4 MB/s with a full 16 MB
    /// bucket could put 10+ s of data in a plane-Wi-Fi queue before the
    /// first ACK comes back: missed PONGs, a reset, and the reconnect's cold
    /// start does it again (BENCHMARKS 'Tile governor on thin links: late
    /// ACKs, loss, slow start'). A LAN still reaches 100 MB/s in ~1.2 s.
    /// At ≥ 150 ms handshake RTT, start with 32 KB per round trip instead;
    /// latency isn't a capacity measurement, so retain slow start to probe.
    static let initialAutoRate = 2_000_000
    static let highRTTUS: UInt64 = 150_000
    static let initialWindowBytes = 32_000
    static let slowStartFactor = 2.0
    /// `fastLinkStart`: a fast-link start (8.4 MB/s, a full 16 MB
    /// bucket at every rate) for unit tests of logic that assumes one tick
    /// ships a whole frame — scrolls, webp budgets — over a capture
    /// transport with no path at all.
    static let fastStartRate = 8_400_000
    static let minAutoRate = 8_000         // 64 kbps
    static let maxAutoRate = 125_000_000     // ~gigabit
    static let growthFactor = 1.25
    static let drainFactor = 0.9
    static let queueHealthyUS: UInt64 = 20_000
    static let queueBuildingUS: UInt64 = 60_000
    static let queueSevereUS: UInt64 = 200_000
    static let dutyGrowthCeiling = 0.5
    static let dutyOverload = 0.75
    static let dutyShrinkFactor = 0.85
    static let encodeBoundFloor = 2_800_000   // encode overload never sheds below this
    /// Minimum spacing between rate decisions (one ACK round, roughly).
    static let adaptIntervalUS: UInt64 = 25_000
    /// The path-delay baseline is the minimum over a window this long (the
    /// previous window's minimum is kept too, so a route change is learned
    /// within two windows rather than never).
    static let baselineWindowUS: UInt64 = 10_000_000
    /// Standing-queue window: the queue estimate is the path-delay minimum
    /// over this window and the previous one.
    static let recentWindowUS: UInt64 = 200_000
    /// `limitedDeliveryRate` reads at most this much of the limited stretch.
    static let deliveryWindowUS: UInt64 = 1_000_000

    /// Minimum per-tile admission estimate (`2 KB`, near full-tile 64×64 `VP8L`'s
    /// geometric mean) restored when a dissolved video region queues full-tile
    /// repaints after small `DELTA` / `CACHE REF` ticks decayed `tileEstimate`.
    static let postDissolveMinTileEstimate = 2_048.0
    /// Base quiet uncongested hold (`10 s`, backing off exponentially `10 → 20 → 40 → 60 s`
    /// after repeated cuts below `minCrispBytesPerSecond`) on a `< 10 ms` LAN before re-arming
    /// `slowStart` so `CrispMotionGate` can probe lossless-first delivery again without
    /// repeatedly bursting into a `20–35 Mbit/s` low-RTT bottleneck.
    static let lanSlowStartRearmUS: UInt64 = 10_000_000
    static let lanSlowStartRearmMaxUS: UInt64 = 60_000_000
    /// Minimum share of proven concurrent video throughput (`1 - VideoRateController.capFraction` =
    /// `15%`, matching the headroom `VideoRateController` leaves on the link for tiles and control)
    /// retained as a floor while active video's own `60 ms` target queue shares the path with
    /// per-tile `handoff record` datagrams.
    static let concurrentHeadroomShare = 1.0 - VideoRateController.capFraction

    /// Spendable bytes; may go negative (bounded debt) after an overshoot.
    private(set) var tokens = Int(Double(SendGovernor.initialAutoRate) * SendGovernor.bucketSeconds)
    /// Until the first backoff (queue or loss), growth doubles.
    private(set) var slowStart = true
    private var fastLinkStart = false
    var isFastLinkStart: Bool { fastLinkStart }

    init() {}

    init(fastLinkStart: Bool) {
        guard fastLinkStart else { return }
        self.fastLinkStart = true
        autoRate = Self.fastStartRate
        tokens = Self.bucketCap
        slowStart = false
    }
    private var lastRefillUS: UInt64 = 0
    /// EWMA of encoded bytes per sent tile. Starts RAW-sized (conservative):
    /// admission arithmetic must bound the very first flood tick, before any
    /// learning — a low start would let a 9.7 MB cold flood through whole. For
    /// compressed workloads the EWMA falls within a few ticks and admission
    /// widens to match.
    private(set) var tileEstimate = 16_384.0
    /// Rotating admission start (a tile index): the worklist is row-major,
    /// so a fixed scan start starves the bottom of the screen under deferral
    /// pressure — measured as "the top strip of a dragged window stays
    /// fresh, everything below stays ancient". Admission starts where the
    /// last tick's budget ran out and wraps. 0 = start at the top.
    var rotor = 0

    // Auto-rate state.
    private(set) var autoRate = SendGovernor.initialAutoRate
    private(set) var pathDelayUS: UInt64 = 0 // EWMA — telemetry
    private var pathSampleFresh = false
    private var lossPending = false
    private var lastLossCutUS: UInt64 = 0
    private var lastLossEventUS: UInt64 = 0
    private var lastGrowthUS: UInt64 = 0
    private var lastDecreaseUS: UInt64 = 0
    private var lastSlowStartExitUS: UInt64 = 0
    private(set) var lastSlowStartExitRate = 0
    private(set) var slowStartProbeCeiling: Int?
    private(set) var lanRearmedSlowStart = false
    private(set) var lanRearmBackoffShift = 0
    private var rearmTargetBytesPerSecond = 0
    private(set) var lossCuts = 0
    /// Delay-based decreases (telemetry): a building queue, a severe one.
    private(set) var queueCuts = 0
    private(set) var severeCuts = 0
    private var recentMinUS = UInt64.max
    private var previousRecentMinUS = UInt64.max
    private var recentWindowStartUS: UInt64 = 0
    private var baselineMinUS = UInt64.max
    private var previousBaselineMinUS = UInt64.max
    private var baselineWindowStartUS: UInt64 = 0
    private var deferredSinceAdapt = false
    /// EWMA of encode duty (0 = idle, 1 = encoding the whole interval);
    /// nil until the host measures it.
    private(set) var encodeDuty: Double?
    /// Set when encode duty (`overloaded`) shrinks `autoRate`; cleared once a
    /// network cut (queue/loss) runs or the governor has encode headroom and
    /// either grows or stops deferring.
    private var encodeBound = false
    /// Set when a packet-loss cut or external `clampToMeasuredDrain` lowers
    /// `autoRate` below `initialAutoRate` without a standing delay queue;
    /// cleared once a delay-queue cut runs, `autoRate` climbs back to
    /// `initialAutoRate`, or the governor stops deferring.
    private(set) var isRecoveringFromLossOrClamp = false
    /// Set when `capForPostDissolve` lowers an unmeasured `autoRate` without a congestion cut;
    /// cleared on any growth step or network congestion cut so self-capped dissolve batches on a
    /// clean WAN path are not mistaken for link saturation by `LinkEstimate`.
    private(set) var isPostDissolveSelfCapped = false
    /// True while host CPU / encode duty, rather than the link, is holding or
    /// shrinking `autoRate`: deferrals then reflect CPU headroom, not a full
    /// network path, so they must not mark `HostEngine.hostLimited`.
    var isEncodeBound: Bool {
        encodeBound || (encodeDuty ?? 0) >= Self.dutyGrowthCeiling
    }
    private var lastAdaptUS: UInt64 = 0
    private var deliveredBytes = 0
    /// ≥ 20 ms apart, so 64 hold at least the last 1.3 s.
    private var deliveryRing = [(timeUS: UInt64, bytes: Int)](repeating: (0, 0), count: 64)
    private var deliveryHead = 0
    private var deliveryCount = 0
    /// The decision before the governor became the limit (a tick deferred
    /// tiles at every decision since); 0 while it isn't.
    private var limitedSinceUS: UInt64 = 0
    /// Building-queue readings held as not ours (telemetry).
    private(set) var queueHolds = 0

    /// Per-tile admission charge for this tick.
    var admissionEstimate: Int { max(256, Int(tileEstimate)) }

    /// Baseline minimum path delay over the last 10–20 s (`0` until measured).
    var minPathUS: UInt64 {
        let base = min(baselineMinUS, previousBaselineMinUS)
        return base == .max ? 0 : base
    }

    /// Standing path queue over the baseline (0 until measured).
    var queueDelayUS: UInt64 {
        let base = min(baselineMinUS, previousBaselineMinUS)
        let recent = min(recentMinUS, previousRecentMinUS)
        guard base != .max, recent != .max, recent > base else { return 0 }
        return recent - base
    }

    /// True while recent datagram loss is still holding rate growth back.
    func isInLossHold(nowUS: UInt64) -> Bool {
        lastLossEventUS != 0 && nowUS &- lastLossEventUS < Self.growthQuietAfterLossUS
    }

    /// Active uncongested hold (`10 → 20 → 40 → 60 s`) before `rearmUncongestedLANSlowStartIfNeeded`
    /// may re-arm `slowStart`.
    var currentLanSlowStartRearmUS: UInt64 {
        let shift = min(lanRearmBackoffShift, 3)
        return min(Self.lanSlowStartRearmMaxUS, Self.lanSlowStartRearmUS << shift)
    }

    private mutating func noteSlowStartExitOrCut(
        ceilingRate: Int,
        postCutRate: Int,
        isCongestionCut: Bool,
        nowUS: UInt64
    ) {
        let wasSlowStart = slowStart
        let wasRearmed = lanRearmedSlowStart
        if isCongestionCut {
            isPostDissolveSelfCapped = false
        }
        if wasSlowStart {
            slowStart = false
            lastSlowStartExitUS = nowUS
            lastSlowStartExitRate = max(Self.initialAutoRate, ceilingRate)
        } else if isCongestionCut {
            lastSlowStartExitRate = max(Self.initialAutoRate, ceilingRate)
        }
        slowStartProbeCeiling = nil
        if wasRearmed {
            let crispBar = rearmTargetBytesPerSecond > 0 ? rearmTargetBytesPerSecond : 6_250_000
            if isCongestionCut && postCutRate < crispBar {
                lanRearmBackoffShift = min(3, lanRearmBackoffShift + 1)
            }
            lanRearmedSlowStart = false
        }
    }

    /// The rate the bucket refills at under `limit`.
    func rate(_ limit: RateLimit) -> Int {
        switch limit {
        case .auto: autoRate
        case let .capped(cap): min(autoRate, cap)
        }
    }

    // MARK: Signals

    /// The HELLO round trip is known before the first tile batch. On a
    /// long path, start with 32 KB per round trip instead of a LAN's rate,
    /// and seed the baseline before a congested first ACK can define it.
    mutating func start(roundTripUS: UInt64, nowUS: UInt64) {
        guard !fastLinkStart, roundTripUS >= Self.highRTTUS else { return }
        autoRate = max(Self.minAutoRate, min(Self.initialAutoRate,
            Int(UInt64(Self.initialWindowBytes) * 1_000_000 / roundTripUS)))
        tokens = min(tokens, bucketCapacity(.auto))
        baselineMinUS = roundTripUS
        baselineWindowStartUS = nowUS
    }

    /// A confirmed datagram's path delay: its ACK time minus its estimated
    /// departure from the pacer.
    mutating func notePathDelay(_ sampleUS: UInt64, nowUS: UInt64) {
        pathDelayUS = pathDelayUS == 0 ? sampleUS : (pathDelayUS &* 3 &+ sampleUS) / 4
        pathSampleFresh = true
        if baselineWindowStartUS == 0 || nowUS &- baselineWindowStartUS > Self.baselineWindowUS {
            previousBaselineMinUS = baselineMinUS
            baselineMinUS = .max
            baselineWindowStartUS = nowUS
        }
        baselineMinUS = min(baselineMinUS, sampleUS)
        if recentWindowStartUS == 0 || nowUS &- recentWindowStartUS > Self.recentWindowUS {
            // A quiet gap expires BOTH windows. Keeping the old clean
            // minimum would let the first queued ACK after idle grow Auto.
            previousRecentMinUS = nowUS &- recentWindowStartUS > Self.recentWindowUS * 2 ? .max : recentMinUS
            recentMinUS = .max
            recentWindowStartUS = nowUS
        }
        recentMinUS = min(recentMinUS, sampleUS)
    }

    /// A batch resolved by timeout with `lost` of its `datagrams` never
    /// confirmed.
    /// Only batches sent after the last cut count: the ones already queued
    /// when the rate dropped describe the old rate, and charging each of
    /// them would collapse Auto to its floor while the old queue drains.
    /// (Still losing at all — even on those — holds growth off.)
    mutating func noteTimeout(datagrams: Int, lost: Int, sentUS: UInt64, nowUS: UInt64) {
        guard datagrams >= Self.lossMinDatagrams,
              Double(lost) >= Double(datagrams) * Self.lossFraction else { return }
        lastLossEventUS = nowUS
        if sentUS > lastLossCutUS { lossPending = true }
    }

    /// Bytes the viewer just confirmed.
    mutating func noteDelivered(_ bytes: Int, nowUS: UInt64) {
        deliveredBytes += bytes
        let newest = deliveryCount == 0 ? 0 : deliveryRing[(deliveryHead + deliveryCount - 1) % deliveryRing.count].timeUS
        guard deliveryCount == 0 || nowUS &- newest >= 20_000 else { return }
        if deliveryCount == deliveryRing.count {
            deliveryHead = (deliveryHead + 1) % deliveryRing.count
            deliveryCount -= 1
        }
        deliveryRing[(deliveryHead + deliveryCount) % deliveryRing.count] = (nowUS, deliveredBytes)
        deliveryCount += 1
    }

    /// Confirmed bytes/s over the samples kept (≥ 100 ms of them), however
    /// old: telemetry. The rate decisions use `limitedDeliveryRate`.
    var deliveryRate: Int? { deliveryRate(sinceUS: 0) }

    /// Confirmed bytes/s since the governor became the limit, over at most
    /// the last `deliveryWindowUS` (≥ 100 ms of samples); nil while it isn't
    /// the limit. Only then is delivery a reading of the link: an
    /// app-limited sender's delivery is just what it chose to send, and the
    /// ring's samples can span minutes of a quiet screen. A burst after
    /// one measured 0.9 × that and took the rate to its floor (#143).
    func limitedDeliveryRate(nowUS: UInt64) -> Int? {
        guard limitedSinceUS != 0 else { return nil }
        return deliveryRate(sinceUS: max(limitedSinceUS, nowUS > Self.deliveryWindowUS ? nowUS - Self.deliveryWindowUS : 0))
    }

    private func deliveryRate(sinceUS: UInt64) -> Int? {
        guard deliveryCount >= 2 else { return nil }
        let newest = deliveryRing[(deliveryHead + deliveryCount - 1) % deliveryRing.count]
        for i in 0..<(deliveryCount - 1) {
            let oldest = deliveryRing[(deliveryHead + i) % deliveryRing.count]
            guard oldest.timeUS >= sinceUS else { continue }
            let span = newest.timeUS &- oldest.timeUS
            guard span >= 100_000 else { return nil }
            return Int(UInt64(newest.bytes - oldest.bytes) &* 1_000_000 / span)
        }
        return nil
    }

    /// Bytes confirmed in about the last second: from the newest sample a
    /// second old, else the oldest kept.
    func deliveredInLastSecond(nowUS: UInt64) -> Int {
        guard deliveryCount > 0 else { return 0 }
        var base = deliveryRing[deliveryHead]
        for i in 1..<max(1, deliveryCount) {
            let s = deliveryRing[(deliveryHead + i) % deliveryRing.count]
            guard s.timeUS &+ 1_000_000 <= nowUS else { break }
            base = s
        }
        return deliveredBytes - base.bytes
    }

    /// One encode tick took `durationUS` of real time out of a capture
    /// interval of `intervalUS`.
    mutating func noteEncode(durationUS: UInt64, intervalUS: UInt64) {
        guard intervalUS > 0 else { return }
        let sample = min(Double(durationUS) / Double(intervalUS), 4)
        encodeDuty = encodeDuty.map { $0 * 7 / 8 + sample / 8 } ?? sample
    }

    /// Admission held tiles back this tick: the rate is binding.
    mutating func noteDeferred() {
        deferredSinceAdapt = true
    }

    // MARK: Rate + bucket

    /// Auto-rate decision on a fresh path sample, at most once per
    /// `adaptIntervalUS`; `ceiling` is the transport's pace (sending faster
    /// than the pacer releases only queues on the host), and
    /// `concurrentBytesPerSecond` is proven concurrent video throughput sharing
    /// the bottleneck so per-tile `handoff record` trickles never mistake
    /// tile-only `limitedDeliveryRate` for the whole link's capacity.
    mutating func adapt(nowUS: UInt64, ceiling: Int, concurrentBytesPerSecond: Int = 0) {
        let overloaded = (encodeDuty ?? 0) > Self.dutyOverload
        guard pathSampleFresh || overloaded || lossPending,
              nowUS &- lastAdaptUS >= Self.adaptIntervalUS else { return }
        pathSampleFresh = false
        // The limited stretch: from the decision before the first one with
        // a deferral behind it, until a decision without.
        if !deferredSinceAdapt {
            limitedSinceUS = 0
            isRecoveringFromLossOrClamp = false
        } else if limitedSinceUS == 0 {
            limitedSinceUS = max(lastAdaptUS, 1)
        }
        lastAdaptUS = nowUS
        if lossPending {
            lossPending = false
            if (lastLossCutUS == 0 || nowUS &- lastLossCutUS >= Self.lossHoldUS)
                && (lastDecreaseUS == 0 || nowUS &- lastDecreaseUS >= Self.decreaseHoldUS) {
                let prevRate = autoRate
                lastLossCutUS = nowUS
                lastDecreaseUS = nowUS
                lossCuts += 1
                encodeBound = false
                autoRate = max(Self.minAutoRate, autoRate / 2)
                noteSlowStartExitOrCut(
                    ceilingRate: prevRate,
                    postCutRate: autoRate,
                    isCongestionCut: true,
                    nowUS: nowUS
                )
                if autoRate < Self.initialAutoRate {
                    isRecoveringFromLossOrClamp = true
                }
                deferredSinceAdapt = false
                return
            }
        }
        let queue = queueDelayUS
        let cap = max(Self.minAutoRate, min(Self.maxAutoRate, ceiling))
        if overloaded {
            // The host can't encode what it admits: shrink, but never below
            // `encodeBoundFloor` (2.8 MB/s).
            let floor = min(autoRate, Self.encodeBoundFloor)
            autoRate = max(floor, Int(Double(autoRate) * Self.dutyShrinkFactor))
            encodeBound = true
            deferredSinceAdapt = false
            return
        }
        let encodeHeadroom = (encodeDuty ?? 0) < Self.dutyGrowthCeiling
        if !deferredSinceAdapt && encodeHeadroom { encodeBound = false }
        let decreaseHeld = lastDecreaseUS != 0 && nowUS &- lastDecreaseUS < Self.decreaseHoldUS
        let concurrent = max(0, concurrentBytesPerSecond)
        let concurrentFloor = concurrent > 0
            ? max(Self.minAutoRate, Int((Double(concurrent) * Self.concurrentHeadroomShare).rounded()))
            : Self.minAutoRate
        let severeUS = effectiveQueueSevereUS
        let buildingUS = effectiveQueueBuildingUS
        let healthyUS = effectiveQueueHealthyUS
        if queue > severeUS {
            if !decreaseHeld {
                let notOursWhileConcurrent = concurrent > 0
                    && !deferredSinceAdapt
                    && deliveredInLastSecond(nowUS: nowUS) * 2 < autoRate
                if notOursWhileConcurrent {
                    queueHolds += 1
                } else {
                    // Halve, or straight to what the link just delivered if
                    // that's lower (late ACKs keep it honest under a deep queue)
                    // — a reading only while the governor is the limit, including
                    // proven concurrent video throughput sharing the bottleneck.
                    var next = autoRate / 2
                    if let delivered = limitedDeliveryRate(nowUS: nowUS), delivered > 0 {
                        let effectiveDelivered = delivered + concurrent
                        next = min(next, Int(Double(effectiveDelivered) * Self.drainFactor))
                    }
                    if concurrent > 0 {
                        next = max(next, min(autoRate, concurrentFloor))
                    }
                    let prevRate = autoRate
                    autoRate = next
                    lastDecreaseUS = nowUS
                    noteSlowStartExitOrCut(
                        ceilingRate: prevRate,
                        postCutRate: next,
                        isCongestionCut: true,
                        nowUS: nowUS
                    )
                    encodeBound = false
                    isRecoveringFromLossOrClamp = false
                    severeCuts += 1
                }
            }
        } else if queue > buildingUS {
            if !decreaseHeld {
                if deferredSinceAdapt {
                    let prevRate = autoRate
                    var next: Int
                    if let delivered = limitedDeliveryRate(nowUS: nowUS) {
                        let effectiveDelivered = delivered + concurrent
                        if concurrent > 0 {
                            next = min(Int(Double(autoRate) * Self.drainFactor),
                                       Int(Double(effectiveDelivered) * Self.drainFactor))
                        } else {
                            next = min(autoRate, Int(Double(effectiveDelivered) * Self.drainFactor))
                        }
                    } else {
                        next = Int(Double(autoRate) * Self.drainFactor)
                    }
                    if concurrent > 0 {
                        next = max(next, min(autoRate, concurrentFloor))
                    }
                    autoRate = next
                    lastDecreaseUS = nowUS
                    noteSlowStartExitOrCut(
                        ceilingRate: prevRate,
                        postCutRate: next,
                        isCongestionCut: true,
                        nowUS: nowUS
                    )
                    encodeBound = false
                    isRecoveringFromLossOrClamp = false
                    queueCuts += 1
                } else if deliveredInLastSecond(nowUS: nowUS) * 2 >= autoRate {
                    // App-limited, but sending enough to fill the path.
                    let prevRate = autoRate
                    var next = Int(Double(autoRate) * Self.drainFactor)
                    if concurrent > 0 {
                        next = max(next, min(autoRate, concurrentFloor))
                    }
                    autoRate = next
                    lastDecreaseUS = nowUS
                    noteSlowStartExitOrCut(
                        ceilingRate: prevRate,
                        postCutRate: next,
                        isCongestionCut: true,
                        nowUS: nowUS
                    )
                    encodeBound = false
                    isRecoveringFromLossOrClamp = false
                    queueCuts += 1
                } else {
                    if slowStart {
                        noteSlowStartExitOrCut(
                            ceilingRate: autoRate,
                            postCutRate: autoRate,
                            isCongestionCut: false,
                            nowUS: nowUS
                        )
                    }
                    // A queue we aren't feeding isn't ours to drain: under
                    // half the rate delivered in the last second, cutting a
                    // rate we don't use only lowers the next burst's budget,
                    // and on a jittery path (Wi-Fi power save: an idle
                    // path's latency swings 15–130 ms) growth rarely sees the
                    // clean < 20 ms it needs to win it back. Cut per reading,
                    // a quiet screen walked the rate to its floor in minutes
                    // and a menu then went out over many ticks, torn (#143).
                    // A queue our bursts do build is severe soon enough.
                    queueHolds += 1
                }
            }
        } else if queue < healthyUS && deferredSinceAdapt && encodeHeadroom && !decreaseHeld
                    && (lastLossEventUS == 0 || nowUS &- lastLossEventUS >= Self.growthQuietAfterLossUS)
                    && (lastGrowthUS == 0 || nowUS &- lastGrowthUS >= max(!slowStart && autoRate < 50_000 ? Self.decreaseHoldUS : Self.growthIntervalUS, pathDelayUS)) {
            let nextRate: Int
            if slowStart {
                if let probeCap = slowStartProbeCeiling, autoRate < probeCap {
                    nextRate = min(probeCap, Int(Double(autoRate) * Self.slowStartFactor))
                } else if slowStartProbeCeiling != nil {
                    nextRate = Int(Double(autoRate) * Self.growthFactor)
                } else {
                    nextRate = Int(Double(autoRate) * Self.slowStartFactor)
                }
            } else {
                let factor = autoRate < 50_000 ? 1.10 : Self.growthFactor
                nextRate = Int(Double(autoRate) * factor)
            }
            autoRate = nextRate
            lastGrowthUS = nowUS
            encodeBound = false
            isPostDissolveSelfCapped = false
            if autoRate >= Self.initialAutoRate {
                isRecoveringFromLossOrClamp = false
            }
            let crispBar = rearmTargetBytesPerSecond > 0 ? rearmTargetBytesPerSecond : 6_250_000
            if min(cap, autoRate) >= crispBar {
                lanRearmBackoffShift = 0
                lanRearmedSlowStart = false
                slowStartProbeCeiling = nil
                lastSlowStartExitRate = 0
            }
        }
        autoRate = max(Self.minAutoRate, min(cap, autoRate))
        deferredSinceAdapt = false
    }

    /// Refill for the time since the last call (at most 2 s' worth).
    mutating func refill(nowUS: UInt64, limit: RateLimit) {
        if lastRefillUS == 0 {
            lastRefillUS = nowUS
            return
        }
        let dt = nowUS &- lastRefillUS
        lastRefillUS = nowUS
        guard dt > 0 else { return }
        let refill = Int(min(dt, 2_000_000)) * rate(limit) / 1_000_000
        tokens = min(tokens + refill, bucketCapacity(limit))
    }

    /// A quarter-second of the current rate: a LAN (rate climbs within
    /// ~0.5 s) still takes a full-screen change in one burst; a thin link
    /// gets paced instead of seconds of network queue.
    func bucketCapacity(_ limit: RateLimit) -> Int {
        if fastLinkStart { return Self.bucketCap }
        let floorBucket = max(2_048, min(Self.minBucket, admissionEstimate))
        return min(Self.bucketCap, max(floorBucket, Int(Double(rate(limit)) * Self.bucketSeconds)))
    }

    /// Settlement: admission deducted estimates from a scratch budget; the
    /// real spend is the packed batch. Debt is allowed (an overshooting
    /// batch borrows from future refill) but bounded, and the per-tile
    /// estimate tracks reality so admission counts stay honest across codec
    /// mixes (RAW vs delta/REF).
    mutating func settle(batchBytes: Int, tilesSent: Int) {
        tokens = max(tokens - batchBytes, -Self.bucketCap)
        // (Debt stays bounded by the ceiling: an overshooting batch is paid
        // back at the rate, however low.)
        if tilesSent > 0 {
            tileEstimate = 0.9 * tileEstimate + 0.1 * Double(batchBytes) / Double(tilesSent)
        }
    }

    private var effectiveQueueHealthyUS: UInt64 {
        guard autoRate < 50_000 else { return Self.queueHealthyUS }
        return min(90_000, max(Self.queueHealthyUS, UInt64(1_500 * 1_000_000 / max(1, autoRate))))
    }

    private var effectiveQueueBuildingUS: UInt64 {
        guard autoRate < 50_000 else { return Self.queueBuildingUS }
        return min(180_000, max(Self.queueBuildingUS, UInt64(3_000 * 1_000_000 / max(1, autoRate))))
    }

    private var effectiveQueueSevereUS: UInt64 {
        guard autoRate < 50_000 else { return Self.queueSevereUS }
        return min(350_000, max(Self.queueSevereUS, UInt64(6_000 * 1_000_000 / max(1, autoRate))))
    }

    /// Clamps `autoRate` when the video stream or `LinkEstimate` has already
    /// proven the path drains slower than `autoRate`, preventing an initial
    /// multi-second tile burst upon dissolve or Rung 2 tile fallback.
    mutating func clampToMeasuredDrain(bytesPerSecond: Int, nowUS: UInt64) {
        guard !fastLinkStart else { return }
        let target = max(Self.minAutoRate, Int(Double(max(0, bytesPerSecond)) * Self.drainFactor))
        guard slowStart || target * 2 < autoRate else { return }
        let prevRate = autoRate
        autoRate = target
        noteSlowStartExitOrCut(
            ceilingRate: min(prevRate, max(target, bytesPerSecond)),
            postCutRate: target,
            isCongestionCut: true,
            nowUS: nowUS
        )
        encodeBound = false
        isRecoveringFromLossOrClamp = target < Self.initialAutoRate
        lastDecreaseUS = nowUS
        tokens = min(tokens, max(2_048, Int(Double(autoRate) * Self.bucketSeconds)))
    }

    /// Re-floors `tileEstimate` when a dissolved video region queues full-tile
    /// repaints after a stretch of tiny `DELTA` / `CACHE REF` batches.
    mutating func prepareForPostDissolveRepaint() {
        guard !fastLinkStart else { return }
        if tileEstimate < Self.postDissolveMinTileEstimate {
            tileEstimate = Self.postDissolveMinTileEstimate
        }
    }

    /// Reconciles `autoRate` and pre-accumulated burst `tokens` when a video region
    /// dissolves on a WAN or measured-capacity path (`LinkEstimate`, `vlink`, or `link rx`):
    /// - Caps an unmeasured `10–50 MB/s` (`80–400 Mbps`) slow-start / idle `autoRate` down
    ///   to `linkBytesPerSecond` before `LinkEstimate` or path-delay min-filters engage.
    /// - Restores a video-starved `autoRate` (e.g. after per-tile handoffs backed off
    ///   behind active video's `60 ms` target queue) up to `floorBytesPerSecond` once video
    ///   stops so post-dissolve repaints don't crawl at `0.0–0.1 MB/s`.
    /// Leaves `lastDecreaseUS` untouched on downward cap (and cleared on upward restore) so
    /// a faster path can probe upward smoothly once clean ACKs confirm `< 20 ms` queue.
    mutating func capForPostDissolve(
        linkBytesPerSecond: Int,
        floorBytesPerSecond: Int = 0,
        burstUS: Int,
        limit: RateLimit = .auto,
        nowUS: UInt64
    ) {
        guard !fastLinkStart else { return }
        prepareForPostDissolveRepaint()
        let target = max(Self.minAutoRate, min(Self.maxAutoRate, linkBytesPerSecond))
        let floorTarget = floorBytesPerSecond > 0
            ? max(Self.minAutoRate, min(target, floorBytesPerSecond))
            : 0
        let crispBar = rearmTargetBytesPerSecond > 0 ? rearmTargetBytesPerSecond : 6_250_000
        if autoRate > target {
            let selfCappedOnCleanPath = queueDelayUS < Self.queueHealthyUS && !isInLossHold(nowUS: nowUS)
            autoRate = target
            if slowStart || lanRearmedSlowStart {
                noteSlowStartExitOrCut(
                    ceilingRate: target,
                    postCutRate: target,
                    isCongestionCut: target < crispBar,
                    nowUS: nowUS
                )
            }
            isPostDissolveSelfCapped = selfCappedOnCleanPath
            encodeBound = false
            limitedSinceUS = 0
        } else if floorTarget > 0, autoRate < floorTarget {
            autoRate = floorTarget
            isPostDissolveSelfCapped = false
            if slowStart {
                noteSlowStartExitOrCut(
                    ceilingRate: target,
                    postCutRate: floorTarget,
                    isCongestionCut: false,
                    nowUS: nowUS
                )
            }
            encodeBound = false
            if autoRate >= Self.initialAutoRate {
                isRecoveringFromLossOrClamp = false
            }
            limitedSinceUS = 0
            lastDecreaseUS = 0
        } else if slowStart, autoRate >= target {
            noteSlowStartExitOrCut(
                ceilingRate: target,
                postCutRate: autoRate,
                isCongestionCut: false,
                nowUS: nowUS
            )
        }
        if lastRefillUS != 0, nowUS > lastRefillUS {
            let dt = nowUS &- lastRefillUS
            let added = Int(min(dt, 2_000_000)) * rate(limit) / 1_000_000
            tokens = min(tokens + added, bucketCapacity(limit))
        }
        let burstCap = max(admissionEstimate, Int(Int64(rate(limit)) * Int64(max(0, burstUS)) / 1_000_000))
        tokens = min(tokens, burstCap)
        if nowUS > lastRefillUS {
            lastRefillUS = nowUS
        }
    }

    /// Restores a video-starved `autoRate` up to `floorBytesPerSecond` when dissolving on
    /// a low-RTT uncongested LAN/Wi-Fi path that needs no upper rate ceiling.
    /// Preserves `slowStart` (and the quarter-second slow-start burst bucket) when
    /// `preserveSlowStart` is true and the governor has not backed off so `CrispMotionGate`
    /// stays eligible after a calm cold-start video dissolve (§4.6, §4.9), while exiting
    /// `slowStart` into `1.25×` probing if video already measured a `< 50 Mbit/s` bottleneck.
    mutating func restoreForPostDissolve(
        floorBytesPerSecond: Int,
        burstUS: Int,
        preserveSlowStart: Bool = true,
        limit: RateLimit = .auto,
        nowUS: UInt64
    ) {
        guard !fastLinkStart else { return }
        let floorTarget = max(Self.minAutoRate, min(Self.maxAutoRate, floorBytesPerSecond))
        if !preserveSlowStart, slowStart {
            noteSlowStartExitOrCut(
                ceilingRate: max(autoRate, floorTarget),
                postCutRate: max(autoRate, floorTarget),
                isCongestionCut: false,
                nowUS: nowUS
            )
        }
        guard autoRate < floorTarget else {
            if !slowStart {
                let burstCap = max(admissionEstimate, Int(Int64(rate(limit)) * Int64(max(0, burstUS)) / 1_000_000))
                tokens = min(tokens, burstCap)
            }
            return
        }
        autoRate = floorTarget
        encodeBound = false
        if autoRate >= Self.initialAutoRate {
            isRecoveringFromLossOrClamp = false
        }
        limitedSinceUS = 0
        lastDecreaseUS = 0
        if lastRefillUS != 0, nowUS > lastRefillUS {
            let dt = nowUS &- lastRefillUS
            let added = Int(min(dt, 2_000_000)) * rate(limit) / 1_000_000
            tokens = min(tokens + added, bucketCapacity(limit))
        }
        if !slowStart {
            let burstCap = max(admissionEstimate, Int(Int64(rate(limit)) * Int64(max(0, burstUS)) / 1_000_000))
            tokens = min(tokens, burstCap)
        } else {
            tokens = min(tokens, bucketCapacity(limit))
        }
        if nowUS > lastRefillUS {
            lastRefillUS = nowUS
        }
    }

    /// Re-arms `slowStart` on a confirmed uncongested `< 10 ms` LAN path when an earlier
    /// transient queue/cap exit left `autoRate` stranded between `initialAutoRate` (`2 MB/s`)
    /// and `minCrispBytesPerSecond` (`6.25 MB/s`) for at least `currentLanSlowStartRearmUS`
    /// (`10 → 20 → 40 → 60 s` exponential backoff, capped by `lastSlowStartExitRate`).
    mutating func rearmUncongestedLANSlowStartIfNeeded(
        minCrispBytesPerSecond: Int,
        nowUS: UInt64
    ) {
        let holdAnchorUS = max(lastDecreaseUS, lastSlowStartExitUS)
        let requiredHoldUS = currentLanSlowStartRearmUS
        guard !fastLinkStart,
              !slowStart,
              !isEncodeBound,
              !isRecoveringFromLossOrClamp,
              autoRate >= Self.initialAutoRate,
              autoRate < minCrispBytesPerSecond,
              queueDelayUS < Self.queueHealthyUS,
              !isInLossHold(nowUS: nowUS),
              holdAnchorUS != 0,
              nowUS >= holdAnchorUS,
              nowUS &- holdAnchorUS >= requiredHoldUS
        else { return }
        slowStart = true
        lanRearmedSlowStart = true
        rearmTargetBytesPerSecond = minCrispBytesPerSecond
        if lastSlowStartExitRate > 0 {
            slowStartProbeCeiling = max(autoRate, min(minCrispBytesPerSecond, lastSlowStartExitRate))
        } else {
            slowStartProbeCeiling = nil
        }
    }
}
