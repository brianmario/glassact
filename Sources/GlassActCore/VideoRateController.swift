/// Host video send control: how much encoded video may wait in the
/// transport, and what bitrate the encoder should aim for — both from the
/// rate the video stream actually drains at, so a thin link costs framerate
/// and sharpness instead of seconds of lag.
///
/// Why time, not bytes: a byte gate (say 4 MB, 512 KB once SRTT > 50 ms,
/// of unsent video) is not a lag bound — at the 2.5 Mbps an airport Wi-Fi
/// link carries, 512 KB is ~1.6 s, enough for 1.6–2.2 s p50 glass-to-glass
/// for 30 s at a stretch. The transport's backlog count is accurate
/// (VideoSendGateTests: it matches the stream's own
/// sentApplicationByteCount to within a frame); a byte limit is what fails
/// (BENCHMARKS 'Video send gate: time at the drain rate, not bytes').
///
/// - Drain rate: bytes that left the transport per window, i.e. handed −
///   Δbacklog. Only a window that stayed backlogged measures the link (the
///   congestion controller was the limit); an app-limited window is a lower
///   bound and can only raise the estimate.
/// - Gate: submit a frame only while the backlog is under
///   `rate × targetQueueUS` (floor `minQueueBytes`, so a link estimated too
///   low still moves) — newest-wins skips the rest.
/// - Network queue: the transport's smoothed − minimum RTT. Above
///   `queueHighUS` the link is buffering what we already sent: back the
///   estimate off; below `queueLowUS` on an app-limited window, probe up.
/// - Send budget: a token bucket at the estimate (burst `burstUS` of it).
///   The backlog limit alone keeps QUIC fed, and QUIC then fills the
///   bottleneck's buffer (relay test: 130–170 ms standing); handing bytes
///   no faster than the link drains them is what lets that queue empty. A
///   burst (an IDR) is paid back by skipped frames, not by queueing.
/// - Encoder bitrate cap: `capFraction` of the estimate, so the encoder
///   aims under the link and the budget rarely binds.
///
/// Engine-queue confined; plain value type, deterministic for tests.
public struct VideoRateController: Sendable {
    public static let windowUS: UInt64 = 250_000
    public static let targetQueueUS = 60_000
    public static let minQueueBytes = 16_384
    /// Before a first measurement. Small: it only decides whether the NEXT
    /// frame may go on top of what's queued — any single frame (an IDR)
    /// is submitted whenever the backlog is under it — and whatever it lets
    /// pile up is startup lag on a thin link (256 KB = 0.8 s at 2.5 Mbps).
    public static let initialQueueBytes = 64 << 10
    public static let queueHighUS: UInt64 = 60_000
    public static let queueLowUS: UInt64 = 30_000
    public static let capFraction = 0.85
    public static let burstUS = 100_000
    public static let probeFactor = 1.03
    /// CUBIC-style recovery: without it, after a brief network hiccup the
    /// cap sits at 0.3 Mbit/s and takes ~60 s to climb back to 2.6 at the
    /// gentle 1.03/window. `pushbackRate` (CUBIC's W_max) is the
    /// rate the link last pushed back at; a cut that lands below
    /// `recoveryEnter` of it (a hiccup — the normal saw-tooth never cuts
    /// that deep) probes at `recoveryProbeFactor` until `recoveryExit` of
    /// it, then gently. (A "best clean rate" memory instead would be inflated
    /// by startup bursts and overshoot every cycle: relay p95 60 → 134–430 ms.)
    public static let recoveryProbeFactor = 1.15
    public static let recoveryEnter = 0.4
    public static let recoveryExit = 0.7
    /// Half-life of the pushback memory, in 250 ms windows (~60 s).
    public static let pushbackDecayPerWindow = 0.9971
    /// Backoff scales with the queue: 0.85× at the threshold, down to 0.5×
    /// (a first estimate can read ~2× the link — it measures QUIC's opening
    /// burst into the bottleneck's buffer — and fixed 0.85 steps would take
    /// 3 s).
    public static let backoffFactor = 0.85
    public static let minBackoffFactor = 0.5
    /// Smoothed RTT trails the queue by a few RTTs: one backoff per this,
    /// or a draining queue would be charged again and again.
    public static let backoffHoldUS: UInt64 = 300_000
    /// 300 kbps: below this HEVC screen content is not worth showing.
    public static let minRate = 37_500
    /// 80 kbps: Hybrid AV1 ultra-thin floor (with ½×½ `ReducedFrames` + `maxQindex 192`
    /// and 12–15 fps coalesced motion, usable screen updates fit below a 200 kbps shaper).
    public static let hybridMinRate = 10_000
    /// Active lower floor in bytes/s (`minRate` for HEVC/GSC4; `hybridMinRate` for Hybrid AV1).
    public var minRateBytesPerSecond: Int = VideoRateController.minRate
    /// The 4:2:0 encoder's own ceiling (20 Mbps) — no point estimating past it.
    public static let maxRate = 2_500_000
    /// Single-region 4:4:4 `GSC4` ceiling (40 Mbps = 5.0 MB/s, matching 2-region
    /// spatial tandem so Retina/5K 4:4:4 `GSC4` can utilize 25–40 Mbps links
    /// without hitting a 20 Mbps / `vcap 17.00 Mbps` wall).
    public static let gsc4MaxRate = 5_000_000
    /// Active upper ceiling in bytes/s; defaults to `maxRate` (20 Mbps) for a
    /// single 4:2:0 region and rises to 40 Mbps for 2-region tandem or single-region `GSC4`.
    public var maxRateBytesPerSecond: Int = VideoRateController.maxRate
    /// Startup: until the link is measured, the encoder is capped here
    /// instead of running at its 20 Mbps base (on a phone tether, a first
    /// keyframe and the frames behind it sized for 20 Mbps queue in the path
    /// and the first picture shows ~1.5 s behind capture — 3 fps and 262 ms
    /// SRTT for the first seconds; BENCHMARKS 'Video startup: 3 Mbit/s cap
    /// until the link is measured').
    public static let startupCapBps = 3_000_000
    /// While unmeasured, a clean window that actually used the startup cap
    /// raises it by this (3 → 20 Mbps in ~2 s of motion). The first
    /// pushback measures the link and the normal controller takes over; a
    /// link that never pushes back reaches the ceiling and runs uncapped.
    public static let startupProbeFactor = 1.25
    /// Faster startup ramp factor (`1.35×` per 250 ms clean window) once the path has already
    /// cleared `6 Mbps` with zero backlog and `< 15 ms` standing queue, reaching `20–40 Mbps`
    /// rapidly without overshooting `20–25 Mbps` Wi-Fi/WAN buffers in a single step.
    public static let fastStartupProbeFactor = 1.35
    /// Upper ceiling (`12 Mbps`) for partial-screen (`< 25 %` cap utilization) startup probing so
    /// partial desktop motion unlocks `GSC4` `4:4:4` (`6 Mbps`) and key boost (`10 Mbps`) without
    /// ever clearing `startupCap` to `nil` (`40 Mbps`) before multi-megabit traffic is tested.
    public static let partialStartupProbeCeilingBps = 12_000_000
    /// Minimum active send rate (`150 kbps` = `18,750 B/s`) required for partial-screen desktop
    /// motion to probe `startupCap` upward below the `25 %` full-screen utilization bar, keeping
    /// static desktops and blinking carets pinned at `3 Mbps`.
    public static let minPartialStartupSendBytesPerSecond = 18_750

    /// Drain estimate, bytes/s; 0 until the first backlogged window.
    public private(set) var rate = 0
    /// Backlogged windows so far: each is a reading of what the link itself
    /// carries (the send queue never emptied, so the link, not the screen,
    /// set the pace). `rate` alone isn't that evidence: a backoff from the
    /// startup cap sets it with no backlog at all.
    public private(set) var linkMeasurements = 0
    /// The last backlogged window's drain, bytes/s.
    public private(set) var lastLinkDrain = 0
    public private(set) var backoffs = 0
    /// The rate the link last pushed back at (bytes/s, decaying).
    public private(set) var pushbackRate = 0.0
    public private(set) var recovering = false
    /// The rate grew (a probe) since the last backoff — so a backoff now is
    /// the link pushing back on a probe, not the old queue still draining.
    private var grewSinceBackoff = false
    /// What was being sent in the last app-limited window (bytes/s).
    private var lastSentRate = 0
    /// Encoder cap before the first measurement (bits/s); nil once the
    /// ramp reaches the encoder's ceiling.
    public private(set) var startupCap: Int? = VideoRateController.startupCapBps

    /// Over the link's proven capacity (`LinkEstimate`, what the viewer
    /// received while the path was queued), the most the estimate may
    /// reach. Under 1: the encoder aims at `capFraction` of it, and tiles
    /// share the link (BENCHMARKS "Link estimate from the viewer: a fresh
    /// queue and a capacity ceiling"; 0.8 cost frames for little latency).
    public static let linkHeadroom = 0.9

    /// Bytes/s handed in each of the last 4 windows (~1 s).
    private var offeredRing = [Int](repeating: 0, count: 4)
    private var offeredRingNext = 0
    /// Active 250 ms video observation windows remaining (`16` = `4.0 s`) during which a
    /// post-dissolve tile-burst standing queue is ignored by `notOurs` while `rate == 0`.
    public static let postDissolveNotOursWindows = 16
    private var postDissolveGraceWindowsRemaining = 0
    private var windowStartUS: UInt64 = 0
    private var windowStartBacklog = 0
    private var windowHanded = 0
    private var windowAlwaysBacklogged = true
    private var lastBackoffUS: UInt64 = 0
    /// Engine timestamp of the most recent backlogged window, queue backoff, or drain clamp (`0` = none).
    public private(set) var lastLinkPressureUS: UInt64 = 0
    private var tokens = 0
    private var tokensAtUS: UInt64 = 0
    /// Keep a full second of queue readings even at 120 Hz. The filter
    /// still expires readings by timestamp when capture slows or stops.
    private var queueRing = [(UInt64, UInt64)](repeating: (0, 0), count: 128)
    private var queueRingNext = 0
    /// The queue signal is the MINIMUM reading over this window: a queue
    /// that stands shows in every sample; cellular jitter doesn't (the
    /// tile governor filters the same way). Used before the link is
    /// measured — a raw spike must not install a cap on a fast link.
    public static let queueFilterUS: UInt64 = 1_000_000
    /// The same filter while the startup ramp probes: ~6 readings.
    public static let rampQueueFilterUS: UInt64 = 100_000


    public init() {}

    /// Bytes just handed to the transport's video channel.
    public mutating func noteHanded(_ bytes: Int) {
        windowHanded += bytes
        tokens -= bytes
    }

    /// Once per video tick. `networkQueueUS` = transport smoothed − min RTT
    /// (nil if the transport has no RTT view); `freshQueueUS`, the latest
    /// PING's reading, for cuts only (nil: none). `linkCapacity`: what the
    /// link has proven it delivers (bytes/s, `LinkEstimate`; 0 unknown).
    /// `inFlightBytes`: real unacknowledged video bytes on the wire (nil when
    /// unsupported by a mock transport), used to clear phantom negative token
    /// debt once a keyframe burst has actually drained on a clean path.
    /// Returns true when `rate` changed (the caller re-applies the encoder
    /// cap).
    @discardableResult
    public mutating func observe(nowUS: UInt64, backlogBytes: Int, networkQueueUS: UInt64?,
                                 freshQueueUS: UInt64? = nil, linkCapacity: Int = 0,
                                 inFlightBytes: Int? = nil) -> Bool {
        if rate > 0, nowUS > tokensAtUS {
            let burst = max(effectiveMinQueueBytes, rate * Self.burstUS / 1_000_000)
            tokens = min(burst, tokens + Int((nowUS - tokensAtUS) * UInt64(rate) / 1_000_000))
        }
        let liveQueueUS = freshQueueUS.map { min(networkQueueUS ?? 0, $0) } ?? (networkQueueUS ?? 0)
        if rate > 0, let inFlight = inFlightBytes, tokens <= 0,
           liveQueueUS < effectiveQueueLowUS {
            let clampedInFlight = max(0, inFlight)
            tokens = max(tokens, clampedInFlight == 0 ? 1 : -clampedInFlight)
        }
        tokensAtUS = nowUS
        if let q = networkQueueUS {
            queueRing[queueRingNext] = (max(nowUS, 1), q)
            queueRingNext = (queueRingNext + 1) % queueRing.count
        }
        if windowStartUS == 0 {
            startWindow(nowUS, backlogBytes)
            return false
        }
        if backlogBytes == 0 { windowAlwaysBacklogged = false }
        guard nowUS >= windowStartUS, nowUS - windowStartUS >= Self.windowUS else { return false }
        let elapsed = nowUS - windowStartUS
        let drained = max(0, windowHanded - (backlogBytes - windowStartBacklog))
        let sample = Int(UInt64(drained) &* 1_000_000 / max(elapsed, 1))
        let backlogged = windowAlwaysBacklogged && windowStartBacklog > 0 && backlogBytes > 0
        let old = rate
        let oldStartup = startupCap
        // Measured link: the raw reading — any filter delays the backoff
        // (relay rig p95 54 → 156–475 ms even at a 300 ms window).
        // Unmeasured: the jitter-filtered one, since acting on it installs
        // the first cap at all.
        // Startup ramp in progress (grown past its first step): a queue that
        // stands now is the link pushing back on the ramp's own probe — the
        // 1 s filter's lag would let the ramp fill the bottleneck's buffer (relay
        // rig p95 57–67 → 422–486 ms). A short filter still ignores
        // single-reading jitter spikes.
        let ramping = rate == 0 && startupCap.map { $0 > Self.startupCapBps } ?? true
        let queue = rate > 0 ? (networkQueueUS ?? 0)
            : standingQueueUS(nowUS: nowUS, window: ramping ? Self.rampQueueFilterUS : Self.queueFilterUS)
        // Cuts on the fresher reading too: the smoothed one stays high for
        // ~20 s after a burst drains and keeps cutting a starved stream.
        // Growth keeps the smoothed one alone: a PING can land between
        // bursts and read an empty queue the link is filling (10 Mbit/s
        // scroll-win: the startup ramp ran to 17.9 Mbit/s on it).
        let cutQueue = freshQueueUS.map { min(queue, $0) } ?? queue
        // A queue we aren't feeding isn't ours to drain: with nothing backed
        // up here and well under half the rate handed, cutting again only
        // walks the cap to the floor (measured: a 6 s queue at a quiet connect)
        // — hold instead. A burst that does queue backs up and cuts.
        // Over the last second, not this window: a queue in the path holds
        // what was sent up to its own depth ago, and right after a cut the
        // gate makes the current window look quiet (relay rig p95 59–64 →
        // 79–137 ms judging by one window).
        let offered = Int(UInt64(max(0, windowHanded)) &* 1_000_000 / max(elapsed, 1))
        offeredRing[offeredRingNext] = offered
        offeredRingNext = (offeredRingNext + 1) % offeredRing.count
        let peakOffered = offeredRing.max() ?? 0
        let notOurs: Bool
        if backlogged {
            notOurs = false
        } else if rate > 0 {
            notOurs = peakOffered * 2 < rate
        } else if ramping || postDissolveGraceWindowsRemaining > 0 {
            // Once the path has ramped above 3 Mbps (`ramping`) or within the bounded post-dissolve
            // grace window (`postDissolveGraceWindowsRemaining`), a standing queue built by a
            // post-dissolve tile flood while video offered < 25 % of the active ceiling is not
            // video's queue to drain, while an unproven cold-start connect still caps on a standing tether queue.
            let activeCap = max(1, startupCap ?? (maxRateBytesPerSecond * 8))
            notOurs = peakOffered * 8 * 4 < activeCap
        } else {
            notOurs = false
        }
        if postDissolveGraceWindowsRemaining > 0 {
            postDissolveGraceWindowsRemaining -= 1
        }
        let highUS = effectiveQueueHighUS
        let lowUS = effectiveQueueLowUS
        // On a real QUIC transport (`inFlightBytes != nil`), the very first 100 KB+ cold-start
        // keyframe starts behind QUIC's ~12 KB initial `cwnd`: if 1–2 slow-start RTTs take
        // >= 250 ms during a Wi-Fi radio wake/scan while `networkQueueUS < queueLowUS` (0 standing
        // queue), `streamUnsent` stays non-zero with < 32 KB drained purely while waiting on ACKs
        // to open `cwnd`. Do not lock `rate` onto that initial-`cwnd` quantum as a sub-Mbps link.
        let unqueuedInitialCwndRamp = rate == 0
            && inFlightBytes != nil
            && (networkQueueUS ?? 0) < Self.queueLowUS
            && drained < 2 * Self.minQueueBytes
        if cutQueue > highUS, rate > 0 || sample > 0, !notOurs {
            guard nowUS &- lastBackoffUS >= Self.backoffHoldUS else {
                startWindow(nowUS, backlogBytes)
                return false
            }
            lastBackoffUS = nowUS
            lastLinkPressureUS = max(nowUS, 1)
            // The network is holding what we sent: whatever the drain says,
            // deliver less until it empties. Unmeasured (the host's send
            // queue never backed up — e.g. a 150 ms tether: `vlink
            // unmeasured`, queue standing at 80–100 ms): start from what is
            // being sent, so the encoder gets a cap at all.
            let excess = Double(cutQueue - highUS) / 1_000_000
            // With a startup cap in force, cut from the cap: a quiet screen
            // sends far less than it allows, and cutting from that (~27 KB/s
            // at a connect with a 200 ms queue) would land on the 0.3 Mbit/s
            // floor and take minutes to probe back.
            let base = rate > 0 ? rate : max(sample, (startupCap ?? 0) / 8)
            // A pushback on a probe (or the first one) sets W_max. Repeated
            // cuts while a hiccup's queue drains don't: they would erase the
            // memory the recovery needs.
            if grewSinceBackoff || pushbackRate == 0 { pushbackRate = Double(base) }
            grewSinceBackoff = false
            rate = Int(Double(base) * max(Self.minBackoffFactor, Self.backoffFactor - excess * 2))
            if old == 0 { tokens = 0 }
            backoffs += 1
        } else if backlogged && !unqueuedInitialCwndRamp {
            linkMeasurements += 1
            lastLinkDrain = sample
            lastLinkPressureUS = max(nowUS, 1)
            rate = rate == 0 ? sample : (rate * 3 + sample) / 4
            if old == 0 { tokens = 0 }
            // A first measurement (or a drain that halves the rate) taken in
            // a stall: remember what was being sent (or the active startup cap)
            // before it so CUBIC recovery can climb back once the stall clears.
            if old == 0 || rate * 2 < old {
                let reference = old == 0 ? max(lastSentRate, (startupCap ?? 0) / 8) : max(old, lastSentRate)
                pushbackRate = max(pushbackRate, Double(reference))
            }
        } else if rate > 0 {
            // App-limited: the link carried everything offered. A lower
            // bound — raise to it, and probe past it while the path is clean
            // and actually in use (an idle screen proves nothing; 25 % of `rate`
            // admits encoders aiming at 40 % of `cap` = 34 % of `rate`). Never the
            // first estimate: until a backlogged window measures the link,
            // there is nothing to gate against (a link that never backlogs
            // is never throttled).
            let used = sample * 4 >= rate
            rate = max(rate, sample)
            lastSentRate = sample
            if used, queue < lowUS {
                rate = Int(Double(rate) * (recovering ? Self.recoveryProbeFactor : Self.probeFactor))
                grewSinceBackoff = true
            }
        }
        if rate == 0 {
            lastSentRate = sample
            // Startup ramp: a clean path carrying at least a quarter of the cap
            // (or >= 16.7 % active partial-screen desktop motion above 150 kbps up to
            // `partialStartupProbeCeilingBps` = 12 Mbps when outbound backlog is 0 and
            // queue < 15 ms, so partial-screen motion unlocks `4:4:4` + key boost while
            // static/caret screens stay at 3 Mbit/s and untested high rates stay bounded).
            // Growth also needs a clean RAW reading: it must stop the window
            // a queue starts to show, before any filter agrees.
            if let cap = startupCap, !backlogged, (networkQueueUS ?? 0) < Self.queueLowUS,
               queue < Self.queueLowUS {
                let rawQueueUS = networkQueueUS ?? 0
                let ultraClean = backlogBytes == 0 && rawQueueUS < Self.queueLowUS / 2 && queue < Self.queueLowUS / 2
                let peakBytes = max(sample, peakOffered)
                let fullQuarterUsed = sample * 8 * 4 >= cap
                let usedEnough: Bool
                if fullQuarterUsed {
                    usedEnough = true
                } else if ultraClean,
                          cap < Self.partialStartupProbeCeilingBps,
                          sample >= Self.minPartialStartupSendBytesPerSecond {
                    usedEnough = peakBytes * 8 * 6 >= cap
                } else {
                    usedEnough = false
                }
                if usedEnough {
                    let factor = (cap >= 6_000_000 && ultraClean)
                        ? Self.fastStartupProbeFactor
                        : Self.startupProbeFactor
                    var next = Int(Double(cap) * factor)
                    if !fullQuarterUsed {
                        next = min(next, Self.partialStartupProbeCeilingBps)
                    }
                    startupCap = next >= maxRateBytesPerSecond * 8 ? nil : next
                }
            }
        }
        // What the viewer has actually received bounds every reading taken
        // here: on a deep buffer, bytes leave the host faster than the link
        // carries them. Applied after the startup ramp so clean windows never
        // probe 1.25× past a proven `LinkEstimate` or clear `startupCap` to nil.
        if rate > 0, linkCapacity > 0 { rate = min(rate, Int(Double(linkCapacity) * Self.linkHeadroom)) }
        if rate == 0, linkCapacity > 0 {
            let capFromLink = max(minRateBytesPerSecond * 8,
                                  Int(Double(linkCapacity * 8) * Self.linkHeadroom))
            if capFromLink < maxRateBytesPerSecond * 8 {
                startupCap = min(startupCap ?? Int.max, capFromLink)
            }
        }
        if rate > 0 { rate = min(maxRateBytesPerSecond, max(minRateBytesPerSecond, rate)) }
        // Recovery mode: entered by a cut deep below the pushback rate (a
        // hiccup), left once most of the way back.
        pushbackRate *= Self.pushbackDecayPerWindow
        if rate > 0 && pushbackRate > 0 {
            if Double(rate) < pushbackRate * Self.recoveryEnter && (old == 0 || rate < old) { recovering = true }
            if Double(rate) >= pushbackRate * Self.recoveryExit { recovering = false }
        }
        startWindow(nowUS, backlogBytes)
        return rate != old || (rate == 0 && startupCap != oldStartup)
    }

    /// Min of the readings in the last `window` µs (0 with none).
    private func standingQueueUS(nowUS: UInt64, window: UInt64) -> UInt64 {
        var m = UInt64.max
        for (t, q) in queueRing where t != 0 && nowUS &- t <= window { m = min(m, q) }
        return m == .max ? 0 : m
    }

    /// Why the send gate admitted or withheld a frame.
    public enum FrameGate: Equatable, Sendable {
        /// Transport backlog and pacing budget both have room.
        case allow
        /// Real unsent bytes in the transport reached `queueLimitBytes`: the
        /// path itself is backing up (`hostLimited` + bandwidth pressure).
        case backlog
        /// Transport backlog is under `queueLimitBytes`; withheld only by
        /// self-imposed pacing (the token bucket or estimated bytes already in
        /// flight inside an async encoder). Must not mark `hostLimited` or
        /// bandwidth pressure, or the sender ratchets its own ceiling down.
        case pacing
    }

    /// Gate decision for submitting a new frame with `backlogBytes` unsent in
    /// the transport and `pendingBytes` estimated bytes already in flight
    /// inside an async encoder.
    public func frameGate(backlogBytes: Int, pendingBytes: Int = 0) -> FrameGate {
        if backlogBytes >= queueLimitBytes { return .backlog }
        if rate > 0 {
            let pending = max(0, pendingBytes)
            if tokens - pending <= 0 || backlogBytes + pending >= queueLimitBytes {
                return .pacing
            }
        }
        return .allow
    }

    /// May a new frame be submitted with `backlogBytes` still unsent and
    /// `pendingBytes` estimated in flight inside an async encoder?
    public func allowsFrame(backlogBytes: Int, pendingBytes: Int = 0) -> Bool {
        frameGate(backlogBytes: backlogBytes, pendingBytes: pendingBytes) == .allow
    }

    /// Non-mutating pre-check matching what `frameGate(backlogBytes:pendingBytes:)` will return
    /// after `observe(nowUS:...)` refills tokens up to `nowUS`. Lets 100 Hz timer ticks
    /// (`HostEngine.tick`) wake a deferred trailing frame as soon as pacing/backlog clears
    /// without inflating skip counters or quality-pressure windows while still gated.
    public func wouldAllowFrame(
        nowUS: UInt64,
        backlogBytes: Int,
        pendingBytes: Int = 0,
        networkQueueUS: UInt64? = nil,
        freshQueueUS: UInt64? = nil,
        inFlightBytes: Int? = nil
    ) -> Bool {
        if backlogBytes >= queueLimitBytes { return false }
        guard rate > 0 else { return true }
        var projectedTokens = tokens
        if nowUS > tokensAtUS {
            let burst = max(effectiveMinQueueBytes, rate * Self.burstUS / 1_000_000)
            projectedTokens = min(burst, projectedTokens + Int((nowUS - tokensAtUS) * UInt64(rate) / 1_000_000))
        }
        let liveQueueUS = freshQueueUS.map { min(networkQueueUS ?? 0, $0) } ?? (networkQueueUS ?? 0)
        if let inFlight = inFlightBytes, projectedTokens <= 0,
           liveQueueUS < effectiveQueueLowUS {
            let clampedInFlight = max(0, inFlight)
            projectedTokens = max(projectedTokens, clampedInFlight == 0 ? 1 : -clampedInFlight)
        }
        let pending = max(0, pendingBytes)
        if projectedTokens - pending <= 0 || backlogBytes + pending >= queueLimitBytes {
            return false
        }
        return true
    }

    /// True when the video path saw a backlogged window, queue backoff, or drain clamp within `withinUS`.
    public func wasRecentlyLinkPressured(nowUS: UInt64, withinUS: UInt64) -> Bool {
        lastLinkPressureUS != 0 && lastLinkPressureUS <= nowUS && nowUS - lastLinkPressureUS <= withinUS
    }

    public var queueLimitBytes: Int {
        if rate > 0 {
            return max(effectiveMinQueueBytes, rate * Self.targetQueueUS / 1_000_000)
        }
        // Start at `initialQueueBytes` (64 KB) while `startupCap` is still low,
        // so a thin link never piles up startup lag; once the clean startup ramp
        // proves higher headroom (> 8.7 Mbit/s, up to uncapped 20 Mbit/s), scale
        // to `targetQueueUS` of that proven ramp rate so 70–120 KB full-screen
        // frames on fast Wi-Fi/LAN don't trigger false `.backlog` skips.
        let rampBytesPerSec = (startupCap ?? maxRateBytesPerSecond * 8) / 8
        return max(Self.initialQueueBytes, rampBytesPerSec * Self.targetQueueUS / 1_000_000)
    }

    /// Encoder average-bitrate cap in bits/s: from the measured rate, else
    /// the startup ramp (nil = uncapped: the ramp reached the ceiling).
    public var bitrateCap: Int? {
        rate == 0 ? startupCap : Int(Double(rate * 8) * Self.capFraction)
    }

    var effectiveMinQueueBytes: Int {
        guard rate > 0, rate < Self.minRate else { return Self.minQueueBytes }
        return max(2_048, rate * 120_000 / 1_000_000)
    }

    /// Below 400 kbps (`50 KB/s`), 1–2 MTU packets take 25–150 ms simply to
    /// serialize onto the link; account for that packetization quantum so single
    /// frames aren't misread as standing bufferbloat.
    var effectiveQueueLowUS: UInt64 {
        guard rate > 0, rate < 50_000 else { return Self.queueLowUS }
        return min(90_000, max(Self.queueLowUS, UInt64(1_500 * 1_000_000 / max(1, rate))))
    }

    var effectiveQueueHighUS: UInt64 {
        guard rate > 0, rate < 50_000 else { return Self.queueHighUS }
        return min(180_000, max(Self.queueHighUS, UInt64(3_000 * 1_000_000 / max(1, rate))))
    }

    /// Clamps `rate` directly to a delivery time-budget drain reading (`bytesDrained / budgetElapsed`)
    /// after an oversized video flight is truncated (`RESET_STREAM`), leaving one frame's token
    /// allowance so the replacement stream's compact recovery sync frame can be submitted immediately.
    /// `restoring`: also lifts a `rate` that collapsed during the stall (the reading is a proven rate).
    public mutating func clampToMeasuredDrain(bytesPerSecond: Int, nowUS: UInt64, backlogBytes: Int = 0,
                                              restoring: Bool = false) {
        let target = Int(Double(max(0, bytesPerSecond)) * Self.linkHeadroom)
        let clamped = min(maxRateBytesPerSecond, max(minRateBytesPerSecond, target))
        if restoring || rate == 0 || clamped < rate {
            if pushbackRate == 0, rate > 0 { pushbackRate = Double(rate) }
            rate = clamped
        }
        startupCap = min(restoring ? Int.max : startupCap ?? Int.max, max(minRateBytesPerSecond * 8, rate * 8))
        tokens = effectiveMinQueueBytes
        tokensAtUS = nowUS
        lastBackoffUS = nowUS
        lastLinkPressureUS = max(nowUS, 1)
        grewSinceBackoff = false
        for i in 0..<offeredRing.count { offeredRing[i] = 0 }
        offeredRingNext = 0
        for i in 0..<queueRing.count { queueRing[i] = (0, 0) }
        queueRingNext = 0
        startWindow(nowUS, backlogBytes)
    }

    /// Rolling ~1 s offered video throughput (bytes/s) across the last three completed
    /// 250 ms windows (`offeredRing`) plus `windowHanded` in the active window.
    public func recentOfferedBytesPerSecond(nowUS: UInt64) -> Int {
        guard windowStartUS > 0 else {
            var sum = 0
            for r in offeredRing { sum += r }
            return sum / offeredRing.count
        }
        let prev1 = offeredRing[(offeredRingNext + offeredRing.count - 1) % offeredRing.count]
        let prev2 = offeredRing[(offeredRingNext + offeredRing.count - 2) % offeredRing.count]
        let prev3 = offeredRing[(offeredRingNext + offeredRing.count - 3) % offeredRing.count]
        let bytes3 = (prev1 + prev2 + prev3) / 4
        let elapsed = nowUS > windowStartUS ? min(1_000_000, nowUS - windowStartUS) : 0
        let spanUS = 750_000 &+ elapsed
        return Int(UInt64(max(0, bytes3 + max(0, windowHanded))) &* 1_000_000 / max(1, spanUS))
    }

    /// Resets transient window counters when an engine is rebuilt in-session (`continueSession`)
    /// while preserving the learned `rate`, `startupCap`, and `pushbackRate`.
    public mutating func resetWindowForRebuild() {
        windowStartUS = 0
        windowStartBacklog = 0
        windowHanded = 0
        windowAlwaysBacklogged = false
        if rate > 0 {
            tokens = max(tokens, effectiveMinQueueBytes)
        }
    }

    /// Restarts the active 250 ms drain-observation window and clears completed `offeredRing`
    /// samples from the previous region across a video region dissolve / re-formation without
    /// inventing token credit or erasing `rate`, `startupCap`, or `pushbackRate`.
    public mutating func noteRegionBoundary(dissolved: Bool = false) {
        windowStartUS = 0
        windowStartBacklog = 0
        windowHanded = 0
        windowAlwaysBacklogged = false
        for i in 0..<offeredRing.count { offeredRing[i] = 0 }
        offeredRingNext = 0
        if dissolved {
            postDissolveGraceWindowsRemaining = Self.postDissolveNotOursWindows
        }
    }

    /// Lifts `startupCap` on an unmeasured (`rate == 0`, `backoffs == 0`) path once an initial
    /// cold-start sync flight is acknowledged cleanly at `provenFloorBps` with zero backlog and
    /// low network queue, bounded by `12 Mbps` (`keyBoostDisableCapBps` headroom) and any known
    /// `linkCapacity`.
    @discardableResult
    public mutating func noteProvenCleanDeliveryFloor(bitsPerSecond provenFloorBps: Int, linkCapacity: Int = 0) -> Bool {
        guard rate == 0, backoffs == 0, let current = startupCap else { return false }
        var target = min(12_000_000, max(current, provenFloorBps))
        if linkCapacity > 0 {
            target = min(target, max(minRateBytesPerSecond * 8, Int(Double(linkCapacity * 8) * Self.linkHeadroom)))
        }
        guard target > current else { return false }
        startupCap = target >= maxRateBytesPerSecond * 8 ? nil : target
        return true
    }

    private mutating func startWindow(_ nowUS: UInt64, _ backlog: Int) {
        windowStartUS = nowUS
        windowStartBacklog = backlog
        windowHanded = 0
        windowAlwaysBacklogged = backlog > 0
    }
}
