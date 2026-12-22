import Foundation
import Testing
@testable import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
import GlassActTestSupport

/// VideoRateController: the video send gate is time at the measured drain
/// rate, not bytes; the network-queue signal backs it off; an idle screen
/// does not inflate it.
@Suite struct VideoRateControllerTests {
    /// Drives a sender at `offered` B/s into a link draining `link` B/s for
    /// `seconds`, frames of `frameBytes` at 60 Hz, submitting only when the
    /// gate allows. Returns (controller, worst backlog in link-seconds).
    private func simulate(offered: Int, link: Int, frameBytes: Int, seconds: Double,
                          queueUS: (Int) -> UInt64? = { _ in 0 }) -> (VideoRateController, Double) {
        var c = VideoRateController()
        var backlog = 0
        var worst = 0.0
        let tickUS: UInt64 = 16_667
        var now: UInt64 = 1_000_000
        let ticks = Int(seconds * 60)
        let offeredPerTick = offered / 60
        var credit = 0
        for t in 0..<ticks {
            now += tickUS
            backlog = max(0, backlog - link / 60)
            c.observe(nowUS: now, backlogBytes: backlog, networkQueueUS: queueUS(t))
            credit += offeredPerTick
            if credit >= frameBytes, c.allowsFrame(backlogBytes: backlog) {
                credit -= frameBytes
                backlog += frameBytes
                c.noteHanded(frameBytes)
            } else if credit >= frameBytes {
                credit = 0 // newest-wins: the skipped frame is superseded
            }
            if t > 120 { worst = max(worst, Double(backlog) / Double(link)) } // steady state
        }
        return (c, worst)
    }

    @Test func thinLinkQueueStaysNearTarget() {
        // A remote session on a thin link: ~10 Mbps of HEVC offered into a
        // 2.5 Mbps link.
        let (c, worst) = simulate(offered: 1_250_000, link: 312_500, frameBytes: 20_000, seconds: 10)
        #expect(c.rate > 250_000 && c.rate < 400_000, "rate \(c.rate)")
        // ≤ target + one frame of queueing, never the 1.6 s a byte gate allows.
        #expect(worst < 0.2, "worst backlog \(worst) s")
        #expect(c.bitrateCap! < 2_500_000, "cap \(c.bitrateCap!) bps")
    }

    @Test func fastLinkIsNotThrottled() {
        let (c, worst) = simulate(offered: 1_250_000, link: 12_500_000, frameBytes: 20_000, seconds: 10)
        #expect(worst < 0.01)
        // App-limited: the estimate climbs past what's offered (probe), so
        // the encoder cap never binds below the offered 10 Mbps.
        #expect(c.bitrateCap ?? .max >= 10_000_000, "cap \(String(describing: c.bitrateCap))")
    }

    @Test func networkQueueBacksOffOncePerHold() {
        // Link measured at 2.5 Mbps, then the network reports a standing
        // queue: back off, but no faster than once per hold period.
        var (c, _) = simulate(offered: 1_250_000, link: 312_500, frameBytes: 20_000, seconds: 5)
        let before = c.rate
        var now: UInt64 = 100_000_000
        for _ in 0..<8 { // 2 s of 250 ms windows at 200 ms queue
            now += VideoRateController.windowUS
            c.observe(nowUS: now, backlogBytes: 1000, networkQueueUS: 200_000)
        }
        #expect(c.rate < before)
        #expect(c.backoffs <= 5, "backoffs \(c.backoffs) in 2 s (hold 500 ms)")
    }

    /// The smoothed queue lags a burst that already drained: a fresh PING
    /// reading of an empty queue stops the cuts it would keep making.
    @Test func aFreshEmptyQueueStopsTheCuts() {
        var (c, _) = simulate(offered: 1_250_000, link: 312_500, frameBytes: 20_000, seconds: 5)
        let backoffs = c.backoffs
        var now: UInt64 = 100_000_000
        for _ in 0..<8 {
            now += VideoRateController.windowUS
            c.observe(nowUS: now, backlogBytes: 1000, networkQueueUS: 200_000, freshQueueUS: 5_000)
        }
        #expect(c.backoffs == backoffs)
    }

    /// …but never lets it grow: one PING can land between bursts while the
    /// link fills, so growth waits for the smoothed queue to clear.
    @Test func aFreshEmptyQueueDoesntGrowIt() {
        var (c, _) = simulate(offered: 1_250_000, link: 312_500, frameBytes: 20_000, seconds: 5)
        let before = c.rate
        var now: UInt64 = 100_000_000
        for _ in 0..<8 { // carrying all of the rate, smoothed queue 45 ms
            now += VideoRateController.windowUS
            c.noteHanded(before / 4)
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 45_000, freshQueueUS: 0)
        }
        #expect(c.rate == before)
    }

    /// What the viewer received caps the estimate, and the startup ramp.
    @Test func linkCapacityCapsTheRate() {
        var (c, _) = simulate(offered: 1_250_000, link: 12_500_000, frameBytes: 20_000, seconds: 3)
        var now: UInt64 = 100_000_000
        for _ in 0..<4 {
            now += VideoRateController.windowUS
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0, linkCapacity: 500_000)
        }
        if c.rate > 0 {
            #expect(c.rate <= 450_000, "rate \(c.rate)")
        } else {
            #expect(c.startupCap ?? .max <= 3_600_000, "startup cap \(String(describing: c.startupCap))")
        }
    }

    /// Even while actively sending (`sample * 8 * 4 >= cap`) across clean 250 ms windows,
    /// `startupCap` must never probe `1.25×` above `linkCapacity * 8 * linkHeadroom` or clear
    /// to `nil` when `capFromLink < maxRateBytesPerSecond * 8` (e.g. a 33 Mbps Tailscale link
    /// under GSC4's 40 Mbps ceiling, or an 18.4 Mbps link under the default 20 Mbps ceiling),
    /// while a link whose `capFromLink >= maxRateBytesPerSecond * 8` still ramps to `nil`.
    @Test func linkCapacityBoundsActiveStartupRampWithoutProbingPastLinkEstimate() {
        // 1. GSC4 40 Mbps ceiling (`gsc4MaxRate = 5,000,000 B/s`) over a 32.96 Mbps link
        //    (`linkCapacity = 4,120,000 B/s` -> `capFromLink = 29,664,000 bps`).
        var gsc = VideoRateController()
        gsc.maxRateBytesPerSecond = VideoRateController.gsc4MaxRate
        let tailscaleLink = 4_120_000
        let expectedGSCCap = Int(Double(tailscaleLink * 8) * VideoRateController.linkHeadroom)
        var now: UInt64 = 1_000_000
        for _ in 0..<300 {
            now += 16_667
            gsc.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0, linkCapacity: tailscaleLink)
            let cap = gsc.bitrateCap ?? (gsc.maxRateBytesPerSecond * 8)
            #expect(gsc.rate == 0)
            #expect(gsc.bitrateCap != nil, "33 Mbps LinkEstimate under 40 Mbps GSC4 ceiling must not clear startupCap to nil")
            #expect(cap <= expectedGSCCap, "startupCap \(cap) probed past LinkEstimate ceiling \(expectedGSCCap)")
            gsc.noteHanded(cap / 8 / 60)
        }
        #expect(gsc.bitrateCap == expectedGSCCap)

        // 2. Default 20 Mbps ceiling (`maxRate = 2,500,000 B/s`) over an 18.4 Mbps link
        //    (`linkCapacity = 2,300,000 B/s` -> `capFromLink = 16,560,000 bps`, where `1.25×`
        //    would reach `20.7 Mbps >= 20 Mbps` and clear `startupCap` to `nil` if unclamped).
        var mid = VideoRateController()
        let midLink = 2_300_000
        let expectedMidCap = Int(Double(midLink * 8) * VideoRateController.linkHeadroom)
        now = 1_000_000
        for _ in 0..<300 {
            now += 16_667
            mid.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0, linkCapacity: midLink)
            let cap = mid.bitrateCap ?? (mid.maxRateBytesPerSecond * 8)
            #expect(mid.bitrateCap != nil, "18.4 Mbps LinkEstimate under 20 Mbps ceiling must not clear startupCap to nil")
            #expect(cap <= expectedMidCap, "startupCap \(cap) probed past LinkEstimate ceiling \(expectedMidCap)")
            mid.noteHanded(cap / 8 / 60)
        }
        #expect(mid.bitrateCap == expectedMidCap)

        // 3. Fast link (`capFromLink >= maxRateBytesPerSecond * 8`) still ramps cleanly to `nil`.
        var fast = VideoRateController()
        now = 1_000_000
        for _ in 0..<300 {
            now += 16_667
            fast.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0, linkCapacity: 4_000_000)
            let cap = fast.bitrateCap ?? (fast.maxRateBytesPerSecond * 8)
            fast.noteHanded(cap / 8 / 60)
        }
        #expect(fast.rate == 0 && fast.bitrateCap == nil)
    }

    @Test func idleScreenDoesNotInflateTheEstimate() {
        var (c, _) = simulate(offered: 1_250_000, link: 312_500, frameBytes: 20_000, seconds: 5)
        let measured = c.rate
        var now: UInt64 = 100_000_000
        for _ in 0..<40 { // 10 s of static screen
            now += VideoRateController.windowUS
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0)
        }
        #expect(c.rate == measured)
    }

    @Test func beforeMeasurementTheAllowanceIsSmall() {
        let c = VideoRateController()
        #expect(c.bitrateCap == VideoRateController.startupCapBps)
        #expect(c.allowsFrame(backlogBytes: 60_000))
        #expect(!c.allowsFrame(backlogBytes: 70_000))
        #expect(c.frameGate(backlogBytes: 70_000) == .backlog)
    }

    /// `frameGate` distinguishes real transport backlog (`backlogBytes >= queueLimitBytes`)
    /// from self-imposed pacing (token debt or estimated bytes in flight inside an async
    /// encoder), while leaving an uncapped LAN (`rate == 0 && startupCap == nil`) unpaced.
    @Test func frameGateSplitsBacklogFromPacingAndRespectsPendingBytes() {
        var (c, _) = simulate(offered: 1_250_000, link: 500_000, frameBytes: 20_000, seconds: 4)
        #expect(c.rate > 0)
        // Drain token bucket negative while transport backlog is empty: self-imposed pacing.
        c.noteHanded(c.queueLimitBytes * 4)
        #expect(c.frameGate(backlogBytes: 0) == .pacing)
        #expect(!c.allowsFrame(backlogBytes: 0))
        // Real transport backlog still reports `.backlog`.
        #expect(c.frameGate(backlogBytes: c.queueLimitBytes) == .backlog)

        // Refill tokens cleanly, then account for bytes already in flight inside VT:
        // a single frame with `pendingBytes == 0` is allowed, while a second frame
        // behind a large in-flight frame is paced rather than dumped as a burst.
        var now: UInt64 = 100_000_000
        for _ in 0..<8 {
            now += VideoRateController.windowUS
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0)
        }
        #expect(c.frameGate(backlogBytes: 0, pendingBytes: 0) == .allow)
        #expect(c.frameGate(backlogBytes: 0, pendingBytes: c.queueLimitBytes) == .pacing)
        #expect(c.frameGate(backlogBytes: 0, pendingBytes: 70_000) == .pacing)

        // On an uncapped fast link (`rate == 0 && startupCap == nil`), pending encoder
        // frames are never paced against `initialQueueBytes`.
        var lan = VideoRateController()
        var lanNow: UInt64 = 1_000_000
        for _ in 0..<200 {
            lanNow += 16_667
            lan.observe(nowUS: lanNow, backlogBytes: 0, networkQueueUS: 0)
            let cap = lan.bitrateCap ?? 20_000_000
            lan.noteHanded(cap / 8 / 60)
        }
        #expect(lan.rate == 0 && lan.bitrateCap == nil)
        #expect(lan.queueLimitBytes > VideoRateController.initialQueueBytes,
                "clean startup ramp to uncapped LAN must widen queueLimitBytes past 64 KB")
        #expect(lan.frameGate(backlogBytes: 0, pendingBytes: 200_000) == .allow)
        #expect(lan.frameGate(backlogBytes: VideoRateController.initialQueueBytes, pendingBytes: 0) == .allow)
        #expect(lan.frameGate(backlogBytes: lan.queueLimitBytes, pendingBytes: 0) == .backlog)
    }

    @Test func queueLimitWidensWithCleanStartupRamp() {
        var c = VideoRateController()
        // Initial 3 Mbit/s startup cap stays at the 64 KB floor (thin-link safe).
        #expect(c.queueLimitBytes == VideoRateController.initialQueueBytes)
        // Clean probing past 8.7 Mbit/s widens `queueLimitBytes` smoothly to 60 ms of the ramp cap.
        var now: UInt64 = 1_000_000
        for _ in 0..<200 {
            now += 16_667
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 0)
            let cap = c.bitrateCap ?? (VideoRateController.maxRate * 8)
            c.noteHanded(cap / 8 / 60)
        }
        #expect(c.rate == 0 && c.bitrateCap == nil)
        #expect(c.queueLimitBytes == VideoRateController.maxRate * VideoRateController.targetQueueUS / 1_000_000)
    }

    /// Reproduces the 3-frame async VT burst stall: with a 40 ms encoder pipeline emitting
    /// 70 KB frames at a ~5 Mbps measured rate (43–60 KB bucket), ignoring in-flight encoder
    /// bytes dumps 3 frames (210 KB) back-to-back and stalls ~300 ms while token debt drains;
    /// passing `pendingBytes` paces submissions smoothly without burst stalls.
    @Test func asyncPipelinePendingBytesPreventsBurstStalls() {
        func runPipeline(trackPending: Bool) -> (frames: Int, maxGapMS: Double, maxBacklogBytes: Int) {
            // Seed the controller at ~5 Mbps (625 KB/s), matching a mid-session rate.
            var (c, _) = simulate(offered: 1_250_000, link: 625_000, frameBytes: 20_000, seconds: 4)
            let linkBps = 625_000 // 5 Mbps
            let frameBytes = 70_000
            let encodeDelayUS: UInt64 = 40_000
            let maxPending = 3
            var backlog = 0
            var inFlight: [UInt64] = [] // delivery timestamps
            var now: UInt64 = 10_000_000
            var frames = 0
            var lastDeliveryUS: UInt64 = 0
            var maxGapUS: UInt64 = 0
            var maxBacklog = 0
            for tick in 0..<(5 * 60) {
                now += 16_667
                backlog = max(0, backlog - linkBps / 60)
                while let due = inFlight.first, due <= now {
                    inFlight.removeFirst()
                    backlog += frameBytes
                    c.noteHanded(frameBytes)
                    if tick >= 60 {
                        frames += 1
                        if lastDeliveryUS != 0 { maxGapUS = max(maxGapUS, now - lastDeliveryUS) }
                        lastDeliveryUS = now
                        maxBacklog = max(maxBacklog, backlog)
                    }
                }
                let qUS = UInt64(Double(backlog) / Double(linkBps) * 1_000_000)
                c.observe(nowUS: now, backlogBytes: backlog, networkQueueUS: qUS)
                let pending = trackPending ? inFlight.count * frameBytes : 0
                if inFlight.count < maxPending && c.allowsFrame(backlogBytes: backlog, pendingBytes: pending) {
                    inFlight.append(now + encodeDelayUS)
                }
            }
            return (frames, Double(maxGapUS) / 1000, maxBacklog)
        }

        let unpaced = runPipeline(trackPending: false)
        let paced = runPipeline(trackPending: true)
        #expect(unpaced.maxBacklogBytes > 140_000, "without pendingBytes, 3-frame pipeline bursts >140 KB (got \(unpaced.maxBacklogBytes) B)")
        #expect(unpaced.maxGapMS > 240, "without pendingBytes, burst dumps stall >240 ms (got \(unpaced.maxGapMS) ms)")
        #expect(paced.maxBacklogBytes <= 100_000, "with pendingBytes, backlog stays bounded (got \(paced.maxBacklogBytes) B)")
        #expect(paced.maxGapMS < 200, "with pendingBytes, no long burst stalls (got \(paced.maxGapMS) ms)")
        #expect(paced.frames >= 25, "sustained smooth cadence over 4 s (got \(paced.frames) frames)")
    }

    /// Reproduces the settle-keyframe `vpace` freeze: when a 1.4 MB settle keyframe drains over a
    /// clean 32 Mbps path (`netq = 2 ms`) faster than an underestimated 20 Mbps `rate`, clearing
    /// phantom negative token debt once `inFlightBytes` reaches 0 admits resumed motion immediately
    /// instead of freezing for ~250 ms, while preserving debt whenever bytes remain in flight or
    /// the path still shows a standing queue.
    @Test func inFlightReconciliationClearsPhantomKeyframeDebtOnCleanPath() {
        var (c, _) = simulate(offered: 4_000_000, link: 2_500_000, frameBytes: 60_000, seconds: 4)
        #expect(c.rate > 2_000_000)

        var now: UInt64 = 50_000_000
        c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000)
        c.noteHanded(1_400_000)
        #expect(c.frameGate(backlogBytes: 0) == .pacing)

        // While 600 KB are still unacknowledged on the wire (`inFlightBytes > 0`), pacing holds.
        now += 200_000
        c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000, inFlightBytes: 600_000)
        #expect(c.frameGate(backlogBytes: 0) == .pacing)

        // If the network still shows a standing queue (>= 30 ms), even `inFlightBytes == 0` holds.
        now += 50_000
        c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 40_000, inFlightBytes: 0)
        #expect(c.frameGate(backlogBytes: 0) == .pacing)

        // Once the keyframe is fully ACKed (`inFlightBytes == 0`) AND `netq` is clean (`2 ms`),
        // one interactive frame is admitted immediately, while a second pipelined frame behind it
        // is still paced.
        now += 16_667
        c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000, inFlightBytes: 0)
        #expect(c.frameGate(backlogBytes: 0, pendingBytes: 0) == .allow)
        #expect(c.frameGate(backlogBytes: 0, pendingBytes: 50_000) == .pacing)
    }
}

/// Startup: the encoder starts at 3 Mbps, not its 20 Mbps base, and ramps
/// only on a clean path that is actually carrying the cap (an uncapped start
/// puts a tether's first picture ~1.5 s behind capture).
@Suite struct VideoStartupTests {
    /// 60 Hz, frames sized to the current cap when `busy`, into a link of
    /// `link` B/s whose queue is visible as network queue.
    private func run(seconds: Double, link: Double, busy: Bool = true)
        -> (VideoRateController, [(t: Double, cap: Int?)], worstQueueS: Double) {
        var c = VideoRateController()
        var backlog = 0.0, worst = 0.0
        var now: UInt64 = 1_000_000
        var trace: [(Double, Int?)] = []
        for i in 0..<Int(seconds * 60) {
            let t = Double(i) / 60
            now += 16_667
            backlog = max(0, backlog - link / 60)
            c.observe(nowUS: now, backlogBytes: Int(backlog), networkQueueUS: UInt64(backlog / link * 1_000_000))
            if c.allowsFrame(backlogBytes: Int(backlog)) {
                let cap = c.bitrateCap ?? 20_000_000
                let frame = busy ? cap / 8 / 60 : 200
                backlog += Double(frame)
                c.noteHanded(frame)
            }
            worst = max(worst, backlog / link)
            trace.append((t, c.bitrateCap))
        }
        return (c, trace, worst)
    }

    @Test func startsAtThreeMegabits() {
        #expect(VideoRateController().bitrateCap == 3_000_000)
    }

    @Test func aFastLinkRampsToUncappedInSeconds() {
        let (c, trace, _) = run(seconds: 5, link: 12_500_000) // 100 Mbps
        let uncapped = trace.first { $0.cap == nil }
        #expect(uncapped != nil && uncapped!.t < 3, "uncapped at \(uncapped.map { String($0.t) } ?? "never") s")
        #expect(c.rate == 0 && c.bitrateCap == nil) // a LAN is never throttled
    }

    @Test func aStaticScreenDoesNotRamp() {
        let (c, _, _) = run(seconds: 5, link: 12_500_000, busy: false)
        #expect(c.bitrateCap == VideoRateController.startupCapBps)
    }

    @Test func aQueueAtAQuietStartKeepsAUsableCap() {
        // A connect can see a 200 ms queue while video sends ~27 KB/s; a cut
        // from that sample alone would hit the 0.3 Mbit/s floor.
        var c = VideoRateController()
        var now: UInt64 = 1_000_000
        for _ in 0..<120 {
            now += 16_667
            c.noteHanded(450)
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 200_000)
        }
        #expect(c.rate > 0, "a standing queue must cap")
        #expect(c.bitrateCap! >= 1_000_000, "cap \(c.bitrateCap!) bps")
    }

    @Test func aThinLinkIsCaughtBeforeTheQueueGrows() {
        // 6 Mbps tether: the ramp overshoots it once (to ~9 Mbps at 1.25 s),
        // the pushback measures it, and the cap rides the controller's
        // normal saw-tooth around the link (5.6–6.3 Mbps).
        let (c, trace, worst) = run(seconds: 10, link: 750_000)
        #expect(c.rate > 0, "never measured")
        let late = trace.filter { $0.t > 6 }.compactMap(\.cap)
        #expect(!late.isEmpty && late.allSatisfy { $0 < 6_600_000 }, "late caps \(late.max() ?? 0)")
        #expect(worst < 0.2, "worst queue \(worst) s")
    }

    /// Regression for H1: an on-target `GSC4` / `HybridAV1` encoder aiming at `40 %` of `cap`
    /// (`34 %` of `rate`, below the old `50 %` bar) must both ramp `startupCap` out of `3 Mbit/s`
    /// to `nil` on a clean link and probe upward out of `< 6 Mbit/s` in measured mode, while a
    /// sparse UI/caret screen (`10 %` of `startupCapBps`) still never ramps.
    @Test func fortyPercentAimedEncoderRampsStartupCapAndProbesMeasuredRate() {
        // 1. Unmeasured startup ramp at 40 % of `cap`: climbs from 3 Mbps to `nil` (`uncapped`).
        var startup = VideoRateController()
        startup.maxRateBytesPerSecond = VideoRateController.gsc4MaxRate // 40 Mbps ceiling
        var now: UInt64 = 1_000_000
        for _ in 0..<(4 * 60) {
            now += 16_667
            startup.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000)
            let cap = startup.bitrateCap ?? (startup.maxRateBytesPerSecond * 8)
            let aimedBps = cap * 40 / 100
            startup.noteHanded(aimedBps / 8 / 60)
        }
        #expect(startup.rate == 0)
        #expect(startup.bitrateCap == nil,
                "40 %-aimed encoder on a clean link must ramp startupCap to nil (stuck at \(String(describing: startup.bitrateCap)))")

        // 2. Sparse UI/caret traffic (10 % of 3 Mbps = 300 kbps < 25 %) stays at 3 Mbps.
        var sparse = VideoRateController()
        now = 1_000_000
        for _ in 0..<(4 * 60) {
            now += 16_667
            sparse.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000)
            sparse.noteHanded(300_000 / 8 / 60)
        }
        #expect(sparse.bitrateCap == VideoRateController.startupCapBps)

        // 3. Measured mode after a transient cut to ~3.0 Mbps (`rate = 375,000 B/s`, `cap = 2.55 Mbps`):
        //    sending 40 % of `cap` (`34 %` of `rate`) across clean windows probes `bitrateCap` past 6 Mbps.
        var measured = VideoRateController()
        now = 1_000_000
        measured.clampToMeasuredDrain(bytesPerSecond: 416_667, nowUS: now) // rate = 375,000 B/s
        #expect(measured.rate == 375_000)
        #expect((measured.bitrateCap ?? 0) < 3_000_000)
        for _ in 0..<(10 * 60) {
            now += 16_667
            measured.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000)
            let cap = measured.bitrateCap ?? (measured.maxRateBytesPerSecond * 8)
            let aimedBps = cap * 40 / 100
            measured.noteHanded(aimedBps / 8 / 60)
        }
        #expect((measured.bitrateCap ?? .max) >= 6_000_000,
                "40 %-aimed encoder in measured mode must probe past 6 Mbps 4:2:0 threshold (got \(String(describing: measured.bitrateCap)))")
    }

    @Test func startupNotOursRegionBoundaryPartialRampAndProvenDeliveryFloor() {
        // 1. `notOurs` while `rate == 0` after dissolve / startup ramp: a post-dissolve tile queue
        //    (`150 ms` standing queue, `backlogBytes == 0`) while video offered `< 25 %` of
        //    `startupCap` (`400 B/tick` = `192 kbps < 750 kbps`) must NOT clamp `rate` from
        //    `startupCap / 8` (whereas an unproven pre-dissolve cold-start connect still caps in
        //    `aQueueAtAQuietStartKeepsAUsableCap` above).
        var tileQueue = VideoRateController()
        tileQueue.noteRegionBoundary(dissolved: true)
        var now: UInt64 = 1_000_000
        for _ in 0..<120 {
            now += 16_667
            tileQueue.noteHanded(400)
            tileQueue.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 150_000)
        }
        #expect(tileQueue.rate == 0 && tileQueue.backoffs == 0,
                "post-dissolve tile queue with < 25% video offer must hold rate == 0 (got rate=\(tileQueue.rate))")
        #expect(tileQueue.bitrateCap == VideoRateController.startupCapBps)

        // 2. `noteRegionBoundary()` clears an open partial window across a dissolve gap without
        //    erasing `startupCap` / `rate` or inventing token credit.
        var boundary = VideoRateController()
        boundary.observe(nowUS: 1_000_000, backlogBytes: 12_000, networkQueueUS: 5_000)
        boundary.noteHanded(45_000)
        boundary.noteRegionBoundary()
        // 5 seconds later, a new region forms with `backlogBytes == 0`: the 45 KB from the
        // dissolved region must not be divided across a 5 s gap or double-counted.
        boundary.observe(nowUS: 6_000_000, backlogBytes: 0, networkQueueUS: 2_000)
        #expect(boundary.rate == 0)
        #expect(boundary.bitrateCap == VideoRateController.startupCapBps)

        // 3. Partial-screen (`~20 %` of `cap`, `>= 150 kbps`) ultra-clean startup ramp:
        //    climbs out of 3 Mbps past 6 Mbps (`4:4:4`) and 10 Mbps (key boost) using `1.35×`
        //    above 6 Mbps, and stops strictly at `partialStartupProbeCeilingBps = 12 Mbps`
        //    without ever clearing `startupCap` to `nil` (`40 Mbps`).
        var partial = VideoRateController()
        partial.maxRateBytesPerSecond = VideoRateController.gsc4MaxRate
        now = 1_000_000
        var capsSeen: [Int] = []
        for _ in 0..<(5 * 60) {
            now += 16_667
            partial.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000)
            let cap = partial.bitrateCap ?? (partial.maxRateBytesPerSecond * 8)
            capsSeen.append(cap)
            // Offer 20% of cap (`>= 16.7%` and `< 25%` fullQuarterUsed bar).
            partial.noteHanded(cap * 20 / 100 / 8 / 60)
        }
        #expect(partial.rate == 0)
        #expect(partial.bitrateCap == VideoRateController.partialStartupProbeCeilingBps,
                "partial-screen startup ramp must stop at 12 Mbps ceiling (got \(String(describing: partial.bitrateCap)))")
        if let hit6 = capsSeen.firstIndex(where: { $0 >= 6_000_000 }),
           let hit8 = capsSeen.firstIndex(where: { $0 >= 8_000_000 }) {
            #expect(hit8 - hit6 <= 20, "1.35x fastStartupProbeFactor above 6 Mbps must clear 8 Mbps in one 250 ms window")
        } else {
            Issue.record("partial ramp never reached 6–8 Mbps: \(capsSeen.suffix(10))")
        }

        // 4. `noteProvenCleanDeliveryFloor`: lifts unmeasured `3 Mbps` startupCap up to `<= 12 Mbps`
        //    bounded by `0.9 * linkCapacity`, and refuses once `rate > 0` or `backoffs > 0`.
        var floor = VideoRateController()
        let belowCurrent = floor.noteProvenCleanDeliveryFloor(bitsPerSecond: 2_500_000)
        #expect(!belowCurrent)
        let lifted = floor.noteProvenCleanDeliveryFloor(bitsPerSecond: 9_600_000)
        #expect(lifted && floor.bitrateCap == 9_600_000)
        var linkBounded = VideoRateController()
        let cappedLift = linkBounded.noteProvenCleanDeliveryFloor(bitsPerSecond: 11_000_000, linkCapacity: 1_000_000) // 8 Mbps * 0.9 = 7.2 Mbps
        #expect(cappedLift && linkBounded.bitrateCap == 7_200_000)
        linkBounded.clampToMeasuredDrain(bytesPerSecond: 500_000, nowUS: 2_000_000)
        let afterMeasured = linkBounded.noteProvenCleanDeliveryFloor(bitsPerSecond: 11_000_000)
        #expect(!afterMeasured)

        // 5. Historical `offeredRing` reset on `noteRegionBoundary()` + bounded post-dissolve grace:
        var hist = VideoRateController()
        now = 1_000_000
        for _ in 0..<20 {
            now += 16_667
            hist.noteHanded(8_000) // ~480 KB/s (3.84 Mbps > 25% of 3 Mbps)
            hist.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 35_000) // >= 30 ms (no ramp) & < 60 ms (no backoff)
        }
        #expect(hist.rate == 0 && hist.bitrateCap == VideoRateController.startupCapBps)
        hist.noteRegionBoundary(dissolved: true)
        now += 5_000_000
        for _ in 0..<150 { // ~2.5 s = 10 windows <= 16-window grace
            now += 16_667
            hist.noteHanded(400) // 192 kbps < 25% of 3 Mbps; stale 480 KB/s peak must be gone!
            hist.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 150_000)
        }
        #expect(hist.rate == 0 && hist.backoffs == 0,
                "cleared offeredRing across dissolve must protect < 25% offer during grace window")
        // Once the 16-window (~4 s) post-dissolve grace expires without ramping, a persistent queue caps:
        for _ in 0..<150 {
            now += 16_667
            hist.noteHanded(400)
            hist.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 150_000)
        }
        #expect(hist.rate > 0 && hist.backoffs > 0,
                "expired post-dissolve grace must resume standing-queue protection when un-ramped")

        // 6. `SendGovernor.capForPostDissolve` during slow start (< 6.25 MB/s crispBar) on a clean path
        //    must preserve `isPostDissolveSelfCapped` across `noteSlowStartExitOrCut` until growth/cut:
        var gov = SendGovernor()
        gov.capForPostDissolve(linkBytesPerSecond: 1_200_000, floorBytesPerSecond: 0, burstUS: 50_000, nowUS: 500_000)
        #expect(gov.autoRate == 1_200_000)
        #expect(gov.isPostDissolveSelfCapped,
                "clean slow-start post-dissolve cap below crispBar must retain isPostDissolveSelfCapped")
        gov.clampToMeasuredDrain(bytesPerSecond: 500_000, nowUS: 600_000)
        #expect(!gov.isPostDissolveSelfCapped, "real congestion/drain cut must clear isPostDissolveSelfCapped")
    }

    @Test func hostEngineFirstFlightDeliveryFloorTenBitCeilingSubmitCaptureRingAndWanPacing() {
        // 1. 10-bit/HDR base bitrate & 40 Mbps `VideoRateController` ceiling on >= 2.0 MP regions:
        #expect(AV1Rate.baseBitrate(width: 3840, height: 2160, tenBit: false) == 20_000_000)
        #expect(AV1Rate.baseBitrate(width: 3840, height: 2160, tenBit: true) == 36_000_000)

        final class AsyncManualGSCEncoder: VideoRegionEncoder {
            let codecID: UInt8
            var maxPendingFrames: Int { 3 }
            var armedStartupRefineCount = 0
            var appliedCaps: [Int?] = []
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var queued: [(sync: Bool, bytes: Int)] = []
            private var sentCfg = false

            init(codecID: UInt8 = VideoCodec.gsc4) { self.codecID = codecID }
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func setBitrateCap(_ bitsPerSecond: Int?) { appliedCaps.append(bitsPerSecond) }
            func armInitialStartupRefineIfNeeded() -> Bool {
                armedStartupRefineCount += 1
                return armedStartupRefineCount == 1
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                queued.append((sync: !sentCfg || forceSync, bytes: !sentCfg ? 65_536 : 4_096))
                sentCfg = true
            }
            func deliverNext() {
                guard !queued.isEmpty else { return }
                let item = queued.removeFirst()
                let cfg: [UInt8]? = item.sync ? [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0] : nil
                onFrame?([UInt8](repeating: 0x42, count: item.bytes), item.sync, cfg)
            }
            func stop() { onFrame = nil }
        }

        final class MockRealQUICWanTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var pacesDatagrams: Bool { true }
            var tracksVideoInFlight: Bool { true }
            var videoBacklogBytes = 0
            var videoInFlightBytes = 0
            var queuedDatagramBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (36_000, 34_000)
            var paceRatesApplied: [Int] = []
            var sentVideoChunks: [Data] = []

            func setDatagramPaceRate(bytesPerSecond: Int) { paceRatesApplied.append(bytesPerSecond) }
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {
                sentVideoChunks.append(data)
                videoInFlightBytes += data.count
            }
        }

        let hdrTransport = MockRealQUICWanTransport()
        let hdrHost = HostEngine(
            width: 1920, height: 1080, transport: hdrTransport,
            videoEncoderFactory: { codec in AsyncManualGSCEncoder(codecID: codec) },
            videoCodecPreference: [VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true,
            colorMode: .p3HDR10
        )
        hdrHost.start(nowUS: 1_000)
        hdrHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.colorHDR | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 35_000
        )
        #expect(hdrHost.videoRate.maxRateBytesPerSecond == VideoRateController.gsc4MaxRate,
                ">= 2.0 MP 10-bit/HDR sessions must unlock the 40 Mbps VideoRateController ceiling")

        // 2. Per-submit `submitCaptureUS` ring + first-flight ACK delivery floor + WAN datagram pacing:
        let wanTransport = MockRealQUICWanTransport()
        let manualGSC = AsyncManualGSCEncoder(codecID: VideoCodec.gsc4)
        let nowClock = Atomic<UInt64>(10_000)
        let wanHost = HostEngine(
            width: 512, height: 384, transport: wanTransport,
            videoEncoderFactory: { _ in manualGSC },
            videoCodecPreference: [VideoCodec.gsc4],
            clock: { nowClock.load(ordering: .relaxed) }
        )
        wanHost.crispLANMotionGating = false
        wanHost.start(nowUS: 10_000)
        nowClock.store(44_000, ordering: .relaxed)
        wanHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.deliveryReports,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 44_000
        )
        #expect(wanHost.srttUS >= 30_000 && !wanHost.isLowRTTLANPath)
        let wanPace = wanHost.effectiveDatagramPaceRate(nowUS: 44_000)
        #expect(wanPace < DatagramPacing.bytesPerSecond && wanPace == Int(Double(wanHost.governor.autoRate) * 1.35),
                "real-QUIC WAN datagram pacer must track 1.35 * governor + video (got \(wanPace))")

        let pic0 = [UInt8](repeating: 0x21, count: 512 * 384 * 4)
        let pic1 = [UInt8](repeating: 0x63, count: 512 * 384 * 4)
        nowClock.store(100_000, ordering: .relaxed)
        pic0.withUnsafeBytes {
            wanHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil,
                               captureTimestampUS: 100_000, nowUS: 100_000)
        }
        // Submit a second frame at t = 116_667 BEFORE frame 0 delivers from the async encoder!
        nowClock.store(116_667, ordering: .relaxed)
        pic1.withUnsafeBytes {
            wanHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil,
                               captureTimestampUS: 116_667, nowUS: 116_667)
        }
        // Deliver both async frames while `currentCaptureUS` is already 116_667:
        manualGSC.deliverNext()
        manualGSC.deliverNext()

        var deframer = VideoDeframer()
        for chunk in wanTransport.sentVideoChunks { deframer.append(chunk) }
        var deliveredCaptureTimestamps: [UInt64] = []
        while case let .message(msg) = deframer.next() {
            if case let .frame(_, _, _, _, capUS, _, _) = msg {
                deliveredCaptureTimestamps.append(capUS)
            }
        }
        #expect(deliveredCaptureTimestamps == [100_000, 116_667],
                "per-submit submitCaptureUS ring must preserve exact captureTimestampUS across pipelined async deliveries")
        #expect(wanHost.videoRate.bitrateCap == VideoRateController.startupCapBps)

        // Simulate QUIC acknowledging the initial 64 KB flight cleanly within 40 ms (`~13.9 Mbps >= 8 Mbps`, `< 20 ms` queue):
        wanTransport.videoInFlightBytes = 0
        nowClock.store(156_667, ordering: .relaxed)
        wanHost.tick(nowUS: 156_667)
        #expect((wanHost.videoRate.bitrateCap ?? 0) >= 9_000_000,
                "clean >= 8 Mbps initial sync ACK must lift startupCap past 6 Mbps (got \(String(describing: wanHost.videoRate.bitrateCap)))")
        #expect(manualGSC.armedStartupRefineCount == 1,
                "initial sync flight proving >= 8 Mbps must arm initial 4:4:4 startup refine")
        #expect(!wanHost.wantsGSC4Prewarm(width: 512, height: 384),
                "active GSC4 region must not schedule redundant prewarm on workerQueue")
        #expect(!hdrHost.wantsGSC4Prewarm(width: 1920, height: 1080),
                "10-bit HDR session must not prewarm 8-bit GSC4")

        // `continueSession` preserves `lastAppliedTransportPaceRate` so rebuilding onto LAN/50 MB/s pushes the reset:
        let prevApplied = wanHost.lastAppliedTransportPaceRate
        #expect(prevApplied < DatagramPacing.bytesPerSecond)
        let rebuiltWan = HostEngine(
            width: 512, height: 384, transport: wanTransport,
            videoEncoderFactory: { _ in manualGSC },
            videoCodecPreference: [VideoCodec.gsc4],
            clock: { nowClock.load(ordering: .relaxed) }
        )
        rebuiltWan.continueSession(from: wanHost)
        #expect(rebuiltWan.lastAppliedTransportPaceRate == prevApplied)

        // `effectiveVideoLinkCapacity` must NOT withhold a known WAN LinkEstimate once `videoRate` has
        // backed off or clamped (`rate > 0`), even when `linkMeasurements == 0`:
        nowClock.store(6_200_000, ordering: .relaxed)
        rebuiltWan.tick(nowUS: 6_200_000)
        rebuiltWan.linkEstimate.noteReceived(bytes: 0, viewerTUS: 200_000, nowUS: 200_000, queued: true)
        rebuiltWan.linkEstimate.noteReceived(bytes: 1_250_000, viewerTUS: 5_700_000, nowUS: 5_700_000, queued: true)
        #expect(rebuiltWan.linkCapacityBytesPerSecond > 0)
        rebuiltWan.videoRate.clampToMeasuredDrain(bytesPerSecond: 200_000, nowUS: 6_000_000)
        #expect(rebuiltWan.videoRate.linkMeasurements == 0 && rebuiltWan.videoRate.rate > 0)
        #expect(rebuiltWan.effectiveVideoLinkCapacity(nowUS: 6_200_000) > 0,
                "WAN effectiveVideoLinkCapacity must retain LinkEstimate after videoRate clamp/backoff")
    }
}

/// The network-queue signal: jitter-filtered, and able to act before the
/// link is measured (e.g. a 150 ms tether: `vlink unmeasured`, 80–100 ms
/// standing queue, video uncapped).
@Suite struct VideoQueueSignalTests {
    /// 60 Hz ticks for `seconds`, sending `perTick` bytes (never backlogged).
    private func drive(_ c: inout VideoRateController, from t0: UInt64, seconds: Double,
                       perTick: Int, queue: (Int) -> UInt64) -> UInt64 {
        var now = t0
        for i in 0..<Int(seconds * 60) {
            now += 16_667
            c.noteHanded(perTick)
            c.observe(nowUS: now, backlogBytes: 0, networkQueueUS: queue(i))
        }
        return now
    }

    @Test func aStandingQueueCapsAnUnmeasuredLink() {
        var c = VideoRateController()
        _ = drive(&c, from: 1_000_000, seconds: 3, perTick: 6_250, queue: { _ in 100_000 }) // 3 Mbps, 100 ms queue
        #expect(c.rate > 0 && c.rate < 375_000, "rate \(c.rate) B/s from a 375 KB/s send")
        #expect(c.bitrateCap != nil)
    }

    @Test func jitterAloneNeverCapsIt() {
        var c = VideoRateController()
        // Cellular-style: most readings clean, spikes to 250 ms.
        _ = drive(&c, from: 1_000_000, seconds: 5, perTick: 6_250, queue: { $0 % 7 == 0 ? 250_000 : 5_000 })
        #expect(c.rate == 0, "jitter read as a queue: rate \(c.rate)")
    }

    @Test func highRefreshRetainsAFullSecondOfQueueReadings() {
        var c = VideoRateController()
        // Small offers keep the startup ramp at its first step. A 64-slot
        // buffer loses the initial clean reading before the 750 ms check.
        for i in 0...150 {
            c.noteHanded(1_000)
            c.observe(nowUS: 1_000_000 + UInt64(i) * 1_000_000 / 120,
                      backlogBytes: 0, networkQueueUS: i == 0 ? 0 : 100_000)
            if i == 120 { #expect(c.rate == 0) }
        }
        #expect(c.rate > 0)
    }

    @Test func noQueueNoCap() {
        var c = VideoRateController()
        _ = drive(&c, from: 1_000_000, seconds: 3, perTick: 6_250, queue: { _ in 10_000 })
        #expect(c.rate == 0)
    }
}

/// Recovery after a brief hiccup (without it, a two-second network stall on
/// a ~3 Mbit/s path leaves the cap stuck at 0.3 Mbit/s for ~60 s).
@Suite struct VideoRecoveryTests {
    /// 60 Hz encoder offering 10 Mbit/s (frames shrink to the cap) into a
    /// link whose rate follows `link(t)`; the queue sits in the path, so
    /// the controller sees it both as backlog and as network queue.
    private func run(seconds: Double, link: (Double) -> Int) -> [(t: Double, rate: Int)] {
        var c = VideoRateController()
        var backlog = 0.0
        var now: UInt64 = 1_000_000
        var trace: [(Double, Int)] = []
        for i in 0..<Int(seconds * 60) {
            let t = Double(i) / 60
            now += 16_667
            let l = Double(link(t))
            backlog = max(0, backlog - l / 60)
            let queueUS = UInt64(backlog / l * 1_000_000)
            c.observe(nowUS: now, backlogBytes: Int(backlog), networkQueueUS: queueUS)
            if c.allowsFrame(backlogBytes: Int(backlog)) {
                let frame = c.bitrateCap.map { min(20_000, max(1_000, $0 / 8 / 60)) } ?? 20_000
                backlog += Double(frame)
                c.noteHanded(frame)
            }
            trace.append((t, c.rate))
        }
        return trace
    }

    @Test func aBriefHiccupRecoversInSeconds() {
        let trace = run(seconds: 20) { $0 >= 5 && $0 < 7 ? 37_500 : 375_000 } // 3 Mbps, 0.3 for 2 s
        let before = trace.last { $0.t < 5 }!.rate
        let low = trace.filter { $0.t >= 5 && $0.t < 8 }.map(\.rate).min()!
        #expect(low < before / 2, "the hiccup must cut the rate (before \(before), low \(low))")
        let back = trace.first { $0.t >= 7 && $0.rate >= before * 7 / 10 }
        #expect(back != nil && back!.t < 11, "recovered at \(back.map { String($0.t) } ?? "never") s (hiccup ended at 7 s; before \(before) B/s)")
    }

    @Test func aLinkThatReallySlowedIsNotOverProbed() {
        // 3 Mbps, then permanently 1 Mbps: after settling, the rate stays
        // near the new link instead of re-climbing to the old one.
        let trace = run(seconds: 30) { $0 >= 5 ? 125_000 : 375_000 }
        let late = trace.filter { $0.t > 20 }.map(\.rate)
        let mean = late.reduce(0, +) / late.count
        #expect(mean < 180_000, "late mean \(mean) B/s on a 125 KB/s link")
    }
}
