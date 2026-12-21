import Testing
@testable import GlassActCore

/// SendGovernor in isolation: the auto rate's growth / drain / severe rules,
/// the limit, the refill cap, bounded debt.
@Suite struct SendGovernorTests {
    typealias G = SendGovernor

    /// Baseline path delay 10 ms, then `queueUS` of STANDING queue: every
    /// sample in the current and previous short windows carries it.
    private func sample(_ g: inout SendGovernor, queueUS: UInt64, at nowUS: UInt64) {
        g.notePathDelay(10_000, nowUS: 1)
        let earlier = nowUS > G.recentWindowUS + 2 ? nowUS - G.recentWindowUS - 1 : 2
        g.notePathDelay(10_000 + queueUS, nowUS: earlier)
        g.notePathDelay(10_000 + queueUS, nowUS: nowUS)
    }

    @Test func jitterIsNotAQueue() {
        var g = SendGovernor()
        var rng = UInt64(7)
        var t: UInt64 = 0
        for _ in 0..<400 { // 20–80 ms uniform latency, one sample per 5 ms
            rng = rng &* 6_364_136_223_846_793_005 &+ 1
            t += 5_000
            g.notePathDelay(20_000 + (rng >> 33) % 60_000, nowUS: t)
        }
        #expect(g.queueDelayUS < G.queueHealthyUS, "jitter read as \(g.queueDelayUS) µs of queue")
    }

    @Test func lanStillReaches100MegabytesPerSecondInSlowStart() {
        var g = SendGovernor()
        g.start(roundTripUS: 10_000, nowUS: 10_000)
        #expect(g.autoRate == G.initialAutoRate)
        for step in 1...6 {
            let now = UInt64(step) * 200_000
            g.notePathDelay(10_000, nowUS: now)
            g.noteDeferred()
            g.adapt(nowUS: now, ceiling: G.maxAutoRate)
        }
        #expect(g.autoRate >= 100_000_000, "a LAN still climbs in 1.2 s")
    }

    @Test func highRTTBoundsTheInitialFlight() {
        var g = SendGovernor()
        g.start(roundTripUS: 700_000, nowUS: 700_000)
        #expect(g.autoRate < 50_000, "a long path starts with a small flight, not 16 Mbit/s")
        #expect(g.tokens >= g.admissionEstimate, "one RAW tile can ship immediately")
        #expect(g.tokens <= 37_500 / 2, "the burst is under half a second at 0.3 Mbit/s")
        g.refill(nowUS: 1_000_000, limit: .auto)
        g.refill(nowUS: 5_000_000, limit: .auto)
        #expect(g.tokens <= 37_500 / 2, "waiting for the first capture must not restore a LAN burst")
    }

    @Test func firstCongestedAckDoesNotDefineAHealthyPath() {
        var g = SendGovernor()
        g.start(roundTripUS: 175_000, nowUS: 175_000)
        let before = g.autoRate
        g.notePathDelay(700_000, nowUS: 1_000_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_000_000, ceiling: G.maxAutoRate)
        #expect(g.queueDelayUS > G.queueSevereUS)
        #expect(g.autoRate < before && !g.slowStart, "the handshake predates this queue")
    }

    @Test func growthWaitsForTheLongPathsFeedback() {
        var g = SendGovernor()
        g.start(roundTripUS: 700_000, nowUS: 700_000)
        g.notePathDelay(700_000, nowUS: 1_400_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_400_000, ceiling: G.maxAutoRate)
        let after = g.autoRate
        for now in stride(from: UInt64(1_600_000), through: 2_000_000, by: 200_000) {
            g.notePathDelay(700_000, nowUS: now)
            g.noteDeferred()
            g.adapt(nowUS: now, ceiling: G.maxAutoRate)
            #expect(g.autoRate == after, "do not grow several times within one RTT")
        }
        g.notePathDelay(700_000, nowUS: 2_100_000)
        g.noteDeferred()
        g.adapt(nowUS: 2_100_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate > after, "a clean long path still probes upward")
    }

    @Test func aQuietGapExpiresOldCleanSamples() {
        var g = SendGovernor()
        g.notePathDelay(10_000, nowUS: 100_000)
        g.notePathDelay(510_000, nowUS: 1_000_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_000_000, ceiling: G.maxAutoRate)
        #expect(g.queueDelayUS > G.queueSevereUS, "the clean sample is older than both recent windows")
        #expect(g.autoRate < G.initialAutoRate, "back off on the new queue instead of growing")
    }

    @Test func theBaselineCanStillLearnAHigherRTTRoute() {
        var g = SendGovernor()
        g.start(roundTripUS: 175_000, nowUS: 175_000)
        for step in 1...120 {
            g.notePathDelay(700_000, nowUS: 1_000_000 + UInt64(step) * 250_000)
        }
        #expect(g.queueDelayUS < G.queueHealthyUS, "pinning the baseline forever mistakes a route change for a queue")
    }

    @Test func backoffHoldsGrowthToo() {
        var g = SendGovernor()
        sample(&g, queueUS: 100_000, at: 1_000_000)
        g.noteDeferred() // the limit: a building queue is a backoff (app-limited, it would hold)
        g.adapt(nowUS: 1_000_000, ceiling: G.maxAutoRate)
        let after = g.autoRate
        #expect(after < G.initialAutoRate)
        g.notePathDelay(10_000, nowUS: 1_100_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_100_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == after, "a clean ACK cannot immediately undo the cut")
        g.notePathDelay(10_000, nowUS: 1_500_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_500_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate > after)
    }

    @Test func autoGrowsOnlyWhileLimitingOnAnUnqueuedPath() {
        var g = SendGovernor()
        sample(&g, queueUS: 0, at: 100_000)
        g.adapt(nowUS: 100_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate, "not limiting: hold")
        sample(&g, queueUS: 0, at: 300_000)
        g.noteDeferred()
        g.adapt(nowUS: 300_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(Double(G.initialAutoRate) * G.slowStartFactor), "slow start doubles")
        sample(&g, queueUS: 0, at: 400_000)
        g.noteDeferred()
        g.adapt(nowUS: 400_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(Double(G.initialAutoRate) * G.slowStartFactor),
                "one growth step per \(G.growthIntervalUS) µs — the queue sensor's lag")
        sample(&g, queueUS: 0, at: 600_000)
        g.noteDeferred()
        g.adapt(nowUS: 600_000, ceiling: 5_000_000)
        #expect(g.autoRate == 5_000_000, "never above the transport's pace")
    }

    @Test func slowStartEndsAtTheFirstBackoff() {
        var g = SendGovernor()
        var t: UInt64 = 0
        for _ in 0..<3 { // 2 → 4 → 8 → 16 MB/s
            t += G.growthIntervalUS
            sample(&g, queueUS: 0, at: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        #expect(g.autoRate == 16_000_000 && g.slowStart)
        t += G.growthIntervalUS
        sample(&g, queueUS: 100_000, at: t) // a building queue
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(!g.slowStart)
        let after = g.autoRate
        t += G.baselineWindowUS * 3 // a fresh, clean path
        sample(&g, queueUS: 0, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(Double(after) * G.growthFactor), "then ×1.25, not ×2")
    }

    @Test func aBuildingQueueDrainsToTheDeliveryRate() {
        var g = SendGovernor()
        var t: UInt64 = 0
        while g.autoRate < 40_000_000 { // climb first: limiting on a clean path
            t += 30_000
            sample(&g, queueUS: 0, at: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        for i in 0...16 { // the bottleneck delivers 20 MB/s
            g.noteDelivered(500_000, nowUS: t + UInt64(i) * 25_000)
        }
        let delivered = g.deliveryRate ?? 0
        #expect(abs(delivered - 20_000_000) < 1_000_000, "delivery rate \(delivered)")
        t += 500_000
        sample(&g, queueUS: 100_000, at: t)
        g.noteDeferred() // limiting: delivery is the bottleneck's rate, not ours
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(Double(delivered) * G.drainFactor), "drains to 0.9 × delivered")
    }

    /// A quiet screen on a jittery path (#143): readings of a 60–200 ms
    /// queue arrive while the host sends almost nothing. The queue isn't
    /// ours, and cutting a rate we don't use only lowers the next burst's
    /// budget: the rate holds. (Cut ×0.9 per reading, it reached the floor.)
    @Test func aQueueWeArentFeedingHolds() {
        var g = SendGovernor()
        var t: UInt64 = 0
        for _ in 0..<600 { // 5 minutes, a 1 KB update and a 100 ms "queue" every half second
            t += 500_000
            g.noteDelivered(1_000, nowUS: t)
            sample(&g, queueUS: 100_000, at: t)
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        #expect(g.autoRate == G.initialAutoRate, "held at \(g.autoRate)")
        #expect(g.queueHolds > 0 && g.queueCuts == 0)
    }

    /// App-limited but sending enough to fill the path (at least half the
    /// rate delivered in the last second): a building queue may be ours,
    /// and it still backs off gently.
    @Test func aQueueWeAreFeedingStillBacksOff() {
        var g = SendGovernor()
        var t: UInt64 = 1_000_000
        for _ in 0..<40 { // 1.2 MB/s delivered for 1 s, rate 2 MB/s
            t += 25_000
            g.noteDelivered(30_000, nowUS: t)
        }
        sample(&g, queueUS: 100_000, at: t)
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(Double(G.initialAutoRate) * G.drainFactor))
    }

    /// The delivery rate a backoff drains to is measured over the governor's
    /// limited stretch only. Here a minute of a quiet screen sits in the ring
    /// ahead of a burst: across it, delivery reads ~1 KB/s, and 0.9 × that
    /// is the floor (#143). Over the burst it reads the link.
    @Test func aBurstAfterIdleDrainsToItsOwnDelivery() {
        var g = SendGovernor()
        var t: UInt64 = 0
        for _ in 0..<60 { // a minute of 1 KB a second, no queue
            t += 1_000_000
            g.noteDelivered(1_000, nowUS: t)
            sample(&g, queueUS: 0, at: t)
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        // A burst: the governor is the limit, the link delivers 1.6 MB/s.
        for i in 1...12 {
            t += 25_000
            g.noteDelivered(40_000, nowUS: t)
            if i == 1 {
                sample(&g, queueUS: 0, at: t)
                g.noteDeferred()
                g.adapt(nowUS: t, ceiling: G.maxAutoRate) // the stretch starts
            }
        }
        sample(&g, queueUS: 100_000, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        let expected = Int(Double(1_600_000) * G.drainFactor)
        #expect(abs(g.autoRate - expected) < 50_000, "drained to \(g.autoRate), want ~\(expected)")
    }

    /// A severe queue while app-limited halves; the delivered bound applies
    /// only to a limited stretch's reading.
    @Test func aSevereQueueWhileAppLimitedHalves() {
        var g = SendGovernor()
        var t: UInt64 = 0
        for _ in 0..<30 {
            t += 1_000_000
            g.noteDelivered(1_000, nowUS: t)
        }
        sample(&g, queueUS: 300_000, at: t)
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate / 2)
    }

    @Test func severeQueueHalvesOncePerHoldAndTheFloorHolds() {
        var g = SendGovernor()
        sample(&g, queueUS: 500_000, at: 1_000_000)
        g.adapt(nowUS: 1_000_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate / 2)
        sample(&g, queueUS: 500_000, at: 1_100_000)
        g.adapt(nowUS: 1_100_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate / 2, "held: the queue it just cut for is still draining")
        var t: UInt64 = 1_100_000
        for _ in 0..<60 {
            t += 100_000
            sample(&g, queueUS: 500_000, at: t)
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        #expect(g.autoRate == G.minAutoRate, "down to the 64 kbps floor, no lower")
    }

    /// Once a deep queue outlasts the timeout, every batch "times out":
    /// loss is the signal left. Only batches sent after the last cut count.
    @Test func timeoutLossCutsOncePerFreshBatch() {
        var g = SendGovernor()
        g.noteTimeout(datagrams: 20, lost: 18, sentUS: 50_000, nowUS: 100_000)
        g.adapt(nowUS: 100_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate / 2 && g.lossCuts == 1)
        // Sent BEFORE that cut: describes the old rate — ignored.
        g.noteTimeout(datagrams: 20, lost: 18, sentUS: 90_000, nowUS: 700_000)
        g.adapt(nowUS: 700_000, ceiling: G.maxAutoRate)
        #expect(g.lossCuts == 1)
        // Small or mostly-delivered batches aren't loss events.
        g.noteTimeout(datagrams: 4, lost: 4, sentUS: 800_000, nowUS: 1_400_000)
        g.noteTimeout(datagrams: 20, lost: 5, sentUS: 800_000, nowUS: 1_400_000)
        g.adapt(nowUS: 1_400_000, ceiling: G.maxAutoRate)
        #expect(g.lossCuts == 1)
        // No growth for a second after a loss event.
        sample(&g, queueUS: 0, at: 1_500_000)
        g.noteDeferred()
        g.adapt(nowUS: 1_500_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate / 2)
    }

    @Test func encodeOverloadShrinksToTheOldBaseButNoFurther() {
        var g = SendGovernor(fastLinkStart: true) // starts above the 2.8 MB/s base
        for _ in 0..<8 { g.noteEncode(durationUS: 15_000, intervalUS: 16_000) } // ~94 % duty
        var t: UInt64 = 0
        for _ in 0..<40 {
            t += 30_000
            g.adapt(nowUS: t, ceiling: G.maxAutoRate) // no path sample needed
        }
        #expect(g.autoRate == G.encodeBoundFloor)
    }

    @Test func midDutyBlocksGrowthLowDutyAllowsIt() {
        var g = SendGovernor()
        for _ in 0..<16 { g.noteEncode(durationUS: 10_000, intervalUS: 16_000) } // ~62 %
        sample(&g, queueUS: 0, at: 300_000)
        g.noteDeferred()
        g.adapt(nowUS: 300_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate == G.initialAutoRate, "no headroom: hold")
        for _ in 0..<32 { g.noteEncode(durationUS: 2_000, intervalUS: 16_000) } // ~12 %
        sample(&g, queueUS: 0, at: 700_000)
        g.noteDeferred()
        g.adapt(nowUS: 700_000, ceiling: G.maxAutoRate)
        #expect(g.autoRate > G.initialAutoRate, "headroom: grow")
    }

    @Test func limitCapsTheAutoRate() {
        let g = SendGovernor(fastLinkStart: true) // 8.4 MB/s: above the 25 Mbit cap
        #expect(g.rate(.auto) == G.fastStartRate)
        #expect(g.rate(.megabits(25)) == 3_125_000)
        #expect(g.rate(.capped(bytesPerSecond: 100_000_000)) == G.fastStartRate, "a cap is a ceiling, not a target")
    }

    /// The bucket is a quarter-second of the rate: idle time never banks a
    /// burst the link can't take (16 MB at 2 Mbps would be a minute of
    /// queue).
    @Test func bucketIsAQuarterSecondOfTheRate() {
        var g = SendGovernor()
        #expect(g.tokens == Int(Double(G.initialAutoRate) * G.bucketSeconds))
        g.settle(batchBytes: g.tokens, tilesSent: 1)
        #expect(g.tokens == 0)
        g.refill(nowUS: 1_000_000, limit: .auto)
        g.refill(nowUS: 11_000_000, limit: .auto) // 10 s idle
        #expect(g.tokens == g.bucketCapacity(.auto))
        #expect(g.bucketCapacity(.auto) == 500_000)
        for i in 0..<60 { // severe queue → floor rate → floor bucket
            sample(&g, queueUS: 500_000, at: 20_000_000 + UInt64(i) * 500_000)
            g.adapt(nowUS: 20_000_000 + UInt64(i) * 500_000, ceiling: G.maxAutoRate)
        }
        #expect(g.bucketCapacity(.auto) == G.minBucket)
    }

    @Test func refillIsCappedAtTwoSecondsAndTheBucket() {
        var g = SendGovernor(fastLinkStart: true) // the fixed 16 MB bucket
        g.settle(batchBytes: G.bucketCap, tilesSent: 1) // drain
        #expect(g.tokens == 0)
        let limit = RateLimit.megabits(25)
        g.refill(nowUS: 1_000_000, limit: limit)          // first call only anchors
        #expect(g.tokens == 0)
        g.refill(nowUS: 11_000_000, limit: limit)         // 10 s idle → at most 2 s of refill
        #expect(g.tokens == 2 * 3_125_000)
        for t in 2...20 { g.refill(nowUS: 11_000_000 + UInt64(t) * 2_000_000, limit: limit) }
        #expect(g.tokens == G.bucketCap)
    }

    @Test func debtIsBoundedAndTheEstimateLearns() {
        var g = SendGovernor()
        g.settle(batchBytes: 10 * G.bucketCap, tilesSent: 0)
        #expect(g.tokens == -G.bucketCap, "debt is bounded")
        let before = g.admissionEstimate
        for _ in 0..<50 { g.settle(batchBytes: 1_000 * 100, tilesSent: 1_000) } // 100 B per tile
        #expect(g.admissionEstimate < before && g.admissionEstimate >= 256, "estimate tracks reality, floored")
    }

    @Test func postDissolveCapBoundsWanBurstAndRestoresTileEstimateFloor() {
        var g = SendGovernor()
        var t: UInt64 = 0
        for _ in 0..<3 { // climb in slow start to 16 MB/s with tiny DELTA/REF tiles
            t += G.growthIntervalUS
            sample(&g, queueUS: 0, at: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        for _ in 0..<50 { g.settle(batchBytes: 10 * 60, tilesSent: 10) } // decay tileEstimate to floor
        g.refill(nowUS: t + 10_000, limit: .auto)
        g.refill(nowUS: t + 5_000_000, limit: .auto) // bank full 0.25 s = 4 MB burst during video
        #expect(g.autoRate == 16_000_000 && g.slowStart)
        #expect(g.admissionEstimate == 256)
        #expect(g.tokens == 4_000_000)

        // Dissolving on a 28 Mbps (3.5 MB/s) Tailscale WAN link clamps autoRate to 3.5 MB/s,
        // exits slow start, restores tileEstimate >= 2 KB, and caps tokens to one 50 ms slice (175 KB).
        g.capForPostDissolve(linkBytesPerSecond: 3_500_000, burstUS: 50_000, nowUS: t + 5_000_000)
        #expect(g.autoRate == 3_500_000)
        #expect(!g.slowStart)
        #expect(g.admissionEstimate >= Int(G.postDissolveMinTileEstimate))
        #expect(g.tokens <= 175_000)
    }

    @Test func concurrentVideoHandoffTrickleDoesNotCollapseAutoRate() {
        var g = SendGovernor()
        var t: UInt64 = 100_000
        // Start a governor-limited handoff stretch on a 4 Mbps (500 KB/s) link where video carries
        // 425 KB/s and background handoff tile datagrams trickle at 50 KB/s (1,250 B / 25 ms).
        sample(&g, queueUS: 0, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate, concurrentBytesPerSecond: 425_000)
        for _ in 0..<12 {
            t += 25_000
            g.noteDelivered(1_250, nowUS: t)
        }

        // First video-induced 75 ms building queue: must account for 425 KB/s concurrent video
        // (~0.9 * 475 KB/s ≈ 427.5 KB/s) rather than snapping to 0.9 * 50 KB/s = 45 KB/s.
        sample(&g, queueUS: 75_000, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate, concurrentBytesPerSecond: 425_000)
        #expect(g.autoRate >= 400_000, "expected total-link backoff, got \(g.autoRate)")

        // Sustained 20 s of active video holding 75–220 ms queue alongside handoff trickles:
        // autoRate backs off into video's 15% headroom (~63.75 KB/s) and never enters the
        // < 50 KB/s (1.10x / 400 ms) ultra-thin crawl pit.
        let floor = Int((425_000.0 * G.concurrentHeadroomShare).rounded())
        for step in 0..<50 {
            for _ in 0..<16 {
                t += 25_000
                g.noteDelivered(1_250, nowUS: t)
            }
            sample(&g, queueUS: step % 5 == 0 ? 220_000 : 75_000, at: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate, concurrentBytesPerSecond: 425_000)
        }
        #expect(g.autoRate >= floor && g.autoRate >= 50_000,
                "active-video queue cuts must hold above 15% video headroom (\(floor)), got \(g.autoRate)")
    }

    @Test func postDissolveRestoresVideoStarvedAutoRateAndSeedsOneSlice() {
        var g = SendGovernor()
        var t: UInt64 = 1_000_000
        // Force autoRate down into the < 50 KB/s pit and drain tokens to 0.
        for _ in 0..<10 {
            t += 450_000
            sample(&g, queueUS: 300_000, at: t)
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        for _ in 0..<40 { g.settle(batchBytes: 2_000, tilesSent: 1) }
        g.refill(nowUS: t, limit: .auto)
        g.settle(batchBytes: g.tokens, tilesSent: max(1, g.tokens / 2_000))
        #expect(g.autoRate < 50_000 && g.tokens == 0)

        // Video stops after 500 ms of quiet on a 4 Mbps (500 KB/s) link (0.9x floor = 450 KB/s):
        // capForPostDissolve restores autoRate to 450 KB/s, seeds one 50 ms slice (22.5 KB),
        // and clears the decrease hold so the next clean window probes at 1.25x (not 1.10x).
        let dissolveUS = t + 500_000
        g.capForPostDissolve(linkBytesPerSecond: 500_000,
                             floorBytesPerSecond: 450_000,
                             burstUS: 50_000,
                             nowUS: dissolveUS)
        #expect(g.autoRate == 450_000)
        #expect(g.tokens == 22_500)

        let probeUS = dissolveUS + G.recentWindowUS * 3
        g.notePathDelay(10_000, nowUS: probeUS)
        g.noteDeferred()
        g.adapt(nowUS: probeUS, ceiling: G.maxAutoRate)
        #expect(g.autoRate == Int(450_000.0 * G.growthFactor))

        // Low-RTT Wi-Fi path without an upper cap restores upward when starved, and leaves
        // healthy high rates untouched.
        var wifi = SendGovernor()
        wifi.clampToMeasuredDrain(bytesPerSecond: 40_000, nowUS: 100_000)
        wifi.restoreForPostDissolve(floorBytesPerSecond: 2_250_000, burstUS: 50_000, nowUS: 600_000)
        #expect(wifi.autoRate == 2_250_000)

        var fastLan = SendGovernor()
        for step in 1...4 {
            let now = UInt64(step) * 200_000
            fastLan.notePathDelay(2_000, nowUS: now)
            fastLan.noteDeferred()
            fastLan.adapt(nowUS: now, ceiling: G.maxAutoRate)
        }
        let lanRate = fastLan.autoRate
        fastLan.restoreForPostDissolve(floorBytesPerSecond: 2_250_000, burstUS: 50_000, nowUS: 1_000_000)
        #expect(fastLan.autoRate == lanRate, "must not lower an uncongested fast-LAN rate")
    }

    @Test func postDissolveSlowStartPreservationAndUncongestedLANRearm() {
        // 1. Calm cold-start dissolve on an uncongested LAN (`slowStart == true` throughout video):
        //    `restoreForPostDissolve` raises `autoRate` while preserving `slowStart == true` and the
        //    quarter-second slow-start burst bucket (`>= 500 KB`) instead of dropping out of slow start.
        var coldStartLAN = SendGovernor()
        #expect(coldStartLAN.slowStart && coldStartLAN.autoRate == G.initialAutoRate)
        coldStartLAN.refill(nowUS: 10_000, limit: .auto)
        coldStartLAN.restoreForPostDissolve(
            floorBytesPerSecond: 2_250_000,
            burstUS: 50_000,
            nowUS: 420_000
        )
        #expect(coldStartLAN.autoRate == 2_250_000)
        #expect(coldStartLAN.slowStart,
                "uncongested LAN cold-start dissolve must preserve slowStart so CrispMotionGate stays eligible")
        #expect(coldStartLAN.tokens == coldStartLAN.bucketCapacity(.auto),
                "slowStart dissolve on uncongested LAN must retain its quarter-second burst bucket")

        // 2. When a transient queue spike or `capForPostDissolve` exited `slowStart` at `3.5 MB/s`
        //    (`< 6.25 MB/s` = `50 Mbps`), `rearmUncongestedLANSlowStartIfNeeded` waits `10 s`
        //    (`lanSlowStartRearmUS`) of clean `< 20 ms`-queue path readings before re-arming `slowStart`.
        var dippedLAN = SendGovernor()
        dippedLAN.notePathDelay(1_500, nowUS: 50_000)
        dippedLAN.capForPostDissolve(
            linkBytesPerSecond: 4_000_000,
            floorBytesPerSecond: 3_600_000,
            burstUS: 50_000,
            nowUS: 500_000
        )
        #expect(!dippedLAN.slowStart && dippedLAN.autoRate == 3_600_000)

        // Before 10 s hold expires: stays out of slow start.
        dippedLAN.notePathDelay(1_700, nowUS: 5_000_000)
        dippedLAN.rearmUncongestedLANSlowStartIfNeeded(
            minCrispBytesPerSecond: CrispMotionGate.minLinkBytesPerSecond,
            nowUS: 5_000_000
        )
        #expect(!dippedLAN.slowStart)

        // If a standing queue (`>= 20 ms`) is still present at 11 s: must NOT re-arm.
        dippedLAN.notePathDelay(25_000, nowUS: 10_600_000)
        dippedLAN.notePathDelay(25_000, nowUS: 10_850_000)
        dippedLAN.rearmUncongestedLANSlowStartIfNeeded(
            minCrispBytesPerSecond: CrispMotionGate.minLinkBytesPerSecond,
            nowUS: 10_900_000
        )
        #expect(!dippedLAN.slowStart)

        // Once recent standing queue clears (`< 20 ms`) and `>= 10 s` have elapsed: re-arms slow start!
        dippedLAN.notePathDelay(1_600, nowUS: 11_200_000)
        dippedLAN.notePathDelay(1_600, nowUS: 11_500_000)
        dippedLAN.rearmUncongestedLANSlowStartIfNeeded(
            minCrispBytesPerSecond: CrispMotionGate.minLinkBytesPerSecond,
            nowUS: 11_500_000
        )
        #expect(dippedLAN.slowStart)

        // A genuinely thin link that backed off below `initialAutoRate` (`2 MB/s`) never re-arms slow start.
        var thin = SendGovernor()
        thin.clampToMeasuredDrain(bytesPerSecond: 600_000, nowUS: 100_000)
        thin.notePathDelay(2_000, nowUS: 15_000_000)
        thin.rearmUncongestedLANSlowStartIfNeeded(
            minCrispBytesPerSecond: CrispMotionGate.minLinkBytesPerSecond,
            nowUS: 15_000_000
        )
        #expect(!thin.slowStart)
    }

    @Test func lanSlowStartRearmHonorsExitCeilingExponentialBackoffAndSixtySecondLinkEstimateVeto() {
        let crispMin = CrispMotionGate.minLinkBytesPerSecond // 6.25 MB/s (50 Mbps)
        var g = SendGovernor()
        var t: UInt64 = 1_000_000

        func pushClean(_ g: inout SendGovernor, at now: UInt64) {
            g.notePathDelay(10_000, nowUS: now - G.recentWindowUS - 10_000)
            g.notePathDelay(10_000, nowUS: now)
        }
        func pushQueued(_ g: inout SendGovernor, queueUS: UInt64, at now: UInt64) {
            g.notePathDelay(10_000, nowUS: now - 500_000)
            g.notePathDelay(10_000 + queueUS, nowUS: now - G.recentWindowUS - 10_000)
            g.notePathDelay(10_000 + queueUS, nowUS: now)
        }

        // Climb in initial slow start to 4.0 MB/s, then hit a building queue on a ~3.5 MB/s link:
        // exits slow start at 3.6 MB/s with `lastSlowStartExitRate == 4,000,000`.
        t += G.growthIntervalUS
        pushClean(&g, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == 4_000_000 && g.slowStart)

        t += 600_000
        pushQueued(&g, queueUS: 75_000, at: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(!g.slowStart && g.autoRate == 3_600_000)
        #expect(g.lastSlowStartExitRate == 4_000_000)
        #expect(g.lanRearmBackoffShift == 0 && g.currentLanSlowStartRearmUS == 10_000_000)

        // First re-arm after 10 s: caps `2×` step at `slowStartProbeCeiling == 4,000,000` (NOT 7.2 MB/s!)
        // and probes gently at `1.25×` above `4.0 MB/s`.
        t += 10_500_000
        pushClean(&g, at: t)
        g.rearmUncongestedLANSlowStartIfNeeded(minCrispBytesPerSecond: crispMin, nowUS: t)
        #expect(g.slowStart && g.slowStartProbeCeiling == 4_000_000)

        t += G.growthIntervalUS
        g.notePathDelay(10_000, nowUS: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == 4_000_000, "re-armed slow-start probe must clamp 2x jump at previous exit ceiling")

        t += G.growthIntervalUS
        g.notePathDelay(10_000, nowUS: t)
        g.noteDeferred()
        g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        #expect(g.autoRate == 5_000_000, "above exit ceiling, probe must advance at 1.25x instead of 2x")

        // Suppose the 3.5 MB/s link pushes back again (< 6.25 MB/s): backoff shift escalates 10 -> 20 -> 40 -> 60 s!
        let expectedHolds: [UInt64] = [20_000_000, 40_000_000, 60_000_000, 60_000_000]
        for expectedHold in expectedHolds {
            t += 600_000
            pushQueued(&g, queueUS: 80_000, at: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
            #expect(!g.slowStart)
            #expect(g.currentLanSlowStartRearmUS == expectedHold)

            // Before backed-off hold expires: must NOT re-arm!
            let early = t + expectedHold - 1_000_000
            pushClean(&g, at: early)
            g.rearmUncongestedLANSlowStartIfNeeded(minCrispBytesPerSecond: crispMin, nowUS: early)
            #expect(!g.slowStart, "must honor \(expectedHold / 1_000_000) s backed-off re-arm hold")

            t += expectedHold + 500_000
            pushClean(&g, at: t)
            g.rearmUncongestedLANSlowStartIfNeeded(minCrispBytesPerSecond: crispMin, nowUS: t)
            #expect(g.slowStart)
        }

        // Once the bottleneck clears and the probe climbs cleanly to `>= 6.25 MB/s`, backoff resets to 10 s!
        for _ in 0..<5 {
            t += G.growthIntervalUS
            g.notePathDelay(10_000, nowUS: t)
            g.noteDeferred()
            g.adapt(nowUS: t, ceiling: G.maxAutoRate)
        }
        #expect(g.autoRate >= crispMin)
        #expect(g.lanRearmBackoffShift == 0 && g.currentLanSlowStartRearmUS == 10_000_000)
        #expect(g.slowStartProbeCeiling == nil)
    }
}
