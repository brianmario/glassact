package import GlassActWire

/// Incoming packets and playout both run on the playback queue. Only decoded
/// PCM crosses to the render callback. Local arrival time anchors the first
/// deadline. Subsequent deadlines advance by sample count, independent of
/// sender clock offset and the timing of individual arrivals.
///
/// Supports both fixed-delay mode (`adaptive == false`, preserving exact
/// deterministic timing for tests and A/B baselines) and adaptive LAN/WAN
/// jitter-buffer mode (`adaptive == true`, ~5–8 ms on clean LAN, expanding
/// smoothly on jitter, active FEC lookahead, or A/V sync alignment).
package final class SystemAudioPlayout {
    package struct Block: Equatable {
        package let index: UInt32
        package let concealed: Bool
        /// Host monotonic capture timestamp (µs) carried by `AudioExtendedDatagram`
        /// (or extrapolated by FEC), or `0` for legacy `0x41` datagrams.
        package let captureTimestampUS: UInt64
        /// Micro-slew direction for continuous audio time-scaling (`-1` = speed up
        /// slightly to drain excess buffer / match fast sender; `+1` = slow down
        /// slightly to build headroom / match slow sender; `0` = exact 1:1).
        package let timeScaleHint: Int8

        package init(
            index: UInt32,
            concealed: Bool,
            captureTimestampUS: UInt64 = 0,
            timeScaleHint: Int8 = 0
        ) {
            self.index = index
            self.concealed = concealed
            self.captureTimestampUS = captureTimestampUS
            self.timeScaleHint = timeScaleHint
        }

        /// Convenience equality ignoring optional metadata for legacy fixed-mode assertions.
        package static func == (lhs: Block, rhs: Block) -> Bool {
            lhs.index == rhs.index
                && lhs.concealed == rhs.concealed
                && lhs.captureTimestampUS == rhs.captureTimestampUS
                && lhs.timeScaleHint == rhs.timeScaleHint
        }
    }

    package struct Telemetry: Equatable, Sendable {
        package let targetDelayUS: UInt64
        package let jitterUS: UInt64
        package let fecLookaheadUS: UInt64
        package let avSyncExtraDelayUS: UInt64
        package let decodedBlocks: UInt64
        package let concealedBlocks: UInt64
        package let fecRecoveredBlocks: UInt64
        package let lateDrops: UInt64
        package let quietSkips: UInt64
        package let expansions: UInt64
    }

    private static let fixedCapacity = 8
    private static let adaptiveCapacity = 16
    private static let transitBucketUS: UInt64 = 2_000_000
    private static let slackBucketUS: UInt64 = 1_000_000
    private static let fecHoldWindowUS: UInt64 = 2_000_000
    /// Quiet-frame threshold (-40 dBFS) for click-free whole-block skip/expand.
    private static let quietPeakThreshold: Float = 0.01

    private let capacity: Int
    private let concealLimit: Int
    private let adaptive: Bool
    private let minDelayUS: UInt64
    private let maxDelayUS: UInt64
    private let codec: SystemAudioCodec
    private let decoder: any AudioPacketDecoder
    private let framePeriodUS: UInt64
    private let windowUS: UInt64

    private var fractionalUS: UInt64 = 0
    private var bytes: [UInt8]
    private var lengths: [Int]
    private var slotCaptureUS: [UInt64]
    private var slotFromFEC: [Bool]

    private var next: UInt32 = 0
    private var newest: UInt32 = 0
    private var playedThrough: UInt32?
    private var consecutiveLosses = 0
    private var starting = true
    package private(set) var deadlineUS: UInt64?

    // Adaptive jitter & slack state (zero allocations).
    package private(set) var targetDelayUS: UInt64
    private var hasTransitAnchor = false
    private var anchorSeq: UInt32 = 0
    private var anchorArrivalUS: UInt64 = 0
    private var transitBucketStartUS: UInt64 = 0
    private var curTransitMin: Int64 = 0
    private var prevTransitMin: Int64?
    private var jitterUS: UInt64 = 0
    private var peakJitterUS: UInt64 = 0

    private var hasSlack = false
    private var slackBucketStartUS: UInt64 = 0
    /// Sliding 2-bucket maximum arrival slack (`due - arrival` of fastest/base-OWD packets),
    /// which equals the exact playout buffer depth above minimum network one-way delay.
    private var curSlackMax: Int64 = 0
    private var prevSlackMax: Int64?

    private var fecLookaheadUS: UInt64 = 0
    private var lastFECSeenUS: UInt64 = 0
    private var avSyncExtraDelayUS: UInt64 = 0
    private var consecutiveExpansions = 0

    // Direct network arrival bitmap (64-packet sliding window) for exact pre-FEC
    // true-loss accounting immune to packet reordering and early FEC recovery.
    private var hasDirectSeq = false
    private var highestDirectSeq: UInt32 = 0
    private var directReceivedMask: UInt64 = 0
    private var lastAuditedSeq: UInt32 = 0

    // Telemetry & feedback window counters.
    private var totalDecoded: UInt64 = 0
    private var totalConcealed: UInt64 = 0
    private var totalFECRecovered: UInt64 = 0
    private var totalLateDrops: UInt64 = 0
    private var totalQuietSkips: UInt64 = 0
    private var totalExpansions: UInt64 = 0

    private var fbWindowDirectAudited: UInt32 = 0
    private var fbWindowDirectLost: UInt32 = 0
    private var fbWindowPlayedBlocks: UInt32 = 0
    private var fbWindowPostFECLost: UInt32 = 0
    package private(set) var hasImmediateLossTrigger = false

    /// Fixed-delay initializer (preserves exact legacy semantics for unit tests and A/B benchmarks).
    package init?(codec: SystemAudioCodec, delayUS: UInt64 = 20_000) {
        let cap = Self.fixedCapacity
        let frameUS = codec.framePeriodUS
        let winUS = UInt64(cap * codec.frames) * 1_000_000 / UInt64(SystemAudioCodec.sampleRate)
        guard delayUS < winUS, let decoder = codec.makeDecoder() else { return nil }
        self.capacity = cap
        self.concealLimit = max(3, Int(30_000 / max(1, frameUS)))
        self.adaptive = false
        self.minDelayUS = delayUS
        self.maxDelayUS = delayUS
        self.targetDelayUS = delayUS
        self.codec = codec
        self.decoder = decoder
        self.framePeriodUS = frameUS
        self.windowUS = winUS
        self.bytes = [UInt8](repeating: 0, count: cap * codec.maxPacketBytes)
        self.lengths = [Int](repeating: 0, count: cap)
        self.slotCaptureUS = [UInt64](repeating: 0, count: cap)
        self.slotFromFEC = [Bool](repeating: false, count: cap)
    }

    /// Adaptive LAN/WAN playout initializer (~5 ms floor at 5 ms packets, ~8 ms floor at 10 ms packets).
    package init?(
        codec: SystemAudioCodec,
        adaptive: Bool,
        minDelayUS: UInt64? = nil,
        maxDelayUS: UInt64? = nil
    ) {
        let cap = adaptive ? Self.adaptiveCapacity : Self.fixedCapacity
        let frameUS = codec.framePeriodUS
        let winUS = UInt64(cap * codec.frames) * 1_000_000 / UInt64(SystemAudioCodec.sampleRate)
        let defaultMin: UInt64 = adaptive ? (codec.frameDuration == .ms5 ? 5_000 : 8_000) : 20_000
        let defaultMax: UInt64 = adaptive
            ? min(winUS - frameUS, codec.frameDuration == .ms5 ? 50_000 : 60_000)
            : defaultMin
        let lo = minDelayUS ?? defaultMin
        let hi = max(lo, min(maxDelayUS ?? defaultMax, winUS - frameUS))
        guard lo < winUS, let decoder = codec.makeDecoder() else { return nil }
        self.capacity = cap
        self.concealLimit = max(3, Int(30_000 / max(1, frameUS)))
        self.adaptive = adaptive
        self.minDelayUS = lo
        self.maxDelayUS = hi
        self.targetDelayUS = lo
        self.codec = codec
        self.decoder = decoder
        self.framePeriodUS = frameUS
        self.windowUS = winUS
        self.bytes = [UInt8](repeating: 0, count: cap * codec.maxPacketBytes)
        self.lengths = [Int](repeating: 0, count: cap)
        self.slotCaptureUS = [UInt64](repeating: 0, count: cap)
        self.slotFromFEC = [Bool](repeating: false, count: cap)
    }

    package var telemetry: Telemetry {
        Telemetry(
            targetDelayUS: targetDelayUS,
            jitterUS: jitterUS,
            fecLookaheadUS: fecLookaheadUS,
            avSyncExtraDelayUS: avSyncExtraDelayUS,
            decodedBlocks: totalDecoded,
            concealedBlocks: totalConcealed,
            fecRecoveredBlocks: totalFECRecovered,
            lateDrops: totalLateDrops,
            quietSkips: totalQuietSkips,
            expansions: totalExpansions
        )
    }

    /// Updates A/V sync extra delay requested by `AVSyncClock` (adaptive mode only).
    package func setAVSyncExtraDelayUS(_ extraUS: UInt64) {
        guard adaptive else { return }
        avSyncExtraDelayUS = extraUS
        recomputeTargetDelay(nowUS: lastFECSeenUS)
    }

    /// Notes active FEC parity traffic so the adaptive buffer holds enough lookahead
    /// for parity packets to arrive before missing media deadlines.
    package func noteFECActivity(spanPackets: Int, nowUS: UInt64) {
        guard adaptive, spanPackets > 0 else { return }
        fecLookaheadUS = UInt64(spanPackets) * framePeriodUS
        lastFECSeenUS = nowUS
        recomputeTargetDelay(nowUS: nowUS)
    }

    /// Adjusts `deadlineUS` by an exact signed PCM frame delta (e.g. `±1` frame when
    /// `AudioTimeScaler` stretches or compresses a block by 1 sample so timer cadence
    /// stays phase-locked to Core Audio's DAC clock).
    package func nudgeDeadline(byFrames deltaFrames: Int) {
        guard let due = deadlineUS, deltaFrames != 0 else { return }
        let rate = Int64(SystemAudioCodec.sampleRate)
        let deltaNum = Int64(deltaFrames) * 1_000_000 + Int64(fractionalUS)
        let q: Int64
        let r: Int64
        if deltaNum >= 0 {
            q = deltaNum / rate
            r = deltaNum % rate
        } else {
            // Euclidean division so remainder `fractionalUS` stays in `0..<rate`.
            let absNum = -deltaNum
            let ceilDiv = (absNum + rate - 1) / rate
            q = -ceilDiv
            r = ceilDiv * rate - absNum
        }
        let shifted = Int64(bitPattern: due) &+ q
        if shifted >= 0 {
            deadlineUS = UInt64(shifted)
            fractionalUS = UInt64(r)
            if hasSlack {
                curSlackMax &+= q
                if let p = prevSlackMax { prevSlackMax = p &+ q }
            }
        }
    }

    /// Consumes the current feedback window and produces an `AudioFeedback` report for the Host.
    package func takeFeedback(generation: UInt16) -> AudioFeedback {
        // Prefer audited direct-arrival loss (immune to reordering / early FEC recovery);
        // fall back to playout-level loss when a run is shorter than the 16-packet audit lag.
        let lossPermille: UInt16
        if fbWindowDirectAudited > 0 {
            let total = UInt64(fbWindowDirectAudited)
            let lost = UInt64(fbWindowDirectLost)
            lossPermille = UInt16(min(1_000, (lost * 1_000 + total / 2) / total))
        } else if fbWindowPlayedBlocks > 0 {
            let total = UInt64(fbWindowPlayedBlocks)
            let lost = UInt64(fbWindowPostFECLost)
            lossPermille = UInt16(min(1_000, (lost * 1_000 + total / 2) / total))
        } else {
            lossPermille = 0
        }
        let playedTotal = max(1, UInt64(fbWindowPlayedBlocks))
        let unrecPermille = UInt16(min(1_000, (UInt64(fbWindowPostFECLost) * 1_000 + playedTotal / 2) / playedTotal))
        // If unrecovered concealments occurred before the audit horizon caught up, ensure loss >= unrec.
        let reportedLoss = max(lossPermille, unrecPermille)
        fbWindowDirectAudited = 0
        fbWindowDirectLost = 0
        fbWindowPlayedBlocks = 0
        fbWindowPostFECLost = 0
        hasImmediateLossTrigger = false
        return AudioFeedback(
            generation: generation,
            lossPermille: reportedLoss,
            unrecoveredPermille: unrecPermille,
            jitterUS: UInt32(min(UInt64(UInt32.max), max(jitterUS, peakJitterUS))),
            playoutDelayUS: UInt32(min(UInt64(UInt32.max), targetDelayUS))
        )
    }

    /// Some codecs have packet periods that are fractional microseconds.
    /// Keep the remainder so rounding never accumulates across a run.
    private func advance(from due: UInt64, packets: Int) {
        let period = UInt64(packets * codec.frames) * 1_000_000 + fractionalUS
        let rate = UInt64(SystemAudioCodec.sampleRate)
        deadlineUS = due &+ period / rate
        fractionalUS = period % rate
    }

    /// Forget a whole run, including partially decoded sound and the late
    /// packet cutoff. Call on a discontinuity, pause or session change.
    package func reset() {
        clear()
        playedThrough = nil
        hasTransitAnchor = false
        prevTransitMin = nil
        jitterUS = 0
        peakJitterUS = 0
        fecLookaheadUS = 0
        lastFECSeenUS = 0
        avSyncExtraDelayUS = 0
        targetDelayUS = minDelayUS
        hasDirectSeq = false
        highestDirectSeq = 0
        directReceivedMask = 0
        lastAuditedSeq = 0
        fbWindowDirectAudited = 0
        fbWindowDirectLost = 0
        fbWindowPlayedBlocks = 0
        fbWindowPostFECLost = 0
        hasImmediateLossTrigger = false
    }

    /// Shift the opening playout deadline forward when lazy output setup
    /// runs after the first packet arrives (only before any block is read).
    package func reanchor(nowUS: UInt64) {
        guard starting, deadlineUS != nil else { return }
        deadlineUS = nowUS &+ targetDelayUS
    }

    private func clear() {
        decoder.reset()
        for i in 0..<capacity {
            lengths[i] = 0
            slotCaptureUS[i] = 0
            slotFromFEC[i] = false
        }
        starting = true
        consecutiveLosses = 0
        consecutiveExpansions = 0
        fractionalUS = 0
        deadlineUS = nil
        hasSlack = false
        prevSlackMax = nil
    }

    private func discardBacklog() {
        // A concealed block can already be newer than the last arrival.
        // A stalled device must not reopen a slot we have already played.
        if playedThrough.map({ Serial.newer(newest, than: $0) }) ?? true {
            playedThrough = newest
        }
        clear()
    }

    private func recomputeTargetDelay(nowUS: UInt64) {
        guard adaptive else { return }
        let activeFEC: UInt64
        if fecLookaheadUS > 0 && nowUS >= lastFECSeenUS && (nowUS - lastFECSeenUS) <= Self.fecHoldWindowUS {
            activeFEC = fecLookaheadUS
        } else {
            if nowUS > lastFECSeenUS && (nowUS - lastFECSeenUS) > Self.fecHoldWindowUS {
                fecLookaheadUS = 0
            }
            activeFEC = 0
        }
        // `peakJitterUS` tracks the one-sided arrival-lateness envelope above `baseTransit`;
        // adding a small safety margin (2.5 ms at 5 ms, 4 ms at 10 ms) avoids double-counting
        // while keeping clean LAN pinned at `minDelayUS`.
        let jitterMargin = min(UInt64(4_000), framePeriodUS / 2)
        let jitterTarget = max(minDelayUS, peakJitterUS &+ jitterMargin)
        let desired = jitterTarget &+ activeFEC &+ avSyncExtraDelayUS
        targetDelayUS = min(maxDelayUS, max(minDelayUS, desired))
    }

    /// Tracks direct network media arrivals in a 64-packet bitmap and audits sequence numbers
    /// once they fall 40 ms behind `highestDirectSeq` (8 packets at 5 ms, 4 at 10 ms — past
    /// reordering) so pre-FEC loss accounting is exact even when FEC recovers packets early.
    private func recordDirectSequence(_ index: UInt32) {
        let auditLag: UInt32 = codec.frameDuration == .ms5 ? 8 : 4
        if !hasDirectSeq {
            hasDirectSeq = true
            highestDirectSeq = index
            directReceivedMask = 1
            lastAuditedSeq = index &- 1
            return
        }
        if Serial.newer(index, than: highestDirectSeq) {
            let advance = index &- highestDirectSeq
            if advance >= 64 {
                highestDirectSeq = index
                directReceivedMask = 1
                lastAuditedSeq = index &- 1
                return
            }
            // Audit any sequence numbers crossing the `auditLag` horizon before shifting.
            let newHighest = index
            let newHorizon = newHighest &- auditLag
            if Serial.newer(newHorizon, than: lastAuditedSeq) {
                let steps = min(UInt32(64), newHorizon &- lastAuditedSeq)
                for step in 1...steps {
                    let seq = lastAuditedSeq &+ step
                    let received: Bool
                    if seq == newHighest {
                        received = true
                    } else if Serial.newer(seq, than: highestDirectSeq) {
                        received = false
                    } else {
                        let age = highestDirectSeq &- seq
                        received = age < 64 && ((directReceivedMask >> age) & 1) != 0
                    }
                    fbWindowDirectAudited &+= 1
                    if !received { fbWindowDirectLost &+= 1 }
                }
                lastAuditedSeq = newHorizon
            }
            directReceivedMask = (directReceivedMask << advance) | 1
            highestDirectSeq = newHighest
        } else {
            let age = highestDirectSeq &- index
            if age < 64 {
                directReceivedMask |= (UInt64(1) << age)
            }
        }
    }

    private func recordMediaArrival(index: UInt32, nowUS: UInt64) {
        guard adaptive else { return }
        if !hasTransitAnchor {
            hasTransitAnchor = true
            anchorSeq = index
            anchorArrivalUS = nowUS
            transitBucketStartUS = nowUS
            curTransitMin = 0
            prevTransitMin = nil
            recomputeTargetDelay(nowUS: nowUS)
            return
        }
        let deltaPackets = Int64(Int32(bitPattern: index &- anchorSeq))
        // Guard against massive sequence jumps overflowing transit math.
        guard abs(deltaPackets) < 10_000_000 else {
            anchorSeq = index
            anchorArrivalUS = nowUS
            transitBucketStartUS = nowUS
            curTransitMin = 0
            prevTransitMin = nil
            return
        }
        let transit = (Int64(bitPattern: nowUS) &- Int64(bitPattern: anchorArrivalUS))
            &- (deltaPackets &* Int64(framePeriodUS))
        if nowUS >= transitBucketStartUS, nowUS - transitBucketStartUS >= Self.transitBucketUS {
            prevTransitMin = (nowUS - transitBucketStartUS >= Self.transitBucketUS * 2) ? nil : curTransitMin
            curTransitMin = transit
            transitBucketStartUS = nowUS
        } else {
            curTransitMin = min(curTransitMin, transit)
        }
        let baseTransit = prevTransitMin.map { min(curTransitMin, $0) } ?? curTransitMin
        let lateness = transit > baseTransit ? UInt64(transit &- baseTransit) : 0
        if lateness >= jitterUS {
            jitterUS &+= (lateness - jitterUS) / 16
        } else {
            jitterUS &-= (jitterUS - lateness) / 16
        }
        if lateness > peakJitterUS {
            peakJitterUS &+= ((lateness - peakJitterUS) * 3 + 3) / 4
        } else {
            peakJitterUS = (peakJitterUS * 255) / 256
        }
        recomputeTargetDelay(nowUS: nowUS)
    }

    private func recordSlack(index: UInt32, dueUS: UInt64, nowUS: UInt64) {
        guard adaptive, !starting else { return }
        let ahead = Int64(Int32(bitPattern: index &- next))
        let packetDue = Int64(bitPattern: dueUS) &+ (ahead &* Int64(framePeriodUS))
        let slack = packetDue &- Int64(bitPattern: nowUS)
        if !hasSlack {
            hasSlack = true
            slackBucketStartUS = nowUS
            curSlackMax = slack
            prevSlackMax = nil
        } else if nowUS >= slackBucketStartUS, nowUS - slackBucketStartUS >= Self.slackBucketUS {
            prevSlackMax = (nowUS - slackBucketStartUS >= Self.slackBucketUS * 2) ? nil : curSlackMax
            curSlackMax = slack
            slackBucketStartUS = nowUS
        } else {
            curSlackMax = max(curSlackMax, slack)
        }
    }

    /// Estimated current playout buffer depth above minimum network OWD (fastest-packet slack).
    private var currentBufferDepthUS: Int64? {
        guard hasSlack else { return nil }
        return prevSlackMax.map { max(curSlackMax, $0) } ?? curSlackMax
    }

    @discardableResult
    package func insert(
        _ packet: UnsafeRawBufferPointer,
        index: UInt32,
        nowUS: UInt64,
        captureTimestampUS: UInt64 = 0,
        fromFEC: Bool = false
    ) -> Bool {
        guard codec.accepts(packet) else { return false }
        if !fromFEC {
            recordDirectSequence(index)
        }
        if let playedThrough, !Serial.newer(index, than: playedThrough) {
            if adaptive && !fromFEC {
                totalLateDrops &+= 1
                let behind = next &- index
                if behind <= UInt32(capacity) {
                    recordMediaArrival(index: index, nowUS: nowUS)
                }
            }
            return false
        }

        if !fromFEC {
            recordMediaArrival(index: index, nowUS: nowUS)
        }

        if let due = deadlineUS {
            if nowUS >= due, nowUS - due >= windowUS {
                guard Serial.newer(index, than: newest) else { return false }
                discardBacklog()
            } else if Serial.newer(next, than: index) {
                // The first arrival can itself have overtaken its predecessor.
                guard starting, newest &- index < UInt32(capacity) else { return false }
                next = index
            } else if index &- next >= UInt32(capacity) {
                // A large jump starts a new window at the incoming packet.
                guard Serial.newer(index, than: newest) else { return false }
                discardBacklog()
            } else if Serial.newer(index, than: newest) {
                newest = index
            }
        }
        if deadlineUS == nil {
            next = index
            newest = index
            deadlineUS = nowUS &+ targetDelayUS
        } else if !fromFEC, let due = deadlineUS {
            recordSlack(index: index, dueUS: due, nowUS: nowUS)
        }
        let slot = Int(index) % capacity
        guard lengths[slot] == 0 else { return false }
        let start = slot * codec.maxPacketBytes
        bytes.withUnsafeMutableBytes { storage in
            UnsafeMutableRawBufferPointer(rebasing: storage[start..<(start + packet.count)]).copyMemory(from: packet)
        }
        lengths[slot] = packet.count
        slotCaptureUS[slot] = captureTimestampUS
        slotFromFEC[slot] = fromFEC
        return true
    }

    /// Pull one block when due. Nil leaves the output unused. Once the loss
    /// budget runs out, sleep until the next queued block or a fresh arrival.
    package func read(nowUS: UInt64, into pcm: UnsafeMutableBufferPointer<Float>) -> Block? {
        guard let due = deadlineUS, nowUS >= due, pcm.count == codec.samples else { return nil }
        if nowUS - due >= windowUS {
            discardBacklog()
            return nil
        }
        if adaptive {
            recomputeTargetDelay(nowUS: nowUS)
        }
        return readBlock(due: due, nowUS: nowUS, into: pcm, allowQuietSkip: adaptive)
    }

    private func readBlock(
        due: UInt64,
        nowUS: UInt64,
        into pcm: UnsafeMutableBufferPointer<Float>,
        allowQuietSkip: Bool
    ) -> Block? {
        let slot = Int(next) % capacity
        let count = lengths[slot]
        if count == 0 {
            // Adaptive fast expansion: if the target buffer grew (jitter spike, FEC activation,
            // or A/V sync alignment) above our current buffer depth (`currentBufferDepthUS`),
            // conceal one frame while holding `next` so the in-flight packet or FEC recovery lands.
            if adaptive,
               consecutiveExpansions < 2,
               consecutiveLosses < concealLimit,
               let depth = currentBufferDepthUS,
               depth < Int64(targetDelayUS) - Int64(framePeriodUS / 2)
            {
                let decoded = decoder.decode(nil, into: pcm)
                consecutiveExpansions += 1
                consecutiveLosses += 1
                totalExpansions &+= 1
                totalConcealed &+= 1
                starting = false
                advance(from: due, packets: 1)
                // Shift depth estimate up by one packet since deadline moved forward.
                curSlackMax &+= Int64(framePeriodUS)
                if let p = prevSlackMax { prevSlackMax = p &+ Int64(framePeriodUS) }
                guard decoded else { return nil }
                return Block(index: next, concealed: true, captureTimestampUS: 0, timeScaleHint: 0)
            }

            if consecutiveLosses == concealLimit {
                for skip in 1..<capacity {
                    let candidate = next &+ UInt32(skip)
                    if lengths[Int(candidate) % capacity] > 0 {
                        next = candidate
                        playedThrough = candidate &- 1
                        advance(from: due, packets: skip)
                        decoder.reset()
                        consecutiveLosses = 0
                        consecutiveExpansions = 0
                        return nil
                    }
                }
                clear()
                return nil
            }
        }

        let start = slot * codec.maxPacketBytes
        let decoded = bytes.withUnsafeBytes { storage in
            let packet = UnsafeRawBufferPointer(rebasing: storage[start..<(start + count)])
            return decoder.decode(count == 0 ? nil : packet, into: pcm)
        }
        let index = next
        let captureUS = slotCaptureUS[slot]
        let fromFEC = slotFromFEC[slot]
        lengths[slot] = 0
        slotCaptureUS[slot] = 0
        slotFromFEC[slot] = false
        playedThrough = index
        next &+= 1
        starting = false
        consecutiveExpansions = 0

        fbWindowPlayedBlocks &+= 1
        if count == 0 {
            consecutiveLosses += 1
            totalConcealed &+= 1
            fbWindowPostFECLost &+= 1
            hasImmediateLossTrigger = true
        } else {
            consecutiveLosses = 0
            totalDecoded &+= 1
            if fromFEC {
                totalFECRecovered &+= 1
            }
        }

        // Click-free instant contraction on quiet frames when excess buffer > 1 full packet
        // and the next packet is already queued.
        if allowQuietSkip, decoded, count > 0,
           let depth = currentBufferDepthUS,
           depth > Int64(targetDelayUS) + Int64(framePeriodUS),
           lengths[Int(next) % capacity] > 0,
           isQuiet(pcm)
        {
            totalQuietSkips &+= 1
            curSlackMax &-= Int64(framePeriodUS)
            if let p = prevSlackMax { prevSlackMax = p &- Int64(framePeriodUS) }
            return readBlock(due: due, nowUS: nowUS, into: pcm, allowQuietSkip: false)
        }

        advance(from: due, packets: 1)
        guard decoded else { return nil }

        let hint: Int8
        if adaptive, let depth = currentBufferDepthUS {
            let err = depth - Int64(targetDelayUS)
            if err > 3_000 {
                hint = -1 // slightly faster (+0.2%) to shed excess latency / match fast sender
            } else if err < -3_000 {
                hint = 1 // slightly slower (-0.2%) to build headroom / match slow sender
            } else {
                hint = 0
            }
        } else {
            hint = 0
        }
        return Block(index: index, concealed: count == 0, captureTimestampUS: captureUS, timeScaleHint: hint)
    }

    private func isQuiet(_ pcm: UnsafeMutableBufferPointer<Float>) -> Bool {
        let threshold = Self.quietPeakThreshold
        for sample in pcm {
            if abs(sample) > threshold { return false }
        }
        return true
    }
}
