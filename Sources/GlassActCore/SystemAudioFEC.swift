package import GlassActWire

/// Active strided XOR parity configuration for adaptive audio FEC (§3.3, §4.1).
/// Clean LAN links run `.off` (`0%` bandwidth tax, zero extra packets).
package enum AudioFECProfile: Equatable, Hashable, Sendable {
    /// Disabled: zero parity packets emitted.
    case off
    /// Light single-loss protection: 1 parity packet per `groupCount` consecutive frames
    /// (`K = 4, S = 1` at 5 ms = 25 % overhead; `K = 3, S = 1` at 10 ms = 33 % overhead).
    case light(groupCount: UInt8, stride: UInt8)
    /// Burst-resilient interleaved XOR (`K = 2, S = 2` = 50 % overhead): recovers any
    /// isolated drop or 2-packet consecutive burst.
    case burst(groupCount: UInt8, stride: UInt8)
    /// Heavy delayed redundancy (`K = 1, S = 1` delayed by 1 media packet = 100 % overhead):
    /// separates original and copy by one packet interval to survive burst drops on lossy paths.
    case heavy

    package static func lightDefault(for frameDuration: AudioFrameDuration) -> Self {
        switch frameDuration {
        case .ms5: .light(groupCount: 4, stride: 1)
        case .ms10: .light(groupCount: 3, stride: 1)
        }
    }

    package static var burstDefault: Self {
        .burst(groupCount: 2, stride: 2)
    }

    package var isActive: Bool {
        self != .off
    }

    package var groupCount: UInt8 {
        switch self {
        case .off: 0
        case let .light(k, _), let .burst(k, _): k
        case .heavy: 1
        }
    }

    package var stride: UInt8 {
        switch self {
        case .off: 0
        case let .light(_, s), let .burst(_, s): s
        case .heavy: 1
        }
    }

    /// Maximum packet intervals between the first protected media packet and its parity packet.
    package var recoverySpanPackets: Int {
        switch self {
        case .off: 0
        case let .light(k, s), let .burst(k, s): max(1, (Int(k) - 1) * Int(s))
        case .heavy: 1
        }
    }
}

/// Host-side adaptive audio FEC controller (queue-confined on `glassact.host.audio`).
/// Starts `.off` (`0%` tax on clean LAN), snaps up immediately when the Viewer reports
/// audio loss via `AUDIO_FEEDBACK`, and steps back down smoothly after 5 s of clean feedback.
package struct AdaptiveAudioFECController: Sendable {
    package static let stepDownCleanWindowUS: UInt64 = 5_000_000

    package var mode: AudioFECMode = .automatic
    package private(set) var profile: AudioFECProfile = .off
    package private(set) var recommendedPacketLossPercent: UInt32 = 0
    private var cleanSinceUS: UInt64?
    private var lastFrameDuration: AudioFrameDuration = .ms10

    package init(mode: AudioFECMode = .automatic) {
        self.mode = mode
    }

    package mutating func reset(frameDuration: AudioFrameDuration) {
        lastFrameDuration = frameDuration
        cleanSinceUS = nil
        recommendedPacketLossPercent = 0
        profile = mode == .on ? .lightDefault(for: frameDuration) : .off
    }

    @discardableResult
    package mutating func setMode(_ newMode: AudioFECMode, frameDuration: AudioFrameDuration) -> Bool {
        let oldProfile = profile
        let oldLoss = recommendedPacketLossPercent
        mode = newMode
        lastFrameDuration = frameDuration
        switch newMode {
        case .off:
            profile = .off
            recommendedPacketLossPercent = 0
            cleanSinceUS = nil
        case .on:
            if profile == .off {
                profile = .lightDefault(for: frameDuration)
            } else if case .light = profile {
                profile = .lightDefault(for: frameDuration)
            }
        case .automatic:
            if case .light = profile {
                profile = .lightDefault(for: frameDuration)
            }
        }
        return profile != oldProfile || recommendedPacketLossPercent != oldLoss
    }

    /// Incorporates Viewer `AUDIO_FEEDBACK`. Returns `true` when FEC profile or Opus
    /// packet-loss percentage changed.
    @discardableResult
    package mutating func update(
        feedback: AudioFeedback,
        frameDuration: AudioFrameDuration,
        nowUS: UInt64
    ) -> Bool {
        let oldProfile = profile
        let oldLoss = recommendedPacketLossPercent
        lastFrameDuration = frameDuration

        guard mode != .off else {
            profile = .off
            recommendedPacketLossPercent = 0
            cleanSinceUS = nil
            return profile != oldProfile || recommendedPacketLossPercent != oldLoss
        }

        let loss = feedback.lossPermille
        let floorProfile: AudioFECProfile = mode == .on ? .lightDefault(for: frameDuration) : .off
        let rawDesired: AudioFECProfile
        if loss >= 120 {
            // Never jump directly `.off -> .heavy` on a single short-window trigger;
            // engage `.burst` first and escalate `.burst -> .heavy` if severe loss persists.
            rawDesired = profile == .off ? .burstDefault : .heavy
        } else if loss >= 30 {
            rawDesired = .burstDefault
        } else if loss >= 5 {
            rawDesired = .lightDefault(for: frameDuration)
        } else {
            rawDesired = floorProfile
        }
        let desired = tierRank(rawDesired) < tierRank(floorProfile) ? floorProfile : rawDesired

        if tierRank(desired) > tierRank(profile) {
            // Fast attack on rising loss.
            profile = desired
            cleanSinceUS = nil
            let reportedPct = UInt32(min(50, (Int(loss) + 5) / 10))
            recommendedPacketLossPercent = max(recommendedPacketLossPercent, max(1, reportedPct))
        } else if tierRank(desired) == tierRank(profile) {
            // Stable at the active tier.
            cleanSinceUS = nil
            if case .light = profile {
                profile = .lightDefault(for: frameDuration)
            }
            if loss >= 5 {
                let reportedPct = UInt32(min(50, (Int(loss) + 5) / 10))
                recommendedPacketLossPercent = max(recommendedPacketLossPercent, max(1, reportedPct))
            } else if profile == .off {
                recommendedPacketLossPercent = 0
            }
        } else {
            // Sustained loss below the active tier: step down one tier every `stepDownCleanWindowUS`.
            if let since = cleanSinceUS {
                if nowUS >= since, nowUS - since >= Self.stepDownCleanWindowUS {
                    profile = stepDown(from: profile, floor: desired, frameDuration: frameDuration)
                    cleanSinceUS = tierRank(profile) > tierRank(desired) ? nowUS : nil
                    if profile == .off {
                        recommendedPacketLossPercent = 0
                    } else {
                        let reportedPct = loss >= 5 ? UInt32(min(50, (Int(loss) + 5) / 10)) : 0
                        recommendedPacketLossPercent = max(reportedPct, recommendedPacketLossPercent / 2)
                    }
                }
            } else {
                cleanSinceUS = nowUS
            }
        }

        if mode == .on && profile == .off {
            profile = .lightDefault(for: frameDuration)
        }
        return profile != oldProfile || recommendedPacketLossPercent != oldLoss
    }

    private func tierRank(_ p: AudioFECProfile) -> Int {
        switch p {
        case .off: 0
        case .light: 1
        case .burst: 2
        case .heavy: 3
        }
    }

    private func stepDown(
        from current: AudioFECProfile,
        floor: AudioFECProfile,
        frameDuration: AudioFrameDuration
    ) -> AudioFECProfile {
        let next: AudioFECProfile = switch current {
        case .heavy: .burstDefault
        case .burst: .lightDefault(for: frameDuration)
        case .light: .off
        case .off: .off
        }
        return tierRank(next) < tierRank(floor) ? floor : next
    }
}

/// Zero-allocation host-side strided XOR parity encoder (INV-7).
package final class AudioFECEncoder {
    private static let maxLanes = Int(AudioFECDatagram.maxStride)
    private static let maxBytes = AudioFECDatagram.maxPayloadBytes

    private var laneStorage: [UInt8]
    private var laneBaseSeq = [UInt32](repeating: 0, count: maxLanes)
    private var laneExpectedSeq = [UInt32](repeating: 0, count: maxLanes)
    private var laneCount = [Int](repeating: 0, count: maxLanes)
    private var laneMaxLen = [Int](repeating: 0, count: maxLanes)
    private var laneLenXOR = [UInt16](repeating: 0, count: maxLanes)

    private var activeGeneration: UInt16 = 0
    private var activeCodec: UInt8 = 0
    private var activeFrameDuration: AudioFrameDuration = .ms10
    private var activeProfile: AudioFECProfile = .off
    private var hasStream = false

    package init() {
        laneStorage = [UInt8](repeating: 0, count: Self.maxLanes * Self.maxBytes)
    }

    package func reset() {
        for i in 0..<Self.maxLanes {
            laneCount[i] = 0
            laneMaxLen[i] = 0
            laneLenXOR[i] = 0
        }
        hasStream = false
    }

    /// Feeds one emitted media packet into the FEC accumulator. When a parity group
    /// completes (or when `.heavy` emits the delayed copy of `sequence - 1`), invokes
    /// `emit` synchronously with a zero-copy view of the parity payload.
    package func feedMedia(
        sequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        frameDuration: AudioFrameDuration,
        payload: UnsafeRawBufferPointer,
        profile: AudioFECProfile,
        emit: (AudioFECDatagram, UnsafeRawBufferPointer) -> Void
    ) {
        guard profile.isActive else {
            if hasStream { reset() }
            return
        }
        guard payload.count > 0, payload.count <= AudioExtendedDatagram.maxPayloadBytes else { return }

        if !hasStream || activeGeneration != generation || activeCodec != codec
            || activeFrameDuration != frameDuration || activeProfile != profile
        {
            reset()
            activeGeneration = generation
            activeCodec = codec
            activeFrameDuration = frameDuration
            activeProfile = profile
            hasStream = true
        }

        switch profile {
        case .off:
            return

        case .heavy:
            // Emit the buffered previous packet (delayed by 1 media interval so bursts don't kill both).
            if laneCount[0] == 1 && sequence == laneExpectedSeq[0] && laneMaxLen[0] > 0 {
                let header = AudioFECDatagram(
                    baseSequence: laneBaseSeq[0],
                    generation: generation,
                    codec: codec,
                    frameDuration: frameDuration,
                    groupCount: 1,
                    stride: 1,
                    lengthXOR: laneLenXOR[0]
                )
                let len = laneMaxLen[0]
                laneStorage.withUnsafeBytes { raw in
                    emit(header, UnsafeRawBufferPointer(rebasing: raw[0..<len]))
                }
            }
            // Store current packet into lane 0 for the next interval.
            laneStorage.withUnsafeMutableBytes { dst in
                UnsafeMutableRawBufferPointer(rebasing: dst[0..<payload.count]).copyMemory(from: payload)
            }
            laneBaseSeq[0] = sequence
            laneExpectedSeq[0] = sequence &+ 1
            laneCount[0] = 1
            laneMaxLen[0] = payload.count
            laneLenXOR[0] = UInt16(payload.count)

        case let .light(groupCount, stride), let .burst(groupCount, stride):
            let s = Int(stride)
            let k = Int(groupCount)
            guard s >= 1, s <= Self.maxLanes, k >= 2, k <= Int(AudioFECDatagram.maxGroupCount) else { return }
            let lane = Int(sequence % UInt32(s))
            let baseOffset = lane * Self.maxBytes

            if laneCount[lane] > 0 && sequence != laneExpectedSeq[lane] {
                laneCount[lane] = 0
                laneMaxLen[lane] = 0
                laneLenXOR[lane] = 0
            }

            if laneCount[lane] == 0 {
                laneStorage.withUnsafeMutableBytes { dst in
                    UnsafeMutableRawBufferPointer(rebasing: dst[baseOffset..<(baseOffset + payload.count)])
                        .copyMemory(from: payload)
                }
                laneBaseSeq[lane] = sequence
                laneExpectedSeq[lane] = sequence &+ UInt32(s)
                laneCount[lane] = 1
                laneMaxLen[lane] = payload.count
                laneLenXOR[lane] = UInt16(payload.count)
            } else {
                let prevMax = laneMaxLen[lane]
                let newMax = max(prevMax, payload.count)
                laneStorage.withUnsafeMutableBufferPointer { dst in
                    if newMax > prevMax {
                        for idx in (baseOffset + prevMax)..<(baseOffset + newMax) {
                            dst[idx] = 0
                        }
                    }
                    if let src = payload.baseAddress?.assumingMemoryBound(to: UInt8.self) {
                        for i in 0..<payload.count {
                            dst[baseOffset + i] ^= src[i]
                        }
                    }
                }
                laneMaxLen[lane] = newMax
                laneLenXOR[lane] ^= UInt16(payload.count)
                laneCount[lane] += 1
                laneExpectedSeq[lane] = sequence &+ UInt32(s)
            }

            if laneCount[lane] == k {
                let header = AudioFECDatagram(
                    baseSequence: laneBaseSeq[lane],
                    generation: generation,
                    codec: codec,
                    frameDuration: frameDuration,
                    groupCount: groupCount,
                    stride: stride,
                    lengthXOR: laneLenXOR[lane]
                )
                let len = laneMaxLen[lane]
                laneStorage.withUnsafeBytes { raw in
                    emit(header, UnsafeRawBufferPointer(rebasing: raw[baseOffset..<(baseOffset + len)]))
                }
                laneCount[lane] = 0
                laneMaxLen[lane] = 0
                laneLenXOR[lane] = 0
            }
        }
    }
}

/// Zero-allocation viewer-side strided XOR FEC recoverer (INV-6, INV-7).
/// Holds a fixed 16-slot media history ring and 8-slot parity buffer; recovers any
/// single missing packet per FEC group immediately upon arrival of the completing packet.
package final class AudioFECRecoverer {
    private static let mediaCapacity = 16
    private static let mediaMask = mediaCapacity - 1
    private static let parityCapacity = 8
    private static let maxBytes = AudioFECDatagram.maxPayloadBytes

    private var mediaStorage: [UInt8]
    private var mediaSeq = [UInt32](repeating: 0, count: mediaCapacity)
    private var mediaLen = [Int](repeating: 0, count: mediaCapacity)
    private var mediaCaptureUS = [UInt64](repeating: 0, count: mediaCapacity)
    private var mediaValid = [Bool](repeating: false, count: mediaCapacity)

    private var parityStorage: [UInt8]
    private var parityHeader = [AudioFECDatagram?](repeating: nil, count: parityCapacity)
    private var parityLen = [Int](repeating: 0, count: parityCapacity)
    private var parityCursor = 0

    private var recoveredScratch: [UInt8]

    private var generation: UInt16 = 0
    private var codec: UInt8 = 0
    private var frameDuration: AudioFrameDuration = .ms10
    private var active = false
    private var hasRefTimestamp = false
    private var refSequence: UInt32 = 0
    private var refCaptureUS: UInt64 = 0

    package private(set) var recoveredCount: UInt64 = 0

    package init() {
        mediaStorage = [UInt8](repeating: 0, count: Self.mediaCapacity * Self.maxBytes)
        parityStorage = [UInt8](repeating: 0, count: Self.parityCapacity * Self.maxBytes)
        recoveredScratch = [UInt8](repeating: 0, count: Self.maxBytes)
    }

    package func reset() {
        for i in 0..<Self.mediaCapacity { mediaValid[i] = false }
        for i in 0..<Self.parityCapacity { parityHeader[i] = nil }
        parityCursor = 0
        active = false
        hasRefTimestamp = false
    }

    private func ensureStream(generation: UInt16, codec: UInt8, frameDuration: AudioFrameDuration) {
        if !active || self.generation != generation || self.codec != codec || self.frameDuration != frameDuration {
            reset()
            self.generation = generation
            self.codec = codec
            self.frameDuration = frameDuration
            active = true
        }
    }

    private func storeMedia(sequence: UInt32, captureTimestampUS: UInt64, payload: UnsafeRawBufferPointer) {
        guard payload.count > 0, payload.count <= AudioExtendedDatagram.maxPayloadBytes else { return }
        let slot = Int(sequence) & Self.mediaMask
        let offset = slot * Self.maxBytes
        mediaStorage.withUnsafeMutableBytes { dst in
            UnsafeMutableRawBufferPointer(rebasing: dst[offset..<(offset + payload.count)])
                .copyMemory(from: payload)
        }
        mediaSeq[slot] = sequence
        mediaLen[slot] = payload.count
        mediaCaptureUS[slot] = captureTimestampUS
        mediaValid[slot] = true
        if captureTimestampUS > 0 {
            refSequence = sequence
            refCaptureUS = captureTimestampUS
            hasRefTimestamp = true
        }
    }

    /// Records a received media packet and checks whether any stored parity group
    /// can now recover an earlier missing media packet.
    package func recordMedia(
        sequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        frameDuration: AudioFrameDuration,
        captureTimestampUS: UInt64,
        payload: UnsafeRawBufferPointer,
        emitRecovered: (UInt32, UInt64, UnsafeRawBufferPointer) -> Void
    ) {
        guard payload.count > 0, payload.count <= AudioExtendedDatagram.maxPayloadBytes else { return }
        ensureStream(generation: generation, codec: codec, frameDuration: frameDuration)
        storeMedia(sequence: sequence, captureTimestampUS: captureTimestampUS, payload: payload)
        drainRecoverable(emitRecovered: emitRecovered)
    }

    /// Processes an inbound `AudioFECDatagram` (`0x43`). Recovers immediately when
    /// `K - 1` of the `K` protected media packets are already present, otherwise buffers
    /// the parity packet in the fixed ring until the remaining packet arrives.
    package func insertParity(
        header: AudioFECDatagram,
        parityPayload: UnsafeRawBufferPointer,
        emitRecovered: (UInt32, UInt64, UnsafeRawBufferPointer) -> Void
    ) {
        guard parityPayload.count > 0, parityPayload.count <= Self.maxBytes else { return }
        guard active,
              header.generation == generation,
              header.codec == codec,
              header.frameDuration == frameDuration else { return }

        // Check if this parity packet can be resolved immediately or is already redundant.
        let status = inspectParity(header)
        switch status {
        case .redundant:
            return
        case let .recoverable(missingSeq):
            if recover(header: header, parityPayload: parityPayload, missingSeq: missingSeq, emitRecovered: emitRecovered) {
                drainRecoverable(emitRecovered: emitRecovered)
            }
            return
        case .pending:
            let slot = parityCursor
            parityCursor = (parityCursor + 1) % Self.parityCapacity
            let offset = slot * Self.maxBytes
            parityStorage.withUnsafeMutableBytes { dst in
                UnsafeMutableRawBufferPointer(rebasing: dst[offset..<(offset + parityPayload.count)])
                    .copyMemory(from: parityPayload)
            }
            parityHeader[slot] = header
            parityLen[slot] = parityPayload.count
        }
    }

    private enum ParityStatus {
        case redundant
        case recoverable(UInt32)
        case pending
    }

    private func inspectParity(_ header: AudioFECDatagram) -> ParityStatus {
        let k = Int(header.groupCount)
        let s = UInt32(header.stride)
        var missingCount = 0
        var missingSeq: UInt32 = 0
        for i in 0..<k {
            let seq = header.baseSequence &+ UInt32(i) &* s
            let slot = Int(seq) & Self.mediaMask
            if !mediaValid[slot] || mediaSeq[slot] != seq {
                missingCount += 1
                missingSeq = seq
                if missingCount > 1 { return .pending }
            }
        }
        return missingCount == 0 ? .redundant : .recoverable(missingSeq)
    }

    private func drainRecoverable(emitRecovered: (UInt32, UInt64, UnsafeRawBufferPointer) -> Void) {
        // Bounded iterative pass so cascaded recoveries never recurse.
        for _ in 0..<Self.parityCapacity {
            var progressed = false
            for slot in 0..<Self.parityCapacity {
                guard let header = parityHeader[slot] else { continue }
                switch inspectParity(header) {
                case .redundant:
                    parityHeader[slot] = nil
                case .pending:
                    continue
                case let .recoverable(missingSeq):
                    let pLen = parityLen[slot]
                    let pOffset = slot * Self.maxBytes
                    parityHeader[slot] = nil
                    let ok = parityStorage.withUnsafeBytes { raw in
                        let view = UnsafeRawBufferPointer(rebasing: raw[pOffset..<(pOffset + pLen)])
                        return recover(header: header, parityPayload: view, missingSeq: missingSeq, emitRecovered: emitRecovered)
                    }
                    if ok { progressed = true }
                }
            }
            if !progressed { break }
        }
    }

    private func recover(
        header: AudioFECDatagram,
        parityPayload: UnsafeRawBufferPointer,
        missingSeq: UInt32,
        emitRecovered: (UInt32, UInt64, UnsafeRawBufferPointer) -> Void
    ) -> Bool {
        let k = Int(header.groupCount)
        let s = UInt32(header.stride)
        var lenXOR = header.lengthXOR
        var neighborSeq: UInt32 = 0
        var neighborCaptureUS: UInt64 = 0

        for i in 0..<k {
            let seq = header.baseSequence &+ UInt32(i) &* s
            if seq == missingSeq { continue }
            let slot = Int(seq) & Self.mediaMask
            guard mediaValid[slot] && mediaSeq[slot] == seq else { return false }
            lenXOR ^= UInt16(mediaLen[slot])
            if neighborCaptureUS == 0 && mediaCaptureUS[slot] > 0 {
                neighborSeq = seq
                neighborCaptureUS = mediaCaptureUS[slot]
            }
        }

        let recoveredLen = Int(lenXOR)
        guard recoveredLen > 0, recoveredLen <= AudioExtendedDatagram.maxPayloadBytes else { return false }

        // XOR parity payload with every present member into `recoveredScratch`.
        let copyParity = min(parityPayload.count, recoveredLen)
        recoveredScratch.withUnsafeMutableBytes { dst in
            UnsafeMutableRawBufferPointer(rebasing: dst[0..<copyParity])
                .copyMemory(from: UnsafeRawBufferPointer(rebasing: parityPayload[0..<copyParity]))
            if copyParity < recoveredLen {
                UnsafeMutableRawBufferPointer(rebasing: dst[copyParity..<recoveredLen]).initializeMemory(as: UInt8.self, repeating: 0)
            }
        }
        mediaStorage.withUnsafeBufferPointer { mediaBuf in
            recoveredScratch.withUnsafeMutableBufferPointer { dst in
                for i in 0..<k {
                    let seq = header.baseSequence &+ UInt32(i) &* s
                    if seq == missingSeq { continue }
                    let slot = Int(seq) & Self.mediaMask
                    let offset = slot * Self.maxBytes
                    let n = min(mediaLen[slot], recoveredLen)
                    for b in 0..<n {
                        dst[b] ^= mediaBuf[offset + b]
                    }
                }
            }
        }

        // Reconstruct exact Host monotonic capture timestamp for A/V sync.
        let recoveredCaptureUS: UInt64
        if neighborCaptureUS > 0 {
            recoveredCaptureUS = extrapolateCaptureUS(
                targetSeq: missingSeq, refSeq: neighborSeq, refCaptureUS: neighborCaptureUS
            )
        } else if hasRefTimestamp {
            recoveredCaptureUS = extrapolateCaptureUS(
                targetSeq: missingSeq, refSeq: refSequence, refCaptureUS: refCaptureUS
            )
        } else {
            recoveredCaptureUS = 0
        }

        recoveredCount &+= 1
        recoveredScratch.withUnsafeBytes { raw in
            let view = UnsafeRawBufferPointer(rebasing: raw[0..<recoveredLen])
            storeMedia(sequence: missingSeq, captureTimestampUS: recoveredCaptureUS, payload: view)
            emitRecovered(missingSeq, recoveredCaptureUS, view)
        }
        return true
    }

    private func extrapolateCaptureUS(targetSeq: UInt32, refSeq: UInt32, refCaptureUS: UInt64) -> UInt64 {
        let deltaPackets = Int64(Int32(bitPattern: targetSeq &- refSeq))
        let deltaUS = deltaPackets &* Int64(frameDuration.durationUS)
        let result = Int64(bitPattern: refCaptureUS) &+ deltaUS
        return result > 0 ? UInt64(result) : 0
    }
}
