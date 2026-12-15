package import GlassActWire

/// Active adaptive audio FEC configuration (§3.3, §4.1).
/// Clean LAN links run `.off` (`0 %` bandwidth, packet, and CPU tax).
/// Peers with `WireCaps.audioRedundancy` use compact piggybacked low-bitrate CELT
/// redundancy (`RED`) inside `0x42` (zero extra UDP packets, 5–20 ms lookahead);
/// peers with only `WireCaps.audioEnhanced` fall back to `0x43` strided XOR parity.
package enum AudioFECProfile: Equatable, Hashable, Sendable {
    /// Disabled: zero FEC overhead.
    case off
    /// Legacy `0x43` light single-loss XOR parity (`K = 4, S = 1` at 5 ms = 25 %;
    /// `K = 3, S = 1` at 10 ms = 33 %).
    case light(groupCount: UInt8, stride: UInt8)
    /// Legacy `0x43` burst-resilient interleaved XOR (`K = 3, S = 2` at 5 ms = 33 %;
    /// `K = 2, S = 2` at 10 ms = 50 %): recovers isolated drops and 2-packet bursts.
    case burst(groupCount: UInt8, stride: UInt8)
    /// Legacy `0x43` heavy delayed redundancy (`K = 1, S = 1` delayed by 1 media packet = 100 %):
    /// reserved for sustained severe loss when burst XOR is overwhelmed.
    case heavy
    /// Additive `WireCaps.audioRedundancy`: 1 piggybacked low-bitrate CELT block at
    /// `seq - offset` (default `offset = 1`, `span = 1` pkt = 5/10 ms). Recovers ~95–98 %
    /// of uniform drops with zero extra UDP packets.
    case redSingle(offset: UInt8)
    /// Additive `WireCaps.audioRedundancy`: 1 piggybacked low-bitrate CELT block at
    /// `seq - offset` (default `offset = 2`, `span = 2` pkts = 10/20 ms). Recovers ~95–98 %
    /// of isolated drops AND 2-packet consecutive bursts at the same bandwidth as `.redSingle`.
    case redBurst(offset: UInt8)
    /// Additive `WireCaps.audioRedundancy`: 2 piggybacked low-bitrate CELT blocks at
    /// `seq - firstOffset` and `seq - secondOffset` (default `1, 3`, `span = 3` pkts = 15/30 ms).
    /// Recovers isolated, 2-packet, and 3-packet bursts under severe loss (`>= 10 %`).
    case redDouble(firstOffset: UInt8, secondOffset: UInt8)

    package static func lightDefault(for frameDuration: AudioFrameDuration) -> Self {
        switch frameDuration {
        case .ms5: .light(groupCount: 4, stride: 1)
        case .ms10: .light(groupCount: 3, stride: 1)
        }
    }

    package static func burstDefault(for frameDuration: AudioFrameDuration) -> Self {
        // K=2, S=2 (span = 2 pkts: 10 ms at 5 ms, 20 ms at 10 ms) fits comfortably inside
        // adaptive playout headroom with 0 late parities; K=3/4 S=2 (span 4–6) pushes 5 ms
        // and 10 ms playout age to the 50–60 ms ceiling and drops late recoveries.
        .burst(groupCount: 2, stride: 2)
    }

    package static var burstDefault: Self {
        .burst(groupCount: 2, stride: 2)
    }

    package static var redSingleDefault: Self {
        .redSingle(offset: 1)
    }

    package static var redBurstDefault: Self {
        .redBurst(offset: 2)
    }

    package static var redDoubleDefault: Self {
        .redDouble(firstOffset: 1, secondOffset: 3)
    }

    package var isActive: Bool {
        self != .off
    }

    package var isRED: Bool {
        switch self {
        case .redSingle, .redBurst, .redDouble: true
        case .off, .light, .burst, .heavy: false
        }
    }

    package var isXOR: Bool {
        switch self {
        case .light, .burst, .heavy: true
        case .off, .redSingle, .redBurst, .redDouble: false
        }
    }

    package var groupCount: UInt8 {
        switch self {
        case .off, .redSingle, .redBurst, .redDouble: 0
        case let .light(k, _), let .burst(k, _): k
        case .heavy: 1
        }
    }

    package var stride: UInt8 {
        switch self {
        case .off, .redSingle, .redBurst, .redDouble: 0
        case let .light(_, s), let .burst(_, s): s
        case .heavy: 1
        }
    }

    /// Maximum packet intervals between a protected media packet and its FEC recovery packet.
    package var recoverySpanPackets: Int {
        switch self {
        case .off: 0
        case let .light(k, s), let .burst(k, s): max(1, (Int(k) - 1) * Int(s))
        case .heavy: 1
        case let .redSingle(d), let .redBurst(d): Int(d)
        case let .redDouble(d1, d2): Int(max(d1, d2))
        }
    }
}

/// Host-side adaptive audio FEC controller (queue-confined on `glassact.host.audio`).
/// Starts `.off` (`0 %` tax on clean LAN), fast-attacks to tier 1 on the first observed
/// loss, gates higher-tier escalations on actual post-FEC `unrecoveredPermille` smoothed
/// over time (preventing short 100 ms fast-trigger windows from falsely escalating), and
/// steps down smoothly after 5 s of clean feedback.
package struct AdaptiveAudioFECController: Sendable {
    package static let stepDownCleanWindowUS: UInt64 = 5_000_000
    private static let ewmaTauUS: Double = 1_500_000.0
    private static let tier1EscalationGraceUS: UInt64 = 400_000
    private static let tier2EscalationGraceUS: UInt64 = 600_000

    package var mode: AudioFECMode = .automatic
    package var supportsRedundancy: Bool = false
    package private(set) var profile: AudioFECProfile = .off
    package private(set) var recommendedPacketLossPercent: UInt32 = 0
    private var cleanSinceUS: UInt64?
    private var lastFeedbackUS: UInt64?
    private var lastEscalationUS: UInt64?
    private var smoothedLossPermille: Double = 0
    private var smoothedUnrecoveredPermille: Double = 0
    private var lastFrameDuration: AudioFrameDuration = .ms10

    package init(mode: AudioFECMode = .automatic, supportsRedundancy: Bool = false) {
        self.mode = mode
        self.supportsRedundancy = supportsRedundancy
    }

    package mutating func reset(frameDuration: AudioFrameDuration, supportsRedundancy: Bool? = nil) {
        if let supportsRedundancy {
            self.supportsRedundancy = supportsRedundancy
        }
        lastFrameDuration = frameDuration
        cleanSinceUS = nil
        lastFeedbackUS = nil
        lastEscalationUS = nil
        smoothedLossPermille = 0
        smoothedUnrecoveredPermille = 0
        recommendedPacketLossPercent = 0
        profile = mode == .on ? tierProfile(rank: 1, frameDuration: frameDuration) : .off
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
            lastEscalationUS = nil
            smoothedLossPermille = 0
            smoothedUnrecoveredPermille = 0
        case .on:
            let rank = max(1, tierRank(profile))
            profile = tierProfile(rank: rank, frameDuration: frameDuration)
        case .automatic:
            let rank = tierRank(profile)
            if rank > 0 {
                profile = tierProfile(rank: rank, frameDuration: frameDuration)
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
            lastFeedbackUS = nowUS
            lastEscalationUS = nil
            smoothedLossPermille = 0
            smoothedUnrecoveredPermille = 0
            return profile != oldProfile || recommendedPacketLossPercent != oldLoss
        }

        let loss = feedback.lossPermille
        let unrec = feedback.unrecoveredPermille
        let dtUS: UInt64
        if let prev = lastFeedbackUS {
            dtUS = nowUS >= prev ? min(2_000_000, max(50_000, nowUS - prev)) : 500_000
        } else {
            dtUS = 500_000
        }
        lastFeedbackUS = nowUS

        let currentRank = tierRank(profile)
        let floorRank = mode == .on ? 1 : 0

        // Time-weighted EWMA prevents tiny 100 ms fast-trigger windows (10 packets at 10 ms)
        // from inflating a single concealment into a 100–200‰ spike.
        let alpha = min(1.0, Double(dtUS) / Self.ewmaTauUS)
        let inPostEscalationSettle: Bool
        if let esc = lastEscalationUS {
            inPostEscalationSettle = nowUS < esc || (nowUS - esc) < 200_000
        } else {
            inPostEscalationSettle = false
        }

        if currentRank == 0 && (loss >= 5 || unrec >= 5) {
            smoothedLossPermille = min(Double(loss), 60.0)
            smoothedUnrecoveredPermille = 0.0
        } else {
            smoothedLossPermille += alpha * (Double(loss) - smoothedLossPermille)
            if !inPostEscalationSettle {
                smoothedUnrecoveredPermille += alpha * (Double(unrec) - smoothedUnrecoveredPermille)
            }
        }

        let graceElapsed: Bool
        if let esc = lastEscalationUS {
            let required = currentRank <= 1 ? Self.tier1EscalationGraceUS : Self.tier2EscalationGraceUS
            graceElapsed = nowUS >= esc && (nowUS - esc) >= required
        } else {
            graceElapsed = true
        }

        var nextRank = currentRank
        switch currentRank {
        case 0:
            // Fast attack from `.off` -> tier 1 on the first observed loss.
            // Never jump straight past tier 1 on an opening window (which can include
            // adaptive jitter-buffer startup expansion concealments).
            if loss >= 5 || unrec >= 5 {
                nextRank = 1
            }
        case 1:
            // Escalate tier 1 -> tier 2 only when post-FEC residual concealments in the
            // current window prove tier 1 is insufficient (e.g. 2-packet bursts defeating
            // S=1 XOR or d=1 RED). Never escalate on an `unrec == 0` feedback.
            // Switching `.redSingle(1) -> .redBurst(2)` costs 0 % extra bandwidth (still
            // 1 RED block/pkt), so use a responsive threshold; XOR `.light -> .burst`
            // increases parity overhead (25–33 % -> 50 %), so require sustained burst loss.
            if graceElapsed && unrec > 0 {
                if supportsRedundancy {
                    if smoothedUnrecoveredPermille >= 8.0 || (dtUS >= 400_000 && unrec >= 18) {
                        nextRank = 2
                    }
                } else {
                    if smoothedUnrecoveredPermille >= 18.0 || (dtUS >= 400_000 && unrec >= 28) {
                        nextRank = 2
                    }
                }
            }
        case 2:
            // Escalate tier 2 -> tier 3 only under sustained severe loss or 3+ packet bursts
            // that overwhelm tier 2. Never escalate on an `unrec == 0` feedback.
            if graceElapsed && unrec > 0
                && ((smoothedUnrecoveredPermille >= 22.0 && smoothedLossPermille >= 80.0)
                    || smoothedUnrecoveredPermille >= 32.0
                    || (dtUS >= 400_000 && loss >= 120 && unrec >= 20))
            {
                nextRank = 3
            }
        default:
            break
        }

        if nextRank > currentRank {
            profile = tierProfile(rank: nextRank, frameDuration: frameDuration)
            cleanSinceUS = nil
            lastEscalationUS = nowUS
            // Judge the newly engaged tier strictly on its own post-escalation recovery.
            smoothedUnrecoveredPermille = 0.0
        } else {
            // Determine whether the link has improved enough to step down a tier.
            let desiredHoldRank: Int
            if loss < 5 && unrec == 0 && smoothedLossPermille < 5.0 && smoothedUnrecoveredPermille < 3.0 {
                desiredHoldRank = floorRank
            } else if currentRank == 3 && unrec == 0 && smoothedUnrecoveredPermille < 6.0
                && smoothedLossPermille < 70.0
            {
                desiredHoldRank = 2
            } else if currentRank == 2 && unrec == 0 && smoothedUnrecoveredPermille < 4.0
                && smoothedLossPermille < 20.0
            {
                desiredHoldRank = max(floorRank, 1)
            } else {
                desiredHoldRank = max(floorRank, currentRank)
            }

            if desiredHoldRank < currentRank {
                if let since = cleanSinceUS {
                    if nowUS >= since, nowUS - since >= Self.stepDownCleanWindowUS {
                        let stepped = max(desiredHoldRank, currentRank - 1)
                        profile = tierProfile(rank: stepped, frameDuration: frameDuration)
                        cleanSinceUS = stepped > desiredHoldRank ? nowUS : nil
                        if stepped == 0 {
                            lastEscalationUS = nil
                        }
                    }
                } else {
                    cleanSinceUS = nowUS
                }
            } else {
                cleanSinceUS = nil
                let keptRank = max(floorRank, currentRank)
                profile = tierProfile(rank: keptRank, frameDuration: frameDuration)
            }
        }

        if profile == .off {
            recommendedPacketLossPercent = 0
        } else {
            let lossEstimate = max(smoothedLossPermille, Double(loss) * 0.5)
            let pct = UInt32(min(50, max(1, Int((lossEstimate + 5.0) / 10.0))))
            recommendedPacketLossPercent = pct
        }

        return profile != oldProfile || recommendedPacketLossPercent != oldLoss
    }

    private func tierRank(_ p: AudioFECProfile) -> Int {
        switch p {
        case .off: 0
        case .light, .redSingle: 1
        case .burst, .redBurst: 2
        case .heavy, .redDouble: 3
        }
    }

    private func tierProfile(rank: Int, frameDuration: AudioFrameDuration) -> AudioFECProfile {
        if supportsRedundancy {
            switch rank {
            case ...0: return .off
            case 1: return .redSingleDefault
            case 2: return .redBurstDefault
            default: return .redDoubleDefault
            }
        }
        switch rank {
        case ...0: return .off
        case 1: return .lightDefault(for: frameDuration)
        case 2: return .burstDefault(for: frameDuration)
        default: return .heavy
        }
    }
}

/// Zero-allocation host-side piggybacked low-bitrate CELT redundancy encoder
/// (`WireCaps.audioRedundancy`, §3.3, §4.1, INV-7).
/// Stays completely idle (`0.0 µs` CPU, `0` bytes) while `profile == .off` on clean LAN.
/// When active, encodes a compact 2.0 stereo CELT fallback frame (downmixing 5.1/7.1
/// with unity-loudness headroom) into a fixed 16-slot ring and supplies zero-copy views
/// for 1–2 delayed offsets (`seq - d`) to piggyback inside the outgoing `0x42` datagram.
package final class AudioREDEncoder {
    /// Unity headroom downmix factor (`1 / sqrt(2)`) matched by Viewer's `sqrt(2)` upmix.
    package static let surroundDownmixScale: Float = 0.70710678
    private static let ringCapacity = 16
    private static let ringMask = ringCapacity - 1
    private static let maxRedBytes = AudioExtendedDatagram.maxRedPayloadBytes

    private let encoder10ms: RustOpusEncoder?
    private let encoder5ms: RustOpusEncoder?
    private var downmixPCM: [Float]
    private var encodeScratch: [UInt8]
    private var ringBytes: [UInt8]
    private var ringSeq = [UInt32](repeating: 0, count: ringCapacity)
    private var ringLen = [Int](repeating: 0, count: ringCapacity)
    private var ringValid = [Bool](repeating: false, count: ringCapacity)

    private var activeGeneration: UInt16 = 0
    private var activeCodec: UInt8 = 0
    private var activeFrameDuration: AudioFrameDuration = .ms10
    private var configuredBitrateBPS: UInt32 = 0
    private var configuredBandwidth: RustOpusBandwidth = .superwideband
    private var hasStream = false

    package init() {
        encoder10ms = RustOpusEncoder(
            channels: 2, bitrate: 32_000, bandwidth: .superwideband,
            vbr: true, constrainedVBR: true, complexity: 5, framesPerPacket: 480
        )
        encoder10ms?.setPacketLossPercentage(15)
        encoder5ms = RustOpusEncoder(
            channels: 2, bitrate: 36_000, bandwidth: .wideband,
            vbr: true, constrainedVBR: true, complexity: 5, framesPerPacket: 240
        )
        encoder5ms?.setPacketLossPercentage(15)
        downmixPCM = [Float](repeating: 0, count: 480 * 2)
        encodeScratch = [UInt8](repeating: 0, count: Self.maxRedBytes)
        ringBytes = [UInt8](repeating: 0, count: Self.ringCapacity * Self.maxRedBytes)
    }

    package func reset() {
        for i in 0..<Self.ringCapacity {
            ringValid[i] = false
            ringLen[i] = 0
        }
        encoder10ms?.reset()
        encoder5ms?.reset()
        hasStream = false
    }

    /// Selects the low-bitrate secondary CELT target `(bitrateBPS, bandwidth)` for the
    /// active primary layout, bitrate, and packet duration.
    package static func targetConfig(
        channels: Int,
        primaryBitrateBPS: UInt32,
        frameDuration: AudioFrameDuration
    ) -> (bitrateBPS: UInt32, bandwidth: RustOpusBandwidth) {
        if channels > 2 {
            switch frameDuration {
            case .ms10: return (40_000, .superwideband)
            case .ms5: return (48_000, .superwideband)
            }
        }
        let halfPrimary = primaryBitrateBPS > 0 ? primaryBitrateBPS / 2 : 48_000
        switch frameDuration {
        case .ms10:
            let scaled = primaryBitrateBPS > 0 ? (primaryBitrateBPS * 3) / 8 : 32_000
            let bps = min(UInt32(32_000), max(UInt32(24_000), scaled))
            return (bps, bps >= 32_000 ? .superwideband : .wideband)
        case .ms5:
            let base: UInt32 = primaryBitrateBPS >= 220_000 ? 48_000
                : (primaryBitrateBPS >= 140_000 ? 40_000 : 36_000)
            let bps = min(base, max(UInt32(24_000), halfPrimary))
            return (bps, bps >= 44_000 ? .superwideband : .wideband)
        }
    }

    /// Feeds the current block's PCM into the secondary RED encoder ring and invokes `body`
    /// with zero-copy views of the 0, 1, or 2 delayed RED payloads matching `profile`.
    package func feedMedia<R>(
        sequence: UInt32,
        generation: UInt16,
        codec: SystemAudioCodec,
        primaryBitrateBPS: UInt32,
        primaryPayloadBytes: Int,
        pcm: UnsafeBufferPointer<Float>,
        profile: AudioFECProfile,
        _ body: (
            _ redFirst: (offset: UInt8, payload: UnsafeRawBufferPointer)?,
            _ redSecond: (offset: UInt8, payload: UnsafeRawBufferPointer)?,
            _ isStereoFallback: Bool
        ) -> R
    ) -> R {
        guard profile.isRED else {
            if hasStream { reset() }
            return body(nil, nil, false)
        }
        let duration = codec.frameDuration
        let channels = codec.channels
        let frames = codec.frames
        guard pcm.count == frames * channels,
              let encoder = (duration == .ms5 ? encoder5ms : encoder10ms) else {
            return body(nil, nil, false)
        }

        if !hasStream || activeGeneration != generation || activeCodec != codec.id || activeFrameDuration != duration {
            reset()
            activeGeneration = generation
            activeCodec = codec.id
            activeFrameDuration = duration
            configuredBitrateBPS = 0
            hasStream = true
        }

        let target = Self.targetConfig(
            channels: channels, primaryBitrateBPS: primaryBitrateBPS, frameDuration: duration
        )
        if configuredBitrateBPS != target.bitrateBPS || configuredBandwidth != target.bandwidth {
            encoder.setBitrate(target.bitrateBPS)
            encoder.setBandwidth(target.bandwidth)
            configuredBitrateBPS = target.bitrateBPS
            configuredBandwidth = target.bandwidth
        }

        // Encode current block into the fixed ring (skip bloated RED on tiny DTX silence frames).
        let encodedLen: Int
        if channels == 2 {
            encodedLen = encodeScratch.withUnsafeMutableBytes { dst in
                encoder.encode(pcm, frameSamples: frames, into: dst)
            }
        } else {
            downmixToStereo(pcm, channels: channels, frames: frames)
            encodedLen = downmixPCM.withUnsafeBufferPointer { stBuf in
                let view = UnsafeBufferPointer(rebasing: stBuf[0..<(frames * 2)])
                return encodeScratch.withUnsafeMutableBytes { dst in
                    encoder.encode(view, frameSamples: frames, into: dst)
                }
            }
        }

        let curSlot = Int(sequence) & Self.ringMask
        if encodedLen >= AudioExtendedDatagram.minRedPayloadBytes,
           encodedLen <= Self.maxRedBytes,
           primaryPayloadBytes > encodedLen
        {
            let curBase = curSlot * Self.maxRedBytes
            ringBytes.withUnsafeMutableBytes { dst in
                encodeScratch.withUnsafeBytes { src in
                    UnsafeMutableRawBufferPointer(rebasing: dst[curBase..<(curBase + encodedLen)])
                        .copyMemory(from: UnsafeRawBufferPointer(rebasing: src[0..<encodedLen]))
                }
            }
            ringSeq[curSlot] = sequence
            ringLen[curSlot] = encodedLen
            ringValid[curSlot] = true
        } else {
            ringValid[curSlot] = false
            ringLen[curSlot] = 0
        }

        // Resolve requested delayed offset(s) from the ring (16 slots >> max offset 8).
        let off1: UInt8
        let off2: UInt8
        switch profile {
        case let .redSingle(d), let .redBurst(d):
            off1 = d
            off2 = 0
        case let .redDouble(d1, d2):
            off1 = d1
            off2 = d2
        default:
            return body(nil, nil, false)
        }

        let isStereoFallback = channels > 2
        return ringBytes.withUnsafeBytes { raw in
            var first: (offset: UInt8, payload: UnsafeRawBufferPointer)?
            var second: (offset: UInt8, payload: UnsafeRawBufferPointer)?

            if off1 >= 1 && off1 <= AudioExtendedDatagram.maxRedOffset && sequence >= UInt32(off1) {
                let targetSeq = sequence &- UInt32(off1)
                let slot = Int(targetSeq) & Self.ringMask
                if ringValid[slot] && ringSeq[slot] == targetSeq && ringLen[slot] >= AudioExtendedDatagram.minRedPayloadBytes {
                    let start = slot * Self.maxRedBytes
                    first = (off1, UnsafeRawBufferPointer(rebasing: raw[start..<(start + ringLen[slot])]))
                }
            }
            if off2 >= 1 && off2 <= AudioExtendedDatagram.maxRedOffset && off2 != off1 && sequence >= UInt32(off2) {
                let targetSeq = sequence &- UInt32(off2)
                let slot = Int(targetSeq) & Self.ringMask
                if ringValid[slot] && ringSeq[slot] == targetSeq && ringLen[slot] >= AudioExtendedDatagram.minRedPayloadBytes {
                    let start = slot * Self.maxRedBytes
                    let entry = (off2, UnsafeRawBufferPointer(rebasing: raw[start..<(start + ringLen[slot])]))
                    if first == nil {
                        first = entry
                    } else {
                        second = entry
                    }
                }
            }
            return body(first, second, isStereoFallback)
        }
    }

    private func downmixToStereo(_ src: UnsafeBufferPointer<Float>, channels: Int, frames: Int) {
        let scale = Self.surroundDownmixScale
        let centerGain: Float = 0.70710678
        let surroundGain: Float = 0.5
        downmixPCM.withUnsafeMutableBufferPointer { dst in
            if channels == 6 {
                // Core Audio MPEG_5_1_A: 0=L, 1=R, 2=C, 3=LFE, 4=Ls, 5=Rs
                for f in 0..<frames {
                    let s = f * 6
                    let l = (src[s] + centerGain * src[s + 2] + surroundGain * src[s + 4]) * scale
                    let r = (src[s + 1] + centerGain * src[s + 2] + surroundGain * src[s + 5]) * scale
                    dst[f * 2] = max(-1.0, min(1.0, l))
                    dst[f * 2 + 1] = max(-1.0, min(1.0, r))
                }
            } else if channels == 8 {
                // Core Audio MPEG_7_1_C: 0=L, 1=R, 2=C, 3=LFE, 4=Ls, 5=Rs, 6=Rls, 7=Rrs
                for f in 0..<frames {
                    let s = f * 8
                    let l = (src[s] + centerGain * src[s + 2] + surroundGain * (src[s + 4] + src[s + 6])) * scale
                    let r = (src[s + 1] + centerGain * src[s + 2] + surroundGain * (src[s + 5] + src[s + 7])) * scale
                    dst[f * 2] = max(-1.0, min(1.0, l))
                    dst[f * 2 + 1] = max(-1.0, min(1.0, r))
                }
            } else {
                for f in 0..<frames {
                    let s = f * channels
                    dst[f * 2] = src[s]
                    dst[f * 2 + 1] = channels > 1 ? src[s + 1] : src[s]
                }
            }
        }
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
        guard profile.isXOR else {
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
        case .off, .redSingle, .redBurst, .redDouble:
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
