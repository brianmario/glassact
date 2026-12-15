package import Foundation
package import GlassActWire

extension SystemAudioCodec {
    /// Stereo-only capture sources (ScreenCaptureKit) offer only stereo codecs.
    package static let stereoSupported: [Self] = [.opus]

    /// Full codec preference order (highest negotiated channel layout first).
    /// Factories that fail are omitted from that endpoint's offer. Only codecs
    /// with a wire assignment belong here.
    package static let supported: [Self] = [.opus71, .opus51, .opus]

    /// Preferences may change while streaming. An unavailable preference
    /// leaves selection in the original Host order within the common set.
    package static func select(from codecs: [Self] = supported, allowed: UInt32, preferred: UInt8?) -> Self? {
        if let preferred, let match = codecs.first(where: { $0.id == preferred && allowed & $0.capability != 0 }) {
            return match
        }
        return codecs.first { allowed & $0.capability != 0 }
    }
}

/// Capture queue. Sequence numbers count source blocks, including those
/// the network or local path drops. A fresh generation can start with any
/// received sequence number, so losing its first packet is harmless.
package struct SystemAudioPacketizer {
    private var generation: UInt16 = 0
    private var sequence: UInt32 = 0
    private var activeCodec: UInt8?
    private var activeDuration: AudioFrameDuration?
    package private(set) var lastGeneration: UInt16 = 0
    package private(set) var lastSequence: UInt32 = 0
    package init() {}

    /// Legacy `0x41` datagram framing (for peers without `WireCaps.audioEnhanced`).
    package mutating func packet(_ bytes: UnsafeRawBufferPointer, codec: SystemAudioCodec,
                                 first: Bool) -> Data? {
        packet(bytes, codec: codec, first: first, enhanced: false, captureTimestampUS: 0)
    }

    /// Encodes one audio datagram (`0x42` with capture timestamp + duration flag when
    /// `enhanced == true`, else legacy `0x41`). Bumps generation on startup, silence wake,
    /// codec switch, or frame-duration switch.
    package mutating func packet(
        _ bytes: UnsafeRawBufferPointer,
        codec: SystemAudioCodec,
        first: Bool,
        enhanced: Bool,
        captureTimestampUS: UInt64
    ) -> Data? {
        let (seq, gen) = advanceHeader(codec: codec, first: first)
        if enhanced {
            return AudioExtendedDatagram(
                sequence: seq,
                generation: gen,
                codec: codec.id,
                frameDuration: codec.frameDuration,
                captureTimestampUS: captureTimestampUS
            ).encode(bytes)
        }
        return AudioDatagram(sequence: seq, generation: gen, codec: codec.id).encode(bytes)
    }

    /// Encodes one `0x42` audio datagram with optional piggybacked RED blocks (`WireCaps.audioRedundancy`).
    /// Falls back cleanly to a plain `0x42` datagram when no RED blocks are supplied or if the
    /// combined datagram would exceed `AudioExtendedDatagram.maximumSize` (1,200 B).
    package mutating func packetWithRedundancy(
        _ primary: UnsafeRawBufferPointer,
        codec: SystemAudioCodec,
        first: Bool,
        captureTimestampUS: UInt64,
        redFirst: (offset: UInt8, payload: UnsafeRawBufferPointer)?,
        redSecond: (offset: UInt8, payload: UnsafeRawBufferPointer)?,
        redStereoFallback: Bool
    ) -> Data? {
        let (seq, gen) = advanceHeader(codec: codec, first: first)
        if let redFirst,
           let combined = AudioExtendedDatagram.encodeWithRedundancy(
               sequence: seq,
               generation: gen,
               codec: codec.id,
               frameDuration: codec.frameDuration,
               captureTimestampUS: captureTimestampUS,
               primary: primary,
               redFirst: redFirst,
               redSecond: redSecond,
               redStereoFallback: redStereoFallback
           )
        {
            return combined
        }
        return AudioExtendedDatagram(
            sequence: seq,
            generation: gen,
            codec: codec.id,
            frameDuration: codec.frameDuration,
            captureTimestampUS: captureTimestampUS
        ).encode(primary)
    }

    /// Previews the `(sequence, generation)` that the next `packet*` call will assign without
    /// advancing the packetizer (used to feed `AudioREDEncoder` before framing).
    package func nextIdentity(codec: SystemAudioCodec, first: Bool) -> (sequence: UInt32, generation: UInt16) {
        let duration = codec.frameDuration
        if first || activeCodec != codec.id || activeDuration != duration {
            return (0, generation &+ 1)
        }
        return (sequence, generation)
    }

    private mutating func advanceHeader(codec: SystemAudioCodec, first: Bool) -> (sequence: UInt32, generation: UInt16) {
        let duration = codec.frameDuration
        if first || activeCodec != codec.id || activeDuration != duration {
            generation &+= 1
            sequence = 0
            activeCodec = codec.id
            activeDuration = duration
        }
        let seq = sequence
        let gen = generation
        lastSequence = seq
        lastGeneration = gen
        sequence &+= 1
        return (seq, gen)
    }
}

/// Playback queue. Retain the generation fence across pauses and geometry
/// changes, and never let an invalid future packet evict a working decoder.
/// Supports both legacy `0x41` packets and enhanced `0x42` (5 ms / 10 ms +
/// capture timestamps) + `0x43` strided XOR FEC parity recovery.
package final class SystemAudioReceiver {
    private struct ChoiceKey: Hashable {
        let codecID: UInt8
        let frameDuration: AudioFrameDuration
    }

    private let baseCodecs: [SystemAudioCodec]
    private let adaptive: Bool
    private let fixedDelayUS: UInt64
    private var choices: [ChoiceKey: (codec: SystemAudioCodec, playout: SystemAudioPlayout)] = [:]
    private let fecRecoverer = AudioFECRecoverer()
    package let capabilities: UInt32
    package private(set) var generation: UInt16?
    package private(set) var codec: SystemAudioCodec?
    package private(set) var playout: SystemAudioPlayout?
    package private(set) var fecRecoveredCount: UInt64 = 0

    /// Fixed-delay initializer (preserves exact legacy behavior for existing callers/tests).
    package init(codecs: [SystemAudioCodec] = SystemAudioCodec.supported, delayUS: UInt64 = 20_000) {
        self.baseCodecs = codecs
        self.adaptive = false
        self.fixedDelayUS = delayUS
        var caps: UInt32 = 0
        for c in codecs {
            if let playout = SystemAudioPlayout(codec: c, delayUS: delayUS) {
                choices[ChoiceKey(codecID: c.id, frameDuration: c.frameDuration)] = (c, playout)
                caps |= c.capability
            }
        }
        capabilities = caps
    }

    /// Adaptive playout initializer (used by `SystemAudioPlayer` and adaptive benchmarks).
    package init(codecs: [SystemAudioCodec] = SystemAudioCodec.supported, adaptive: Bool) {
        self.baseCodecs = codecs
        self.adaptive = adaptive
        self.fixedDelayUS = 20_000
        var caps: UInt32 = 0
        for c in codecs {
            if let playout = SystemAudioPlayout(codec: c, adaptive: adaptive) {
                choices[ChoiceKey(codecID: c.id, frameDuration: c.frameDuration)] = (c, playout)
                caps |= c.capability
            }
        }
        capabilities = caps
    }

    package func reset() {
        playout?.reset()
        fecRecoverer.reset()
        playout = nil
        codec = nil
    }

    package func setAVSyncExtraDelayUS(_ extraUS: UInt64) {
        playout?.setAVSyncExtraDelayUS(extraUS)
    }

    private func choice(codecID: UInt8, frameDuration: AudioFrameDuration) -> (codec: SystemAudioCodec, playout: SystemAudioPlayout)? {
        let key = ChoiceKey(codecID: codecID, frameDuration: frameDuration)
        if let existing = choices[key] { return existing }
        // Lazily materialize 5 ms / 10 ms sibling variant only when requested by the peer.
        guard let base = baseCodecs.first(where: { $0.id == codecID }) else { return nil }
        let variant = base.withFrameDuration(frameDuration)
        guard variant.frameDuration == frameDuration else { return nil }
        let created: SystemAudioPlayout? = adaptive
            ? SystemAudioPlayout(codec: variant, adaptive: true)
            : SystemAudioPlayout(codec: variant, delayUS: fixedDelayUS)
        guard let created else { return nil }
        let entry = (variant, created)
        choices[key] = entry
        return entry
    }

    /// Legacy `0x41` datagram insertion (preserved for existing callers and tests).
    @discardableResult
    package func insert(_ header: AudioDatagram, data: Data, allowed: UInt32, nowUS: UInt64) -> Bool {
        insert(.legacy(header), data: data, allowed: allowed, enhancedAllowed: false, nowUS: nowUS)
    }

    /// Handles legacy `0x41`, enhanced `0x42` (5 ms / 10 ms + capture timestamps + optional
    /// piggybacked RED behind `WireCaps.audioRedundancy`), and `0x43` strided XOR FEC parity
    /// packets. Returns `true` when at least one media packet (direct or FEC-recovered) was
    /// inserted into playout.
    @discardableResult
    package func insert(
        _ wirePacket: AudioWirePacket,
        data: Data,
        allowed: UInt32,
        enhancedAllowed: Bool,
        redundancyAllowed: Bool = false,
        nowUS: UInt64
    ) -> Bool {
        let hdrSize = wirePacket.headerSize
        guard data.count > hdrSize, data.count <= AudioDatagram.maximumSize else { return false }
        if wirePacket.isEnhanced && !enhancedAllowed { return false }

        switch wirePacket {
        case let .legacy(h):
            return data.withUnsafeBytes { bytes in
                let payload = UnsafeRawBufferPointer(rebasing: bytes[hdrSize...])
                return insertMedia(
                    sequence: h.sequence,
                    generation: h.generation,
                    codecID: h.codec,
                    frameDuration: .ms10,
                    captureTimestampUS: 0,
                    payload: payload,
                    allowed: allowed,
                    nowUS: nowUS,
                    recordForFEC: false
                )
            }

        case let .extended(h):
            if h.hasRedundancy && !redundancyAllowed { return false }
            return data.withUnsafeBytes { bytes in
                guard let layout = h.parsePayloadLayout(bytes) else { return false }
                let primary = UnsafeRawBufferPointer(
                    rebasing: bytes[layout.primaryStart..<(layout.primaryStart + layout.primaryLength)]
                )
                let insertedPrimary = insertMedia(
                    sequence: h.sequence,
                    generation: h.generation,
                    codecID: h.codec,
                    frameDuration: h.frameDuration,
                    captureTimestampUS: h.captureTimestampUS,
                    payload: primary,
                    allowed: allowed,
                    nowUS: nowUS,
                    recordForFEC: !h.hasRedundancy
                )
                guard h.hasRedundancy,
                      generation == h.generation,
                      let codec, codec.id == h.codec, codec.frameDuration == h.frameDuration,
                      let playout else {
                    return insertedPrimary
                }
                playout.noteFECActivity(spanPackets: Int(layout.maxRedOffset), nowUS: nowUS)
                let frameUS = h.frameDuration.durationUS
                var insertedAny = insertedPrimary
                if layout.redCount >= 1 && h.sequence >= UInt32(layout.red0Offset) {
                    let targetSeq = h.sequence &- UInt32(layout.red0Offset)
                    let shiftUS = UInt64(layout.red0Offset) * frameUS
                    let targetCapUS = h.captureTimestampUS > shiftUS ? h.captureTimestampUS - shiftUS : 0
                    let redSlice = UnsafeRawBufferPointer(
                        rebasing: bytes[layout.red0Start..<(layout.red0Start + layout.red0Length)]
                    )
                    if playout.insertRED(
                        redSlice, index: targetSeq, nowUS: nowUS,
                        captureTimestampUS: targetCapUS, stereoFallback: h.isRedStereoFallback
                    ) {
                        insertedAny = true
                    }
                }
                if layout.redCount >= 2 && h.sequence >= UInt32(layout.red1Offset) {
                    let targetSeq = h.sequence &- UInt32(layout.red1Offset)
                    let shiftUS = UInt64(layout.red1Offset) * frameUS
                    let targetCapUS = h.captureTimestampUS > shiftUS ? h.captureTimestampUS - shiftUS : 0
                    let redSlice = UnsafeRawBufferPointer(
                        rebasing: bytes[layout.red1Start..<(layout.red1Start + layout.red1Length)]
                    )
                    if playout.insertRED(
                        redSlice, index: targetSeq, nowUS: nowUS,
                        captureTimestampUS: targetCapUS, stereoFallback: h.isRedStereoFallback
                    ) {
                        insertedAny = true
                    }
                }
                return insertedAny
            }

        case let .fec(h):
            guard generation == h.generation,
                  let codec, codec.id == h.codec, codec.frameDuration == h.frameDuration,
                  allowed & codec.capability != 0,
                  let playout else { return false }
            let span = max(1, (Int(h.groupCount) - 1) * Int(h.stride))
            playout.noteFECActivity(spanPackets: span, nowUS: nowUS)
            var insertedAny = false
            data.withUnsafeBytes { bytes in
                let parity = UnsafeRawBufferPointer(rebasing: bytes[hdrSize...])
                fecRecoverer.insertParity(header: h, parityPayload: parity) { seq, captureUS, recovered in
                    if playout.insert(recovered, index: seq, nowUS: nowUS, captureTimestampUS: captureUS, fromFEC: true) {
                        fecRecoveredCount &+= 1
                        insertedAny = true
                    }
                }
            }
            return insertedAny
        }
    }

    private func insertMedia(
        sequence: UInt32,
        generation incomingGen: UInt16,
        codecID: UInt8,
        frameDuration: AudioFrameDuration,
        captureTimestampUS: UInt64,
        payload: UnsafeRawBufferPointer,
        allowed: UInt32,
        nowUS: UInt64,
        recordForFEC: Bool
    ) -> Bool {
        if generation == incomingGen {
            guard let codec, codec.id == codecID, codec.frameDuration == frameDuration,
                  allowed & codec.capability != 0, let playout else {
                return false
            }
            var inserted = playout.insert(
                payload, index: sequence, nowUS: nowUS, captureTimestampUS: captureTimestampUS, fromFEC: false
            )
            if recordForFEC && codec.accepts(payload) {
                fecRecoverer.recordMedia(
                    sequence: sequence, generation: incomingGen, codec: codecID,
                    frameDuration: frameDuration, captureTimestampUS: captureTimestampUS, payload: payload
                ) { recSeq, recCaptureUS, recBytes in
                    if playout.insert(recBytes, index: recSeq, nowUS: nowUS, captureTimestampUS: recCaptureUS, fromFEC: true) {
                        fecRecoveredCount &+= 1
                        inserted = true
                    }
                }
            }
            return inserted
        }

        if let generation, incomingGen &- generation >= 0x8000 { return false }
        guard let next = choice(codecID: codecID, frameDuration: frameDuration),
              allowed & next.codec.capability != 0,
              next.codec.accepts(payload) else { return false }
        reset()
        generation = incomingGen
        codec = next.codec
        playout = next.playout
        let inserted = next.playout.insert(
            payload, index: sequence, nowUS: nowUS, captureTimestampUS: captureTimestampUS, fromFEC: false
        )
        if inserted && recordForFEC {
            fecRecoverer.recordMedia(
                sequence: sequence, generation: incomingGen, codec: codecID,
                frameDuration: frameDuration, captureTimestampUS: captureTimestampUS, payload: payload
            ) { _, _, _ in }
        }
        return inserted
    }
}
