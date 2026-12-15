package import Foundation

extension WireCaps {
    /// §3.8. Permission to stream system output and the available codecs
    /// are independent. A codec bit alone never enables capture.
    public static let systemAudio: UInt32 = 1 << 15
    public static let audioOpus: UInt32 = 1 << 16
    /// Opus Multistream 5.1 surround (RFC 7845 Mapping Family 1: 4 streams,
    /// 2 coupled, 48 kHz, 10 ms / 480 frames, codec ID 2).
    public static let audioOpus51: UInt32 = 1 << 20
    /// Opus Multistream 7.1 surround (RFC 7845 Mapping Family 1: 5 streams,
    /// 3 coupled, 48 kHz, 10 ms / 480 frames, codec ID 3).
    public static let audioOpus71: UInt32 = 1 << 21
    /// Enhanced audio transport (§3.3, §3.5, §3.8): extended `0x42` audio datagrams
    /// carrying Host monotonic capture timestamps and optional 5 ms packetization,
    /// adaptive strided XOR FEC parity datagrams (`0x43`), `AUDIO_CONFIG` (`0x20`),
    /// and `AUDIO_FEEDBACK` (`0x21`).
    public static let audioEnhanced: UInt32 = 1 << 22
    /// Piggybacked low-bitrate secondary CELT audio redundancy (`RED`) inside `0x42`
    /// extended audio datagrams (§3.3, §3.8, §4.1). Requires `audioEnhanced`. Cuts
    /// 5 % loss FEC overhead to ~7–17 % on 5.1/7.1 and ~22–30 % on Stereo with zero
    /// extra UDP packets and 5–20 ms recovery span.
    public static let audioRedundancy: UInt32 = 1 << 24
    public static let audioSurroundCodecs: UInt32 = audioOpus51 | audioOpus71
    public static let audioCodecs: UInt32 = audioOpus | audioOpus51 | audioOpus71

    package static func commonAudio(_ local: UInt32, _ peer: UInt32) -> UInt32 {
        let common = local & peer
        let codecs = common & audioCodecs
        return common & systemAudio != 0 && codecs != 0 ? systemAudio | codecs : 0
    }

    package static func commonAudioEnhanced(_ local: UInt32, _ peer: UInt32) -> Bool {
        commonAudio(local, peer) != 0 && (local & peer & audioEnhanced) != 0
    }

    package static func commonAudioRedundancy(_ local: UInt32, _ peer: UInt32) -> Bool {
        commonAudioEnhanced(local, peer) && (local & peer & audioRedundancy) != 0
    }
}

public enum AudioCodec {
    public static let opus: UInt8 = 1
    public static let opus51: UInt8 = 2
    public static let opus71: UInt8 = 3
}

/// Opus packet frame duration (§3.3, §3.8, §4.1). Raw values match persisted
/// `ConnectionSettings` and `AUDIO_CONFIG` wire codes.
public enum AudioFrameDuration: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// 10 ms (480 samples/ch at 48 kHz, 100 pkt/s). Default.
    case ms10 = 0
    /// 5 ms (240 samples/ch at 48 kHz, 200 pkt/s). Cuts packetization latency by 5 ms
    /// when both peers negotiate `WireCaps.audioEnhanced`.
    case ms5 = 1

    public var id: Int { rawValue }

    public var wireCode: UInt8 { UInt8(rawValue) }

    public var frames48k: Int {
        switch self {
        case .ms10: 480
        case .ms5: 240
        }
    }

    public var durationUS: UInt64 {
        switch self {
        case .ms10: 10_000
        case .ms5: 5_000
        }
    }

    /// Number of quiet blocks for the 200 ms silence-gate hangover (§4.1).
    public var trailingPackets: Int {
        switch self {
        case .ms10: 20
        case .ms5: 40
        }
    }

    public var title: String {
        switch self {
        case .ms10: "Standard (10 ms)"
        case .ms5: "Low Latency (5 ms)"
        }
    }

    public var shortTitle: String {
        switch self {
        case .ms10: "10 ms"
        case .ms5: "5 ms"
        }
    }

    public static func from(wireCode: UInt8) -> Self {
        wireCode == 1 ? .ms5 : .ms10
    }
}

/// Adaptive audio FEC mode (§3.5, §4.1). Raw values match `AUDIO_CONFIG.fecMode`.
public enum AudioFECMode: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// Zero overhead on clean LAN; activates strided XOR parity automatically when loss is observed.
    case automatic = 0
    /// Never send audio FEC parity packets (PLC only).
    case off = 1
    /// Keep at least light XOR parity enabled continuously, escalating on heavier loss.
    case on = 2

    public var id: Int { rawValue }

    public var wireCode: UInt8 { UInt8(rawValue) }

    public var title: String {
        switch self {
        case .automatic: "Automatic"
        case .off: "Off"
        case .on: "Always On"
        }
    }

    public static func from(wireCode: UInt8) -> Self {
        Self(rawValue: Int(wireCode)) ?? .automatic
    }
}

/// User-selectable Opus bitrate preset, scaling proportionally across Stereo, 5.1, and 7.1 (§3.5, §4.1).
/// Raw value `0` is `.balanced` (preserving exact existing defaults on upgrade).
public enum AudioBitratePreset: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// Default balanced bitrates: 96 kbps (2.0), 256 kbps (5.1), 450 kbps (7.1).
    case balanced = 0
    /// Lower bandwidth for thin links: 64 kbps (2.0), 160 kbps (5.1), 256 kbps (7.1).
    case low = 1
    /// High fidelity: 160 kbps (2.0), 384 kbps (5.1), 512 kbps (7.1).
    case high = 2
    /// Transparent / studio LAN quality: 256 kbps (2.0), 512 kbps (5.1), 640 kbps (7.1).
    case studio = 3

    public static var allCases: [Self] { [.low, .balanced, .high, .studio] }

    public var id: Int { rawValue }

    public var title: String {
        switch self {
        case .low: "Low"
        case .balanced: "Balanced"
        case .high: "High"
        case .studio: "Studio"
        }
    }

    public func bitrateBPS(for layout: AudioChannelLayout) -> UInt32 {
        bitrateBPS(forChannels: layout.channels)
    }

    public func bitrateBPS(forChannels channels: Int) -> UInt32 {
        switch (self, channels) {
        case (.low, 2): 64_000
        case (.balanced, 2): 96_000
        case (.high, 2): 160_000
        case (.studio, 2): 256_000
        case (.low, 6): 160_000
        case (.balanced, 6): 256_000
        case (.high, 6): 384_000
        case (.studio, 6): 512_000
        case (.low, 8): 256_000
        case (.balanced, 8): 450_000
        case (.high, 8): 512_000
        case (.studio, 8): 640_000
        default:
            Self.clampBitrate(96_000, channels: channels)
        }
    }

    public func label(for layout: AudioChannelLayout) -> String {
        let kbps = bitrateBPS(for: layout) / 1_000
        return "\(title) (\(kbps) kbps)"
    }

    /// Safe bitrate bounds (bits/sec) per channel layout so 10 ms & 5 ms VBR packets
    /// always fit inside the 1,180-byte `AudioExtendedDatagram` payload ceiling.
    public static func bounds(forChannels channels: Int) -> ClosedRange<UInt32> {
        switch channels {
        case 6: 128_000...512_000
        case 8: 192_000...640_000
        default: 32_000...320_000
        }
    }

    public static func clampBitrate(_ bps: UInt32, channels: Int) -> UInt32 {
        let range = bounds(forChannels: channels)
        return min(max(bps, range.lowerBound), range.upperBound)
    }
}

/// Live audio configuration sent Viewer → Host via `AUDIO_CONFIG` (`0x20`).
public struct AudioConfig: Equatable, Hashable, Sendable {
    /// Target Opus bitrate in bits/sec; `0` selects the active codec's default bitrate.
    public var bitrateBPS: UInt32
    public var frameDuration: AudioFrameDuration
    public var fecMode: AudioFECMode

    public static let `default` = AudioConfig()

    public init(
        bitrateBPS: UInt32 = 0,
        frameDuration: AudioFrameDuration = .ms10,
        fecMode: AudioFECMode = .automatic
    ) {
        self.bitrateBPS = bitrateBPS
        self.frameDuration = frameDuration
        self.fecMode = fecMode
    }
}

/// Periodic / loss-triggered audio path telemetry sent Viewer → Host via `AUDIO_FEEDBACK` (`0x21`).
public struct AudioFeedback: Equatable, Hashable, Sendable {
    public var generation: UInt16
    /// Observed media loss rate before FEC in permille (`0...1000`).
    public var lossPermille: UInt16
    /// Residual unrecovered loss rate after FEC in permille (`0...1000`).
    public var unrecoveredPermille: UInt16
    /// Measured arrival jitter in microseconds.
    public var jitterUS: UInt32
    /// Current adaptive playout delay target in microseconds.
    public var playoutDelayUS: UInt32

    public init(
        generation: UInt16,
        lossPermille: UInt16,
        unrecoveredPermille: UInt16,
        jitterUS: UInt32,
        playoutDelayUS: UInt32
    ) {
        self.generation = generation
        self.lossPermille = min(lossPermille, 1_000)
        self.unrecoveredPermille = min(unrecoveredPermille, 1_000)
        self.jitterUS = jitterUS
        self.playoutDelayUS = playoutDelayUS
    }
}

/// Viewer audio channel layout preference (§3.8). Raw integer values match persisted
/// `ConnectionSettings` and `UserDefaults` storage. Stereo is the default so surround
/// bandwidth is strictly opt-in.
public enum AudioChannelLayout: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// 2.0 Stereo (`AudioCodec.opus`, ~96 kbps VBR). Default.
    case stereo = 0
    /// 5.1 Surround (`AudioCodec.opus51`, ~256 kbps VBR) when the Host supports it; falls back to Stereo.
    case surround51 = 1
    /// 7.1 Surround (`AudioCodec.opus71`, ~384 kbps VBR) when the Host supports it; falls back to 5.1 → Stereo.
    case surround71 = 2

    public var id: Int { rawValue }

    public var title: String {
        switch self {
        case .stereo: "Stereo"
        case .surround51: "5.1 Surround"
        case .surround71: "7.1 Surround"
        }
    }

    public var shortBadge: String? {
        switch self {
        case .stereo: nil
        case .surround51: "5.1"
        case .surround71: "7.1"
        }
    }

    public var channels: Int {
        switch self {
        case .stereo: 2
        case .surround51: 6
        case .surround71: 8
        }
    }

    public var codecID: UInt8 {
        switch self {
        case .stereo: AudioCodec.opus
        case .surround51: AudioCodec.opus51
        case .surround71: AudioCodec.opus71
        }
    }

    /// Codec capability bits the Viewer advertises in `HELLO_OK.caps` for this preference.
    public var allowedCapabilities: UInt32 {
        switch self {
        case .stereo: WireCaps.audioOpus
        case .surround51: WireCaps.audioOpus | WireCaps.audioOpus51
        case .surround71: WireCaps.audioOpus | WireCaps.audioOpus51 | WireCaps.audioOpus71
        }
    }

    public static func from(codecID: UInt8) -> Self? {
        switch codecID {
        case AudioCodec.opus: .stereo
        case AudioCodec.opus51: .surround51
        case AudioCodec.opus71: .surround71
        default: nil
        }
    }

    public static func highestSupported(in caps: UInt32) -> Self? {
        if caps & WireCaps.audioOpus71 != 0 { return .surround71 }
        if caps & WireCaps.audioOpus51 != 0 { return .surround51 }
        if caps & WireCaps.audioOpus != 0 { return .stereo }
        return nil
    }
}

/// §3.3. One independently identified audio packet per QUIC datagram.
/// A zero in the tile count position prevents even a legacy tile reader
/// (which ignores reserved flags) from treating the sequence as a batch.
package struct AudioDatagram: Equatable, Sendable {
    package static let headerSize = 10
    package static let maximumSize = 1200
    private static let marker = WireVersion.current << 4 | 1
    package let sequence: UInt32
    package let generation: UInt16
    package let codec: UInt8

    package init(sequence: UInt32, generation: UInt16, codec: UInt8) {
        self.sequence = sequence
        self.generation = generation
        self.codec = codec
    }

    package static func parse(_ bytes: UnsafeRawBufferPointer) -> Self? {
        var reader = unsafe ByteReader(bytes)
        guard reader.remaining <= maximumSize, reader.readU8() == marker,
              let sequence = reader.readU32(), let generation = reader.readU16(),
              reader.readU16() == 0, let codec = reader.readU8(), codec != 0,
              reader.remaining > 0 else { return nil }
        return Self(sequence: sequence, generation: generation, codec: codec)
    }

    package func encode(_ payload: UnsafeRawBufferPointer) -> Data? {
        let count = payload.count
        guard codec != 0, count > 0, count <= Self.maximumSize - Self.headerSize else { return nil }
        var data = Data(count: Self.headerSize + count)
        unsafe data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            unsafe bytes[0] = Self.marker
            unsafe bytes.storeBytes(of: sequence.littleEndian, toByteOffset: 1, as: UInt32.self)
            unsafe bytes.storeBytes(of: generation.littleEndian, toByteOffset: 5, as: UInt16.self)
            unsafe bytes.storeBytes(of: UInt16(0), toByteOffset: 7, as: UInt16.self)
            unsafe bytes[9] = codec
            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[Self.headerSize...]).copyMemory(from: payload)
        }
        return data
    }
}

package enum AudioDatagramFlags {
    /// Bit 0 set = 5 ms (240 frames/ch at 48 kHz); clear = 10 ms (480 frames/ch).
    package static let frame5ms: UInt8 = 1 << 0
    /// Bit 1 set = `0x42` datagram carries 1–2 piggybacked low-bitrate CELT RED blocks
    /// ahead of the primary payload (`WireCaps.audioRedundancy`, §3.3).
    package static let hasRedundancy: UInt8 = 1 << 1
    /// Bit 2 set = piggybacked RED blocks are 2.0 stereo downmix CELT fallbacks for a
    /// multichannel (5.1/7.1) primary stream. Must be clear unless `hasRedundancy` is set.
    package static let redStereoFallback: UInt8 = 1 << 2
}

/// Zero-allocation byte-range layout of a parsed `AudioExtendedDatagram` (`0x42`),
/// separating any piggybacked RED blocks (`0...2`) from the primary Opus payload (INV-6, INV-7).
package struct AudioExtendedPayloadLayout: Equatable, Sendable {
    package let redCount: UInt8
    package let red0Offset: UInt8
    package let red0Start: Int
    package let red0Length: Int
    package let red1Offset: UInt8
    package let red1Start: Int
    package let red1Length: Int
    package let primaryStart: Int
    package let primaryLength: Int

    package var maxRedOffset: UInt8 {
        switch redCount {
        case 0: 0
        case 1: red0Offset
        default: max(red0Offset, red1Offset)
        }
    }
}

/// §3.3. Extended audio media datagram (`0x42`), negotiated behind `WireCaps.audioEnhanced`.
/// Carries frame-duration flags and the Host monotonic capture timestamp (same clock as
/// video frames and tile datagrams) while preserving bytes `7..8 == 0x0000` so tile parsers
/// always reject it. When `WireCaps.audioRedundancy` is also negotiated and adaptive FEC is
/// active, bit 1 (`hasRedundancy`) prefixes 1–2 compact `{offset u8, len u8, celtBytes}`
/// piggybacked redundancy blocks ahead of the primary payload with zero extra UDP packets.
package struct AudioExtendedDatagram: Equatable, Sendable {
    package static let headerSize = 20
    package static let maximumSize = AudioDatagram.maximumSize
    package static let maxPayloadBytes = maximumSize - headerSize
    package static let maxRedBlocks: UInt8 = 2
    package static let maxRedOffset: UInt8 = 8
    package static let minRedPayloadBytes = 2
    package static let maxRedPayloadBytes = 255
    package static let redBlockHeaderSize = 2
    private static let marker = WireVersion.current << 4 | 2

    package let sequence: UInt32
    package let generation: UInt16
    package let codec: UInt8
    package let flags: UInt8
    package let redCount: UInt8
    package let captureTimestampUS: UInt64

    package var frameDuration: AudioFrameDuration {
        (flags & AudioDatagramFlags.frame5ms) != 0 ? .ms5 : .ms10
    }

    package var hasRedundancy: Bool {
        (flags & AudioDatagramFlags.hasRedundancy) != 0
    }

    package var isRedStereoFallback: Bool {
        (flags & AudioDatagramFlags.redStereoFallback) != 0
    }

    package init(
        sequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        frameDuration: AudioFrameDuration = .ms10,
        flags: UInt8 = 0,
        redCount: UInt8 = 0,
        captureTimestampUS: UInt64
    ) {
        self.sequence = sequence
        self.generation = generation
        self.codec = codec
        let durationFlag: UInt8 = frameDuration == .ms5 ? AudioDatagramFlags.frame5ms : 0
        var resolvedFlags = (flags & ~AudioDatagramFlags.frame5ms) | durationFlag
        if redCount > 0 {
            resolvedFlags |= AudioDatagramFlags.hasRedundancy
        } else {
            resolvedFlags &= ~(AudioDatagramFlags.hasRedundancy | AudioDatagramFlags.redStereoFallback)
        }
        self.flags = resolvedFlags
        self.redCount = redCount
        self.captureTimestampUS = captureTimestampUS
    }

    private init(
        sequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        rawFlags: UInt8,
        redCount: UInt8,
        captureTimestampUS: UInt64
    ) {
        self.sequence = sequence
        self.generation = generation
        self.codec = codec
        self.flags = rawFlags
        self.redCount = redCount
        self.captureTimestampUS = captureTimestampUS
    }

    package static func parse(_ bytes: UnsafeRawBufferPointer) -> Self? {
        var reader = unsafe ByteReader(bytes)
        guard reader.remaining <= maximumSize, reader.readU8() == marker,
              let sequence = reader.readU32(), let generation = reader.readU16(),
              reader.readU16() == 0, let codec = reader.readU8(), codec != 0,
              let flags = reader.readU8(), let redCountByte = reader.readU8(),
              let captureTimestampUS = reader.readU64() else { return nil }

        let hasRed = (flags & AudioDatagramFlags.hasRedundancy) != 0
        if hasRed {
            guard redCountByte >= 1, redCountByte <= maxRedBlocks else { return nil }
            for _ in 0..<redCountByte {
                guard let offset = reader.readU8(), offset >= 1, offset <= maxRedOffset,
                      let length = reader.readU8(), Int(length) >= minRedPayloadBytes,
                      reader.remaining > Int(length) else { return nil }
                guard unsafe reader.readBytes(Int(length)) != nil else { return nil }
            }
            guard reader.remaining > 0 else { return nil }
            return Self(
                sequence: sequence, generation: generation, codec: codec,
                rawFlags: flags, redCount: redCountByte, captureTimestampUS: captureTimestampUS
            )
        } else {
            guard (flags & AudioDatagramFlags.redStereoFallback) == 0,
                  reader.remaining > 0 else { return nil }
            return Self(
                sequence: sequence, generation: generation, codec: codec,
                rawFlags: flags, redCount: 0, captureTimestampUS: captureTimestampUS
            )
        }
    }

    /// Extracts zero-copy byte ranges for any piggybacked RED blocks and the primary
    /// Opus payload from an already-parsed `0x42` datagram (INV-6, INV-7).
    package func parsePayloadLayout(_ bytes: UnsafeRawBufferPointer) -> AudioExtendedPayloadLayout? {
        let total = bytes.count
        guard total > Self.headerSize, total <= Self.maximumSize else { return nil }
        if !hasRedundancy {
            return AudioExtendedPayloadLayout(
                redCount: 0,
                red0Offset: 0, red0Start: 0, red0Length: 0,
                red1Offset: 0, red1Start: 0, red1Length: 0,
                primaryStart: Self.headerSize, primaryLength: total - Self.headerSize
            )
        }
        guard redCount >= 1, redCount <= Self.maxRedBlocks else { return nil }
        var cursor = Self.headerSize
        var r0Off: UInt8 = 0, r0Start = 0, r0Len = 0
        var r1Off: UInt8 = 0, r1Start = 0, r1Len = 0
        for idx in 0..<Int(redCount) {
            guard cursor + Self.redBlockHeaderSize < total else { return nil }
            let off = unsafe bytes[cursor]
            let len = Int(unsafe bytes[cursor + 1])
            cursor += Self.redBlockHeaderSize
            guard off >= 1, off <= Self.maxRedOffset,
                  len >= Self.minRedPayloadBytes,
                  cursor + len < total else { return nil }
            if idx == 0 {
                r0Off = off; r0Start = cursor; r0Len = len
            } else {
                r1Off = off; r1Start = cursor; r1Len = len
            }
            cursor += len
        }
        let primaryLen = total - cursor
        guard primaryLen > 0 else { return nil }
        return AudioExtendedPayloadLayout(
            redCount: redCount,
            red0Offset: r0Off, red0Start: r0Start, red0Length: r0Len,
            red1Offset: r1Off, red1Start: r1Start, red1Length: r1Len,
            primaryStart: cursor, primaryLength: primaryLen
        )
    }

    package func encode(_ payload: UnsafeRawBufferPointer) -> Data? {
        let count = payload.count
        guard codec != 0, !hasRedundancy, redCount == 0,
              count > 0, count <= Self.maxPayloadBytes else { return nil }
        var data = Data(count: Self.headerSize + count)
        unsafe data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            unsafe bytes[0] = Self.marker
            unsafe bytes.storeBytes(of: sequence.littleEndian, toByteOffset: 1, as: UInt32.self)
            unsafe bytes.storeBytes(of: generation.littleEndian, toByteOffset: 5, as: UInt16.self)
            unsafe bytes.storeBytes(of: UInt16(0), toByteOffset: 7, as: UInt16.self)
            unsafe bytes[9] = codec
            unsafe bytes[10] = flags
            unsafe bytes[11] = 0
            unsafe bytes.storeBytes(of: captureTimestampUS.littleEndian, toByteOffset: 12, as: UInt64.self)
            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[Self.headerSize...]).copyMemory(from: payload)
        }
        return data
    }

    /// Encodes a `0x42` datagram with 1 or 2 piggybacked RED blocks ahead of the primary payload.
    /// Falls back to `nil` if any RED block is invalid or if the combined packet would exceed
    /// `maximumSize` (1,200 B).
    package static func encodeWithRedundancy(
        sequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        frameDuration: AudioFrameDuration,
        captureTimestampUS: UInt64,
        primary: UnsafeRawBufferPointer,
        redFirst: (offset: UInt8, payload: UnsafeRawBufferPointer),
        redSecond: (offset: UInt8, payload: UnsafeRawBufferPointer)? = nil,
        redStereoFallback: Bool
    ) -> Data? {
        let primaryCount = primary.count
        let firstOffset = unsafe redFirst.offset
        let firstCount = unsafe redFirst.payload.count
        guard codec != 0, primaryCount > 0 else { return nil }
        guard firstOffset >= 1, firstOffset <= maxRedOffset,
              firstCount >= minRedPayloadBytes,
              firstCount <= maxRedPayloadBytes else { return nil }

        var totalBytes = headerSize + redBlockHeaderSize + firstCount + primaryCount
        var count: UInt8 = 1
        var secondOffset: UInt8 = 0
        var secondCount = 0
        if let second = unsafe redSecond {
            secondOffset = unsafe second.offset
            secondCount = unsafe second.payload.count
            guard secondOffset >= 1, secondOffset <= maxRedOffset,
                  secondCount >= minRedPayloadBytes,
                  secondCount <= maxRedPayloadBytes else { return nil }
            totalBytes += redBlockHeaderSize + secondCount
            count = 2
        }
        guard totalBytes <= maximumSize else { return nil }

        var flags: UInt8 = (frameDuration == .ms5 ? AudioDatagramFlags.frame5ms : 0)
            | AudioDatagramFlags.hasRedundancy
        if redStereoFallback {
            flags |= AudioDatagramFlags.redStereoFallback
        }

        var data = Data(count: totalBytes)
        unsafe data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            unsafe bytes[0] = Self.marker
            unsafe bytes.storeBytes(of: sequence.littleEndian, toByteOffset: 1, as: UInt32.self)
            unsafe bytes.storeBytes(of: generation.littleEndian, toByteOffset: 5, as: UInt16.self)
            unsafe bytes.storeBytes(of: UInt16(0), toByteOffset: 7, as: UInt16.self)
            unsafe bytes[9] = codec
            unsafe bytes[10] = flags
            unsafe bytes[11] = count
            unsafe bytes.storeBytes(of: captureTimestampUS.littleEndian, toByteOffset: 12, as: UInt64.self)

            var cursor = headerSize
            unsafe bytes[cursor] = firstOffset
            unsafe bytes[cursor + 1] = UInt8(firstCount)
            cursor += redBlockHeaderSize
            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[cursor..<(cursor + firstCount)])
                .copyMemory(from: redFirst.payload)
            cursor += firstCount

            if let second = unsafe redSecond {
                unsafe bytes[cursor] = secondOffset
                unsafe bytes[cursor + 1] = UInt8(secondCount)
                cursor += redBlockHeaderSize
                unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[cursor..<(cursor + secondCount)])
                    .copyMemory(from: second.payload)
                cursor += secondCount
            }

            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[cursor..<(cursor + primaryCount)])
                .copyMemory(from: primary)
        }
        return data
    }
}

/// §3.3. Strided XOR parity datagram (`0x43`) for adaptive audio FEC, negotiated behind
/// `WireCaps.audioEnhanced`. Protects media sequences
/// `baseSequence, baseSequence + stride, ..., baseSequence + (groupCount - 1) * stride`.
/// Never sent on clean LAN (`0%` overhead when no loss is observed).
package struct AudioFECDatagram: Equatable, Sendable {
    package static let headerSize = 16
    package static let maximumSize = AudioDatagram.maximumSize
    package static let maxPayloadBytes = maximumSize - headerSize
    package static let maxGroupCount: UInt8 = 8
    package static let maxStride: UInt8 = 4
    private static let marker = WireVersion.current << 4 | 3

    package let baseSequence: UInt32
    package let generation: UInt16
    package let codec: UInt8
    package let flags: UInt8
    package let groupCount: UInt8
    package let stride: UInt8
    package let lengthXOR: UInt16

    package var frameDuration: AudioFrameDuration {
        (flags & AudioDatagramFlags.frame5ms) != 0 ? .ms5 : .ms10
    }

    package init(
        baseSequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        frameDuration: AudioFrameDuration = .ms10,
        flags: UInt8 = 0,
        groupCount: UInt8,
        stride: UInt8,
        lengthXOR: UInt16
    ) {
        self.baseSequence = baseSequence
        self.generation = generation
        self.codec = codec
        let durationFlag: UInt8 = frameDuration == .ms5 ? AudioDatagramFlags.frame5ms : 0
        self.flags = (flags & ~AudioDatagramFlags.frame5ms) | durationFlag
        self.groupCount = groupCount
        self.stride = stride
        self.lengthXOR = lengthXOR
    }

    private init(
        baseSequence: UInt32,
        generation: UInt16,
        codec: UInt8,
        rawFlags: UInt8,
        groupCount: UInt8,
        stride: UInt8,
        lengthXOR: UInt16
    ) {
        self.baseSequence = baseSequence
        self.generation = generation
        self.codec = codec
        self.flags = rawFlags
        self.groupCount = groupCount
        self.stride = stride
        self.lengthXOR = lengthXOR
    }

    package static func parse(_ bytes: UnsafeRawBufferPointer) -> Self? {
        var reader = unsafe ByteReader(bytes)
        guard reader.remaining <= maximumSize, reader.readU8() == marker,
              let baseSequence = reader.readU32(), let generation = reader.readU16(),
              reader.readU16() == 0, let codec = reader.readU8(), codec != 0,
              let flags = reader.readU8(),
              let groupCount = reader.readU8(), groupCount >= 1, groupCount <= maxGroupCount,
              let stride = reader.readU8(), stride >= 1, stride <= maxStride,
              reader.readU8() != nil,
              let lengthXOR = reader.readU16(),
              reader.remaining > 0 else { return nil }
        return Self(
            baseSequence: baseSequence, generation: generation, codec: codec,
            rawFlags: flags, groupCount: groupCount, stride: stride, lengthXOR: lengthXOR
        )
    }

    package func encode(_ parityPayload: UnsafeRawBufferPointer) -> Data? {
        let count = parityPayload.count
        guard codec != 0, groupCount >= 1, groupCount <= Self.maxGroupCount,
              stride >= 1, stride <= Self.maxStride,
              count > 0, count <= Self.maxPayloadBytes else { return nil }
        var data = Data(count: Self.headerSize + count)
        unsafe data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            unsafe bytes[0] = Self.marker
            unsafe bytes.storeBytes(of: baseSequence.littleEndian, toByteOffset: 1, as: UInt32.self)
            unsafe bytes.storeBytes(of: generation.littleEndian, toByteOffset: 5, as: UInt16.self)
            unsafe bytes.storeBytes(of: UInt16(0), toByteOffset: 7, as: UInt16.self)
            unsafe bytes[9] = codec
            unsafe bytes[10] = flags
            unsafe bytes[11] = groupCount
            unsafe bytes[12] = stride
            unsafe bytes[13] = 0
            unsafe bytes.storeBytes(of: lengthXOR.littleEndian, toByteOffset: 14, as: UInt16.self)
            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[Self.headerSize...]).copyMemory(from: parityPayload)
        }
        return data
    }
}

/// Zero-allocation classifier for all Glass Act audio datagram wire formats (`0x41`, `0x42`, `0x43`).
package enum AudioWirePacket: Equatable, Sendable {
    case legacy(AudioDatagram)
    case extended(AudioExtendedDatagram)
    case fec(AudioFECDatagram)

    package static func parse(_ bytes: UnsafeRawBufferPointer) -> Self? {
        guard let first = unsafe bytes.first else { return nil }
        let version = WireVersion.current << 4
        switch first {
        case version | 1:
            return unsafe AudioDatagram.parse(bytes).map(Self.legacy)
        case version | 2:
            return unsafe AudioExtendedDatagram.parse(bytes).map(Self.extended)
        case version | 3:
            return unsafe AudioFECDatagram.parse(bytes).map(Self.fec)
        default:
            return nil
        }
    }

    package var headerSize: Int {
        switch self {
        case .legacy: AudioDatagram.headerSize
        case .extended: AudioExtendedDatagram.headerSize
        case .fec: AudioFECDatagram.headerSize
        }
    }

    package var generation: UInt16 {
        switch self {
        case let .legacy(h): h.generation
        case let .extended(h): h.generation
        case let .fec(h): h.generation
        }
    }

    package var codec: UInt8 {
        switch self {
        case let .legacy(h): h.codec
        case let .extended(h): h.codec
        case let .fec(h): h.codec
        }
    }

    package var isEnhanced: Bool {
        switch self {
        case .legacy: false
        case .extended, .fec: true
        }
    }
}
