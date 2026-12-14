import AudioToolbox
import CoreMedia
import Foundation
import GlassActCore
import GlassActTransport
import GlassActWire
import ScreenCaptureKit

/// ScreenCaptureKit's audio output has its own serial queue. Nothing on
/// the screen sample or tile encode queues waits for an audio conversion.
/// Keep one output across stream replacements and reject superseded sources.
final class SystemAudioCapture: NSObject, SCStreamOutput, @unchecked Sendable {
    typealias Sink = @Sendable (Data) -> Void
    private struct EncoderKey: Hashable {
        let codecID: UInt8
        let frameDuration: AudioFrameDuration
    }

    let queue = DispatchQueue(label: "glassact.host.audio", qos: .userInteractive)

    let capabilities: UInt32
    private let baseCodecs: [SystemAudioCodec]
    private var encoderCache: [EncoderKey: (codec: SystemAudioCodec, encoder: SystemAudioEncoder)] = [:]
    private var current: (codec: SystemAudioCodec, encoder: SystemAudioEncoder)?
    private var selectedBaseCodec: SystemAudioCodec?
    private var enhancedMode = false
    private var redundancyMode = false
    private var activeConfig = AudioConfig.default
    private var activeBitrateBPS: UInt32 = 0
    private var packetizer = SystemAudioPacketizer()
    private var fecController = AdaptiveAudioFECController()
    private let fecEncoder = AudioFECEncoder()
    private let redEncoder = AudioREDEncoder()
    private var source: ObjectIdentifier?
    private var sink: Sink?
    private var nextPTS: CMTime = .invalid

    /// Both starting capture and sending a queued packet require the same
    /// live full-display scope. A stale sink can't cross into a new session.
    static func permits(_ scope: CaptureScopeState.Snapshot, for id: ObjectIdentifier,
                        locked: Bool, offScreen: Bool) -> Bool {
        scope.liveTransportID == id && scope.captureActive && scope.singleWindowID == 0 && !locked && !offScreen
    }

    init?(codecs: [SystemAudioCodec] = SystemAudioCodec.stereoSupported) {
        var loadedBase: [SystemAudioCodec] = []
        for codec in codecs {
            if let encoder = SystemAudioEncoder(codec: codec) {
                encoderCache[EncoderKey(codecID: codec.id, frameDuration: codec.frameDuration)] = (codec, encoder)
                loadedBase.append(codec)
            }
        }
        guard !loadedBase.isEmpty else { return nil }
        baseCodecs = loadedBase
        capabilities = loadedBase.reduce(
            WireCaps.systemAudio | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        ) { $0 | $1.capability }
        super.init()
    }

    /// Replace or revoke the destination. Discard even a partial input block
    /// so that two sessions can never share one packet.
    func setSink(
        codecs: UInt32,
        enhanced: Bool = false,
        redundancy: Bool = false,
        config: AudioConfig = .default,
        _ sink: Sink?
    ) {
        queue.async { [self] in
            reset()
            enhancedMode = enhanced
            redundancyMode = enhanced && redundancy
            activeConfig = config
            selectedBaseCodec = baseCodecs.first { codecs & $0.capability != 0 }
            self.sink = sink
            if let base = selectedBaseCodec {
                let effectiveDuration: AudioFrameDuration = enhanced ? config.frameDuration : .ms10
                current = resolvedEncoder(for: base, duration: effectiveDuration)
                fecController.reset(
                    frameDuration: current?.codec.frameDuration ?? .ms10,
                    supportsRedundancy: redundancyMode
                )
                fecController.setMode(config.fecMode, frameDuration: current?.codec.frameDuration ?? .ms10)
                applyBitrateAndLossToCurrent()
            } else {
                current = nil
                fecController.reset(frameDuration: .ms10, supportsRedundancy: false)
            }
        }
    }

    /// Applies live Viewer `AUDIO_CONFIG` (`0x20`) without dropping the session.
    /// Bitrate and FEC mode update in-place with zero audio glitch; switching
    /// 10 ms ↔ 5 ms swaps encoders cleanly on a fresh packet generation.
    func applyConfig(_ config: AudioConfig) {
        queue.async { [self] in
            let prevDuration = current?.codec.frameDuration
            activeConfig = config
            guard let base = selectedBaseCodec else { return }
            let targetDuration: AudioFrameDuration = enhancedMode ? config.frameDuration : .ms10
            if prevDuration != targetDuration || current == nil {
                reset()
                current = resolvedEncoder(for: base, duration: targetDuration)
                fecController.setMode(config.fecMode, frameDuration: targetDuration)
                applyBitrateAndLossToCurrent()
            } else {
                fecController.setMode(config.fecMode, frameDuration: targetDuration)
                applyBitrateAndLossToCurrent()
            }
        }
    }

    /// Applies Viewer `AUDIO_FEEDBACK` (`0x21`) directly on the audio queue to drive
    /// adaptive FEC (0 % tax on clean LAN, fast attack on loss, 5 s clean decay).
    func applyFeedback(_ feedback: AudioFeedback, nowUS: UInt64 = MonotonicClock.nowUS) {
        queue.async { [self] in
            guard enhancedMode, let current else { return }
            if fecController.update(feedback: feedback, frameDuration: current.codec.frameDuration, nowUS: nowUS) {
                current.encoder.setPacketLossPercentage(fecController.recommendedPacketLossPercent)
            }
        }
    }

    private func resolvedEncoder(
        for base: SystemAudioCodec,
        duration: AudioFrameDuration
    ) -> (codec: SystemAudioCodec, encoder: SystemAudioEncoder)? {
        let key = EncoderKey(codecID: base.id, frameDuration: duration)
        if let cached = encoderCache[key] { return cached }
        let variant = base.withFrameDuration(duration)
        guard let encoder = SystemAudioEncoder(codec: variant) else {
            return encoderCache[EncoderKey(codecID: base.id, frameDuration: base.frameDuration)]
        }
        let entry = (variant, encoder)
        encoderCache[key] = entry
        return entry
    }

    private func applyBitrateAndLossToCurrent() {
        guard let current else { return }
        let targetBPS: UInt32
        if activeConfig.bitrateBPS == 0 {
            targetBPS = current.codec.defaultBitrate
        } else {
            targetBPS = AudioBitratePreset.clampBitrate(activeConfig.bitrateBPS, channels: current.codec.channels)
        }
        current.encoder.setBitrate(targetBPS)
        activeBitrateBPS = targetBPS
        current.encoder.setPacketLossPercentage(fecController.recommendedPacketLossPercent)
    }

    func select(_ stream: ObjectIdentifier, enabled: Bool) {
        queue.async { [self] in
            if enabled {
                guard source != stream else { return }
                source = stream
            } else {
                guard source == stream else { return }
                source = nil
            }
            reset()
        }
    }

    private func reset() {
        nextPTS = .invalid
        current?.encoder.reset()
        fecEncoder.reset()
        redEncoder.reset()
    }

    private func emitEncodedPacket(
        _ bytes: UnsafeRawBufferPointer,
        first: Bool,
        codec: SystemAudioCodec,
        encoder: SystemAudioEncoder,
        captureUS: UInt64,
        sink: Sink
    ) {
        if first {
            fecEncoder.reset()
            redEncoder.reset()
        }

        // Additive piggybacked low-bitrate CELT RED (`WireCaps.audioRedundancy`):
        // 0 % overhead and 0 µs extra CPU on clean LAN (`profile == .off`).
        if enhancedMode, redundancyMode, fecController.profile.isRED {
            let nextID = packetizer.nextIdentity(codec: codec, first: first)
            let data: Data? = encoder.withLastEmittedPCM { pcm in
                redEncoder.feedMedia(
                    sequence: nextID.sequence,
                    generation: nextID.generation,
                    codec: codec,
                    primaryBitrateBPS: activeBitrateBPS,
                    primaryPayloadBytes: bytes.count,
                    pcm: pcm,
                    profile: fecController.profile
                ) { redFirst, redSecond, isStereoFallback in
                    packetizer.packetWithRedundancy(
                        bytes,
                        codec: codec,
                        first: first,
                        captureTimestampUS: captureUS,
                        redFirst: redFirst,
                        redSecond: redSecond,
                        redStereoFallback: isStereoFallback
                    )
                }
            }
            if let data { sink(data) }
            return
        }

        guard let data = packetizer.packet(
            bytes, codec: codec, first: first, enhanced: enhancedMode, captureTimestampUS: captureUS
        ) else { return }
        sink(data)

        // Legacy `0x43` strided XOR parity (`WireCaps.audioEnhanced` without `audioRedundancy`):
        // 0 % overhead on clean LAN (`profile == .off`).
        if enhancedMode, fecController.profile.isXOR {
            fecEncoder.feedMedia(
                sequence: packetizer.lastSequence,
                generation: packetizer.lastGeneration,
                codec: codec.id,
                frameDuration: codec.frameDuration,
                payload: bytes,
                profile: fecController.profile
            ) { fecHeader, parityBytes in
                if let fecData = fecHeader.encode(parityBytes) {
                    sink(fecData)
                }
            }
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        if type == .audio { receive(sampleBuffer, from: ObjectIdentifier(stream)) }
    }

    /// Confined to queue. Ingests packed N-channel interleaved 48 kHz Float32 PCM
    /// drained from Core Audio Process Tap's lock-free SPSC ring buffer (INV-7).
    func receiveInterleavedPCM(
        _ samples: UnsafeBufferPointer<Float>,
        channels: Int,
        discontinuity: Bool,
        captureUS: UInt64 = 0,
        from stream: ObjectIdentifier
    ) {
        guard source == stream, let current, let sink else { return }
        guard current.codec.channels == channels else {
            reset()
            return
        }
        if discontinuity {
            reset()
        }
        guard !samples.isEmpty else { return }
        guard samples.count.isMultiple(of: channels) else {
            reset()
            return
        }
        current.encoder.pushInterleaved(samples, captureUS: captureUS) { bytes, first in
            emitEncodedPacket(
                bytes, first: first, codec: current.codec, encoder: current.encoder,
                captureUS: current.encoder.lastEmittedCaptureUS, sink: sink
            )
        }
    }

    /// Confined to queue. Both planar and interleaved Float32 occur in
    /// audio buffers. Borrow each plane only for the duration of this call.
    func receive(_ sample: CMSampleBuffer, from stream: ObjectIdentifier) {
        guard source == stream, let current, let sink else { return }
        guard sample.isValid, sample.dataReadiness == .ready,
              let format = sample.formatDescription?.audioStreamBasicDescription,
              format.mFormatID == kAudioFormatLinearPCM, format.mSampleRate == Double(SystemAudioCodec.sampleRate),
              format.mChannelsPerFrame == 2, format.mBitsPerChannel == 32,
              format.mFormatFlags & kAudioFormatFlagIsFloat != 0,
              format.mFormatFlags & kAudioFormatFlagIsBigEndian == 0,
              (1...SystemAudioCodec.sampleRate).contains(sample.numSamples) else {
            reset()
            return
        }
        let pts = sample.presentationTimeStamp
        if nextPTS.isNumeric && pts.isNumeric && abs((pts - nextPTS).seconds) > 0.001 { reset() }
        nextPTS = pts + CMTime(value: Int64(sample.numSamples), timescale: Int32(SystemAudioCodec.sampleRate))
        let captureUS: UInt64 = pts.isNumeric && pts.seconds > 0 ? UInt64(pts.seconds * 1_000_000) : 0
        let planar = format.mFormatFlags & kAudioFormatFlagIsNonInterleaved != 0
        let stride = planar ? 1 : 2
        let count = sample.numSamples * stride
        let valid = try? sample.withAudioBufferList { buffers, _ -> Bool in
            guard buffers.count == (planar ? 2 : 1), format.mBytesPerFrame == stride * 4 else { return false }
            func plane(_ i: Int) -> UnsafeBufferPointer<Float>? {
                let b = buffers[i]
                guard b.mNumberChannels == stride, b.mDataByteSize >= count * 4, let data = b.mData,
                      Int(bitPattern: data).isMultiple(of: MemoryLayout<Float>.alignment) else { return nil }
                return UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: count)
            }
            guard let left = plane(0) else { return false }
            let right = planar ? plane(1) : nil
            guard !planar || right != nil else { return false }
            current.encoder.push(left, right: right, captureUS: captureUS) { bytes, first in
                emitEncodedPacket(
                    bytes, first: first, codec: current.codec, encoder: current.encoder,
                    captureUS: current.encoder.lastEmittedCaptureUS, sink: sink
                )
            }
            return true
        }
        if valid != true { reset() }
    }
}
