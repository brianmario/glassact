import AudioToolbox
import CoreMedia
import Foundation
import GlassActCore
import GlassActWire
import ScreenCaptureKit

/// ScreenCaptureKit's audio output has its own serial queue. Nothing on
/// the screen sample or tile encode queues waits for an audio conversion.
/// Keep one output across stream replacements and reject superseded sources.
final class SystemAudioCapture: NSObject, SCStreamOutput, @unchecked Sendable {
    typealias Sink = @Sendable (Data) -> Void
    let queue = DispatchQueue(label: "glassact.host.audio", qos: .userInteractive)

    let capabilities: UInt32
    private let choices: [(codec: SystemAudioCodec, encoder: SystemAudioEncoder)]
    private var current: (codec: SystemAudioCodec, encoder: SystemAudioEncoder)?
    private var packetizer = SystemAudioPacketizer()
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
        choices = codecs.compactMap { codec in
            SystemAudioEncoder(codec: codec).map { (codec, $0) }
        }
        guard !choices.isEmpty else { return nil }
        capabilities = choices.reduce(WireCaps.systemAudio) { $0 | $1.codec.capability }
        super.init()
    }

    /// Replace or revoke the destination. Discard even a partial input block
    /// so that two sessions can never share one packet.
    func setSink(codecs: UInt32, _ sink: Sink?) {
        queue.async { [self] in
            reset()
            current = choices.first { codecs & $0.codec.capability != 0 }
            self.sink = sink
        }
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
        current.encoder.pushInterleaved(samples) { bytes, first in
            if let data = packetizer.packet(bytes, codec: current.codec, first: first) { sink(data) }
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
            current.encoder.push(left, right: right) { bytes, first in
                if let data = packetizer.packet(bytes, codec: current.codec, first: first) { sink(data) }
            }
            return true
        }
        if valid != true { reset() }
    }
}
