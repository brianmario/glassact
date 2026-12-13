import AVFAudio
import Foundation
import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
@testable import GlassActSession
import Testing

@Suite struct SystemAudioOutputTests {
    private final class Probe: SystemAudioRendering, @unchecked Sendable {
        let audible = DispatchSemaphore(value: 0)
        let stopped = DispatchSemaphore(value: 0)
        let stopCount = Atomic(0)
        func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool {
            if pcm.count == 960 && pcm.contains(where: { abs($0) > 0.01 }) { audible.signal() }
            return true
        }
        func stop() {
            stopCount.add(1, ordering: .sequentiallyConsistent)
            stopped.signal()
        }
    }

    @Test func negotiatedDatagramsReachPlaybackTimerAndPauseStopsOutput() throws {
        #expect(SystemAudioPlayer.defaultIdleStopDelayUS == 5_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()
        SystemAudioPlayer { _ in probe }.attach(to: viewer)
        defer { viewer.stopAudio() }
        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioOpus)
        viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let pcm = (0..<1_440).flatMap { i -> [Float] in
            let value = 0.25 * sin(Float(i) / 16)
            return [value, -value]
        }
        var sender = SystemAudioPacketizer()
        pcm.withUnsafeBufferPointer { input in
            encoder.push(input) { bytes, first in
                if let data = sender.packet(bytes, codec: .opus, first: first) {
                    viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS)
                }
            }
        }
        #expect(probe.audible.wait(timeout: .now() + 2) == .success)
        viewer.setContentPaused(true)
        #expect(probe.stopped.wait(timeout: .now() + 2) == .success)
    }

    @Test func idleHoldKeepsOutputWarmAcrossShortPausesThenStops() throws {
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()
        SystemAudioPlayer(idleStopDelayUS: 400_000) { _ in probe }.attach(to: viewer)
        defer { viewer.stopAudio() }
        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioOpus)
        viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let pcm = (0..<1_440).flatMap { i -> [Float] in
            let value = 0.25 * sin(Float(i) / 16)
            return [value, -value]
        }
        var sender = SystemAudioPacketizer()
        func sendBurst() {
            encoder.reset()
            pcm.withUnsafeBufferPointer { input in
                encoder.push(input) { bytes, first in
                    if let data = sender.packet(bytes, codec: .opus, first: first) {
                        viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS)
                    }
                }
            }
        }
        sendBurst()
        #expect(probe.audible.wait(timeout: .now() + 2) == .success)
        // Let the 3-block burst + 30 ms PLC drain into silence, well within the 400 ms idle hold.
        #expect(probe.stopped.wait(timeout: .now() + .milliseconds(120)) == .timedOut)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)
        // Drain any extra signals from the first burst before checking the warm resume.
        while probe.audible.wait(timeout: .now()) == .success {}

        sendBurst()
        #expect(probe.audible.wait(timeout: .now() + 2) == .success)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)

        // Sustained silence past idleStopDelayUS stops the output engine.
        #expect(probe.stopped.wait(timeout: .now() + 2) == .success)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 1)
    }

    /// No speakers, microphone or screen capture. Exercise the real source
    /// node and mixer, including backpressure while the device is stalled.
    @Test func renderStereoOfflineWithBoundedQueue() throws {
        let engine = AVAudioEngine()
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 480)
        let player = try #require(SystemAudioOutput(codec: .opus, engine: engine))
        defer { player.stop() }
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))
        var pcm = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)
        for i in 0..<480 {
            pcm[i * 2] = 0.5 * Float(sin(Double(i) * .pi / 48))
            pcm[i * 2 + 1] = -pcm[i * 2] / 2
        }
        for i in 0..<4 {
            let accepted = try pcm.withUnsafeBufferPointer { try player.play($0) }
            #expect(accepted == (i < 3))
        }
        for _ in 0..<3 {
            let status = try engine.renderOffline(480, to: buffer)
            #expect(status == .success)
            #expect(buffer.frameLength == 480)
            let channels = try #require(buffer.floatChannelData)
            #expect(abs(channels[0][24] - 0.5) < 0.001)
            #expect(abs(channels[1][24] + 0.25) < 0.001)
        }
        // An underflow zero-fills only the missing suffix. Partial reads
        // must join across the wrap at the end of the three-block ring.
        for count: UInt32 in [128, 256, 256] {
            if count == 128 {
                let accepted = try pcm.withUnsafeBufferPointer { try player.play($0) }
                #expect(accepted)
            }
            let status = try engine.renderOffline(count, to: buffer)
            #expect(status == .success)
        }
        let left = try #require(buffer.floatChannelData)[0]
        #expect(abs(left[24] - pcm[2 * (384 + 24)]) < 0.001)
        #expect(UnsafeBufferPointer(start: left + 96, count: 160).allSatisfy { $0 == 0 })
        player.stop()
        #expect(!engine.isRunning)
    }
}
