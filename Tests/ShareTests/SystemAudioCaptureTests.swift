import AVFAudio
import CoreMedia
import Foundation
import GlassActCore
import GlassActWire
@testable import GlassActSession
@testable import GlassActShare
import Testing
import os

@Suite struct SystemAudioCaptureTests {
    private func sample(frames: Int, offset: Int, interleaved: Bool = false,
                        rate: Double = 48_000) throws -> CMSampleBuffer {
        let format = try #require(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                                channels: 2, interleaved: interleaved))
        let pcm = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(frames)))
        pcm.frameLength = UInt32(frames)
        let channels = try #require(pcm.floatChannelData)
        for frame in 0..<frames {
            let v = Float((frame + offset) % 64) / 128 - 0.25
            channels[0][frame * pcm.stride] = v
            channels[1][frame * pcm.stride] = -v
        }
        let timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: Int32(rate)),
                                        presentationTimeStamp: CMTime(value: Int64(offset), timescale: Int32(rate)),
                                        decodeTimeStamp: .invalid)
        let buffer = try CMSampleBuffer(dataBuffer: nil, formatDescription: format.formatDescription,
                                        numSamples: frames, sampleTimings: [timing], sampleSizes: [])
        try buffer.setDataBuffer(fromAudioBufferList: pcm.audioBufferList)
        return buffer
    }

    @Test func onlyLiveUnlockedFullDisplayCanSend() {
        let id = ObjectIdentifier(NSObject.self)
        var scope = CaptureScopeState.Snapshot(captureActive: true, liveTransportID: id)
        func permits(locked: Bool = false, offScreen: Bool = false) -> Bool {
            SystemAudioCapture.permits(scope, for: id, locked: locked, offScreen: offScreen)
        }
        #expect(permits())
        #expect(!permits(locked: true))
        #expect(!permits(offScreen: true))
        scope.singleWindowID = 10
        #expect(!permits())
        scope.singleWindowID = 0
        scope.captureActive = false
        #expect(!permits())
        scope.captureActive = true
        scope.liveTransportID = ObjectIdentifier(SystemAudioCapture.self)
        #expect(!permits())
        scope.liveTransportID = nil
        #expect(!permits())
    }

    @Test func offlineCaptureThroughPlaybackWithOneLostBlock() throws {
        let capture = try #require(SystemAudioCapture())
        let source = ObjectIdentifier(NSObject.self)
        let packets = OSAllocatedUnfairLock(initialState: [Data]())
        capture.setSink(codecs: WireCaps.audioOpus) { packet in
            packets.withLock { $0.append(packet) }
        }
        capture.select(source, enabled: true)
        let input = try sample(frames: 1_440, offset: 0)
        capture.queue.sync { capture.receive(input, from: source) }
        let blocks = packets.withLock { $0 }
        try #require(blocks.count == 3)

        let receiver = SystemAudioReceiver()
        let engine = AVAudioEngine()
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 480)
        let player = try #require(SystemAudioOutput(codec: .opus, engine: engine))
        defer { player.stop() }
        let output = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))
        var pcm = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)
        for i in [0, 2] {
            let header = try #require(blocks[i].withUnsafeBytes { AudioDatagram.parse($0) })
            #expect(header.sequence == UInt32(i))
            let accepted = receiver.insert(header, data: blocks[i], allowed: WireCaps.audioOpus,
                                           nowUS: UInt64(i) * 10_000)
            #expect(accepted)
        }
        let playout = try #require(receiver.playout)
        for i in 0..<3 {
            let block = pcm.withUnsafeMutableBufferPointer {
                playout.read(nowUS: 20_000 + UInt64(i) * 10_000, into: $0)
            }
            #expect(block?.concealed == (i == 1))
            let accepted = try pcm.withUnsafeBufferPointer { try player.play($0) }
            #expect(accepted)
            let result = try engine.renderOffline(480, to: output)
            try #require(result == .success && output.frameLength == 480)
            let samples = try #require(output.floatChannelData)
            for channel in 0..<2 {
                let plane = UnsafeBufferPointer(start: samples[channel], count: 480)
                let peak = plane.map(abs).max() ?? 0
                #expect(peak > 0.01, "block \(i), channel \(channel)")
                let matches = plane.indices.allSatisfy { abs(plane[$0] - pcm[$0 * 2 + channel]) < 0.00001 }
                #expect(matches, "rendered PCM must match decoded block \(i), channel \(channel)")
            }
        }
    }

    @Test func onlySelectedStreamFeedsTheCurrentSink() throws {
        let capture = try #require(SystemAudioCapture())
        let first = ObjectIdentifier(NSObject.self)
        let second = ObjectIdentifier(SystemAudioCapture.self)
        let received = OSAllocatedUnfairLock(initialState: [Bool]())
        let sink: SystemAudioCapture.Sink = { data in
            let first = data.withUnsafeBytes { AudioDatagram.parse($0)?.sequence == 0 }
            received.withLock { $0.append(first) }
        }
        func submit(_ source: ObjectIdentifier, _ sample: CMSampleBuffer) {
            capture.queue.sync { capture.receive(sample, from: source) }
        }
        let block = try sample(frames: 480, offset: 0)
        capture.setSink(codecs: WireCaps.audioOpus, sink)
        submit(first, block)
        capture.select(first, enabled: true)
        submit(second, block)
        #expect(received.withLock { $0.isEmpty })
        submit(first, try sample(frames: 400, offset: 0))
        submit(first, try sample(frames: 560, offset: 400, interleaved: true))
        #expect(received.withLock { $0 } == [true, false])

        capture.select(second, enabled: true)
        capture.select(first, enabled: false) // a delayed stop
        submit(first, block)
        submit(second, block)
        capture.setSink(codecs: 0, nil)
        submit(second, block)
        capture.setSink(codecs: WireCaps.audioOpus, sink)
        submit(second, block)
        capture.select(second, enabled: false)
        submit(second, block)
        #expect(received.withLock { $0 } == [true, false, true, true])
    }

    @Test func formatChangesAndTimeGapsDiscardPartialBlocks() throws {
        let capture = try #require(SystemAudioCapture())
        let source = ObjectIdentifier(NSObject.self)
        let received = OSAllocatedUnfairLock(initialState: [Bool]())
        capture.setSink(codecs: WireCaps.audioOpus) { data in
            let first = data.withUnsafeBytes { AudioDatagram.parse($0)?.sequence == 0 }
            received.withLock { $0.append(first) }
        }
        capture.select(source, enabled: true)
        let buffers = try [
            sample(frames: 479, offset: 0),
            sample(frames: 480, offset: 479, rate: 44_100),
            sample(frames: 1, offset: 479),
            sample(frames: 479, offset: 4_800),
            sample(frames: 1, offset: 5_279),
            sample(frames: 480, offset: 48_000),
        ]
        for (index, buffer) in buffers.enumerated() {
            capture.queue.sync { capture.receive(buffer, from: source) }
            if index < 4 { #expect(received.withLock { $0.isEmpty }) }
        }
        #expect(received.withLock { $0 } == [true, true])
    }
}
