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

    @Test func enhancedCaptureTimestampsLiveBitrate5msSwitchAndAdaptiveFEC() throws {
        let capture = try #require(SystemAudioCapture(codecs: SystemAudioCodec.supported))
        let source = ObjectIdentifier(NSObject.self)
        let received = OSAllocatedUnfairLock(initialState: [(AudioWirePacket, Data)]())
        capture.setSink(
            codecs: WireCaps.audioOpus,
            enhanced: true,
            config: AudioConfig(bitrateBPS: 96_000, frameDuration: .ms10, fecMode: .automatic)
        ) { data in
            if let parsed = data.withUnsafeBytes({ AudioWirePacket.parse($0) }) {
                received.withLock { $0.append((parsed, data)) }
            }
        }
        capture.select(source, enabled: true)

        // 1) Clean LAN: emits 0x42 with capture timestamps and ZERO 0x43 FEC packets.
        let block10ms = try sample(frames: 480, offset: 48_000) // PTS = 1_000_000 µs
        capture.queue.sync { capture.receive(block10ms, from: source) }
        let firstBatch = received.withLock { $0 }
        #expect(firstBatch.count == 1)
        guard case let .extended(h0) = firstBatch[0].0 else {
            Issue.record("expected 0x42 extended datagram")
            return
        }
        #expect(h0.frameDuration == .ms10)
        #expect(h0.captureTimestampUS == 1_000_000)

        // 2) Live bitrate update does NOT bump generation (zero-glitch live setBitrate).
        capture.applyConfig(AudioConfig(bitrateBPS: 256_000, frameDuration: .ms10, fecMode: .automatic))
        let nextBlock = try sample(frames: 480, offset: 48_480)
        capture.queue.sync { capture.receive(nextBlock, from: source) }
        let secondBatch = received.withLock { $0 }
        #expect(secondBatch.count == 2)
        guard case let .extended(h1) = secondBatch[1].0 else {
            Issue.record("expected 0x42 extended datagram")
            return
        }
        #expect(h1.generation == h0.generation)
        #expect(h1.sequence == h0.sequence + 1)

        // 3) Switching 10 ms -> 5 ms bumps generation and emits two 5 ms packets per 480 samples.
        capture.applyConfig(AudioConfig(bitrateBPS: 160_000, frameDuration: .ms5, fecMode: .automatic))
        let blockFor5ms = try sample(frames: 480, offset: 48_960)
        capture.queue.sync { capture.receive(blockFor5ms, from: source) }
        let thirdBatch = received.withLock { $0 }
        #expect(thirdBatch.count == 4) // +2 five-ms packets, still 0 FEC packets
        guard case let .extended(h5a) = thirdBatch[2].0, case let .extended(h5b) = thirdBatch[3].0 else {
            Issue.record("expected 5ms extended datagrams")
            return
        }
        #expect(h5a.generation != h0.generation)
        #expect(h5a.frameDuration == .ms5 && h5b.frameDuration == .ms5)
        #expect(h5b.captureTimestampUS == h5a.captureTimestampUS + 5_000)

        // 4) Viewer reports 5% loss -> adaptive FEC activates and emits 0x43 parity packets!
        capture.applyFeedback(
            AudioFeedback(generation: h5a.generation, lossPermille: 50, unrecoveredPermille: 50,
                          jitterUS: 10_000, playoutDelayUS: 20_000),
            nowUS: 2_000_000
        )
        for i in 0..<4 {
            let buf = try sample(frames: 480, offset: 49_440 + i * 480)
            capture.queue.sync { capture.receive(buf, from: source) }
        }
        let fecCount = received.withLock { packets in
            packets.filter { if case .fec = $0.0 { return true }; return false }.count
        }
        #expect(fecCount >= 2, "expected adaptive FEC parity packets after 5% loss feedback")
    }

    @Test func redundancyCaptureZeroCleanOverheadAndPiggybackedREDOnLoss() throws {
        let capture = try #require(SystemAudioCapture(codecs: SystemAudioCodec.supported))
        #expect(capture.capabilities & (WireCaps.systemAudio | WireCaps.audioOpus) == (WireCaps.systemAudio | WireCaps.audioOpus))
        let source = ObjectIdentifier(NSObject.self)
        let received = OSAllocatedUnfairLock(initialState: [(AudioWirePacket, Data)]())
        capture.setSink(
            codecs: WireCaps.audioOpus,
            enhanced: true,
            redundancy: true,
            config: AudioConfig(bitrateBPS: 96_000, frameDuration: .ms5, fecMode: .automatic)
        ) { data in
            if let parsed = data.withUnsafeBytes({ AudioWirePacket.parse($0) }) {
                received.withLock { $0.append((parsed, data)) }
            }
        }
        capture.select(source, enabled: true)

        // 1) Clean LAN: plain 0x42 packets with hasRedundancy == false and ZERO 0x43 packets.
        for i in 0..<2 {
            let buf = try sample(frames: 480, offset: 48_000 + i * 480)
            capture.queue.sync { capture.receive(buf, from: source) }
        }
        let cleanBatch = received.withLock { $0 }
        #expect(cleanBatch.count == 4)
        for (pkt, _) in cleanBatch {
            guard case let .extended(h) = pkt else {
                Issue.record("expected plain 0x42 datagram on clean LAN")
                return
            }
            #expect(!h.hasRedundancy)
        }

        // 2) Loss feedback activates piggybacked RED inside 0x42 with ZERO separate 0x43 packets.
        let gen = cleanBatch[0].0.generation
        capture.applyFeedback(
            AudioFeedback(generation: gen, lossPermille: 50, unrecoveredPermille: 50,
                          jitterUS: 10_000, playoutDelayUS: 20_000),
            nowUS: 2_000_000
        )
        received.withLock { $0.removeAll() }
        for i in 0..<3 {
            let buf = try sample(frames: 480, offset: 48_960 + i * 480)
            capture.queue.sync { capture.receive(buf, from: source) }
        }
        let lossBatch = received.withLock { $0 }
        #expect(lossBatch.count == 6) // 6 media packets, 0 extra 0x43 UDP datagrams!
        let xorCount = lossBatch.filter { if case .fec = $0.0 { return true }; return false }.count
        let redCount = lossBatch.filter { if case let .extended(h) = $0.0 { return h.hasRedundancy }; return false }.count
        #expect(xorCount == 0, "expected 0 separate 0x43 XOR packets when audioRedundancy is active")
        #expect(redCount >= 4, "expected piggybacked RED blocks inside 0x42 after loss feedback")
    }

    @Test func ringBufferReconstructsExactHostCaptureTimestampsAcrossPartialDrains() {
        let ring = AudioPCMRingBuffer(capacity: 256)
        let channels = 6
        let writeFrames = 20 // 120 floats
        let input = [Float](repeating: 0.25, count: writeFrames * channels)
        let startHostUS: UInt64 = 5_000_000
        #expect(input.withUnsafeBufferPointer { buf in
            ring.writeInterleaved(buf.baseAddress!, count: buf.count, hostTimeUS: startHostUS)
        })

        // Drain first 12 frames (250 µs), then remaining 8 frames -> timestamps advance by exact 250 µs.
        var dst1 = [Float](repeating: 0, count: 12 * channels)
        let r1 = dst1.withUnsafeMutableBufferPointer { ring.drainWithTimestamp(into: $0, channels: channels) }
        #expect(r1.sampleCount == 12 * channels)
        #expect(r1.captureTimestampUS == startHostUS)

        var dst2 = [Float](repeating: 0, count: 12 * channels)
        let r2 = dst2.withUnsafeMutableBufferPointer { ring.drainWithTimestamp(into: $0, channels: channels) }
        #expect(r2.sampleCount == 8 * channels)
        #expect(r2.captureTimestampUS == startHostUS + 250)
    }
}
