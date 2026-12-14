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
        let audibleCount = Atomic(0)
        let stopCount = Atomic(0)
        func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool {
            if pcm.count == 960 && pcm.contains(where: { abs($0) > 0.01 }) {
                audibleCount.add(1, ordering: .sequentiallyConsistent)
            }
            return true
        }
        func stop() {
            stopCount.add(1, ordering: .sequentiallyConsistent)
        }
    }

    private func stereoTone(frames: Int) -> [Float] {
        (0..<frames).flatMap { i -> [Float] in
            let value = 0.25 * sin(Float(i) / 16)
            return [value, -value]
        }
    }

    @Test func negotiatedDatagramsReachPlaybackTimerAndPauseStopsOutput() async throws {
        #expect(SystemAudioPlayer.defaultIdleStopDelayUS == 5_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()
        SystemAudioPlayer(makeOutput: { _ in probe }).attach(to: viewer)
        defer { viewer.stopAudio() }
        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioOpus)
        viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let block = stereoTone(frames: SystemAudioCodec.opus.frames)
        var sender = SystemAudioPacketizer()

        // Stream 10 ms blocks non-blocking until the real GCD playback timer
        // decodes audible audio, surviving transient CI scheduling stalls without
        // occupying Swift Testing's cooperative thread pool.
        let playDeadline = MonotonicClock.nowUS + 3_000_000
        while probe.audibleCount.load(ordering: .sequentiallyConsistent) == 0,
              MonotonicClock.nowUS < playDeadline {
            block.withUnsafeBufferPointer { input in
                encoder.push(input) { bytes, first in
                    if let data = sender.packet(bytes, codec: .opus, first: first) {
                        viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS)
                    }
                }
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(probe.audibleCount.load(ordering: .sequentiallyConsistent) > 0)

        let stopsBeforePause = probe.stopCount.load(ordering: .sequentiallyConsistent)
        viewer.setContentPaused(true)
        let stopDeadline = MonotonicClock.nowUS + 2_000_000
        while probe.stopCount.load(ordering: .sequentiallyConsistent) <= stopsBeforePause,
              MonotonicClock.nowUS < stopDeadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) > stopsBeforePause)
    }

    @Test func idleHoldKeepsOutputWarmAcrossShortPausesThenStops() throws {
        let clock = Atomic<UInt64>(1_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()
        let player = SystemAudioPlayer(clock: { clock.load(ordering: .sequentiallyConsistent) },
                                       useTimer: false) { _ in probe }
        player.attach(to: viewer)
        defer { viewer.stopAudio() }
        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioOpus)
        viewer.handleControl(Data(hello.encoded()), nowUS: clock.load(ordering: .sequentiallyConsistent))
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let pcm = stereoTone(frames: 1_440)
        var sender = SystemAudioPacketizer()

        func sendBurst() {
            encoder.reset()
            let now = clock.load(ordering: .sequentiallyConsistent)
            pcm.withUnsafeBufferPointer { input in
                encoder.push(input) { bytes, first in
                    if let data = sender.packet(bytes, codec: .opus, first: first) {
                        viewer.handleDatagram(data, nowUS: now)
                    }
                }
            }
        }

        func drainPlayout() throws -> UInt64 {
            let start = clock.load(ordering: .sequentiallyConsistent)
            // 3 queued blocks + 3 concealed blocks + final clear = 7 ticks (<= 100 ms).
            for _ in 0..<10 {
                let due = try #require(player.nextDeadlineForTesting())
                if due >= start + SystemAudioPlayer.defaultIdleStopDelayUS { return due }
                clock.store(due, ordering: .sequentiallyConsistent)
                player.driveForTesting()
            }
            Issue.record("playout did not settle into idle hold")
            return try #require(player.nextDeadlineForTesting())
        }

        // First burst drains into the 5 s idle hold without stopping output.
        sendBurst()
        let firstStopAt = try drainPlayout()
        #expect(probe.audibleCount.load(ordering: .sequentiallyConsistent) > 0)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)

        // Just before the 5 s idle hold expires, output is still warm.
        clock.store(firstStopAt - 1, ordering: .sequentiallyConsistent)
        #expect(player.driveForTesting() == firstStopAt)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)

        // A fresh burst within the idle hold cancels the pending stop and resumes warm.
        let audibleBeforeSecond = probe.audibleCount.load(ordering: .sequentiallyConsistent)
        sendBurst()
        let secondStopAt = try drainPlayout()
        #expect(probe.audibleCount.load(ordering: .sequentiallyConsistent) > audibleBeforeSecond)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)

        // Sustained silence past defaultIdleStopDelayUS stops output once and disarms the timer.
        clock.store(secondStopAt, ordering: .sequentiallyConsistent)
        #expect(player.driveForTesting() == nil)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 1)

        // Explicit pause during an active idle hold stops output immediately without waiting 5 s.
        sendBurst()
        _ = try drainPlayout()
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 1)
        viewer.setContentPaused(true)
        #expect(player.nextDeadlineForTesting() == nil)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 2)
    }

    @Test func slowOutputCreationReanchorsOpeningBurst() throws {
        let clock = Atomic<UInt64>(1_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()
        // Simulate a 150 ms (> 80 ms playout stall window) cold AVAudioEngine setup.
        let player = SystemAudioPlayer(clock: { clock.load(ordering: .sequentiallyConsistent) },
                                       useTimer: false) { _ in
            clock.add(150_000, ordering: .sequentiallyConsistent)
            return probe
        }
        player.attach(to: viewer)
        defer { viewer.stopAudio() }
        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioOpus)
        viewer.handleControl(Data(hello.encoded()), nowUS: clock.load(ordering: .sequentiallyConsistent))
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let pcm = stereoTone(frames: 1_440)
        var sender = SystemAudioPacketizer()
        pcm.withUnsafeBufferPointer { input in
            encoder.push(input) { bytes, first in
                if let data = sender.packet(bytes, codec: .opus, first: first) {
                    viewer.handleDatagram(data, nowUS: clock.load(ordering: .sequentiallyConsistent))
                }
            }
        }
        // Opening deadline anchored after the 150 ms output setup (+8 ms adaptive LAN floor for 10 ms Opus).
        let due = try #require(player.nextDeadlineForTesting())
        #expect(due == 1_158_000)
        for step in 0..<3 {
            clock.store(due + UInt64(step) * 10_000, ordering: .sequentiallyConsistent)
            player.driveForTesting()
        }
        #expect(probe.audibleCount.load(ordering: .sequentiallyConsistent) > 0)
        #expect(probe.stopCount.load(ordering: .sequentiallyConsistent) == 0)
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

    @Test func renderSurround51And71OfflineWithBoundedQueue() throws {
        for codec in [SystemAudioCodec.opus51, SystemAudioCodec.opus71] {
            let ch = codec.channels
            let engine = AVAudioEngine()
            let format = try #require(SystemAudioOutput.audioFormat(for: ch))
            #expect(format.channelCount == AVAudioChannelCount(ch))
            try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 480)
            let player = try #require(SystemAudioOutput(codec: codec, engine: engine))
            defer { player.stop() }
            let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))

            var pcm = [Float](repeating: 0, count: codec.samples)
            for i in 0..<480 {
                let s = Float(sin(Double(i) * .pi / 48))
                for c in 0..<ch {
                    let sign: Float = c.isMultiple(of: 2) ? 1 : -1
                    let scale = Float(c + 1) / Float(ch * 2)
                    pcm[i * ch + c] = sign * scale * s
                }
            }
            for i in 0..<4 {
                let accepted = try pcm.withUnsafeBufferPointer { try player.play($0) }
                #expect(accepted == (i < 3))
            }
            for _ in 0..<3 {
                let status = try engine.renderOffline(480, to: buffer)
                #expect(status == .success)
                #expect(buffer.frameLength == 480)
                let planes = try #require(buffer.floatChannelData)
                for c in 0..<ch {
                    let expected = pcm[24 * ch + c]
                    #expect(abs(planes[c][24] - expected) < 0.001)
                }
            }
            // Underflow zero-fills missing suffix across every channel.
            for count: UInt32 in [128, 256, 256] {
                if count == 128 {
                    let accepted = try pcm.withUnsafeBufferPointer { try player.play($0) }
                    #expect(accepted)
                }
                let status = try engine.renderOffline(count, to: buffer)
                #expect(status == .success)
            }
            let planes = try #require(buffer.floatChannelData)
            for c in 0..<ch {
                #expect(abs(planes[c][24] - pcm[(384 + 24) * ch + c]) < 0.001)
                #expect(UnsafeBufferPointer(start: planes[c] + 96, count: 160).allSatisfy { $0 == 0 })
            }
            player.stop()
            #expect(!engine.isRunning)

            // Playing a 5.1/7.1 stream on a 2-channel stereo output connects and downmixes cleanly.
            let stereoEngine = AVAudioEngine()
            let stereoFmt = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
            try stereoEngine.enableManualRenderingMode(.offline, format: stereoFmt, maximumFrameCount: 480)
            let downmixPlayer = try #require(SystemAudioOutput(codec: codec, engine: stereoEngine))
            defer { downmixPlayer.stop() }
            let stereoBuf = try #require(AVAudioPCMBuffer(pcmFormat: stereoFmt, frameCapacity: 480))
            let accepted = try pcm.withUnsafeBufferPointer { try downmixPlayer.play($0) }
            #expect(accepted)
            #expect(try stereoEngine.renderOffline(480, to: stereoBuf) == .success)
            let stereoPlanes = try #require(stereoBuf.floatChannelData)
            #expect(abs(stereoPlanes[0][24]) > 0.05 && stereoPlanes[0][24].isFinite)
            #expect(abs(stereoPlanes[1][24]) > 0.05 && stereoPlanes[1][24].isFinite)
            downmixPlayer.stop()
        }
    }

    @Test func playerRespectsChannelLayoutPreferenceAndSwitchesLayouts() throws {
        // Default stereo preference advertises stereo only (no surround bandwidth unless opted in).
        for layout in AudioChannelLayout.allCases {
            let link = InProcLink()
            let viewer = ViewerEngine(transport: link.b)
            let player = SystemAudioPlayer(channelLayout: layout, useTimer: false) { _ in Probe() }
            player.attach(to: viewer)
            #expect(viewer.audioCapabilities == (WireCaps.systemAudio | layout.allowedCapabilities | WireCaps.audioEnhanced | WireCaps.audioRedundancy))
            viewer.stopAudio()
        }

        // Opting into 7.1 lets the Host stream 7.1 and step down to stereo mid-session cleanly.
        let clock = Atomic<UInt64>(1_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let createdChannels = Mutex<[Int]>([])
        final class ChannelProbe: SystemAudioRendering, @unchecked Sendable {
            let expectedSamples: Int
            let plays = Atomic(0)
            init(expectedSamples: Int) { self.expectedSamples = expectedSamples }
            func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool {
                if pcm.count == expectedSamples { plays.add(1, ordering: .sequentiallyConsistent) }
                return true
            }
            func stop() {}
        }
        let probes = Mutex<[ChannelProbe]>([])
        let player = SystemAudioPlayer(channelLayout: .surround71,
                                       clock: { clock.load(ordering: .sequentiallyConsistent) },
                                       useTimer: false) { codec in
            createdChannels.withLock { $0.append(codec.channels) }
            let p = ChannelProbe(expectedSamples: codec.samples)
            probes.withLock { $0.append(p) }
            return p
        }
        player.attach(to: viewer)
        defer { viewer.stopAudio() }

        let hello = ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64,
                                         tileSize: 64, pixfmt: PixelFormat.bgra8sRGB,
                                         caps: WireCaps.systemAudio | WireCaps.audioCodecs)
        viewer.handleControl(Data(hello.encoded()), nowUS: clock.load(ordering: .sequentiallyConsistent))

        var sender = SystemAudioPacketizer()
        for codec in [SystemAudioCodec.opus71, .opus] {
            let enc = try #require(SystemAudioEncoder(codec: codec))
            let block = (0..<codec.samples).map { Float(0.3 * sin(Double($0) / 13.0)) }
            let now = clock.load(ordering: .sequentiallyConsistent)
            block.withUnsafeBufferPointer { inp in
                enc.pushInterleaved(inp) { bytes, first in
                    if let data = sender.packet(bytes, codec: codec, first: first) {
                        viewer.handleDatagram(data, nowUS: now)
                    }
                }
            }
            let due = try #require(player.nextDeadlineForTesting())
            clock.store(due, ordering: .sequentiallyConsistent)
            player.driveForTesting()
            clock.add(20_000, ordering: .sequentiallyConsistent)
        }
        #expect(createdChannels.withLock { $0 } == [8, 2])
        #expect(probes.withLock { $0.map { $0.plays.load(ordering: .sequentiallyConsistent) } } == [1, 1])
    }

    @Test func savedHostsPersistsAudioChannelLayoutAndLegacyJSONDefaultsToStereo() throws {
        var ledger = SavedHostsLedger()
        let settings = ConnectionSettings(audioChannelLayout: AudioChannelLayout.surround71.rawValue)
        let firstResult = ledger.recordConnection(
            host: "studio.local", port: 4433, fingerprint: String(repeating: "a", count: 64),
            settings: settings, hostSupportsSurround51: true, hostSupportsSurround71: false
        )
        let first = try #require(firstResult)
        #expect(first.host.settings.audioChannelLayout == AudioChannelLayout.surround71.rawValue)
        #expect(first.host.hostSupportsSurround51 == true)
        #expect(first.host.hostSupportsSurround71 == false)

        // Subsequent nil observations preserve previously recorded surround capabilities.
        let secondResult = ledger.recordConnection(
            host: "studio.local", port: 4433, fingerprint: String(repeating: "a", count: 64),
            settings: .standard, updateSettings: false,
            hostSupportsSurround51: nil, hostSupportsSurround71: nil
        )
        let second = try #require(secondResult)
        #expect(second.host.hostSupportsSurround51 == true)
        #expect(second.host.hostSupportsSurround71 == false)

        // Legacy JSON written before audioChannelLayout / hostSupportsSurround51 / 71 existed decodes cleanly.
        let legacyJSON = """
        {
          "id": "11111111-1111-1111-1111-111111111111",
          "name": "Mac Studio",
          "hasCustomName": false,
          "pinnedKey": "",
          "preferredAddress": { "host": "studio.local", "port": 4433 },
          "knownAddresses": [{ "host": "studio.local", "port": 4433 }],
          "deviceKind": "macDesktop",
          "isPinned": false,
          "settings": { "shareMode": 0, "resolution": 1, "qualityFloor": 0, "motionPreference": 0, "videoAV1": false }
        }
        """
        let decoded = try JSONDecoder().decode(SavedHost.self, from: Data(legacyJSON.utf8))
        #expect(decoded.settings.audioChannelLayout == AudioChannelLayout.stereo.rawValue)
        #expect(decoded.settings.audioBitratePreset == AudioBitratePreset.balanced.rawValue)
        #expect(decoded.settings.audioFrameDuration == AudioFrameDuration.ms10.rawValue)
        #expect(decoded.hostSupportsSurround51 == nil)
        #expect(decoded.hostSupportsSurround71 == nil)
    }

    @Test func audioTimeScalerPreservesEndpointsAndSeamless10msTo5msOfflineRender() throws {
        // Verify exact boundary continuity for ±1 frame linear micro-resampling across 2/6/8 channels.
        let scaler = AudioTimeScaler()
        for channels in [2, 6, 8] {
            let frames = 480
            var input = [Float](repeating: 0, count: frames * channels)
            for i in 0..<frames {
                for c in 0..<channels {
                    input[i * channels + c] = Float(sin(Double(i) * 0.05 + Double(c)))
                }
            }
            for delta in [-1, 0, 1] {
                input.withUnsafeBufferPointer { buf in
                    scaler.scale(buf, channels: channels, deltaFrames: delta) { out in
                        let outFrames = frames + delta
                        #expect(out.count == outFrames * channels)
                        #expect(out.allSatisfy { $0.isFinite })
                        for c in 0..<channels {
                            #expect(out[c] == input[c])
                            #expect(out[(outFrames - 1) * channels + c] == input[(frames - 1) * channels + c])
                        }
                    }
                }
            }
        }

        // Verify SystemAudioOutput accepts 10 ms (480), micro-scaled (479/481), and 5 ms (240)
        // blocks seamlessly in the same offline AVAudioEngine without restarting.
        let engine = AVAudioEngine()
        let format = try #require(SystemAudioOutput.audioFormat(for: 2))
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 480)
        let output = try #require(SystemAudioOutput(codec: .opus, engine: engine))
        defer { output.stop() }
        let renderBuf = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))

        for blockFrames in [480, 479, 481, 240, 239, 241, 240] {
            let pcm = stereoTone(frames: blockFrames)
            #expect(try pcm.withUnsafeBufferPointer { try output.play($0) })
            if output.queuedDurationUS >= 10_000 {
                #expect(try engine.renderOffline(480, to: renderBuf) == .success)
                let left = try #require(renderBuf.floatChannelData?[0])
                var peak: Float = 0
                for i in 0..<480 { peak = max(peak, abs(left[i])) }
                #expect(peak > 0.1 && peak.isFinite)
            }
        }
    }

    @Test func playerHandlesEnhanced5msFECRecoveryAVSyncAndFeedback() throws {
        let clock = Atomic<UInt64>(1_000_000)
        let avSync = AVSyncClock()
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()

        var feedbacks: [AudioFeedback] = []
        link.a.onControl = { data in
            var d = ControlDeframer()
            d.append(Array(data))
            while let ev = d.next() {
                if case let .message(.audioFeedback(gen, loss, unrec, jitter, delay)) = ev {
                    feedbacks.append(AudioFeedback(
                        generation: gen, lossPermille: loss, unrecoveredPermille: unrec,
                        jitterUS: jitter, playoutDelayUS: delay
                    ))
                }
            }
        }

        let player = SystemAudioPlayer(
            channelLayout: .stereo,
            initialConfig: AudioConfig(bitrateBPS: 160_000, frameDuration: .ms5, fecMode: .automatic),
            adaptive: true,
            avSyncClock: avSync,
            clock: { clock.load(ordering: .sequentiallyConsistent) },
            useTimer: false
        ) { _ in probe }
        player.attach(to: viewer)
        defer { viewer.stopAudio() }

        let hello = ControlMessage.hello(
            ver: WireVersion.current, width: 128, height: 64, tileSize: 64,
            pixfmt: PixelFormat.bgra8sRGB,
            caps: WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced
        )
        viewer.handleControl(Data(hello.encoded()), nowUS: clock.load(ordering: .sequentiallyConsistent))

        // Encode 112 blocks at 5 ms (560 ms) + K=2 S=2 XOR parity so the 500 ms periodic
        // AUDIO_FEEDBACK interval fires after the 8-packet audit horizon settles.
        let encoder = try #require(SystemAudioEncoder(codec: .opus5ms))
        var packetizer = SystemAudioPacketizer()
        let fecEnc = AudioFECEncoder()
        var media: [Data] = []
        var parities: [Data] = []
        let totalBlocks = 112
        for idx in 0..<totalBlocks {
            let pcm = stereoTone(frames: 240)
            let capUS = 500_000 + UInt64(idx) * 5_000
            pcm.withUnsafeBufferPointer { buf in
                encoder.pushInterleaved(buf, captureUS: capUS) { bytes, first in
                    if let d = packetizer.packet(bytes, codec: .opus5ms, first: first, enhanced: true, captureTimestampUS: capUS) {
                        media.append(d)
                    }
                    fecEnc.feedMedia(
                        sequence: packetizer.lastSequence, generation: packetizer.lastGeneration,
                        codec: AudioCodec.opus, frameDuration: .ms5, payload: bytes, profile: .burstDefault
                    ) { hdr, pBytes in
                        if let fd = hdr.encode(pBytes) { parities.append(fd) }
                    }
                }
            }
        }
        #expect(media.count == totalBlocks)
        #expect(parities.count == totalBlocks / 2)

        // Interleave packet arrivals and playout ticks in chronological order, dropping
        // media packet #1 (recovered by parity (1, 3) before its playout deadline).
        // Packet #0 arrives with a 15 ms initial transit (establishing ~18 ms buffer depth
        // above the 2 ms steady OWD, just as happens on a jittery/FEC link), while active
        // video presents at ~35 ms end-to-end latency to exercise AVSyncClock.
        let baseNow: UInt64 = 1_000_000
        let firstArrivalUS = baseNow + 15_000
        clock.store(firstArrivalUS, ordering: .sequentiallyConsistent)
        viewer.handleDatagram(media[0], nowUS: firstArrivalUS)

        for idx in 1..<totalBlocks {
            let arrivalUS = baseNow + UInt64(idx) * 5_000 + 2_000
            if idx % 4 == 0 {
                let videoCapUS = 500_000 + UInt64(idx) * 5_000
                avSync.recordVideoPresent(captureUS: videoCapUS, presentedUS: baseNow + UInt64(idx) * 5_000 + 35_000)
            }
            // Drain any playout blocks due before or at this arrival.
            while let due = player.nextDeadlineForTesting(), due <= arrivalUS {
                clock.store(due, ordering: .sequentiallyConsistent)
                player.driveForTesting()
                link.advance(toUS: due)
            }
            if idx != 1 {
                clock.store(arrivalUS, ordering: .sequentiallyConsistent)
                viewer.handleDatagram(media[idx], nowUS: arrivalUS)
            }
            if idx == 3 {
                // Deliver parity covering (1, 3) right after packet 3 arrives (8 ms before packet 1's deadline).
                clock.store(arrivalUS, ordering: .sequentiallyConsistent)
                viewer.handleDatagram(parities[1], nowUS: arrivalUS)
            }
        }

        // Drain the remaining queued blocks (stop once all `totalBlocks` have been read).
        for _ in 0..<totalBlocks {
            guard let due = player.nextDeadlineForTesting() else { break }
            if let t = player.telemetrySnapshot(), t.decodedBlocks >= UInt64(totalBlocks) { break }
            clock.store(due, ordering: .sequentiallyConsistent)
            player.driveForTesting()
            link.advance(toUS: due)
        }
        link.advance(toUS: baseNow + 2_000_000)

        let telemetry = try #require(player.telemetrySnapshot())
        #expect(telemetry.frameDuration == .ms5)
        #expect(telemetry.fecRecoveredBlocks == 1)
        #expect(telemetry.decodedBlocks == UInt64(totalBlocks))
        #expect(telemetry.concealedBlocks == 0)
        #expect(telemetry.avSyncExtraDelayUS > 0)
        // Feedback was emitted because audio was active (and reports pre-FEC loss > 0 so Host holds FEC!).
        #expect(!feedbacks.isEmpty)
        #expect(feedbacks.contains { $0.lossPermille > 0 && $0.unrecoveredPermille == 0 })
    }

    @Test func playerNegotiatesRedundancyAndRecoversTwoPacketBurstWithoutConcealment() throws {
        let clock = Atomic<UInt64>(1_000_000)
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b)
        let probe = Probe()

        var feedbacks: [AudioFeedback] = []
        link.a.onControl = { data in
            var d = ControlDeframer()
            d.append(Array(data))
            while let ev = d.next() {
                if case let .message(.audioFeedback(gen, loss, unrec, jitter, delay)) = ev {
                    feedbacks.append(AudioFeedback(
                        generation: gen, lossPermille: loss, unrecoveredPermille: unrec,
                        jitterUS: jitter, playoutDelayUS: delay
                    ))
                }
            }
        }

        let player = SystemAudioPlayer(
            channelLayout: .stereo,
            initialConfig: AudioConfig(bitrateBPS: 96_000, frameDuration: .ms5, fecMode: .automatic),
            adaptive: true,
            clock: { clock.load(ordering: .sequentiallyConsistent) },
            useTimer: false
        ) { _ in probe }
        player.attach(to: viewer)
        defer { viewer.stopAudio() }
        #expect(viewer.audioCapabilities & WireCaps.audioRedundancy != 0)

        let hello = ControlMessage.hello(
            ver: WireVersion.current, width: 128, height: 64, tileSize: 64,
            pixfmt: PixelFormat.bgra8sRGB,
            caps: WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        )
        viewer.handleControl(Data(hello.encoded()), nowUS: clock.load(ordering: .sequentiallyConsistent))
        #expect(viewer.commonAudioRedundancy)

        let encoder = try #require(SystemAudioEncoder(codec: .opus5ms))
        let redEnc = AudioREDEncoder()
        var packetizer = SystemAudioPacketizer()
        var packets: [Data] = []
        let totalBlocks = 112
        for idx in 0..<totalBlocks {
            let pcm = stereoTone(frames: 240)
            let capUS = 500_000 + UInt64(idx) * 5_000
            pcm.withUnsafeBufferPointer { buf in
                encoder.pushInterleaved(buf, captureUS: capUS) { bytes, first in
                    let id = packetizer.nextIdentity(codec: .opus5ms, first: first)
                    encoder.withLastEmittedPCM { lastPCM in
                        redEnc.feedMedia(
                            sequence: id.sequence, generation: id.generation, codec: .opus5ms,
                            primaryBitrateBPS: 96_000, primaryPayloadBytes: bytes.count,
                            pcm: lastPCM, profile: .redBurstDefault
                        ) { r0, r1, isFallback in
                            if let d = packetizer.packetWithRedundancy(
                                bytes, codec: .opus5ms, first: first, captureTimestampUS: capUS,
                                redFirst: r0, redSecond: r1, redStereoFallback: isFallback
                            ) {
                                packets.append(d)
                            }
                        }
                    }
                }
            }
        }
        #expect(packets.count == totalBlocks)

        let baseNow: UInt64 = 1_000_000
        clock.store(baseNow + 18_000, ordering: .sequentiallyConsistent)
        viewer.handleDatagram(packets[0], nowUS: baseNow + 18_000)
        for idx in 1..<totalBlocks {
            let arrivalUS = baseNow + UInt64(idx) * 5_000 + 2_000
            while let due = player.nextDeadlineForTesting(), due <= arrivalUS {
                clock.store(due, ordering: .sequentiallyConsistent)
                player.driveForTesting()
                link.advance(toUS: due)
            }
            if idx == 4 || idx == 5 { continue } // Drop 2-packet burst; recovered via RED in seq 6 & 7!
            clock.store(arrivalUS, ordering: .sequentiallyConsistent)
            viewer.handleDatagram(packets[idx], nowUS: arrivalUS)
        }
        for _ in 0..<totalBlocks {
            guard let due = player.nextDeadlineForTesting() else { break }
            if let t = player.telemetrySnapshot(), t.decodedBlocks >= UInt64(totalBlocks) { break }
            clock.store(due, ordering: .sequentiallyConsistent)
            player.driveForTesting()
            link.advance(toUS: due)
        }
        link.advance(toUS: baseNow + 2_000_000)

        let telemetry = try #require(player.telemetrySnapshot())
        #expect(telemetry.fecRecoveredBlocks == 2)
        #expect(telemetry.decodedBlocks == UInt64(totalBlocks))
        #expect(telemetry.concealedBlocks == 0)
        #expect(feedbacks.contains { $0.lossPermille > 0 && $0.unrecoveredPermille == 0 })
    }
}
