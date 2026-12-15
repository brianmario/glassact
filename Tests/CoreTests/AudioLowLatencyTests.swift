import Foundation
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing
@testable import GlassActCore

@Suite(.serialized) struct AudioLowLatencyTests {
    private func tone(channels: Int, frames: Int, frameOffset: Int = 0) -> [Float] {
        let freqs = [440.0, 660.0, 523.25, 65.0, 587.33, 698.46, 783.99, 880.0]
        var pcm = [Float](repeating: 0, count: frames * channels)
        for i in 0..<frames {
            let t = 2.0 * Double.pi * Double(frameOffset + i) / Double(SystemAudioCodec.sampleRate)
            let base = i * channels
            for c in 0..<channels {
                pcm[base + c] = 0.35 * Float(sin(freqs[c % freqs.count] * t))
            }
        }
        return pcm
    }

    @Test func fiveMsStereo51And71RoundTripCaptureTimestampsAndHangover() throws {
        for baseCodec in [SystemAudioCodec.opus, .opus51, .opus71] {
            let codec = baseCodec.withFrameDuration(.ms5)
            #expect(codec.frames == 240)
            #expect(codec.frameDuration == .ms5)
            #expect(codec.trailingPackets == 40)

            let encoder = try #require(SystemAudioEncoder(codec: codec))
            var packetizer = SystemAudioPacketizer()
            let receiver = SystemAudioReceiver(codecs: [baseCodec], adaptive: true)
            let allowed = codec.capability

            var packets: [Data] = []
            // 25 blocks (125 ms) of tone + 60 blocks (300 ms) of silence.
            for idx in 0..<85 {
                let pcm = idx < 25
                    ? tone(channels: codec.channels, frames: codec.frames, frameOffset: idx * codec.frames)
                    : [Float](repeating: 0, count: codec.samples)
                let captureUS = 10_000_000 + UInt64(idx) * 5_000
                pcm.withUnsafeBufferPointer { buf in
                    encoder.pushInterleaved(buf, captureUS: captureUS) { bytes, first in
                        if let d = packetizer.packet(
                            bytes, codec: codec, first: first,
                            enhanced: true, captureTimestampUS: encoder.lastEmittedCaptureUS
                        ) {
                            packets.append(d)
                        }
                    }
                }
            }
            // Exact 200 ms hangover = 40 trailing packets, then zero idle traffic (INV-10).
            #expect(packets.count == 25 + 40)

            var outPCM = [Float](repeating: 0, count: codec.samples)
            var decodedCount = 0
            for (idx, data) in packets.prefix(25).enumerated() {
                let parsed = try #require(data.withUnsafeBytes { AudioWirePacket.parse($0) })
                guard case let .extended(ext) = parsed else {
                    Issue.record("expected extended 0x42 datagram")
                    return
                }
                #expect(ext.frameDuration == .ms5)
                #expect(ext.captureTimestampUS == 10_000_000 + UInt64(idx) * 5_000)

                let arrivalUS = 500_000 + UInt64(idx) * 5_000
                // Drain any playout blocks whose deadline elapsed before this packet arrives.
                while let playout = receiver.playout, let due = playout.deadlineUS, due <= arrivalUS {
                    let b = try #require(outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) })
                    #expect(!b.concealed)
                    #expect(b.captureTimestampUS == 10_000_000 + UInt64(b.index) * 5_000)
                    #expect(outPCM.allSatisfy { $0.isFinite })
                    decodedCount += 1
                }
                #expect(receiver.insert(parsed, data: data, allowed: allowed, enhancedAllowed: true, nowUS: arrivalUS))
                if idx == 0 {
                    // Clean LAN 5 ms adaptive floor = 5_000 µs.
                    #expect(receiver.playout?.targetDelayUS == 5_000)
                    #expect(receiver.playout?.deadlineUS == arrivalUS + 5_000)
                }
            }

            while let playout = receiver.playout, let due = playout.deadlineUS, decodedCount < 25 {
                let b = try #require(outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) })
                #expect(!b.concealed)
                #expect(b.captureTimestampUS == 10_000_000 + UInt64(b.index) * 5_000)
                #expect(outPCM.allSatisfy { $0.isFinite })
                decodedCount += 1
            }
            #expect(decodedCount == 25)
        }
    }

    @Test func adaptiveFECControllerZeroCleanTaxFastAttackAndCleanDecay() {
        var ctrl = AdaptiveAudioFECController(mode: .automatic)
        ctrl.reset(frameDuration: .ms5)
        #expect(ctrl.profile == .off)
        #expect(ctrl.recommendedPacketLossPercent == 0)

        // Clean LAN feedback keeps FEC completely off (0 % overhead).
        for s in 0..<10 {
            let changed = ctrl.update(
                feedback: AudioFeedback(generation: 1, lossPermille: 0, unrecoveredPermille: 0, jitterUS: 500, playoutDelayUS: 5_000),
                frameDuration: .ms5,
                nowUS: UInt64(s) * 500_000
            )
            #expect(!changed)
            #expect(ctrl.profile == .off)
        }

        // Light loss (1%) snaps immediately to light XOR (K=4, S=1 at 5 ms).
        let changedToLight = ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 10, unrecoveredPermille: 10, jitterUS: 5_000, playoutDelayUS: 10_000),
            frameDuration: .ms5,
            nowUS: 6_000_000
        )
        #expect(changedToLight)
        #expect(ctrl.profile == .light(groupCount: 4, stride: 1))
        #expect(ctrl.recommendedPacketLossPercent >= 1)

        // Uniform 5% loss where light XOR already recovers almost everything (low residual unrec = 5‰)
        // holds `.light` instead of over-escalating to 50% `.burst`!
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 50, unrecoveredPermille: 5, jitterUS: 12_000, playoutDelayUS: 25_000),
            frameDuration: .ms5,
            nowUS: 6_500_000
        )
        #expect(ctrl.profile == .light(groupCount: 4, stride: 1))

        // Burst loss defeating light XOR (high residual unrec = 35‰ past settling grace) escalates to `.burst`.
        let changedToBurst = ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 50, unrecoveredPermille: 35, jitterUS: 12_000, playoutDelayUS: 25_000),
            frameDuration: .ms5,
            nowUS: 7_000_000
        )
        #expect(changedToBurst)
        #expect(ctrl.profile == .burst(groupCount: 2, stride: 2))

        // While network still drops 5% pre-FEC (even if FEC recovers all of it, unrecovered == 0),
        // controller holds burst FEC steady with zero flapping and never falsely escalates.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 50, unrecoveredPermille: 0, jitterUS: 12_000, playoutDelayUS: 25_000),
            frameDuration: .ms5,
            nowUS: 12_000_000
        )
        #expect(ctrl.profile == .burst(groupCount: 2, stride: 2))

        // Severe loss (15%) with high post-FEC residual (25‰) escalates to heavy delayed redundancy.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 150, unrecoveredPermille: 25, jitterUS: 20_000, playoutDelayUS: 35_000),
            frameDuration: .ms5,
            nowUS: 13_000_000
        )
        #expect(ctrl.profile == .heavy)

        // Sustained 0% pre-FEC loss steps down one tier every 5 s back to `.off`.
        // First settle smoothed loss below 5‰ with clean feedback, then verify 5 s step-downs.
        var cleanT: UInt64 = 14_000_000
        for _ in 0..<12 {
            ctrl.update(
                feedback: AudioFeedback(generation: 1, lossPermille: 0, unrecoveredPermille: 0, jitterUS: 500, playoutDelayUS: 15_000),
                frameDuration: .ms5,
                nowUS: cleanT
            )
            cleanT += 500_000
        }
        // After 5+ s clean, stepped down from `.heavy` (and continues stepping down every 5 s to `.off`).
        #expect(ctrl.profile != .heavy)
        for _ in 0..<30 {
            ctrl.update(
                feedback: AudioFeedback(generation: 1, lossPermille: 0, unrecoveredPermille: 0, jitterUS: 500, playoutDelayUS: 5_000),
                frameDuration: .ms5,
                nowUS: cleanT
            )
            cleanT += 500_000
        }
        #expect(ctrl.profile == .off)
        #expect(ctrl.recommendedPacketLossPercent == 0)

        // Explicit `.off` and `.on` modes override automatic policy.
        ctrl.setMode(.on, frameDuration: .ms10)
        #expect(ctrl.profile == .light(groupCount: 3, stride: 1))
        ctrl.setMode(.off, frameDuration: .ms10)
        #expect(ctrl.profile == .off)
    }

    @Test func adaptiveREDControllerTierTransitionsZeroCleanTaxAndBurstRecovery() throws {
        // 1) Controller ladder with `supportsRedundancy = true`.
        var ctrl = AdaptiveAudioFECController(mode: .automatic, supportsRedundancy: true)
        ctrl.reset(frameDuration: .ms5, supportsRedundancy: true)
        #expect(ctrl.profile == .off)

        // Clean LAN stays `.off`.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 0, unrecoveredPermille: 0, jitterUS: 400, playoutDelayUS: 5_000),
            frameDuration: .ms5, nowUS: 500_000
        )
        #expect(ctrl.profile == .off)

        // First loss fast-attacks `.off -> .redSingle(1)` (never jumps straight to double!).
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 150, unrecoveredPermille: 150, jitterUS: 8_000, playoutDelayUS: 20_000),
            frameDuration: .ms5, nowUS: 1_000_000
        )
        #expect(ctrl.profile == .redSingle(offset: 1))

        // Uniform 5% loss with 0 unrecovered holds `.redSingle(1)` cleanly.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 50, unrecoveredPermille: 0, jitterUS: 12_000, playoutDelayUS: 30_000),
            frameDuration: .ms5, nowUS: 1_500_000
        )
        #expect(ctrl.profile == .redSingle(offset: 1))

        // Burst concealments (`unrec = 25‰`) past 400 ms grace escalate `.redSingle(1) -> .redBurst(2)`.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 50, unrecoveredPermille: 25, jitterUS: 12_000, playoutDelayUS: 30_000),
            frameDuration: .ms5, nowUS: 2_000_000
        )
        #expect(ctrl.profile == .redBurst(offset: 2))

        // `unrec == 0` under burst loss NEVER escalates to `.redDouble`.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 130, unrecoveredPermille: 0, jitterUS: 15_000, playoutDelayUS: 38_000),
            frameDuration: .ms5, nowUS: 2_700_000
        )
        #expect(ctrl.profile == .redBurst(offset: 2))

        // Sustained severe loss with high residual (`loss=140, unrec=25`) escalates to `.redDouble(1, 3)`.
        ctrl.update(
            feedback: AudioFeedback(generation: 1, lossPermille: 140, unrecoveredPermille: 25, jitterUS: 20_000, playoutDelayUS: 40_000),
            frameDuration: .ms5, nowUS: 3_200_000
        )
        #expect(ctrl.profile == .redDouble(firstOffset: 1, secondOffset: 3))

        // 2) End-to-end 2-packet burst recovery with piggybacked RED across Stereo, 5.1, and 7.1 at 5 ms & 10 ms.
        for baseCodec in [SystemAudioCodec.opus, .opus51, .opus71] {
            for duration in [AudioFrameDuration.ms10, .ms5] {
                let codec = baseCodec.withFrameDuration(duration)
                let encoder = try #require(SystemAudioEncoder(codec: codec))
                let redEncoder = AudioREDEncoder()
                var packetizer = SystemAudioPacketizer()
                let receiver = SystemAudioReceiver(codecs: [baseCodec], adaptive: true)
                let frameUS = duration.durationUS
                let totalBlocks = 24
                var packets: [Data] = []
                for idx in 0..<totalBlocks {
                    let pcm = tone(channels: codec.channels, frames: codec.frames, frameOffset: idx * codec.frames)
                    let capUS = 2_000_000 + UInt64(idx) * frameUS
                    pcm.withUnsafeBufferPointer { buf in
                        encoder.pushInterleaved(buf, captureUS: capUS) { bytes, first in
                            let id = packetizer.nextIdentity(codec: codec, first: first)
                            encoder.withLastEmittedPCM { lastPCM in
                                redEncoder.feedMedia(
                                    sequence: id.sequence, generation: id.generation, codec: codec,
                                    primaryBitrateBPS: codec.defaultBitrate, primaryPayloadBytes: bytes.count,
                                    pcm: lastPCM, profile: .redBurstDefault
                                ) { r0, r1, isFallback in
                                    if let d = packetizer.packetWithRedundancy(
                                        bytes, codec: codec, first: first,
                                        captureTimestampUS: encoder.lastEmittedCaptureUS,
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

                // Drop a consecutive 2-packet burst (seq 8 & seq 9) — both recovered by RED in seq 10 & seq 11!
                // Also verify a peer without `redundancyAllowed` rejects RED packets cleanly.
                let firstRedPacket = try #require(packets.dropFirst(2).first)
                let firstRedParsed = try #require(firstRedPacket.withUnsafeBytes { AudioWirePacket.parse($0) })
                #expect(!receiver.insert(firstRedParsed, data: firstRedPacket, allowed: codec.capability,
                                         enhancedAllowed: true, redundancyAllowed: false, nowUS: 100_000))
                receiver.reset()

                var outPCM = [Float](repeating: 0, count: codec.samples)
                var decoded = 0
                var concealed = 0
                let baseArrival: UInt64 = 1_000_000
                // Anchor seq 0 with +20 ms initial transit so adaptive playout has burst lookahead headroom.
                let p0 = try #require(packets[0].withUnsafeBytes { AudioWirePacket.parse($0) })
                #expect(receiver.insert(p0, data: packets[0], allowed: codec.capability,
                                        enhancedAllowed: true, redundancyAllowed: true, nowUS: baseArrival + 20_000))
                for idx in 1..<totalBlocks {
                    let arrival = baseArrival + UInt64(idx) * frameUS + 2_000
                    while let playout = receiver.playout, let due = playout.deadlineUS, due <= arrival {
                        let b = try #require(outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) })
                        #expect(outPCM.allSatisfy { $0.isFinite })
                        if b.concealed { concealed += 1 } else {
                            decoded += 1
                            #expect(b.captureTimestampUS == 2_000_000 + UInt64(b.index) * frameUS)
                        }
                    }
                    if idx == 8 || idx == 9 { continue } // 2-packet consecutive burst dropped!
                    let parsed = try #require(packets[idx].withUnsafeBytes { AudioWirePacket.parse($0) })
                    _ = receiver.insert(parsed, data: packets[idx], allowed: codec.capability,
                                        enhancedAllowed: true, redundancyAllowed: true, nowUS: arrival)
                }
                while let playout = receiver.playout, let due = playout.deadlineUS, decoded + concealed < totalBlocks {
                    let b = try #require(outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) })
                    #expect(outPCM.allSatisfy { $0.isFinite })
                    if b.concealed { concealed += 1 } else {
                        decoded += 1
                        #expect(b.captureTimestampUS == 2_000_000 + UInt64(b.index) * frameUS)
                    }
                }
                #expect(decoded == totalBlocks, "expected full 2-burst RED recovery for \(codec.channels)ch \(duration)")
                #expect(concealed == 0, "expected 0 concealments for \(codec.channels)ch \(duration)")
                #expect(receiver.playout?.telemetry.fecRecoveredBlocks == 2)
            }
        }
    }

    @Test func stridedXORFECExactRecoveryForSingleBurstHeavyAndReorderedParity() throws {
        // Test variable-length payloads across K=4 S=1, K=2 S=2 (2-packet burst!), and delayed K=1 S=1.
        let payloads: [[UInt8]] = (0..<12).map { i in
            let len = 40 + (i * 23) % 90
            return (0..<len).map { j in UInt8((i * 37 + j * 13 + 7) & 0xFF) }
        }

        // 1) Burst-resilient K=2, S=2 recovers a consecutive 2-packet burst (seq 0 & seq 1 both dropped!).
        let enc = AudioFECEncoder()
        let dec = AudioFECRecoverer()
        var parityPackets: [(AudioFECDatagram, [UInt8])] = []
        for i in 0..<4 {
            payloads[i].withUnsafeBytes { raw in
                enc.feedMedia(
                    sequence: UInt32(i), generation: 1, codec: AudioCodec.opus,
                    frameDuration: .ms5, payload: raw, profile: .burstDefault
                ) { hdr, bytes in
                    parityPackets.append((hdr, Array(bytes)))
                }
            }
        }
        #expect(parityPackets.count == 2) // (0,2) and (1,3)

        var recovered: [UInt32: (UInt64, [UInt8])] = [:]
        // Deliver seq 2 and seq 3 ONLY (seq 0 and seq 1 lost as a 2-packet burst).
        for i in [2, 3] {
            let capUS = 5_000_000 + UInt64(i) * 5_000
            payloads[i].withUnsafeBytes { raw in
                dec.recordMedia(
                    sequence: UInt32(i), generation: 1, codec: AudioCodec.opus,
                    frameDuration: .ms5, captureTimestampUS: capUS, payload: raw
                ) { seq, ts, bytes in
                    recovered[seq] = (ts, Array(bytes))
                }
            }
        }
        for (hdr, bytes) in parityPackets {
            bytes.withUnsafeBytes { raw in
                dec.insertParity(header: hdr, parityPayload: raw) { seq, ts, rec in
                    recovered[seq] = (ts, Array(rec))
                }
            }
        }
        #expect(recovered[0]?.1 == payloads[0])
        #expect(recovered[0]?.0 == 5_000_000)
        #expect(recovered[1]?.1 == payloads[1])
        #expect(recovered[1]?.0 == 5_005_000)

        // 2) Reordered parity arriving BEFORE the final media packet of K=4 S=1 still recovers!
        enc.reset()
        dec.reset()
        parityPackets.removeAll()
        for i in 0..<4 {
            payloads[i].withUnsafeBytes { raw in
                enc.feedMedia(
                    sequence: UInt32(i), generation: 2, codec: AudioCodec.opus51,
                    frameDuration: .ms5, payload: raw, profile: .light(groupCount: 4, stride: 1)
                ) { hdr, bytes in
                    parityPackets.append((hdr, Array(bytes)))
                }
            }
        }
        #expect(parityPackets.count == 1)
        recovered.removeAll()
        // Deliver 0, 2, then parity early, then 3 -> recovers missing seq 1!
        for i in [0, 2] {
            payloads[i].withUnsafeBytes { raw in
                dec.recordMedia(
                    sequence: UInt32(i), generation: 2, codec: AudioCodec.opus51,
                    frameDuration: .ms5, captureTimestampUS: 1_000_000 + UInt64(i) * 5_000, payload: raw
                ) { seq, ts, rec in recovered[seq] = (ts, Array(rec)) }
            }
        }
        parityPackets[0].1.withUnsafeBytes { raw in
            dec.insertParity(header: parityPackets[0].0, parityPayload: raw) { seq, ts, rec in
                recovered[seq] = (ts, Array(rec))
            }
        }
        #expect(recovered.isEmpty)
        payloads[3].withUnsafeBytes { raw in
            dec.recordMedia(
                sequence: 3, generation: 2, codec: AudioCodec.opus51,
                frameDuration: .ms5, captureTimestampUS: 1_015_000, payload: raw
            ) { seq, ts, rec in recovered[seq] = (ts, Array(rec)) }
        }
        #expect(recovered[1]?.1 == payloads[1])
        #expect(recovered[1]?.0 == 1_005_000)

        // 3) Heavy delayed K=1, S=1 recovers missing packet when next packet's delayed copy arrives.
        enc.reset()
        dec.reset()
        parityPackets.removeAll()
        for i in 0..<3 {
            payloads[i].withUnsafeBytes { raw in
                enc.feedMedia(
                    sequence: UInt32(i), generation: 3, codec: AudioCodec.opus71,
                    frameDuration: .ms10, payload: raw, profile: .heavy
                ) { hdr, bytes in
                    parityPackets.append((hdr, Array(bytes)))
                }
            }
        }
        #expect(parityPackets.count == 2) // delayed copies of seq 0 (sent at 1) and seq 1 (sent at 2)
        recovered.removeAll()
        // Only seq 0 and seq 2 arrive; seq 1 is lost, recovered from parityPackets[1].
        for i in [0, 2] {
            payloads[i].withUnsafeBytes { raw in
                dec.recordMedia(
                    sequence: UInt32(i), generation: 3, codec: AudioCodec.opus71,
                    frameDuration: .ms10, captureTimestampUS: 2_000_000 + UInt64(i) * 10_000, payload: raw
                ) { seq, ts, rec in recovered[seq] = (ts, Array(rec)) }
            }
        }
        parityPackets[1].1.withUnsafeBytes { raw in
            dec.insertParity(header: parityPackets[1].0, parityPayload: raw) { seq, ts, rec in
                recovered[seq] = (ts, Array(rec))
            }
        }
        #expect(recovered[1]?.1 == payloads[1])
        #expect(recovered[1]?.0 == 2_010_000)
    }

    @Test func INV_6_hostileFECAndExtendedPacketsNeverCrashOrCorrupt() throws {
        var rng = SplitMix64(seed: 0xFEC6_BAD0)
        let recoverer = AudioFECRecoverer()
        let receiver = SystemAudioReceiver(codecs: SystemAudioCodec.supported, adaptive: true)
        var scratch = [UInt8](repeating: 0, count: 1200)
        for _ in 0..<2_000 {
            let len = Int(rng.next() % 1201)
            for i in 0..<len { scratch[i] = UInt8(rng.next() & 0xFF) }
            // Bias some packets toward valid markers 0x42 / 0x43 (including RED flags) with zero bytes 7..8.
            if len >= 24 && rng.next() % 3 == 0 {
                scratch[0] = rng.next() % 2 == 0 ? 0x42 : 0x43
                scratch[7] = 0
                scratch[8] = 0
                scratch[9] = UInt8(1 + (rng.next() % 3))
                if scratch[0] == 0x42 && rng.next() % 2 == 0 {
                    scratch[10] = AudioDatagramFlags.hasRedundancy | (rng.next() % 2 == 0 ? AudioDatagramFlags.redStereoFallback : 0)
                    scratch[11] = UInt8(1 + (rng.next() % 2))
                }
            }
            let data = Data(scratch.prefix(len))
            if let parsed = data.withUnsafeBytes({ AudioWirePacket.parse($0) }) {
                _ = receiver.insert(
                    parsed, data: data, allowed: WireCaps.audioCodecs,
                    enhancedAllowed: true, redundancyAllowed: true, nowUS: 100_000
                )
                if case let .fec(hdr) = parsed {
                    data.withUnsafeBytes { raw in
                        let body = UnsafeRawBufferPointer(rebasing: raw[AudioFECDatagram.headerSize...])
                        recoverer.insertParity(header: hdr, parityPayload: body) { _, _, _ in }
                    }
                }
            }
        }
        // Receiver must remain usable for clean audio on the next valid generation after hostile fuzz
        // (`receiver.reset()` intentionally preserves the generation fence across pauses/resets).
        let enc = try #require(SystemAudioEncoder(codec: .opus5ms))
        let input = tone(channels: 2, frames: 240)
        let nextGen = (receiver.generation ?? 0) &+ 1
        var validPacket: Data?
        input.withUnsafeBufferPointer { buf in
            enc.pushInterleaved(buf, captureUS: 500_000) { bytes, _ in
                validPacket = AudioExtendedDatagram(
                    sequence: 0, generation: nextGen, codec: AudioCodec.opus,
                    frameDuration: .ms5, captureTimestampUS: 500_000
                ).encode(bytes)
            }
        }
        let pkt = try #require(validPacket)
        let parsed = try #require(pkt.withUnsafeBytes { AudioWirePacket.parse($0) })
        receiver.reset()
        #expect(receiver.insert(parsed, data: pkt, allowed: WireCaps.audioOpus, enhancedAllowed: true, redundancyAllowed: true, nowUS: 600_000))
    }

    @Test func INV_7_zeroSteadyStateAllocationsOnAdaptivePlayoutAndFEC() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(ScrollAllocationTests.boundaryAllocations())

        let codec = SystemAudioCodec.opus5ms
        let enc = try #require(SystemAudioEncoder(codec: codec))
        let fecEnc = AudioFECEncoder()
        let fecDec = AudioFECRecoverer()
        let playout = try #require(SystemAudioPlayout(codec: codec, adaptive: true))

        // Pre-encode 40 blocks so we measure strictly FEC + adaptive playout steady state.
        var encodedPackets: [[UInt8]] = []
        for i in 0..<40 {
            let pcm = tone(channels: 2, frames: 240, frameOffset: i * 240)
            pcm.withUnsafeBufferPointer { buf in
                enc.pushInterleaved(buf, captureUS: UInt64(i) * 5_000) { bytes, _ in
                    encodedPackets.append(Array(bytes))
                }
            }
        }
        var outPCM = [Float](repeating: 0, count: codec.samples)

        // Warm up once.
        for i in 0..<4 {
            encodedPackets[i].withUnsafeBytes { raw in
                fecEnc.feedMedia(sequence: UInt32(i), generation: 1, codec: codec.id, frameDuration: .ms5,
                                 payload: raw, profile: .burstDefault) { hdr, parity in
                    fecDec.insertParity(header: hdr, parityPayload: parity) { _, _, _ in }
                }
                fecDec.recordMedia(sequence: UInt32(i), generation: 1, codec: codec.id, frameDuration: .ms5,
                                   captureTimestampUS: 100_000 + UInt64(i) * 5_000, payload: raw) { _, _, _ in }
                _ = playout.insert(raw, index: UInt32(i), nowUS: 100_000 + UInt64(i) * 5_000,
                                   captureTimestampUS: 100_000 + UInt64(i) * 5_000)
            }
            if let due = playout.deadlineUS {
                _ = outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) }
            }
        }

        let allocs = outPCM.withUnsafeMutableBufferPointer { pcmBuf in
            MallocCounter.count {
                for i in 4..<40 {
                    let t = 100_000 + UInt64(i) * 5_000
                    encodedPackets[i].withUnsafeBytes { raw in
                        fecEnc.feedMedia(sequence: UInt32(i), generation: 1, codec: codec.id, frameDuration: .ms5,
                                         payload: raw, profile: .burstDefault) { hdr, parity in
                            fecDec.insertParity(header: hdr, parityPayload: parity) { _, _, _ in }
                        }
                        fecDec.recordMedia(sequence: UInt32(i), generation: 1, codec: codec.id, frameDuration: .ms5,
                                           captureTimestampUS: t, payload: raw) { _, _, _ in }
                        _ = playout.insert(raw, index: UInt32(i), nowUS: t, captureTimestampUS: t)
                    }
                    if let due = playout.deadlineUS, due <= t + 20_000 {
                        _ = playout.read(nowUS: due, into: pcmBuf)
                    }
                }
            }
        }
        #if !DEBUG
        if boundary > 0 {
            #expect(allocs == 0, "expected 0 steady-state allocations on FEC + adaptive playout, got \(allocs)")
        }
        #else
        _ = (allocs, boundary)
        #endif

        // Also verify 0 steady-state heap allocations on the piggybacked RED hot path
        // (both Stereo 5 ms and 5.1 Surround 5 ms, including actual RED recovery on lost frames).
        for redCodec in [SystemAudioCodec.opus5ms, .opus51_5ms] {
            let redEnc = AudioREDEncoder()
            let redPlayout = try #require(SystemAudioPlayout(codec: redCodec, adaptive: true))
            let primEnc = try #require(SystemAudioEncoder(codec: redCodec))
            var primPackets: [[UInt8]] = []
            var pcms: [[Float]] = []
            for i in 0..<40 {
                let pcm = tone(channels: redCodec.channels, frames: redCodec.frames, frameOffset: i * redCodec.frames)
                pcms.append(pcm)
                pcm.withUnsafeBufferPointer { buf in
                    primEnc.pushInterleaved(buf, captureUS: UInt64(i) * 5_000) { bytes, _ in
                        primPackets.append(Array(bytes))
                    }
                }
            }
            var redOutPCM = [Float](repeating: 0, count: redCodec.samples)
            // Warm up 4 blocks.
            for i in 0..<4 {
                let t = 100_000 + UInt64(i) * 5_000
                pcms[i].withUnsafeBufferPointer { pcmBuf in
                    primPackets[i].withUnsafeBytes { raw in
                        redEnc.feedMedia(
                            sequence: UInt32(i), generation: 1, codec: redCodec,
                            primaryBitrateBPS: redCodec.defaultBitrate, primaryPayloadBytes: raw.count,
                            pcm: pcmBuf, profile: .redBurstDefault
                        ) { r0, _, isFallback in
                            _ = redPlayout.insert(raw, index: UInt32(i), nowUS: t, captureTimestampUS: t)
                            if let r0, i >= Int(r0.offset) {
                                _ = redPlayout.insertRED(
                                    r0.payload, index: UInt32(i) &- UInt32(r0.offset),
                                    nowUS: t, captureTimestampUS: t - UInt64(r0.offset) * 5_000,
                                    stereoFallback: isFallback
                                )
                            }
                        }
                    }
                }
                if let due = redPlayout.deadlineUS, due <= t {
                    _ = redOutPCM.withUnsafeMutableBufferPointer { redPlayout.read(nowUS: due, into: $0) }
                }
            }

            let redAllocs = redOutPCM.withUnsafeMutableBufferPointer { pcmOut in
                MallocCounter.count {
                    for i in 4..<40 {
                        let t = 100_000 + UInt64(i) * 5_000
                        pcms[i].withUnsafeBufferPointer { pcmBuf in
                            primPackets[i].withUnsafeBytes { raw in
                                redEnc.feedMedia(
                                    sequence: UInt32(i), generation: 1, codec: redCodec,
                                    primaryBitrateBPS: redCodec.defaultBitrate, primaryPayloadBytes: raw.count,
                                    pcm: pcmBuf, profile: .redBurstDefault
                                ) { r0, _, isFallback in
                                    // Drop every 10th primary packet so RED recovery + surround blend run inside MallocCounter!
                                    if i % 10 != 0 {
                                        _ = redPlayout.insert(raw, index: UInt32(i), nowUS: t, captureTimestampUS: t)
                                    }
                                    if let r0, i >= Int(r0.offset) {
                                        _ = redPlayout.insertRED(
                                            r0.payload, index: UInt32(i) &- UInt32(r0.offset),
                                            nowUS: t, captureTimestampUS: t - UInt64(r0.offset) * 5_000,
                                            stereoFallback: isFallback
                                        )
                                    }
                                }
                            }
                        }
                        if let due = redPlayout.deadlineUS, due <= t + 20_000 {
                            _ = redPlayout.read(nowUS: due, into: pcmOut)
                        }
                    }
                }
            }
            #if !DEBUG
            if boundary > 0 {
                #expect(redAllocs == 0, "expected 0 steady-state allocations on RED \(redCodec.channels)ch path, got \(redAllocs)")
            }
            #else
            _ = redAllocs
            #endif
        }
    }

    @Test func adaptivePlayoutExpandsOnJitterContractsOnQuietAndNudgesExactFrames() throws {
        let codec = SystemAudioCodec.opus
        let enc = try #require(SystemAudioEncoder(codec: codec))
        let loud = tone(channels: 2, frames: 480)
        var loudPkt: [UInt8] = []
        loud.withUnsafeBufferPointer { buf in
            enc.pushInterleaved(buf) { bytes, _ in loudPkt = Array(bytes) }
        }
        // Quiet packet (below -40 dBFS) for instant click-free contraction.
        let quietEnc = try #require(SystemAudioEncoder(codec: codec))
        let quietPCM = [Float](repeating: 0.001, count: codec.samples)
        var quietPkt: [UInt8] = []
        quietPCM.withUnsafeBufferPointer { buf in
            quietEnc.pushInterleaved(buf) { bytes, _ in quietPkt = Array(bytes) }
        }

        let playout = try #require(SystemAudioPlayout(codec: codec, adaptive: true))
        #expect(playout.targetDelayUS == 8_000)

        var outPCM = [Float](repeating: 0, count: codec.samples)
        // Anchor packet 0 at t = 0 -> due = 8_000.
        #expect(loudPkt.withUnsafeBytes { playout.insert($0, index: 0, nowUS: 0) })
        #expect(playout.deadlineUS == 8_000)
        #expect(outPCM.withUnsafeMutableBufferPointer { playout.read(nowUS: 8_000, into: $0) }?.index == 0)

        // Inject a 25 ms jitter spike on packet 1 (arrives at t = 35_000 instead of 10_000) -> target expands!
        #expect(loudPkt.withUnsafeBytes { playout.insert($0, index: 1, nowUS: 35_000) })
        #expect(playout.targetDelayUS > 20_000)

        // Verify exact frame-nudge arithmetic keeps 48 kHz remainder lossless across +48 / -48 frames (1 ms).
        let playout2 = try #require(SystemAudioPlayout(codec: codec, adaptive: true))
        #expect(loudPkt.withUnsafeBytes { playout2.insert($0, index: 0, nowUS: 100_000) })
        let baseDue = try #require(playout2.deadlineUS)
        for _ in 0..<48 { playout2.nudgeDeadline(byFrames: 1) }
        #expect(playout2.deadlineUS == baseDue + 1_000)
        for _ in 0..<48 { playout2.nudgeDeadline(byFrames: -1) }
        #expect(playout2.deadlineUS == baseDue)

        // Verify quiet-frame instant contraction when excess slack > 1 packet.
        let playout3 = try #require(SystemAudioPlayout(codec: codec, adaptive: true))
        #expect(quietPkt.withUnsafeBytes { playout3.insert($0, index: 0, nowUS: 0) })
        #expect(outPCM.withUnsafeMutableBufferPointer { playout3.read(nowUS: 8_000, into: $0) }?.index == 0)
        // Push deadline artificially forward by +25 ms (simulating post-spike excess buffer), then queue 2 quiet packets.
        playout3.nudgeDeadline(byFrames: 1_200) // +25 ms
        #expect(quietPkt.withUnsafeBytes { playout3.insert($0, index: 1, nowUS: 10_000) })
        #expect(quietPkt.withUnsafeBytes { playout3.insert($0, index: 2, nowUS: 20_000) })
        let due3 = try #require(playout3.deadlineUS)
        let block = outPCM.withUnsafeMutableBufferPointer { playout3.read(nowUS: due3, into: $0) }
        // Packet 1 was quiet with excess slack -> skipped cleanly so packet 2 plays at `due3`!
        #expect(block?.index == 2)
        #expect(playout3.telemetry.quietSkips == 1)
    }

    @Test func avSyncClockCancelsArbitraryClockOffsetAndAlignsOnlyDuringActiveVideo() {
        let clock = AVSyncClock()
        // Simulate Viewer clock 1 day ahead of Host clock (86_400_000_000 µs offset!).
        let clockOffset: UInt64 = 86_400_000_000

        // Static desktop (no video frames yet): zero extra delay.
        let idle = clock.recordAudioPlayout(
            captureUS: 1_000_000,
            playoutUS: clockOffset + 1_012_000, // 12 ms audio latency
            nowUS: clockOffset + 1_010_000
        )
        #expect(!idle.videoActive)
        #expect(idle.recommendedExtraAudioDelayUS == 0)

        // Video region frames presenting with 32 ms end-to-end latency while audio plays at 12 ms
        // (audio 20 ms ahead of video).
        for step in 0..<20 {
            let hostT = 2_000_000 + UInt64(step) * 16_667
            clock.recordVideoPresent(captureUS: hostT, presentedUS: clockOffset + hostT + 32_000)
            let snap = clock.recordAudioPlayout(
                captureUS: hostT,
                playoutUS: clockOffset + hostT + 12_000,
                nowUS: clockOffset + hostT + 12_000
            )
            #expect(snap.videoActive)
            if step == 19 {
                // Clock offset canceled completely: skew ≈ -20_000 µs -> recommends ~16_000 µs extra delay.
                #expect(abs(snap.skewUS - (-20_000)) < 1_000)
                #expect(snap.recommendedExtraAudioDelayUS >= 14_000 && snap.recommendedExtraAudioDelayUS <= 18_000)
            }
        }

        // If audio is behind video (e.g., 40 ms audio vs 20 ms video), never add extra delay.
        clock.reset()
        clock.recordVideoPresent(captureUS: 5_000_000, presentedUS: clockOffset + 5_020_000)
        let behind = clock.recordAudioPlayout(
            captureUS: 5_000_000,
            playoutUS: clockOffset + 5_040_000,
            nowUS: clockOffset + 5_040_000
        )
        #expect(behind.videoActive)
        #expect(behind.skewUS == 20_000)
        #expect(behind.recommendedExtraAudioDelayUS == 0)

        // After 500 ms with no video frames, static desktop returns immediately to 0 extra delay.
        let expired = clock.snapshot(nowUS: clockOffset + 5_600_000)
        #expect(!expired.videoActive)
        #expect(expired.recommendedExtraAudioDelayUS == 0)
    }

    @Test func clockOffsetEstimatorTracksMultiHourDriftWhileFilteringRTTSpikes() {
        var est = ClockOffsetEstimator(bucketDurationUS: 30_000_000)
        let baseOffset: Int64 = 500_000_000
        // First 30 s: true offset = baseOffset, occasional 50 ms RTT spike ignored.
        #expect(est.recordSample(viewerUS: 1_000_000 + UInt64(baseOffset) + 1_000, hostUS: 1_000_000) == baseOffset + 1_000)
        #expect(est.recordSample(viewerUS: 5_000_000 + UInt64(baseOffset) + 50_000, hostUS: 5_000_000) == baseOffset + 1_000)

        // 70 s later, clocks drifted by +25 ms: old monotonic min would stay stuck forever;
        // sliding 30 s buckets track the new offset cleanly!
        let driftedOffset = baseOffset + 25_000
        let sample = est.recordSample(viewerUS: 75_000_000 + UInt64(driftedOffset) + 1_000, hostUS: 75_000_000)
        #expect(sample == driftedOffset + 1_000)
    }

    @Test func enhancedAudioNegotiationConfigRebuildCarryoverAndLegacyFallback() throws {
        // 1) Both peers support audioEnhanced: Viewer sends AUDIO_CONFIG (resolved for negotiated Stereo
        //    even if Viewer preferred 7.1 + Studio!) and Host preserves it across `continueSession`.
        let link = InProcLink()
        let host = HostEngine(width: 128, height: 64, transport: link.a)
        host.extraHelloCaps = WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        let viewer = ViewerEngine(transport: link.b)
        viewer.audioCapabilities = WireCaps.systemAudio | AudioChannelLayout.surround71.allowedCapabilities
            | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        viewer.initialAudioConfig = AudioConfig(bitrateBPS: 0, frameDuration: .ms5, fecMode: .automatic)
        viewer.initialAudioBitratePreset = .studio

        var receivedConfigs: [AudioConfig] = []
        var receivedFeedback: [AudioFeedback] = []
        host.onAudioConfig = { receivedConfigs.append($0) }
        host.onAudioFeedback = { receivedFeedback.append($0) }

        link.a.onControl = { host.handleControl($0, nowUS: 100) }
        link.b.onControl = { viewer.handleControl($0, nowUS: 100) }
        host.start(nowUS: 100)
        link.advance(toUS: 1_000)

        #expect(host.negotiatedAudioEnhanced)
        #expect(host.negotiatedAudioRedundancy)
        #expect(viewer.commonAudioEnhanced)
        #expect(viewer.commonAudioRedundancy)
        #expect(receivedConfigs.count == 1)
        // Host only offered Stereo, so `.studio` resolved to Stereo Studio (256 kbps), NOT 7.1 Studio (640 kbps)!
        let cfg = try #require(receivedConfigs.first)
        #expect(cfg.bitrateBPS == AudioBitratePreset.studio.bitrateBPS(for: .stereo))
        #expect(cfg.frameDuration == .ms5)
        #expect(cfg.fecMode == .automatic)

        // AUDIO_FEEDBACK flows Viewer -> Host.
        let fb = AudioFeedback(generation: 2, lossPermille: 40, unrecoveredPermille: 0, jitterUS: 8_000, playoutDelayUS: 18_000)
        viewer.sendAudioFeedback(fb)
        link.advance(toUS: 2_000)
        #expect(receivedFeedback == [fb])

        // In-session geometry rebuild (`continueSession`) preserves `clientAudioConfig`.
        let rebuilt = HostEngine(width: 256, height: 128, transport: link.a)
        rebuilt.continueSession(from: host)
        #expect(rebuilt.clientAudioConfig == cfg)

        // 2) Legacy Host (no audioEnhanced bit): Viewer NEVER sends AUDIO_CONFIG or AUDIO_FEEDBACK.
        let legacyLink = InProcLink()
        let legacyHost = HostEngine(width: 128, height: 64, transport: legacyLink.a)
        legacyHost.extraHelloCaps = WireCaps.systemAudio | WireCaps.audioOpus
        let newViewer = ViewerEngine(transport: legacyLink.b)
        newViewer.audioCapabilities = WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced
        newViewer.initialAudioConfig = AudioConfig(bitrateBPS: 160_000, frameDuration: .ms5, fecMode: .automatic)

        var legacySawConfig = false
        var legacySawFeedback = false
        legacyHost.onAudioConfig = { _ in legacySawConfig = true }
        legacyHost.onAudioFeedback = { _ in legacySawFeedback = true }
        legacyLink.a.onControl = { legacyHost.handleControl($0, nowUS: 100) }
        legacyLink.b.onControl = { newViewer.handleControl($0, nowUS: 100) }
        legacyHost.start(nowUS: 100)
        legacyLink.advance(toUS: 1_000)
        newViewer.sendAudioFeedback(fb)
        legacyLink.advance(toUS: 2_000)

        #expect(!legacyHost.negotiatedAudioEnhanced)
        #expect(!legacyHost.negotiatedAudioRedundancy)
        #expect(!newViewer.commonAudioEnhanced)
        #expect(!newViewer.commonAudioRedundancy)
        #expect(!legacySawConfig)
        #expect(!legacySawFeedback)

        // 3) Released audioEnhanced-only Viewer (no audioRedundancy bit): negotiates audioEnhanced
        //    but keeps `negotiatedAudioRedundancy == false` so Host uses zero-wire-change XOR.
        let xorLink = InProcLink()
        let xorHost = HostEngine(width: 128, height: 64, transport: xorLink.a)
        xorHost.extraHelloCaps = WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        let xorViewer = ViewerEngine(transport: xorLink.b)
        xorViewer.audioCapabilities = WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced
        xorLink.a.onControl = { xorHost.handleControl($0, nowUS: 100) }
        xorLink.b.onControl = { xorViewer.handleControl($0, nowUS: 100) }
        xorHost.start(nowUS: 100)
        xorLink.advance(toUS: 1_000)
        #expect(xorHost.negotiatedAudioEnhanced)
        #expect(!xorHost.negotiatedAudioRedundancy)
        #expect(xorViewer.commonAudioEnhanced)
        #expect(!xorViewer.commonAudioRedundancy)
    }
}
