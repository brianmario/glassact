// A deterministic Opus trace. No screen capture, microphone, output device
// or recording file is needed. Only the network and the clock are synthetic.
import Foundation
import GlassActCore
import GlassActWire

let audioCommand = Command(
    name: "audio",
    summary: "Replay a stereo, 5.1, or 7.1 tone through Opus (5/10 ms), adaptive jitter buffer, and adaptive FEC",
    flags: [
        .int("seed", "<n>", 0...Int.max, "network fault seed (default 255)"),
        .int("channels", "<2|6|8>", 2...8, "channel count: 2 (stereo), 6 (5.1), or 8 (7.1) (default 2)"),
        .int("frame-ms", "<5|10>", 5...10, "Opus packet duration in ms: 5 or 10 (default 10)"),
        .int("bitrate", "<kbps>", 0...1_000, "optional target bitrate in kbps (0 = codec default)"),
    ],
    notes: """
      stereo-10s / surround51-10s / surround71-10s plays distinct per-channel
      tones for 10 s, then a second of silence. Compares fixed (0 / 20 ms),
      adaptive playout (no FEC), and closed-loop adaptive playout + adaptive
      XOR FEC across clean LAN (0% FEC tax), 5% random loss + 2–28 ms jitter,
      and 2-packet correlated burst loss, printing wall-clock encode/decode µs.
    """,
    run: {
        try runAudio(
            seed: UInt64($0.int("seed", 255)),
            channels: $0.int("channels", 2),
            frameMS: $0.int("frame-ms", 10),
            bitrateKBPS: $0.int("bitrate", 0)
        )
    }
)

private struct Arrival {
    let time: UInt64
    let data: Data
    let isFEC: Bool
    let mediaIndex: Int?
}

private enum FaultProfile: String, CaseIterable {
    case clean
    case uniform
    case burst
}

private func runAudio(seed: UInt64, channels: Int, frameMS: Int, bitrateKBPS: Int) throws {
    guard frameMS == 5 || frameMS == 10 else {
        throw BenchError("unsupported --frame-ms \(frameMS); expected 5 or 10")
    }
    let duration: AudioFrameDuration = frameMS == 5 ? .ms5 : .ms10
    let (baseLabel, baseCodec, freqs): (String, SystemAudioCodec, [Double]) = switch channels {
    case 2:
        ("stereo-10s", .opus, [440, 660])
    case 6:
        // Core Audio MPEG_5_1_A order: L, R, C, LFE, Ls, Rs
        ("surround51-10s", .opus51, [440, 660, 523.25, 65, 783.99, 880])
    case 8:
        // Core Audio MPEG_7_1_C order: L, R, C, LFE, Ls, Rs, Rls, Rrs
        ("surround71-10s", .opus71, [440, 660, 523.25, 65, 587.33, 698.46, 783.99, 880])
    default:
        throw BenchError("unsupported --channels \(channels); expected 2, 6, or 8")
    }
    let codec = baseCodec.withFrameDuration(duration)
    let label = "\(baseLabel)-\(frameMS)ms"
    guard let encoder = SystemAudioEncoder(codec: codec) else { throw BenchError("Opus encoder unavailable") }
    let effectiveBitrateBPS: UInt32
    if bitrateKBPS > 0 {
        let clamped = AudioBitratePreset.clampBitrate(UInt32(bitrateKBPS) * 1_000, channels: channels)
        encoder.setBitrate(clamped)
        effectiveBitrateBPS = clamped
    } else {
        effectiveBitrateBPS = codec.defaultBitrate
    }

    let blocks = 10_000 / frameMS // 10 s of tone (1,000 at 10 ms; 2,000 at 5 ms)
    let silenceBlocks = 1_000 / frameMS // 1 s of silence
    var pcm = [Float](repeating: 0, count: codec.samples)
    var sender = SystemAudioPacketizer()
    var mediaPackets: [Data] = []
    var rawPayloads: [[UInt8]] = []
    var rawPCMs: [[Float]] = []
    let clock = ContinuousClock()
    var encodeNS: Double = 0

    for index in 0..<(blocks + silenceBlocks) {
        if index < blocks {
            for i in 0..<codec.frames {
                let angle = 2 * Double.pi * Double(index * codec.frames + i) / Double(SystemAudioCodec.sampleRate)
                let base = i * channels
                for c in 0..<channels {
                    let amp: Float = c == 0 ? 0.5 : (c == 3 && channels >= 6 ? 0.45 : 0.25)
                    pcm[base + c] = amp * Float(sin(freqs[c] * angle))
                }
            }
        } else {
            for i in pcm.indices { pcm[i] = 0 }
        }
        let captureUS = 1_000_000 + UInt64(index) * duration.durationUS
        let t0 = clock.now
        pcm.withUnsafeBufferPointer { input in
            encoder.pushInterleaved(input, captureUS: captureUS) { bytes, first in
                let data = sender.packet(
                    bytes, codec: codec, first: first,
                    enhanced: true, captureTimestampUS: encoder.lastEmittedCaptureUS
                )
                if let data {
                    mediaPackets.append(data)
                    rawPayloads.append(Array(bytes))
                    if index < blocks {
                        rawPCMs.append(Array(input))
                    }
                }
            }
        }
        if index < blocks {
            let elapsed = clock.now - t0
            encodeNS += Double(elapsed.components.seconds) * 1e9 + Double(elapsed.components.attoseconds) * 1e-9
            if mediaPackets.count != index + 1 { throw BenchError("missing tone at block \(index)") }
        }
    }
    guard mediaPackets.count == blocks + codec.trailingPackets else {
        throw BenchError("expected \(codec.trailingPackets) trailing Opus hangover packets, got \(mediaPackets.count - blocks)")
    }
    let bytes = mediaPackets.prefix(blocks).reduce(0) { $0 + $1.count }
    let overhead = blocks * AudioExtendedDatagram.headerSize
    let tailBytes = mediaPackets.dropFirst(blocks).reduce(0) { $0 + $1.count - AudioExtendedDatagram.headerSize }
    let encUS = encodeNS / 1_000.0 / Double(blocks)
    print("\(label) seed=\(seed) toneBytes=\(bytes - overhead) framedBytes=\(bytes) headerBytes=\(overhead) " +
          "tailPackets=\(codec.trailingPackets) tailBytes=\(tailBytes) idlePackets=0 " +
          "encUS=\(String(format: "%.1f", encUS))")

    let frameUS = duration.durationUS
    let tonePayloadBytes = bytes

    for profile in FaultProfile.allCases {
        // Generate deterministic per-media-packet drop + one-way delay schedule.
        var rng = BenchRNG(seed: seed &+ UInt64(profile == .clean ? 0 : (profile == .uniform ? 1 : 2)) * 9_973)
        var dropped = [Bool](repeating: false, count: blocks)
        var owdUS = [UInt64](repeating: 1_000, count: blocks)
        switch profile {
        case .clean:
            // Realistic gigabit LAN: 1.0–2.5 ms OWD, 0% loss.
            for i in 0..<blocks {
                owdUS[i] = i == 0 ? 1_000 : UInt64(1_000 + rng.int(0..<1_500))
            }
        case .uniform:
            // Same fault distribution as v1 audio bench: 5% random drop, 2–28 ms OWD.
            for i in 0..<blocks {
                if i == 0 {
                    owdUS[i] = 10_000
                } else {
                    dropped[i] = rng.int(0..<100) < 5
                    owdUS[i] = UInt64(rng.int(2..<29)) * 1_000
                }
            }
        case .burst:
            // Correlated 2-packet Wi-Fi bursts (~5% total loss) + 2–28 ms OWD.
            var i = 0
            while i < blocks {
                if i == 0 {
                    owdUS[i] = 10_000
                    i += 1
                    continue
                }
                owdUS[i] = UInt64(rng.int(2..<29)) * 1_000
                if rng.int(0..<1000) < 26 {
                    dropped[i] = true
                    if i + 1 < blocks {
                        dropped[i + 1] = true
                        owdUS[i + 1] = UInt64(rng.int(2..<29)) * 1_000
                        i += 2
                        continue
                    }
                }
                i += 1
            }
        }

        let configs: [(name: String, adaptive: Bool, fixedDelayUS: UInt64, autoFEC: Bool, redundancy: Bool)] = [
            ("fixed0", false, 0, false, false),
            ("fixed20", false, 20_000, false, false),
            ("adaptive", true, 0, false, false),
            ("adaptive+xor", true, 0, true, false),
            ("adaptive+red", true, 0, true, true),
        ]

        for cfg in configs {
            let receiver = cfg.adaptive
                ? SystemAudioReceiver(codecs: [codec], adaptive: true)
                : SystemAudioReceiver(codecs: [codec], delayUS: cfg.fixedDelayUS)
            guard receiver.capabilities != 0 else { throw BenchError("Opus decoder unavailable") }

            var fecCtrl = AdaptiveAudioFECController(
                mode: cfg.autoFEC ? .automatic : .off,
                supportsRedundancy: cfg.redundancy
            )
            fecCtrl.reset(frameDuration: duration, supportsRedundancy: cfg.redundancy)
            let fecEncoder = AudioFECEncoder()
            let redEncoder = AudioREDEncoder()
            var fecRng = BenchRNG(seed: seed ^ 0xFEC0_1234)

            // Pre-schedule closed-loop arrivals using a simple event priority queue (sorted array).
            var arrivals: [Arrival] = []
            var nextSendIdx = 0
            var lostMedia = 0
            var fecPacketsSent = 0
            var fecBytesSent = 0
            var redBlocksSent = 0
            var decoded = 0
            var concealed = 0
            var ages: [Double] = []
            var decodeNS: Double = 0
            var redEncodeNS: Double = 0
            var lastFeedbackUS: UInt64 = 0
            var scalePhaseToggle = false

            func enqueueMedia(at idx: Int) {
                let sendTime = UInt64(idx) * frameUS
                let captureUS = 1_000_000 + UInt64(idx) * frameUS
                var outboundPacket = mediaPackets[idx]

                if cfg.autoFEC, cfg.redundancy, fecCtrl.profile.isRED {
                    let t0 = clock.now
                    rawPCMs[idx].withUnsafeBufferPointer { pcmBuf in
                        rawPayloads[idx].withUnsafeBytes { primaryBytes in
                            redEncoder.feedMedia(
                                sequence: UInt32(idx),
                                generation: 1,
                                codec: codec,
                                primaryBitrateBPS: effectiveBitrateBPS,
                                primaryPayloadBytes: primaryBytes.count,
                                pcm: pcmBuf,
                                profile: fecCtrl.profile
                            ) { redFirst, redSecond, isStereoFallback in
                                if let redFirst,
                                   let combined = AudioExtendedDatagram.encodeWithRedundancy(
                                       sequence: UInt32(idx),
                                       generation: 1,
                                       codec: codec.id,
                                       frameDuration: duration,
                                       captureTimestampUS: captureUS,
                                       primary: primaryBytes,
                                       redFirst: redFirst,
                                       redSecond: redSecond,
                                       redStereoFallback: isStereoFallback
                                   )
                                {
                                    fecBytesSent += combined.count - outboundPacket.count
                                    redBlocksSent += redSecond == nil ? 1 : 2
                                    outboundPacket = combined
                                }
                            }
                        }
                    }
                    let elapsed = clock.now - t0
                    redEncodeNS += Double(elapsed.components.seconds) * 1e9 + Double(elapsed.components.attoseconds) * 1e-9
                }

                if !dropped[idx] {
                    arrivals.append(Arrival(
                        time: sendTime + owdUS[idx],
                        data: outboundPacket,
                        isFEC: false,
                        mediaIndex: idx
                    ))
                } else {
                    lostMedia += 1
                }
                if cfg.autoFEC, fecCtrl.profile.isXOR {
                    rawPayloads[idx].withUnsafeBytes { raw in
                        fecEncoder.feedMedia(
                            sequence: UInt32(idx),
                            generation: 1,
                            codec: codec.id,
                            frameDuration: duration,
                            payload: raw,
                            profile: fecCtrl.profile
                        ) { fecHeader, parityBytes in
                            guard let fecData = fecHeader.encode(parityBytes) else { return }
                            fecPacketsSent += 1
                            fecBytesSent += fecData.count
                            // Subject parity packets to the same channel loss/delay profile.
                            let fecDrop: Bool = switch profile {
                            case .clean: false
                            case .uniform, .burst: fecRng.int(0..<100) < 5
                            }
                            if !fecDrop {
                                let d: UInt64 = profile == .clean
                                    ? UInt64(1_000 + fecRng.int(0..<1_500))
                                    : UInt64(fecRng.int(2..<29)) * 1_000
                                arrivals.append(Arrival(
                                    time: sendTime + d,
                                    data: fecData,
                                    isFEC: true,
                                    mediaIndex: nil
                                ))
                            }
                        }
                    }
                }
            }

            func popNextArrival(beforeOrAt limit: UInt64) -> Arrival? {
                var bestIdx: Int?
                var bestTime = UInt64.max
                for i in arrivals.indices {
                    if arrivals[i].time <= limit && arrivals[i].time < bestTime {
                        bestTime = arrivals[i].time
                        bestIdx = i
                    }
                }
                guard let idx = bestIdx else { return nil }
                return arrivals.remove(at: idx)
            }

            while nextSendIdx < blocks || !arrivals.isEmpty || receiver.playout?.deadlineUS != nil {
                let nextSendTime = nextSendIdx < blocks ? UInt64(nextSendIdx) * frameUS : UInt64.max
                let nextArrivalTime = arrivals.map(\.time).min() ?? UInt64.max
                let nextDue = receiver.playout?.deadlineUS ?? UInt64.max
                let nextEvent = min(nextSendTime, min(nextArrivalTime, nextDue))
                if nextEvent == UInt64.max { break }

                if nextSendTime == nextEvent && nextSendIdx < blocks {
                    enqueueMedia(at: nextSendIdx)
                    nextSendIdx += 1
                    continue
                }
                if nextArrivalTime == nextEvent, let event = popNextArrival(beforeOrAt: nextEvent) {
                    guard let parsed = event.data.withUnsafeBytes({ AudioWirePacket.parse($0) }) else {
                        throw BenchError("bad audio datagram")
                    }
                    receiver.insert(parsed, data: event.data, allowed: receiver.capabilities,
                                    enhancedAllowed: true, redundancyAllowed: cfg.redundancy, nowUS: event.time)
                    continue
                }
                if let playout = receiver.playout, let now = playout.deadlineUS, now == nextEvent {
                    let t0 = clock.now
                    guard let block = pcm.withUnsafeMutableBufferPointer({ playout.read(nowUS: now, into: $0) }),
                          block.index < blocks else { continue }
                    let elapsed = clock.now - t0
                    decodeNS += Double(elapsed.components.seconds) * 1e9 + Double(elapsed.components.attoseconds) * 1e-9
                    guard pcm.allSatisfy({ $0.isFinite }) else { throw BenchError("non-finite PCM") }
                    if block.concealed {
                        concealed += 1
                    } else {
                        decoded += 1
                        ages.append(Double(now) / 1_000.0 - Double(block.index) * Double(frameMS))
                    }
                    if cfg.adaptive && block.timeScaleHint != 0 {
                        let deltaFrames: Int
                        if duration == .ms5 {
                            scalePhaseToggle.toggle()
                            deltaFrames = scalePhaseToggle ? Int(block.timeScaleHint) : 0
                        } else {
                            deltaFrames = Int(block.timeScaleHint)
                        }
                        if deltaFrames != 0 {
                            playout.nudgeDeadline(byFrames: deltaFrames)
                        }
                    }
                    if cfg.autoFEC {
                        let elapsedFB = now >= lastFeedbackUS ? now - lastFeedbackUS : 500_000
                        if (playout.hasImmediateLossTrigger && elapsedFB >= 100_000) || elapsedFB >= 500_000 {
                            lastFeedbackUS = now
                            let fb = playout.takeFeedback(generation: 1)
                            // Model 10 ms return feedback delay on lossy links, 1 ms on clean LAN.
                            let fbNow = now + (profile == .clean ? 1_000 : 10_000)
                            fecCtrl.update(feedback: fb, frameDuration: duration, nowUS: fbNow)
                        }
                    }
                }
            }

            ages.sort()
            let skipped = max(0, blocks - decoded - concealed)
            let decUS = (decoded + concealed) > 0 ? decodeNS / 1_000.0 / Double(decoded + concealed) : 0
            let fecPct = tonePayloadBytes > 0 ? (Double(fecBytesSent) * 100.0 / Double(tonePayloadBytes)) : 0.0
            let recoveredBlocks = receiver.playout?.telemetry.fecRecoveredBlocks ?? receiver.fecRecoveredCount
            let redEncSuffix = cfg.redundancy && redBlocksSent > 0
                ? " redEncUS=\(String(format: "%.1f", redEncodeNS / 1_000.0 / Double(blocks)))"
                : ""
            print("profile=\(profile.rawValue) mode=\(cfg.name) lost=\(lostMedia) " +
                  "decoded=\(decoded) concealed=\(concealed) skipped=\(skipped) " +
                  "fecPkts=\(fecPacketsSent) redBlks=\(redBlocksSent) fecRec=\(recoveredBlocks) " +
                  "fecPct=\(String(format: "%.1f", fecPct))% " +
                  "ageMS(p50/p95)=\(String(format: "%.1f/%.1f", percentile(ages, 0.5), percentile(ages, 0.95))) " +
                  "decUS=\(String(format: "%.1f", decUS))\(redEncSuffix)")
            if profile == .clean && cfg.autoFEC {
                guard fecPacketsSent == 0 && redBlocksSent == 0 && fecBytesSent == 0 else {
                    throw BenchError("adaptive FEC sent \(fecPacketsSent) pkts / \(redBlocksSent) RED blocks on clean LAN (expected 0)")
                }
            }
            if profile == .clean && (cfg.adaptive || cfg.fixedDelayUS == 20_000) {
                guard decoded == blocks else {
                    throw BenchError("audio lost on clean LAN (\(decoded)/\(blocks))")
                }
            }
        }
    }
}
