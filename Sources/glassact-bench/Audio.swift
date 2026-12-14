// A deterministic Opus trace. No screen capture, microphone, output device
// or recording file is needed. Only the network and the clock are synthetic.
import Foundation
import GlassActCore
import GlassActWire

let audioCommand = Command(
    name: "audio",
    summary: "Replay a stereo, 5.1, or 7.1 tone through Opus and a seeded jitter buffer",
    flags: [
        .int("seed", "<n>", 0...Int.max, "network fault seed (default 255)"),
        .int("channels", "<2|6|8>", 2...8, "channel count: 2 (stereo), 6 (5.1), or 8 (7.1) (default 2)"),
    ],
    notes: """
      stereo-10s / surround51-10s / surround71-10s plays distinct per-channel
      tones for 10 s, then a second of silence. Compares 0 and 20 ms of
      buffering on the same packets, and prints wall-clock encode/decode
      timings alongside virtual-clock jitter-buffer stats.
    """,
    run: {
        try runAudio(seed: UInt64($0.int("seed", 255)), channels: $0.int("channels", 2))
    }
)

private struct Arrival {
    let time: UInt64
    let index: Int
}

private func runAudio(seed: UInt64, channels: Int) throws {
    let (label, codec, freqs): (String, SystemAudioCodec, [Double]) = switch channels {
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
    guard let encoder = SystemAudioEncoder(codec: codec) else { throw BenchError("Opus encoder unavailable") }
    var pcm = [Float](repeating: 0, count: codec.samples)
    var sender = SystemAudioPacketizer()
    var packets: [Data] = []
    let blocks = 1_000
    let clock = ContinuousClock()
    var encodeNS: Double = 0
    for index in 0..<(blocks + 100) {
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
        let t0 = clock.now
        pcm.withUnsafeBufferPointer { input in
            encoder.pushInterleaved(input) { bytes, first in
                if let data = sender.packet(bytes, codec: codec, first: first) { packets.append(data) }
            }
        }
        if index < blocks {
            let elapsed = clock.now - t0
            encodeNS += Double(elapsed.components.seconds) * 1e9 + Double(elapsed.components.attoseconds) * 1e-9
            if packets.count != index + 1 { throw BenchError("missing tone at block \(index)") }
        }
    }
    guard packets.count == blocks + codec.trailingPackets else {
        throw BenchError("expected \(codec.trailingPackets) trailing Opus hangover packets, got \(packets.count - blocks)")
    }
    let bytes = packets.prefix(blocks).reduce(0) { $0 + $1.count }
    let overhead = blocks * AudioDatagram.headerSize
    let tailBytes = packets.dropFirst(blocks).reduce(0) { $0 + $1.count - AudioDatagram.headerSize }
    let encUS = encodeNS / 1_000.0 / Double(blocks)
    print("\(label) seed=\(seed) toneBytes=\(bytes - overhead) framedBytes=\(bytes) headerBytes=\(overhead) " +
          "tailPackets=\(codec.trailingPackets) tailBytes=\(tailBytes) idlePackets=0 " +
          "encUS=\(String(format: "%.1f", encUS))")
    for faults in [false, true] {
        var rng = BenchRNG(seed: seed)
        var arrivals: [Arrival] = []
        // The first block anchors the same clock in both runs. Subsequent
        // arrivals have 2–28 ms one-way delay, allowing reordering.
        for i in 0..<blocks {
            let vary = faults && i != 0
            if vary, rng.int(0..<100) < 5 { continue }
            let delay = vary ? rng.int(2..<29) : 10
            arrivals.append(Arrival(time: UInt64(i * 10 + delay) * 1_000, index: i))
        }
        arrivals.sort { ($0.time, $0.index) < ($1.time, $1.index) }
        for delay: UInt64 in [0, 20_000] {
            let receiver = SystemAudioReceiver(codecs: [codec], delayUS: delay)
            guard receiver.capabilities != 0 else { throw BenchError("Opus decoder unavailable") }
            var cursor = 0, decoded = 0, concealed = 0
            var ages: [Double] = []
            var decodeNS: Double = 0
            while cursor < arrivals.count || receiver.playout?.deadlineUS != nil {
                if cursor < arrivals.count, arrivals[cursor].time <= receiver.playout?.deadlineUS ?? .max {
                    let event = arrivals[cursor]
                    let data = packets[event.index]
                    guard let header = data.withUnsafeBytes({ AudioDatagram.parse($0) }) else {
                        throw BenchError("bad audio datagram")
                    }
                    receiver.insert(header, data: data, allowed: receiver.capabilities, nowUS: event.time)
                    cursor += 1
                } else if let playout = receiver.playout, let now = playout.deadlineUS {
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
                        ages.append(Double(now) / 1_000 - Double(block.index) * 10)
                    }
                }
            }
            ages.sort()
            let skipped = blocks - decoded - concealed
            let decUS = (decoded + concealed) > 0 ? decodeNS / 1_000.0 / Double(decoded + concealed) : 0
            print("faults=\(faults) bufferMS=\(delay / 1000) lost=\(blocks - arrivals.count) " +
                  "decoded=\(decoded) concealed=\(concealed) skipped=\(skipped) " +
                  "ageMS(p50/p95)=\(percentile(ages, 0.5))/\(percentile(ages, 0.95)) " +
                  "decUS=\(String(format: "%.1f", decUS))")
            guard faults || decoded == blocks else { throw BenchError("audio lost on the clean link") }
        }
    }
}
