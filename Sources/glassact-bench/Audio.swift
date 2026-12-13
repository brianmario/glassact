// A deterministic Opus trace. No screen capture, microphone, output device
// or recording file is needed. Only the network and the clock are synthetic.
import Foundation
import GlassActCore
import GlassActWire

let audioCommand = Command(
    name: "audio",
    summary: "Replay a stereo tone through Opus and a seeded jitter buffer",
    flags: [.int("seed", "<n>", 0...Int.max, "network fault seed (default 255)")],
    notes: """
      stereo-10s plays a 440/660 Hz tone, then a second of silence. Compares
      0 and 20 ms of buffering on the same packets. All times are virtual
      and exclude the capture device, codec lookahead and output device.
    """,
    run: { try runAudio(seed: UInt64($0.int("seed", 255))) }
)

private struct Arrival {
    let time: UInt64
    let index: Int
}

private func runAudio(seed: UInt64) throws {
    let codec = SystemAudioCodec.opus
    guard let encoder = SystemAudioEncoder(codec: codec) else { throw BenchError("Opus encoder unavailable") }
    var pcm = [Float](repeating: 0, count: codec.samples)
    var sender = SystemAudioPacketizer()
    var packets: [Data] = []
    let blocks = 1_000
    for index in 0..<(blocks + 100) {
        for i in 0..<codec.frames {
            let angle = 2 * Double.pi * Double(index * codec.frames + i) / Double(SystemAudioCodec.sampleRate)
            pcm[i * 2] = index < blocks ? 0.5 * Float(sin(440 * angle)) : 0
            pcm[i * 2 + 1] = index < blocks ? 0.25 * Float(sin(660 * angle)) : 0
        }
        pcm.withUnsafeBufferPointer { input in
            encoder.push(input) { bytes, first in
                if let data = sender.packet(bytes, codec: codec, first: first) { packets.append(data) }
            }
        }
        if index < blocks, packets.count != index + 1 { throw BenchError("missing tone at block \(index)") }
    }
    guard packets.count == blocks + codec.trailingPackets else {
        throw BenchError("expected \(codec.trailingPackets) trailing Opus hangover packets, got \(packets.count - blocks)")
    }
    let bytes = packets.prefix(blocks).reduce(0) { $0 + $1.count }
    let overhead = blocks * AudioDatagram.headerSize
    let tailBytes = packets.dropFirst(blocks).reduce(0) { $0 + $1.count - AudioDatagram.headerSize }
    print("stereo-10s seed=\(seed) toneBytes=\(bytes - overhead) framedBytes=\(bytes) headerBytes=\(overhead) " +
          "tailPackets=\(codec.trailingPackets) tailBytes=\(tailBytes) idlePackets=0")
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
                    guard let block = pcm.withUnsafeMutableBufferPointer({ playout.read(nowUS: now, into: $0) }),
                          block.index < blocks else { continue }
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
            print("faults=\(faults) bufferMS=\(delay / 1000) lost=\(blocks - arrivals.count) " +
                  "decoded=\(decoded) concealed=\(concealed) skipped=\(skipped) " +
                  "ageMS(p50/p95)=\(percentile(ages, 0.5))/\(percentile(ages, 0.95))")
            guard faults || decoded == blocks else { throw BenchError("audio lost on the clean link") }
        }
    }
}
