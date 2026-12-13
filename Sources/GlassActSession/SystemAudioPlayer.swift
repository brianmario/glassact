import Foundation
import GlassActCore
import GlassActTransport
import GlassActWire

protocol SystemAudioRendering: AnyObject {
    func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool
    func stop()
}

extension SystemAudioOutput: SystemAudioRendering {}

/// Apply queue → bounded handoff → playback queue → PCM ring. Neither
/// device startup nor codec work can block the screen or control stream.
final class SystemAudioPlayer: @unchecked Sendable {
    /// Keep AVAudioEngine warm across short silences so notification sounds
    /// and brief pauses do not cold-start the audio HAL (Bluetooth/HDMI).
    static let defaultIdleStopDelayUS: UInt64 = 5_000_000

    private let queue = DispatchQueue(label: "glassact.viewer.audio", qos: .userInteractive)
    private let available = DispatchSemaphore(value: 8)
    private let receiver = SystemAudioReceiver()
    private let timer: any DispatchSourceTimer
    private let idleStopDelayUS: UInt64
    private var pcm: [Float] = []
    private let makeOutput: @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)?
    private var output: (any SystemAudioRendering)?
    private var outputCodec: UInt8?
    private var stopAt: UInt64?

    init(idleStopDelayUS: UInt64 = defaultIdleStopDelayUS,
         makeOutput: @escaping @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)? = {
        SystemAudioOutput(codec: $0)
    }) {
        self.idleStopDelayUS = idleStopDelayUS
        self.makeOutput = makeOutput
        timer = DispatchSource.makeTimerSource(queue: queue)
        timer.setEventHandler { [weak self] in self?.tick() }
        timer.activate()
    }

    deinit { timer.cancel() }

    func attach(to engine: ViewerEngine) {
        guard receiver.capabilities != 0 else { return }
        engine.audioCapabilities = WireCaps.systemAudio | receiver.capabilities
        engine.onAudioPacket = { [self] header, data, codecs, nowUS in
            guard available.wait(timeout: .now()) == .success else { return }
            queue.async { [self] in
                defer { available.signal() }
                guard receiver.insert(header, data: data, allowed: codecs, nowUS: nowUS),
                      let codec = receiver.codec, let due = receiver.playout?.deadlineUS else { return }
                if codec.id != outputCodec {
                    output?.stop()
                    output = makeOutput(codec)
                    outputCodec = codec.id
                    pcm = [Float](repeating: 0, count: codec.samples)
                }
                stopAt = nil
                schedule(due)
            }
        }
        engine.onAudioReset = { [self] in
            queue.async { [self] in
                receiver.reset()
                timer.schedule(deadline: .distantFuture)
                stopAt = nil
                output?.stop()
                output = nil
                outputCodec = nil
            }
        }
    }

    private func schedule(_ us: UInt64, leeway: DispatchTimeInterval = .microseconds(250)) {
        timer.schedule(deadline: DispatchTime(uptimeNanoseconds: us * 1_000), leeway: leeway)
    }

    private var idleLeeway: DispatchTimeInterval {
        .microseconds(Int(min(50_000, max(250, idleStopDelayUS / 4))))
    }

    private func tick() {
        let now = MonotonicClock.nowUS
        if let stopAt {
            guard now >= stopAt else { return schedule(stopAt, leeway: idleLeeway) }
            self.stopAt = nil
            output?.stop()
            return
        }
        guard let playout = receiver.playout, playout.deadlineUS != nil else { return }
        let block = pcm.withUnsafeMutableBufferPointer { playout.read(nowUS: now, into: $0) }
        if block != nil, let output {
            _ = try? pcm.withUnsafeBufferPointer { try output.play($0) }
        }
        if let next = playout.deadlineUS {
            schedule(next)
        } else {
            // Let the ring drain and keep the engine warm across short pauses
            // before stopping output during sustained silence.
            let stop = now + idleStopDelayUS
            stopAt = stop
            schedule(stop, leeway: idleLeeway)
        }
    }
}
