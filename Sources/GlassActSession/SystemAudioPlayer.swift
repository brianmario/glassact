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
    private let channelLayout: AudioChannelLayout
    private let timer: (any DispatchSourceTimer)?
    private let clock: @Sendable () -> UInt64
    private let idleStopDelayUS: UInt64
    private var pcm: [Float] = []
    private let makeOutput: @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)?
    private var output: (any SystemAudioRendering)?
    private var outputCodec: UInt8?
    private var outputActive = false
    private var stopAt: UInt64?
    private var scheduledDeadlineUS: UInt64?

    init(channelLayout: AudioChannelLayout = .stereo,
         idleStopDelayUS: UInt64 = defaultIdleStopDelayUS,
         clock: @escaping @Sendable () -> UInt64 = { MonotonicClock.nowUS },
         useTimer: Bool = true,
         makeOutput: @escaping @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)? = {
        SystemAudioOutput(codec: $0)
    }) {
        self.channelLayout = channelLayout
        self.idleStopDelayUS = idleStopDelayUS
        self.clock = clock
        self.makeOutput = makeOutput
        if useTimer {
            let source = DispatchSource.makeTimerSource(queue: queue)
            timer = source
            source.schedule(deadline: .distantFuture)
            source.setEventHandler { [weak self] in self?.tick() }
            source.activate()
        } else {
            timer = nil
        }
    }

    deinit { timer?.cancel() }

    func attach(to engine: ViewerEngine) {
        let offered = receiver.capabilities & channelLayout.allowedCapabilities
        guard offered != 0 else { return }
        engine.audioCapabilities = WireCaps.systemAudio | offered
        engine.onAudioPacket = { [self] header, data, codecs, _ in
            guard available.wait(timeout: .now()) == .success else { return }
            queue.async { [self] in
                defer { available.signal() }
                guard receiver.insert(header, data: data, allowed: codecs, nowUS: clock()),
                      let codec = receiver.codec, let playout = receiver.playout else { return }
                if codec.id != outputCodec {
                    output?.stop()
                    outputActive = false
                    output = makeOutput(codec)
                    outputCodec = codec.id
                    pcm = [Float](repeating: 0, count: codec.samples)
                    // Cold-starting AVAudioEngine can take tens of milliseconds;
                    // anchor the opening playout deadline after setup completes.
                    playout.reanchor(nowUS: clock())
                }
                guard let due = playout.deadlineUS else { return }
                stopAt = nil
                schedule(due)
            }
        }
        engine.onAudioReset = { [self] in
            queue.async { [self] in
                receiver.reset()
                scheduledDeadlineUS = nil
                timer?.schedule(deadline: .distantFuture)
                stopAt = nil
                output?.stop()
                outputActive = false
                output = nil
                outputCodec = nil
            }
        }
    }

    private func schedule(_ us: UInt64, leeway: DispatchTimeInterval = .microseconds(250)) {
        scheduledDeadlineUS = us
        timer?.schedule(deadline: DispatchTime(uptimeNanoseconds: us * 1_000), leeway: leeway)
    }

    private var idleLeeway: DispatchTimeInterval {
        .microseconds(Int(min(50_000, max(250, idleStopDelayUS / 4))))
    }

    private func tick() {
        let now = clock()
        if let stopAt {
            guard now >= stopAt else { return schedule(stopAt, leeway: idleLeeway) }
            self.stopAt = nil
            scheduledDeadlineUS = nil
            if outputActive {
                output?.stop()
                outputActive = false
            }
            return
        }
        guard let playout = receiver.playout, playout.deadlineUS != nil else {
            scheduledDeadlineUS = nil
            return
        }
        let block = pcm.withUnsafeMutableBufferPointer { playout.read(nowUS: now, into: $0) }
        if block != nil, let output {
            if (try? pcm.withUnsafeBufferPointer { try output.play($0) }) != nil {
                outputActive = true
            }
        }
        if let next = playout.deadlineUS {
            schedule(next)
        } else if outputActive {
            // Let the ring drain and keep the engine warm across short pauses
            // before stopping output during sustained silence.
            let stop = now + idleStopDelayUS
            stopAt = stop
            schedule(stop, leeway: idleLeeway)
        } else {
            scheduledDeadlineUS = nil
        }
    }

    /// Synchronously flush queued packets/resets and return the next deadline.
    func nextDeadlineForTesting() -> UInt64? {
        queue.sync { scheduledDeadlineUS }
    }

    /// Synchronously flush queued work and run one tick (virtual-clock tests).
    @discardableResult
    func driveForTesting() -> UInt64? {
        queue.sync {
            tick()
            return scheduledDeadlineUS
        }
    }
}
