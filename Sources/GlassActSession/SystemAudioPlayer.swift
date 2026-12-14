import Foundation
import GlassActCore
import GlassActTransport
public import GlassActWire

protocol SystemAudioRendering: AnyObject {
    var channels: Int { get }
    var queuedDurationUS: UInt64 { get }
    var outputLatencyUS: UInt64 { get }
    func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool
    func stop()
}

extension SystemAudioRendering {
    var channels: Int { 2 }
    var queuedDurationUS: UInt64 { 0 }
    var outputLatencyUS: UInt64 { 0 }
}

extension SystemAudioOutput: SystemAudioRendering {}

/// Live viewer-side audio telemetry snapshot (for diagnostics and tests).
public struct AudioSessionTelemetry: Equatable, Sendable {
    public let codecID: UInt8
    public let channels: Int
    public let frameDuration: AudioFrameDuration
    public let targetDelayUS: UInt64
    public let jitterUS: UInt64
    public let fecLookaheadUS: UInt64
    public let avSyncExtraDelayUS: UInt64
    public let fecRecoveredBlocks: UInt64
    public let concealedBlocks: UInt64
    public let decodedBlocks: UInt64
}

/// Apply queue → bounded handoff → playback queue → PCM ring. Neither
/// device startup nor codec work can block the screen or control stream.
final class SystemAudioPlayer: @unchecked Sendable {
    /// Keep AVAudioEngine warm across short silences so notification sounds
    /// and brief pauses do not cold-start the audio HAL (Bluetooth/HDMI).
    static let defaultIdleStopDelayUS: UInt64 = 5_000_000
    /// Periodic `AUDIO_FEEDBACK` cadence while audio is actively playing (2 Hz).
    static let feedbackIntervalUS: UInt64 = 500_000
    /// Minimum spacing between immediate loss-triggered `AUDIO_FEEDBACK` reports.
    static let lossFeedbackMinIntervalUS: UInt64 = 100_000
    /// Opus CELT `RESTRICTED_LOWDELAY` algorithmic lookahead (120 samples at 48 kHz).
    private static let opusLookaheadUS: UInt64 = 2_500

    private let queue = DispatchQueue(label: "glassact.viewer.audio", qos: .userInteractive)
    private let available = DispatchSemaphore(value: 16)
    private let receiver: SystemAudioReceiver
    private let channelLayout: AudioChannelLayout
    private let initialConfig: AudioConfig
    private let initialBitratePreset: AudioBitratePreset
    private let avSyncClock: AVSyncClock?
    private let timer: (any DispatchSourceTimer)?
    private let clock: @Sendable () -> UInt64
    private let idleStopDelayUS: UInt64
    private var pcm: [Float] = []
    private let timeScaler = AudioTimeScaler()
    private var scalePhaseToggle = false
    private let makeOutput: @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)?
    private var output: (any SystemAudioRendering)?
    private var outputChannels: Int?
    private var outputActive = false
    private var enhancedActive = false
    private var stopAt: UInt64?
    private var scheduledDeadlineUS: UInt64?
    private var lastFeedbackUS: UInt64 = 0
    private var onSendFeedback: (@Sendable (AudioFeedback) -> Void)?

    init(channelLayout: AudioChannelLayout = .stereo,
         initialConfig: AudioConfig = .default,
         initialBitratePreset: AudioBitratePreset = .balanced,
         adaptive: Bool = true,
         avSyncClock: AVSyncClock? = nil,
         idleStopDelayUS: UInt64 = defaultIdleStopDelayUS,
         clock: @escaping @Sendable () -> UInt64 = { MonotonicClock.nowUS },
         useTimer: Bool = true,
         makeOutput: @escaping @Sendable (SystemAudioCodec) -> (any SystemAudioRendering)? = {
        SystemAudioOutput(codec: $0)
    }) {
        self.channelLayout = channelLayout
        self.initialConfig = initialConfig
        self.initialBitratePreset = initialBitratePreset
        self.avSyncClock = avSyncClock
        self.receiver = adaptive ? SystemAudioReceiver(adaptive: true) : SystemAudioReceiver()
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

    func attach(to engine: ViewerEngine, engineQueue: DispatchQueue? = nil) {
        let offered = receiver.capabilities & channelLayout.allowedCapabilities
        guard offered != 0 else { return }
        engine.audioCapabilities = WireCaps.systemAudio | offered | WireCaps.audioEnhanced | WireCaps.audioRedundancy
        engine.initialAudioConfig = initialConfig
        engine.initialAudioBitratePreset = initialBitratePreset
        onSendFeedback = { [weak engine] feedback in
            guard let engine else { return }
            if let engineQueue {
                engineQueue.async { engine.sendAudioFeedback(feedback) }
            } else {
                engine.sendAudioFeedback(feedback)
            }
        }
        engine.onAudioWirePacket = { [self] wirePacket, data, codecs, enhanced, redundancy, _ in
            guard available.wait(timeout: .now()) == .success else { return }
            queue.async { [self] in
                defer { available.signal() }
                enhancedActive = enhanced
                let now = clock()
                guard receiver.insert(
                    wirePacket, data: data, allowed: codecs,
                    enhancedAllowed: enhanced, redundancyAllowed: redundancy, nowUS: now
                ),
                      let codec = receiver.codec, let playout = receiver.playout else { return }
                if codec.channels != outputChannels {
                    output?.stop()
                    outputActive = false
                    output = makeOutput(codec)
                    outputChannels = codec.channels
                    // Cold-starting AVAudioEngine can take tens of milliseconds;
                    // anchor the opening playout deadline after setup completes.
                    playout.reanchor(nowUS: clock())
                }
                if pcm.count != codec.samples {
                    pcm = [Float](repeating: 0, count: codec.samples)
                }
                guard let due = playout.deadlineUS else { return }
                stopAt = nil
                schedule(due)
            }
        }
        engine.onAudioReset = { [self] in
            queue.async { [self] in
                receiver.reset()
                avSyncClock?.reset()
                scheduledDeadlineUS = nil
                timer?.schedule(deadline: .distantFuture)
                stopAt = nil
                lastFeedbackUS = 0
                output?.stop()
                outputActive = false
                output = nil
                outputChannels = nil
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
        guard let codec = receiver.codec, let playout = receiver.playout, playout.deadlineUS != nil else {
            scheduledDeadlineUS = nil
            return
        }
        if pcm.count != codec.samples {
            pcm = [Float](repeating: 0, count: codec.samples)
        }
        let block = pcm.withUnsafeMutableBufferPointer { playout.read(nowUS: now, into: $0) }
        if let block, let output {
            // Apply click-free ±0.2 % micro-resampling when continuous audio needs
            // gradual drift or buffer-target convergence (throttled to every 2nd block
            // at 5 ms so pitch shift stays ≤ 0.21 %).
            let deltaFrames: Int
            if block.timeScaleHint != 0 {
                if codec.frameDuration == .ms5 {
                    scalePhaseToggle.toggle()
                    deltaFrames = scalePhaseToggle ? Int(block.timeScaleHint) : 0
                } else {
                    deltaFrames = Int(block.timeScaleHint)
                }
            } else {
                deltaFrames = 0
            }

            let played = pcm.withUnsafeBufferPointer { input -> Bool in
                timeScaler.scale(input, channels: codec.channels, deltaFrames: deltaFrames) { scaled in
                    (try? output.play(scaled)) != nil
                }
            }
            if played {
                outputActive = true
                if deltaFrames != 0 {
                    playout.nudgeDeadline(byFrames: deltaFrames)
                }
            }

            // Shared A/V sync clock: compare estimated physical speaker time against active video present.
            if let avSyncClock {
                if block.captureTimestampUS > 0 {
                    let playoutUS = now &+ output.queuedDurationUS &+ output.outputLatencyUS &+ Self.opusLookaheadUS
                    let decision = avSyncClock.recordAudioPlayout(
                        captureUS: block.captureTimestampUS,
                        playoutUS: playoutUS,
                        nowUS: now
                    )
                    receiver.setAVSyncExtraDelayUS(decision.recommendedExtraAudioDelayUS)
                } else {
                    let snap = avSyncClock.snapshot(nowUS: now)
                    receiver.setAVSyncExtraDelayUS(snap.recommendedExtraAudioDelayUS)
                }
            }

            // Emit AUDIO_FEEDBACK only while actively playing (zero idle traffic, INV-10).
            if enhancedActive, let gen = receiver.generation, let onSendFeedback {
                if lastFeedbackUS == 0 && !playout.hasImmediateLossTrigger {
                    lastFeedbackUS = now
                } else {
                    let elapsed = now >= lastFeedbackUS ? now - lastFeedbackUS : Self.feedbackIntervalUS
                    let shouldSend = (playout.hasImmediateLossTrigger && elapsed >= Self.lossFeedbackMinIntervalUS)
                        || elapsed >= Self.feedbackIntervalUS
                    if shouldSend {
                        lastFeedbackUS = now
                        onSendFeedback(playout.takeFeedback(generation: gen))
                    }
                }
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

    /// Snapshot of active audio playout & FEC telemetry.
    func telemetrySnapshot() -> AudioSessionTelemetry? {
        queue.sync {
            guard let codec = receiver.codec, let playout = receiver.playout else { return nil }
            let t = playout.telemetry
            return AudioSessionTelemetry(
                codecID: codec.id,
                channels: codec.channels,
                frameDuration: codec.frameDuration,
                targetDelayUS: t.targetDelayUS,
                jitterUS: t.jitterUS,
                fecLookaheadUS: t.fecLookaheadUS,
                avSyncExtraDelayUS: t.avSyncExtraDelayUS,
                fecRecoveredBlocks: t.fecRecoveredBlocks,
                concealedBlocks: t.concealedBlocks,
                decodedBlocks: t.decodedBlocks
            )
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
