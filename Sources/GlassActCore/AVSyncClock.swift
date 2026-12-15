import GlassActSync

/// Windowed Host↔Viewer monotonic clock offset estimator (`viewerUS - hostUS`).
/// Uses two sliding buckets (default 30 s each) so RTT spikes are filtered out by the
/// minimum while gradual crystal clock drift over multi-hour sessions is tracked cleanly.
package struct ClockOffsetEstimator: Sendable {
    package static let defaultBucketDurationUS: UInt64 = 30_000_000

    private let bucketDurationUS: UInt64
    private var bucketStartUS: UInt64?
    private var currentMin: Int64?
    private var previousMin: Int64?

    package init(bucketDurationUS: UInt64 = defaultBucketDurationUS) {
        self.bucketDurationUS = max(1_000_000, bucketDurationUS)
    }

    package var estimateUS: Int64? {
        switch (currentMin, previousMin) {
        case let (a?, b?): min(a, b)
        case let (a?, nil): a
        case let (nil, b?): b
        case (nil, nil): nil
        }
    }

    @discardableResult
    package mutating func recordSample(viewerUS: UInt64, hostUS: UInt64) -> Int64 {
        let sample = Int64(bitPattern: viewerUS) &- Int64(bitPattern: hostUS)
        if let start = bucketStartUS {
            if viewerUS >= start, viewerUS - start >= bucketDurationUS {
                let elapsed = viewerUS - start
                if elapsed >= bucketDurationUS * 2 {
                    previousMin = nil
                } else {
                    previousMin = currentMin
                }
                currentMin = sample
                bucketStartUS = viewerUS
            } else if let cur = currentMin {
                currentMin = min(cur, sample)
            } else {
                currentMin = sample
            }
        } else {
            bucketStartUS = viewerUS
            currentMin = sample
            previousMin = nil
        }
        return estimateUS ?? sample
    }

    package mutating func reset() {
        bucketStartUS = nil
        currentMin = nil
        previousMin = nil
    }
}

/// Shared lock-free/Mutex A/V synchronization clock linking video presentation and audio playout
/// without stalling interactive video (INV-4).
///
/// Both video (`VideoMessage.frame.captureUS`) and enhanced audio (`AudioExtendedDatagram.captureTimestampUS`)
/// carry timestamps from the Host's monotonic clock. Comparing
/// `L_v = videoPresentedUS - videoCaptureUS` and `L_a = audioPlayoutUS - audioCaptureUS`
/// cancels cross-machine clock offset identically (`L_a - L_v = D_audio - D_video`).
public final class AVSyncClock: @unchecked Sendable {
    public struct Snapshot: Equatable, Sendable {
        /// True when a video region frame was presented within the recent freshness window.
        public let videoActive: Bool
        /// Signed lip-sync skew in microseconds (`D_audio - D_video`):
        /// negative = audio ahead of video; positive = audio behind video.
        public let skewUS: Int64
        /// Recommended extra audio playout delay (µs) to align audio onto active video.
        public let recommendedExtraAudioDelayUS: UInt64

        public var skewMS: Double { Double(skewUS) / 1_000.0 }
    }

    /// Video is considered active for lip-sync alignment for 500 ms after the last
    /// presented video region frame; static desktop work returns immediately to minimum
    /// LAN audio latency.
    public static let defaultVideoActiveWindowUS: UInt64 = 500_000
    /// Deadband (µs) before delaying audio that arrives ahead of video.
    public static let defaultAheadDeadbandUS: Int64 = 8_000
    /// Target residual lead (µs) left inside the deadband to avoid oscillation.
    public static let defaultAheadTargetMarginUS: Int64 = 4_000
    /// Maximum extra audio playout delay (µs) added for A/V sync so interactive audio
    /// never becomes sluggish even if video briefly stalls.
    public static let defaultMaxExtraAudioDelayUS: UInt64 = 50_000

    private struct State {
        var hasVideo = false
        var videoLatencyPlusOffsetUS: Int64 = 0
        var lastVideoPresentUS: UInt64 = 0
        var hasSkew = false
        var smoothedSkewUS: Int64 = 0
        var recommendedExtraAudioDelayUS: UInt64 = 0
    }

    private let videoActiveWindowUS: UInt64
    private let aheadDeadbandUS: Int64
    private let aheadTargetMarginUS: Int64
    private let maxExtraAudioDelayUS: UInt64
    private let state = Mutex(State())

    public init(
        videoActiveWindowUS: UInt64 = defaultVideoActiveWindowUS,
        aheadDeadbandUS: Int64 = defaultAheadDeadbandUS,
        aheadTargetMarginUS: Int64 = defaultAheadTargetMarginUS,
        maxExtraAudioDelayUS: UInt64 = defaultMaxExtraAudioDelayUS
    ) {
        self.videoActiveWindowUS = videoActiveWindowUS
        self.aheadDeadbandUS = aheadDeadbandUS
        self.aheadTargetMarginUS = aheadTargetMarginUS
        self.maxExtraAudioDelayUS = maxExtraAudioDelayUS
    }

    public func reset() {
        state.withLock { $0 = State() }
    }

    /// Called by the video presentation path when a video region frame hits the display.
    public func recordVideoPresent(captureUS: UInt64, presentedUS: UInt64) {
        guard captureUS > 0 else { return }
        let sample = Int64(bitPattern: presentedUS) &- Int64(bitPattern: captureUS)
        state.withLock { s in
            if !s.hasVideo || abs(sample &- s.videoLatencyPlusOffsetUS) > 250_000 {
                s.videoLatencyPlusOffsetUS = sample
                s.hasVideo = true
            } else {
                // α = 1/8 EWMA in integer µs (zero float drift, zero allocs).
                s.videoLatencyPlusOffsetUS = s.videoLatencyPlusOffsetUS &+ ((sample &- s.videoLatencyPlusOffsetUS) / 8)
            }
            s.lastVideoPresentUS = presentedUS
        }
    }

    /// Called on the audio playback queue when an audio block with a Host capture timestamp
    /// is rendered/scheduled. `playoutUS` should reflect estimated physical speaker time
    /// (`nowUS + queuedAudioUS + outputLatencyUS + codecLookaheadUS`).
    @discardableResult
    public func recordAudioPlayout(
        captureUS: UInt64,
        playoutUS: UInt64,
        nowUS: UInt64
    ) -> Snapshot {
        guard captureUS > 0 else {
            return snapshot(nowUS: nowUS)
        }
        let audioLatencyPlusOffset = Int64(bitPattern: playoutUS) &- Int64(bitPattern: captureUS)
        return state.withLock { s in
            let videoActive = s.hasVideo && (
                (nowUS >= s.lastVideoPresentUS && (nowUS - s.lastVideoPresentUS) <= videoActiveWindowUS) ||
                (s.lastVideoPresentUS > nowUS && (s.lastVideoPresentUS - nowUS) <= videoActiveWindowUS)
            )
            guard videoActive else {
                s.hasSkew = false
                s.smoothedSkewUS = 0
                s.recommendedExtraAudioDelayUS = 0
                return Snapshot(videoActive: false, skewUS: 0, recommendedExtraAudioDelayUS: 0)
            }

            // Cross-machine clock offset cancels identically: (Δ + D_audio) - (Δ + D_video).
            let rawSkew = audioLatencyPlusOffset &- s.videoLatencyPlusOffsetUS
            if !s.hasSkew || abs(rawSkew &- s.smoothedSkewUS) > 250_000 {
                s.smoothedSkewUS = rawSkew
                s.hasSkew = true
            } else {
                s.smoothedSkewUS = s.smoothedSkewUS &+ ((rawSkew &- s.smoothedSkewUS) / 8)
            }

            let extra: UInt64
            if s.smoothedSkewUS < -aheadDeadbandUS {
                let needed = (-s.smoothedSkewUS) - aheadTargetMarginUS
                extra = needed > 0 ? min(maxExtraAudioDelayUS, UInt64(needed)) : 0
            } else {
                extra = 0
            }
            s.recommendedExtraAudioDelayUS = extra
            return Snapshot(videoActive: true, skewUS: s.smoothedSkewUS, recommendedExtraAudioDelayUS: extra)
        }
    }

    public func snapshot(nowUS: UInt64) -> Snapshot {
        state.withLock { s in
            let videoActive = s.hasVideo && (
                (nowUS >= s.lastVideoPresentUS && (nowUS - s.lastVideoPresentUS) <= videoActiveWindowUS) ||
                (s.lastVideoPresentUS > nowUS && (s.lastVideoPresentUS - nowUS) <= videoActiveWindowUS)
            )
            guard videoActive else {
                return Snapshot(videoActive: false, skewUS: 0, recommendedExtraAudioDelayUS: 0)
            }
            return Snapshot(
                videoActive: true,
                skewUS: s.smoothedSkewUS,
                recommendedExtraAudioDelayUS: s.recommendedExtraAudioDelayUS
            )
        }
    }
}
