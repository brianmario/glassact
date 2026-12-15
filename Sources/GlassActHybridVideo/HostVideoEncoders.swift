public import Foundation
public import GlassActCore
import GlassActWire

/// The Host's video encoders (§4.6): hardware HEVC, and AV1 from Glass Act's own encoder
/// (`HybridRegionEncoder`, the hybrid) where it runs. AV1 comes first, so a Viewer that asks for
/// it gets it.
///
/// Glass Act's AV1 goes to any Viewer offering `videoAV1` (VideoToolbox's AV1) or
/// `videoAV1GlassAct` (Glass Act's own decoder). Where Glass Act's AV1 can't run (Intel, a VM's
/// GPU), the Host offers HEVC alone.
public struct HostVideoEncoders {
    /// Which AV1 encoder the Host runs.
    public enum AV1: Sendable, Equatable {
        /// Glass Act's: macOS 14.4+ and an Apple-silicon GPU (`HybridRegionEncoder.isAvailable`).
        case glassAct
        /// None: HEVC only.
        case none
    }

    /// The AV1 this Host runs: the choice, where it can run.
    public let av1: AV1
    /// The engine's codec preference (`HostEngine.videoCodecPreference`).
    public let preference: [UInt8]
    /// The engine's `videoAV1FromGlassAct`.
    public var av1FromGlassAct: Bool { av1 == .glassAct }
    private let callbackQueue: DispatchQueue

    /// `callbackQueue` is the engine's (the VideoRegionEncoder threading contract).
    public init(choice: AV1, callbackQueue: DispatchQueue) {
        self.init(choice: choice, callbackQueue: callbackQueue, glassActAvailable: Self.glassActAvailable)
    }

    /// With availability given (tests).
    public init(choice: AV1, callbackQueue: DispatchQueue, glassActAvailable: Bool) {
        av1 = Self.resolve(choice: choice, glassActAvailable: glassActAvailable)
        preference = av1 == .none ? [VideoCodec.hevc] : [VideoCodec.av1, VideoCodec.hevc]
        self.callbackQueue = callbackQueue
    }

    /// The AV1 that runs: the one chosen if it can, else none.
    public static func resolve(choice: AV1, glassActAvailable: Bool) -> AV1 {
        switch choice {
        case .glassAct: glassActAvailable ? .glassAct : .none
        case .none: .none
        }
    }

    /// Glass Act's encoder runs here: macOS 14.4+, an Apple-silicon GPU.
    public static var glassActAvailable: Bool {
        HybridRegionEncoder.isAvailable
    }

    /// Starts compiling Glass Act's encoder's kernels, at launch, when it's the choice and it
    /// runs here: until they have, its regions start on HEVC instead of waiting for them. `done`
    /// (on another queue) hears whether they compiled; without them, video is HEVC only.
    public static func prepare(_ choice: AV1, done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        guard choice == .glassAct, glassActAvailable else { return }
        HybridRegionEncoder.prepare(done: done)
    }

    /// Short GPU/compile summary once Glass Act's AV1 kernels are ready, for Host status logs.
    public static var glassActReadinessSummary: String? {
        HybridRegionEncoder.readinessSummary
    }

    /// A region's encoder for a negotiated codec (the engine's `videoEncoderFactory`). Nil for a
    /// codec it doesn't run, and for Glass Act's AV1 until its kernels have compiled
    /// (`prepare`): the region then starts on the next codec, HEVC.
    public func encoder(forCodec codec: UInt8) -> (any VideoRegionEncoder)? {
        switch (codec, av1) {
        case (VideoCodec.hevc, _):
            return VTHEVCRegionEncoder(callbackQueue: callbackQueue)
        case (VideoCodec.av1, .glassAct):
            guard HybridRegionEncoder.isReady else { return nil }
            return HybridRegionEncoder(callbackQueue: callbackQueue)
        default:
            return nil
        }
    }

    /// For status lines: "HEVC", "AV1 (Glass Act) + HEVC".
    public var summary: String {
        switch av1 {
        case .glassAct: "AV1 (Glass Act) + HEVC"
        case .none: "HEVC"
        }
    }
}

public extension HostVideoEncoderSuite {
    /// Glass Act's default Host video encoder suite (§4.6): hardware HEVC, plus Glass Act's
    /// hybrid Metal+Rust AV1 encoder where supported (macOS 14.4+, Apple-silicon GPU).
    static func glassAct(av1: HostVideoEncoders.AV1 = .glassAct) -> HostVideoEncoderSuite {
        glassAct(av1: av1, glassActAvailable: HostVideoEncoders.glassActAvailable)
    }

    /// With availability given (tests).
    static func glassAct(av1: HostVideoEncoders.AV1, glassActAvailable: Bool) -> HostVideoEncoderSuite {
        let resolved = HostVideoEncoders.resolve(choice: av1, glassActAvailable: glassActAvailable)
        let preference = resolved == .none ? [VideoCodec.hevc] : [VideoCodec.av1, VideoCodec.hevc]
        let summary = resolved == .glassAct ? "AV1 (Glass Act) + HEVC" : "HEVC"
        return HostVideoEncoderSuite(
            preference: preference,
            av1FromGlassAct: resolved == .glassAct,
            summary: summary,
            prepare: { done in
                guard resolved == .glassAct else { return }
                HostVideoEncoders.prepare(.glassAct) { ready in
                    done(ready, HostVideoEncoders.glassActReadinessSummary)
                }
            },
            make: { codec, queue in
                HostVideoEncoders(choice: resolved, callbackQueue: queue, glassActAvailable: glassActAvailable)
                    .encoder(forCodec: codec)
            }
        )
    }
}
