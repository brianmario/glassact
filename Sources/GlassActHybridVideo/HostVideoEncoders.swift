public import Foundation
public import GlassActCore
import GlassActGSCVideo
import GlassActWire

/// The Host's video encoders (§4.6): GPU-native 8-bit 4:4:4 `GSC4` (`GSCRegionEncoder`), AV1 from
/// Glass Act's own hybrid encoder (`HybridRegionEncoder`), and hardware VideoToolbox HEVC.
///
/// Preference order is `[GSC4, AV1, HEVC]` where Apple-silicon Metal 3.1 GPUs run them (`GSC4` is
/// gated to 8-bit SDR sessions and clamps transform chroma to `4:2:0` on `< 6 Mbit/s` links while
/// keeping UI screen-content blocks in `4:4:4`; 10-bit/HDR sessions run 10-bit Hybrid AV1 or HEVC
/// Main10). Setting `GLASSACT_NO_GSC4=1` disables `GSC4` on the Host for A/B profiling. Where
/// Apple-silicon GPU encoders can't run (Intel, a paravirtual VM's GPU), the Host offers HEVC alone.
public struct HostVideoEncoders {
    /// Which AV1 encoder the Host runs.
    public enum AV1: Sendable, Equatable {
        /// Glass Act's: macOS 14.4+ and an Apple-silicon GPU (`HybridRegionEncoder.isAvailable`).
        case glassAct
        /// None: no AV1.
        case none
    }

    /// Which `GSC4` 8-bit 4:4:4 encoder the Host runs.
    public enum GSC4: Sendable, Equatable {
        /// Glass Act's GPU-native `GSCRegionEncoder` (macOS 14.4+ `Apple7+` GPU, unless `GLASSACT_NO_GSC4=1`).
        case glassAct
        /// Disabled: AV1 / HEVC only.
        case none
    }

    /// The AV1 this Host runs: the choice, where it can run.
    public let av1: AV1
    /// The `GSC4` encoder this Host runs: the choice, where it can run.
    public let gsc4: GSC4
    /// The engine's codec preference (`HostEngine.videoCodecPreference`).
    public let preference: [UInt8]
    /// The engine's `videoAV1FromGlassAct`.
    public var av1FromGlassAct: Bool { av1 == .glassAct }
    private let callbackQueue: DispatchQueue

    /// `callbackQueue` is the engine's (the VideoRegionEncoder threading contract).
    public init(choice: AV1, gsc4: GSC4 = .glassAct, callbackQueue: DispatchQueue) {
        self.init(
            choice: choice,
            gsc4: gsc4,
            callbackQueue: callbackQueue,
            glassActAvailable: Self.glassActAvailable,
            gsc4Available: Self.gsc4Available
        )
    }

    /// With availability given (tests). When `gsc4Available` is omitted, mirrors `glassActAvailable`.
    public init(
        choice: AV1,
        gsc4: GSC4 = .glassAct,
        callbackQueue: DispatchQueue,
        glassActAvailable: Bool,
        gsc4Available: Bool? = nil
    ) {
        let resolvedGSC4Avail = gsc4Available ?? glassActAvailable
        self.av1 = Self.resolve(choice: choice, glassActAvailable: glassActAvailable)
        self.gsc4 = Self.resolve(gsc4: gsc4, gsc4Available: resolvedGSC4Avail)
        var prefs: [UInt8] = []
        if self.gsc4 == .glassAct { prefs.append(VideoCodec.gsc4) }
        if self.av1 == .glassAct { prefs.append(VideoCodec.av1) }
        prefs.append(VideoCodec.hevc)
        self.preference = prefs
        self.callbackQueue = callbackQueue
    }

    /// The AV1 that runs: the one chosen if it can, else none.
    public static func resolve(choice: AV1, glassActAvailable: Bool) -> AV1 {
        switch choice {
        case .glassAct: glassActAvailable ? .glassAct : .none
        case .none: .none
        }
    }

    /// The `GSC4` encoder that runs: the one chosen if available and not disabled, else none.
    public static func resolve(gsc4: GSC4, gsc4Available: Bool) -> GSC4 {
        switch gsc4 {
        case .glassAct: gsc4Available ? .glassAct : .none
        case .none: .none
        }
    }

    /// Glass Act's AV1 encoder runs here: macOS 14.4+, an Apple-silicon GPU.
    public static var glassActAvailable: Bool {
        HybridRegionEncoder.isAvailable
    }

    /// Glass Act's `GSC4` GPU encoder runs here and `GLASSACT_NO_GSC4=1` is not set.
    public static var gsc4Available: Bool {
        gsc4Available(
            environment: ProcessInfo.processInfo.environment,
            gpuAvailable: GSCRegionEncoder.isAvailable
        )
    }

    /// Evaluates `GLASSACT_NO_GSC4=1` + GPU availability (injectable for deterministic tests).
    public static func gsc4Available(environment: [String: String], gpuAvailable: Bool) -> Bool {
        environment["GLASSACT_NO_GSC4"] != "1" && gpuAvailable
    }

    /// Starts compiling Glass Act's GPU encoder kernels (`HybridRegionEncoder` and `GSCRegionEncoder`),
    /// at launch, when chosen and supported here: until ready, regions start on the next available
    /// codec and upgrade live once compilation completes.
    public static func prepare(
        _ choice: AV1,
        gsc4: GSC4 = .glassAct,
        done: (@Sendable (_ ready: Bool) -> Void)? = nil
    ) {
        let wantAV1 = choice == .glassAct && glassActAvailable
        let wantGSC4 = gsc4 == .glassAct && gsc4Available
        if wantGSC4 {
            GSCRegionEncoder.prepare(done: wantAV1 ? nil : done)
        }
        if wantAV1 {
            HybridRegionEncoder.prepare(done: done)
        }
    }

    /// Starts compiling `GSC4`'s 41 Metal encoder pipelines asynchronously at launch.
    public static func prepareGSC4(
        _ choice: GSC4 = .glassAct,
        done: (@Sendable (_ ready: Bool) -> Void)? = nil
    ) {
        guard choice == .glassAct, gsc4Available else { return }
        GSCRegionEncoder.prepare(done: done)
    }

    /// Short GPU/compile summary once Glass Act's AV1 kernels are ready, for Host status logs.
    public static var glassActReadinessSummary: String? {
        HybridRegionEncoder.readinessSummary
    }

    /// Short GPU/compile summary once Glass Act's `GSC4` kernels are ready, for Host status logs.
    public static var gsc4ReadinessSummary: String? {
        GSCRegionEncoder.readinessSummary
    }

    /// Formatted Metal compiler / pipeline error if `GSC4` warmup failed, for Host status logs.
    public static var gsc4PreparationError: String? {
        GSCRegionEncoder.preparationError
    }

    /// Formats the Host status-log line emitted when `GSCRegionEncoder.prepare` finishes.
    public static func gsc4StatusLine(
        ready: Bool,
        readinessSummary: String?,
        preparationError: String?
    ) -> String {
        if ready {
            let detail = readinessSummary.map { " (\($0))" } ?? ""
            return "GSC4: Glass Act's 4:4:4 encoder ready\(detail)"
        }
        if let err = preparationError?.trimmingCharacters(in: .whitespacesAndNewlines), !err.isEmpty {
            return "GSC4: Glass Act's 4:4:4 encoder didn't start (its kernels didn't compile — \(err))"
        }
        return "GSC4: Glass Act's 4:4:4 encoder didn't start (its kernels didn't compile)"
    }

    /// A region's encoder for a negotiated codec (the engine's `videoEncoderFactory`). Nil for a
    /// codec it doesn't run, and for GPU codecs while their Metal pipelines are still compiling
    /// (`prepare`): the region then starts on the next codec and upgrades live once ready.
    /// If `GSCRegionEncoder.preparationFailed`, returns a `GSCRegionEncoder` whose `start` returns
    /// `false` in O(1) so `HostEngine` immediately marks `gsc4UnavailableForCurrentGrid` and unlocks
    /// 2-region tandem.
    public func encoder(forCodec codec: UInt8) -> (any VideoRegionEncoder)? {
        switch codec {
        case VideoCodec.hevc:
            return VTHEVCRegionEncoder(callbackQueue: callbackQueue)
        case VideoCodec.av1 where av1 == .glassAct:
            guard HybridRegionEncoder.isReady else { return nil }
            return HybridRegionEncoder(callbackQueue: callbackQueue)
        case VideoCodec.gsc4 where gsc4 == .glassAct:
            guard GSCRegionEncoder.isReady || GSCRegionEncoder.preparationFailed else { return nil }
            return GSCRegionEncoder(callbackQueue: callbackQueue)
        default:
            return nil
        }
    }

    /// For status lines: `"HEVC"`, `"AV1 (Glass Act) + HEVC"`, `"GSC4 + AV1 (Glass Act) + HEVC"`.
    public var summary: String {
        switch (gsc4, av1) {
        case (.glassAct, .glassAct): "GSC4 + AV1 (Glass Act) + HEVC"
        case (.glassAct, .none): "GSC4 + HEVC"
        case (.none, .glassAct): "AV1 (Glass Act) + HEVC"
        case (.none, .none): "HEVC"
        }
    }
}

public extension HostVideoEncoderSuite {
    /// Glass Act's default Host video encoder suite (§4.6): GPU-native 8-bit 4:4:4 `GSC4` (unless
    /// `GLASSACT_NO_GSC4=1`), Glass Act's hybrid Metal+Rust AV1 encoder, and hardware HEVC.
    static func glassAct(
        av1: HostVideoEncoders.AV1 = .glassAct,
        gsc4: HostVideoEncoders.GSC4 = .glassAct
    ) -> HostVideoEncoderSuite {
        glassAct(
            av1: av1,
            gsc4: gsc4,
            glassActAvailable: HostVideoEncoders.glassActAvailable,
            gsc4Available: HostVideoEncoders.gsc4Available
        )
    }

    /// With availability given (tests).
    static func glassAct(
        av1: HostVideoEncoders.AV1,
        gsc4: HostVideoEncoders.GSC4 = .glassAct,
        glassActAvailable: Bool,
        gsc4Available: Bool? = nil
    ) -> HostVideoEncoderSuite {
        let resolvedGSC4Avail = gsc4Available ?? glassActAvailable
        let resolvedAV1 = HostVideoEncoders.resolve(choice: av1, glassActAvailable: glassActAvailable)
        let resolvedGSC4 = HostVideoEncoders.resolve(gsc4: gsc4, gsc4Available: resolvedGSC4Avail)
        let proto = HostVideoEncoders(
            choice: resolvedAV1,
            gsc4: resolvedGSC4,
            callbackQueue: .main,
            glassActAvailable: glassActAvailable,
            gsc4Available: resolvedGSC4Avail
        )
        let baseApple7 = Self.detectBaseApple7GPU
            || (resolvedGSC4 == .glassAct && GSCRegionEncoder.isBaseApple7GPU)
            || (resolvedAV1 == .glassAct && HybridRegionEncoder.isAvailable && GSCRegionEncoder.isBaseApple7GPU)
        return HostVideoEncoderSuite(
            preference: proto.preference,
            av1FromGlassAct: proto.av1FromGlassAct,
            summary: proto.summary,
            isBaseApple7GPU: baseApple7,
            prepare: { done in
                if resolvedGSC4 == .glassAct {
                    GSCRegionEncoder.prepare { ready in
                        let line = HostVideoEncoders.gsc4StatusLine(
                            ready: ready,
                            readinessSummary: HostVideoEncoders.gsc4ReadinessSummary,
                            preparationError: HostVideoEncoders.gsc4PreparationError
                        )
                        done(ready, line)
                    }
                }
                if resolvedAV1 == .glassAct {
                    HybridRegionEncoder.prepare { ready in
                        done(ready, HostVideoEncoders.glassActReadinessSummary)
                    }
                }
            },
            prewarm: { width, height in
                if resolvedGSC4 == .glassAct {
                    GSCRegionEncoder.prewarmSession(width: width, height: height)
                }
            },
            releaseIdleResources: {
                if resolvedGSC4 == .glassAct {
                    GSCRegionEncoder.releaseCachedResources()
                }
            },
            make: { codec, queue in
                HostVideoEncoders(
                    choice: resolvedAV1,
                    gsc4: resolvedGSC4,
                    callbackQueue: queue,
                    glassActAvailable: glassActAvailable,
                    gsc4Available: resolvedGSC4Avail
                ).encoder(forCodec: codec)
            }
        )
    }
}
