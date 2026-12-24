public import Foundation
import GlassActCodec
import GlassActWire

/// What a Host encodes video regions with (§4.6, #42): hardware HEVC, plus an
/// optional AV1 encoder (e.g. Glass Act's `HybridRegionEncoder` in
/// `GlassActHybridVideo`, which `GlassActCore` and `GlassActShare` don't link).
///
/// Mirrors `ViewerVideoDecoders` on the Host side: apps and embedders pass a
/// `HostVideoEncoderSuite` into the sharing stack (`.glassAct(...)` from
/// `GlassActHybridVideo`, `.hevcOnly()`, or `.tileOnly`).
public struct HostVideoEncoderSuite: Sendable {
    /// Codec preference for `HostEngine.videoCodecPreference` (`[]` for tile-only).
    public let preference: [UInt8]
    /// Whether AV1 frames come from Glass Act's own encoder (`HostEngine.videoAV1FromGlassAct`).
    public let av1FromGlassAct: Bool
    /// Human-readable summary for status lines (e.g. `"HEVC"`, `"AV1 (Glass Act) + HEVC"`).
    public let summary: String
    /// Whether video encoding is enabled (`false` → `HostEngine` gets `videoEncoderFactory: nil`).
    public let videoEnabled: Bool
    /// True when the Host runs on a base `Apple7` GPU (`7/8`-core M1 with `<= 4` P-cores), where
    /// `>= 3.0 MP` Retina/4K+ video regions prefer the dedicated Apple Media Engine (`VTHEVCRegionEncoder`).
    public let isBaseApple7GPU: Bool
    private let make: @Sendable (_ codec: UInt8, _ callbackQueue: DispatchQueue) -> (any VideoRegionEncoder)?
    private let prepareHandler: @Sendable (@escaping @Sendable (_ ready: Bool, _ detail: String?) -> Void) -> Void
    private let prewarmHandler: @Sendable (_ width: Int, _ height: Int) -> Void
    private let releaseIdleHandler: @Sendable () -> Void

    public init(
        preference: [UInt8],
        av1FromGlassAct: Bool,
        summary: String,
        videoEnabled: Bool = true,
        isBaseApple7GPU: Bool = false,
        prepare: @escaping @Sendable (@escaping @Sendable (_ ready: Bool, _ detail: String?) -> Void) -> Void = { _ in },
        prewarm: @escaping @Sendable (_ width: Int, _ height: Int) -> Void = { _, _ in },
        releaseIdleResources: @escaping @Sendable () -> Void = {},
        make: @escaping @Sendable (_ codec: UInt8, _ callbackQueue: DispatchQueue) -> (any VideoRegionEncoder)?
    ) {
        self.preference = preference
        self.av1FromGlassAct = av1FromGlassAct
        self.summary = summary
        self.videoEnabled = videoEnabled
        self.isBaseApple7GPU = isBaseApple7GPU
        self.prepareHandler = prepare
        self.prewarmHandler = prewarm
        self.releaseIdleHandler = releaseIdleResources
        self.make = make
    }

    /// Asynchronously pre-allocates exact-size GPU video encoder resources when target geometry
    /// becomes known (e.g. during `VirtualDisplay` bring-up) so first-frame `formRegion` avoids cold allocation.
    public func prewarm(width: Int, height: Int) {
        guard videoEnabled else { return }
        prewarmHandler(width, height)
    }

    /// Releases any pooled GPU encoder working-set buffers when a session disconnects.
    public func releaseIdleResources() {
        releaseIdleHandler()
    }

    /// Creates a region encoder for `codec` whose callbacks run on `callbackQueue`.
    /// Returns `nil` for unsupported codecs or when `videoEnabled` is false.
    public func encoder(forCodec codec: UInt8, callbackQueue: DispatchQueue) -> (any VideoRegionEncoder)? {
        guard videoEnabled else { return nil }
        return make(codec, callbackQueue)
    }

    /// Returns the `HostEngine.videoEncoderFactory` closure bound to `callbackQueue`,
    /// or `nil` when `videoEnabled` is false (tile-only mode).
    public func factory(callbackQueue: DispatchQueue) -> ((UInt8) -> (any VideoRegionEncoder)?)? {
        guard videoEnabled else { return nil }
        let make = self.make
        return { codec in make(codec, callbackQueue) }
    }

    /// Starts any asynchronous one-time encoder warm-up (e.g. Metal AV1 shader compilation).
    public func prepare(done: (@Sendable (_ ready: Bool, _ detail: String?) -> Void)? = nil) {
        guard videoEnabled else { return }
        prepareHandler(done ?? { _, _ in })
    }

    /// Hardware detection for base `Apple7` GPUs (`7/8`-core M1 with `<= 4` P-cores) on macOS.
    public static var detectBaseApple7GPU: Bool {
        #if os(macOS)
        MetalVP8LTileEncoder.isBaseApple7GPU
        #else
        false
        #endif
    }

    /// Tile-only mode: no video encoders are offered.
    public static let tileOnly = HostVideoEncoderSuite(
        preference: [],
        av1FromGlassAct: false,
        summary: "none (tile-only)",
        videoEnabled: false,
        isBaseApple7GPU: detectBaseApple7GPU,
        make: { _, _ in nil }
    )

    /// Hardware VideoToolbox HEVC only (no AV1). Available everywhere `GlassActCore` builds.
    public static func hevcOnly() -> HostVideoEncoderSuite {
        HostVideoEncoderSuite(
            preference: [VideoCodec.hevc],
            av1FromGlassAct: false,
            summary: "HEVC",
            isBaseApple7GPU: detectBaseApple7GPU,
            make: { codec, queue in
                codec == VideoCodec.hevc ? VTHEVCRegionEncoder(callbackQueue: queue) : nil
            }
        )
    }
}
