public import Foundation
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
    private let make: @Sendable (_ codec: UInt8, _ callbackQueue: DispatchQueue) -> (any VideoRegionEncoder)?
    private let prepareHandler: @Sendable (@escaping @Sendable (_ ready: Bool, _ detail: String?) -> Void) -> Void
    private let releaseIdleHandler: @Sendable () -> Void

    public init(
        preference: [UInt8],
        av1FromGlassAct: Bool,
        summary: String,
        videoEnabled: Bool = true,
        prepare: @escaping @Sendable (@escaping @Sendable (_ ready: Bool, _ detail: String?) -> Void) -> Void = { _ in },
        releaseIdleResources: @escaping @Sendable () -> Void = {},
        make: @escaping @Sendable (_ codec: UInt8, _ callbackQueue: DispatchQueue) -> (any VideoRegionEncoder)?
    ) {
        self.preference = preference
        self.av1FromGlassAct = av1FromGlassAct
        self.summary = summary
        self.videoEnabled = videoEnabled
        self.prepareHandler = prepare
        self.releaseIdleHandler = releaseIdleResources
        self.make = make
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

    /// Tile-only mode: no video encoders are offered.
    public static let tileOnly = HostVideoEncoderSuite(
        preference: [],
        av1FromGlassAct: false,
        summary: "none (tile-only)",
        videoEnabled: false,
        make: { _, _ in nil }
    )

    /// Hardware VideoToolbox HEVC only (no AV1). Available everywhere `GlassActCore` builds.
    public static func hevcOnly() -> HostVideoEncoderSuite {
        HostVideoEncoderSuite(
            preference: [VideoCodec.hevc],
            av1FromGlassAct: false,
            summary: "HEVC",
            make: { codec, queue in
                codec == VideoCodec.hevc ? VTHEVCRegionEncoder(callbackQueue: queue) : nil
            }
        )
    }
}
