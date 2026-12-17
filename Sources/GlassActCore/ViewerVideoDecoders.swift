import GlassActWire

/// What a Viewer decodes video regions with, and the video caps it offers for them in HELLO_OK
/// (§3.8, §4.6): one decoder a region, made at its START for the codec the START names.
///
/// AV1 (codec 3) comes from two encoders. A Host with an Apple-silicon GPU runs Glass
/// Act's (the hybrid); older releases ran libaom's. VideoToolbox decodes both, where the Mac or
/// iPad decodes AV1 in hardware (M3 and later); Glass Act's own decoder decodes only the hybrid's
/// toolset. So a Viewer offers `videoAV1` only with VideoToolbox's AV1, and `videoAV1GlassAct`
/// with either decoder, and takes VideoToolbox whenever it has it: a libaom stream can come only
/// to a Viewer that offered `videoAV1`.
///
/// The Rust decoder lives in GlassActAV1Decode, which GlassActCore doesn't link, so a Viewer that
/// has it passes it in (`ViewerVideoDecoders.glassAct(av1:)` there).
public struct ViewerVideoDecoders: Sendable {
    /// The baseline video caps bits for HELLO_OK.
    public let caps: UInt32
    /// Whether the active AV1 decoder handles 10-bit Main Profile (`av1C` `0x4C`) in
    /// `.p3_10` / `.p3HDR10` sessions (`color10Bit` + `videoAV1` / `videoAV1GlassAct`).
    public let supportsAV1_10Bit: Bool
    private let capsForSize: (@Sendable (_ width: Int, _ height: Int) -> UInt32)?
    private let make: @Sendable (UInt8) -> (any VideoRegionDecoder)?

    public init(
        caps: UInt32,
        supportsAV1_10Bit: Bool = true,
        capsForSize: (@Sendable (_ width: Int, _ height: Int) -> UInt32)? = nil,
        decoder: @escaping @Sendable (_ codec: UInt8) -> (any VideoRegionDecoder)?
    ) {
        self.caps = caps
        self.supportsAV1_10Bit = supportsAV1_10Bit
        self.capsForSize = capsForSize
        make = decoder
    }

    /// Video caps bits for a session of `(width, height)` pixels and bit depth (`tenBit`):
    /// omits `videoGSC4` when a large 5K/6K canvas exceeds the device's Metal working-set
    /// budget or when `tenBit` is true, and omits AV1 bits on 10-bit sessions if the active
    /// AV1 decoder does not decode 10-bit Main Profile (`!supportsAV1_10Bit`).
    public func caps(forWidth width: Int, height: Int, tenBit: Bool = false) -> UInt32 {
        var resolved = capsForSize?(width, height) ?? caps
        if tenBit {
            resolved &= ~WireCaps.videoGSC4
            if !supportsAV1_10Bit {
                resolved &= ~(WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                    | WireCaps.videoReducedFrames | WireCaps.videoMultiRegion)
            }
        }
        return resolved
    }

    /// A new decoder for a region of `codec`, nil for a codec this Viewer doesn't decode.
    public func decoder(forCodec codec: UInt8) -> (any VideoRegionDecoder)? { make(codec) }

    /// HEVC from `hardware` (VideoToolbox); AV1 too when the user opted in (`av1`): from
    /// `hardware` where it decodes AV1 (`hardwareAV1`), any encoder's, else from `glassActAV1`,
    /// Glass Act's encoder's only; and 8-bit 4:4:4 `GSC4` (`videoGSC4`) when `gsc4` is true and
    /// `gsc4Decoder` is supplied (optionally filtered per session size via `gsc4FitsSize`).
    /// Reduced frames (`videoReducedFrames`) with VideoToolbox's AV1, and with `glassActAV1` where
    /// it shows them for less than a full-size frame (`glassActReducedFrames`).
    /// 10-bit AV1 (`supportsAV1_10Bit`, advertised on 10-bit sessions via `color10Bit` +
    /// `videoAV1`/`videoAV1GlassAct`) when `hardwareAV1 && (hardwareAV1TenBit ?? hardwareAV1)` or
    /// when falling back to `glassActAV1` (`OwnAV1RegionDecoder`).
    public static func offer(av1: Bool, hardwareAV1: Bool,
                             hardwareAV1TenBit: Bool? = nil,
                             hardware: @escaping @Sendable () -> any VideoRegionDecoder,
                             glassActAV1: (@Sendable () -> any VideoRegionDecoder)?,
                             glassActReducedFrames: Bool = false,
                             gsc4: Bool = false,
                             gsc4Decoder: (@Sendable () -> any VideoRegionDecoder)? = nil,
                             gsc4FitsSize: (@Sendable (_ width: Int, _ height: Int) -> Bool)? = nil) -> ViewerVideoDecoders {
        let av1Decoder: (@Sendable () -> any VideoRegionDecoder)? = !av1 ? nil : hardwareAV1 ? hardware : glassActAV1
        let activeGSC4Decoder: (@Sendable () -> any VideoRegionDecoder)? = gsc4 ? gsc4Decoder : nil
        let hwTenBit = hardwareAV1TenBit ?? hardwareAV1
        let supportsAV1_10Bit = av1 && ((hardwareAV1 && hwTenBit) || (!hardwareAV1 && glassActAV1 != nil))
        var caps = WireCaps.videoHEVC
        if av1Decoder != nil { caps |= WireCaps.videoAV1GlassAct }
        if activeGSC4Decoder != nil { caps |= WireCaps.videoGSC4 }
        // reduced frames: VideoToolbox scales them for free (8.8 ms a 5K frame against 10.1 at
        // full size); Glass Act's decoder with its own upscaler (BENCHMARKS "Glass Act's decoder
        // scales reduced frames up itself"). Hardware HEVC + hardware AV1 also advertise
        // `videoMultiRegion` for concurrent 2-slot native Metal compositing (§4.6, §5).
        if av1 && hardwareAV1 { caps |= WireCaps.videoAV1 | WireCaps.videoReducedFrames | WireCaps.videoMultiRegion }
        if av1 && !hardwareAV1 && glassActAV1 != nil && glassActReducedFrames { caps |= WireCaps.videoReducedFrames }
        let baseCaps = caps
        let sizeFilter: (@Sendable (Int, Int) -> UInt32)? = if activeGSC4Decoder != nil, let fits = gsc4FitsSize {
            { w, h in fits(w, h) ? baseCaps : (baseCaps & ~WireCaps.videoGSC4) }
        } else {
            nil
        }
        return ViewerVideoDecoders(
            caps: baseCaps,
            supportsAV1_10Bit: supportsAV1_10Bit,
            capsForSize: sizeFilter
        ) { codec in
            switch codec {
            case VideoCodec.hevc: hardware()
            case VideoCodec.av1: av1Decoder?()
            case VideoCodec.gsc4: activeGSC4Decoder?()
            default: nil
            }
        }
    }

    /// VideoToolbox alone: HEVC, and AV1 when the user opted in and this Mac or iPad decodes it in
    /// hardware. What a Viewer without Glass Act's decoder offers.
    public static func videoToolbox(av1: Bool) -> ViewerVideoDecoders {
        offer(av1: av1, hardwareAV1: VTRegionDecoder.canDecodeAV1,
              hardwareAV1TenBit: VTRegionDecoder.canDecodeAV1_10Bit,
              hardware: { VTRegionDecoder() }, glassActAV1: nil)
    }
}
