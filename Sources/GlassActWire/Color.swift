/// §3.8. Additive color capabilities: Display P3 wide gamut, 10-bit `RGB10A2`
/// (`pixfmt = 2`) with HEVC Main10 / P010, and Display P3 PQ HDR/EDR.
extension WireCaps {
    /// Display P3 gamut (§3.2, §3.8). With `pixfmt = 1`, 8-bit BGRA pixels use
    /// Display P3 instead of sRGB (zero bandwidth overhead). With `pixfmt = 2`,
    /// 10-bit `RGB10A2` pixels use Display P3.
    public static let colorP3: UInt32 = 1 << 17
    /// 10-bit `PixelFormat.rgb10a2` (`pixfmt = 2`, `'l10r'` `A2R10G10B10 LE`)
    /// lossless tiles and 10-bit HEVC (`Main10` / `P010`) video (§3.2, §3.8).
    /// Requires `colorP3`.
    public static let color10Bit: UInt32 = 1 << 18
    /// Display P3 PQ HDR (`CGColorSpace.displayP3_PQ`, ST 2084 PQ with 203-nit
    /// SDR reference white) carried in `pixfmt = 2` (`RGB10A2` + HEVC Main10 PQ,
    /// §3.2, §3.8). Requires `colorP3` and `color10Bit`.
    public static let colorHDR: UInt32 = 1 << 19
    /// Mask of all color capability bits.
    public static let colorAll: UInt32 = colorP3 | color10Bit | colorHDR
    /// Viewer → host in `HELLO_OK`: the viewer decodes 8+2 bit-split 10-bit VP8L
    /// lossless tiles (`Opcode.webpl10 = 0x0D`, top-level and inside `DELTA`/`CACHE`),
    /// striped 10-bit lossless keyframes (`KeyframeCodec.webpl10Striped = 4`), and
    /// MSB8 striped 10-bit lossy cold-start first paints
    /// (`KeyframeCodec.webpLossy10Striped = 5`, §3.4, §3.7, §3.8).
    /// Only the viewer's bit matters: older 10-bit Viewers omit it and receive
    /// `LZ4`/`LZBITMAP` tiles without 10-bit lossy first paint.
    public static let webpl10: UInt32 = 1 << 25
}

/// Active session pixel format and color space (§3.2, §3.8).
public enum ColorMode: UInt8, Equatable, Hashable, Sendable, CaseIterable, CustomStringConvertible {
    /// `pixfmt = 1`, 8-bit BGRA sRGB (default for older peers and sRGB displays).
    case sRGB8 = 0
    /// `pixfmt = 1` + `WireCaps.colorP3`, 8-bit BGRA Display P3 SDR.
    case p3_8 = 1
    /// `pixfmt = 2` + `WireCaps.colorP3 | WireCaps.color10Bit`, 10-bit RGB10A2 Display P3 SDR.
    case p3_10 = 2
    /// `pixfmt = 2` + `WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.colorHDR`,
    /// 10-bit RGB10A2 Display P3 PQ HDR (ST 2084, 203-nit SDR reference white).
    case p3HDR10 = 3

    /// Wire `HELLO.pixfmt` byte (§3.2).
    public var pixelFormat: UInt8 {
        is10Bit ? PixelFormat.rgb10a2 : PixelFormat.bgra8sRGB
    }

    public var is10Bit: Bool { self == .p3_10 || self == .p3HDR10 }
    public var isWideGamut: Bool { self != .sRGB8 }
    public var isHDR: Bool { self == .p3HDR10 }

    /// Exact `WireCaps` bits representing this active color mode.
    public var requiredCaps: UInt32 {
        switch self {
        case .sRGB8: 0
        case .p3_8: WireCaps.colorP3
        case .p3_10: WireCaps.colorP3 | WireCaps.color10Bit
        case .p3HDR10: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.colorHDR
        }
    }

    /// Next lower color tier for graceful capture or hardware fallback.
    public var fallback: ColorMode? {
        switch self {
        case .p3HDR10: .p3_10
        case .p3_10: .p3_8
        case .p3_8: .sRGB8
        case .sRGB8: nil
        }
    }

    public var description: String {
        switch self {
        case .sRGB8: "sRGB 8-bit"
        case .p3_8: "Display P3 8-bit"
        case .p3_10: "Display P3 10-bit"
        case .p3HDR10: "Display P3 HDR (10-bit PQ)"
        }
    }

    /// Highest color mode supported by both peers.
    public static func negotiate(hostCaps: UInt32, viewerCaps: UInt32) -> ColorMode {
        let common = hostCaps & viewerCaps
        if common & WireCaps.colorAll == WireCaps.colorAll { return .p3HDR10 }
        if common & (WireCaps.colorP3 | WireCaps.color10Bit) == (WireCaps.colorP3 | WireCaps.color10Bit) {
            return .p3_10
        }
        if common & WireCaps.colorP3 != 0 { return .p3_8 }
        return .sRGB8
    }

    /// Resolves the active `ColorMode` from a Host `HELLO` (`pixfmt` + `hostCaps`)
    /// given the Viewer's own requested color capability bits. Returns `nil` when
    /// `pixfmt` is unsupported or was not negotiated (e.g. `rgb10a2` without `color10Bit`).
    public static func fromHello(pixfmt: UInt8, hostCaps: UInt32, viewerRequestedCaps: UInt32) -> ColorMode? {
        let common = hostCaps & viewerRequestedCaps
        switch pixfmt {
        case PixelFormat.bgra8sRGB:
            return common & WireCaps.colorP3 != 0 ? .p3_8 : .sRGB8
        case PixelFormat.rgb10a2:
            guard common & (WireCaps.colorP3 | WireCaps.color10Bit) == (WireCaps.colorP3 | WireCaps.color10Bit) else {
                return nil
            }
            return common & WireCaps.colorHDR != 0 ? .p3HDR10 : .p3_10
        default:
            return nil
        }
    }
}

/// Viewer color preference (§3.2, §3.8). Raw integer values match persisted
/// `ConnectionSettings` and `UserDefaults` storage.
public enum ColorPreference: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// Automatic Display P3 8-bit on P3 displays (zero extra bandwidth); sRGB on sRGB displays.
    case automatic = 0
    /// Opt-in 10-bit Display P3 SDR (`RGB10A2` tiles + HEVC Main10 / P010).
    case tenBit = 1
    /// Opt-in 10-bit Display P3 PQ HDR/EDR when both Host and Viewer display support EDR;
    /// degrades cleanly to 10-bit SDR → Display P3 8-bit → sRGB.
    case hdr = 2

    public var id: Int { rawValue }

    public var title: String {
        switch self {
        case .automatic: "Automatic (Display P3)"
        case .tenBit: "10-bit Color"
        case .hdr: "HDR"
        }
    }

    /// Color capability bits a Viewer with this preference should advertise given
    /// its destination display's gamut and EDR headroom.
    public func requestedCaps(displaySupportsP3: Bool, displaySupportsEDR: Bool) -> UInt32 {
        guard displaySupportsP3 else { return 0 }
        switch self {
        case .automatic:
            return WireCaps.colorP3
        case .tenBit:
            return WireCaps.colorP3 | WireCaps.color10Bit
        case .hdr:
            return WireCaps.colorP3 | WireCaps.color10Bit | (displaySupportsEDR ? WireCaps.colorHDR : 0)
        }
    }
}
