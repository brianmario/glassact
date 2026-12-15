import CoreGraphics
import Foundation
import GlassActCore
@testable import GlassActSession
import GlassActWire
import ImageIO
import QuartzCore
import Testing

@Suite struct ColorSessionTests {
    private static func packRGB10A2(r: UInt32, g: UInt32, b: UInt32, a: UInt32 = 3) -> UInt32 {
        ((a & 0x3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)
    }

    private static func make10BitPixels(width: Int, height: Int, r: UInt32, g: UInt32, b: UInt32) -> [UInt8] {
        let word = packRGB10A2(r: r, g: g, b: b).littleEndian
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        bytes.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for i in 0..<w.count { w[i] = word }
        }
        return bytes
    }

    @Test func screenFrameImageAndPNGPreserveColorSpaceAnd16BitDepth() throws {
        // 1. 8-bit Display P3
        let p3Bytes = [UInt8](repeating: 180, count: 64 * 48 * 4)
        let p3Frame = ScreenFrame(width: 64, height: 48, bgra: p3Bytes, colorMode: .p3_8)
        let p3Img = try #require(p3Frame.image())
        #expect(p3Img.bitsPerComponent == 8)
        #expect(p3Img.colorSpace?.name == CGColorSpace.displayP3)

        // 2. 10-bit Display P3 SDR & Display P3 PQ HDR -> 16-bit RGBA CGImage + 16-bit PNG
        for (mode, expectedSpace) in [
            (ColorMode.p3_10, CGColorSpace.displayP3),
            (ColorMode.p3HDR10, CGColorSpace.displayP3_PQ),
        ] {
            let r10: UInt32 = 594
            let g10: UInt32 = 769
            let b10: UInt32 = 129
            let pixels = Self.make10BitPixels(width: 64, height: 48, r: r10, g: g10, b: b10)
            let frame = ScreenFrame(width: 64, height: 48, bgra: pixels, colorMode: mode)
            let img = try #require(frame.image())
            #expect(img.bitsPerComponent == 16)
            #expect(img.bitsPerPixel == 64)
            #expect(img.colorSpace?.name == expectedSpace)

            // Verify exact 10-bit -> 16-bit bit-replication unpacking in the CGImage backing data.
            let rawData = try #require(img.dataProvider?.data as Data?)
            rawData.withUnsafeBytes { buf in
                let px = buf.bindMemory(to: UInt16.self)
                #expect(px[0] == UInt16((r10 << 6) | (r10 >> 4)))
                #expect(px[1] == UInt16((g10 << 6) | (g10 >> 4)))
                #expect(px[2] == UInt16((b10 << 6) | (b10 >> 4)))
                #expect(px[3] == 0xFFFF)
            }

            // Full-size and downscaled PNG exports preserve 16-bit depth and color space.
            for (outW, outH) in [(64, 48), (32, 24)] {
                let png = try #require(ImageEncoding.png(img, outWidth: outW, outHeight: outH))
                let src = try #require(CGImageSourceCreateWithData(png as CFData, nil))
                let decoded = try #require(CGImageSourceCreateImageAtIndex(src, 0, nil))
                #expect(decoded.bitsPerComponent == 16)
                #expect(decoded.colorSpace?.name == expectedSpace)
                #expect(decoded.width == outW && decoded.height == outH)
            }
        }
    }

    @Test func hostThumbnailHandlesTenBitIsBlankAndJPEGConversion() throws {
        // Near-black 10-bit frame (channels <= 16) counts as blank -> encodeJPEG returns nil.
        let dark = ScreenFrame(
            width: 128, height: 80,
            bgra: Self.make10BitPixels(width: 128, height: 80, r: 10, g: 12, b: 16),
            colorMode: .p3_10
        )
        #expect(HostThumbnail.encodeJPEG(from: dark) == nil)

        // Bright 10-bit frame (channel > 16) is non-blank and encodes to an 8-bit JPEG thumbnail.
        for mode in [ColorMode.p3_10, .p3HDR10] {
            let bright = ScreenFrame(
                width: 128, height: 80,
                bgra: Self.make10BitPixels(width: 128, height: 80, r: 600, g: 400, b: 200),
                colorMode: mode
            )
            let jpeg = try #require(HostThumbnail.encodeJPEG(from: bright))
            #expect(!jpeg.isEmpty)
            let src = try #require(CGImageSourceCreateWithData(jpeg as CFData, nil))
            let decoded = try #require(CGImageSourceCreateImageAtIndex(src, 0, nil))
            #expect(decoded.bitsPerComponent == 8)
            #expect(decoded.width == 128 && decoded.height == 80)
        }
    }

    @Test func savedHostsPersistsColorSettingsAndDecodesLegacyJSON() throws {
        let fp = String(repeating: "c", count: 64)
        var ledger = SavedHostsLedger()
        let settings = ConnectionSettings(colorPreference: ColorPreference.hdr.rawValue)

        let firstRes = ledger.recordConnection(
            host: "xdr-mac.local", port: 4433, fingerprint: fp,
            settings: settings, hostSupports10Bit: true, hostSupportsHDR: false,
            now: Date(timeIntervalSince1970: 100)
        )
        let first = try #require(firstRes)
        #expect(first.host.settings.colorPreference == ColorPreference.hdr.rawValue)
        #expect(first.host.hostSupports10Bit == true)
        #expect(first.host.hostSupportsHDR == false)

        // Reconnect without observing new capability values preserves previously recorded flags.
        let secondRes = ledger.recordConnection(
            host: "100.64.0.22", port: 4433, fingerprint: fp,
            settings: .standard, updateSettings: false,
            hostSupports10Bit: nil, hostSupportsHDR: nil,
            now: Date(timeIntervalSince1970: 200)
        )
        let second = try #require(secondRes)
        #expect(second.host.hostSupports10Bit == true)
        #expect(second.host.hostSupportsHDR == false)

        // Host gains HDR display -> flag updates to true.
        let thirdRes = ledger.recordConnection(
            host: "xdr-mac.local", port: 4433, fingerprint: fp,
            settings: .standard, updateSettings: false,
            hostSupports10Bit: true, hostSupportsHDR: true,
            now: Date(timeIntervalSince1970: 300)
        )
        let third = try #require(thirdRes)
        #expect(third.host.hostSupportsHDR == true)

        // Legacy JSON written before colorPreference / hostSupports10Bit / hostSupportsHDR existed.
        let legacyJSON = """
        {
          "id": "22222222-3333-4444-5555-666666666666",
          "name": "Pre-Color Mac",
          "hasCustomName": false,
          "pinnedKey": "",
          "preferredAddress": { "host": "old.local", "port": 4433 },
          "knownAddresses": [{ "host": "old.local", "port": 4433 }],
          "deviceKind": "macDesktop",
          "isPinned": false,
          "settings": { "shareMode": 0, "resolution": 1, "videoAV1": false }
        }
        """
        let decoded = try JSONDecoder().decode(SavedHost.self, from: Data(legacyJSON.utf8))
        #expect(decoded.settings.colorPreference == ColorPreference.automatic.rawValue)
        #expect(decoded.hostSupports10Bit == nil)
        #expect(decoded.hostSupportsHDR == nil)
    }

    @MainActor @Test func metalCanvasTargetConfiguresLayerForEveryColorMode() throws {
        guard MetalCanvasRenderer.device != nil else { return }
        let parent = CALayer()
        let target = try #require(MetalCanvasTarget(parent: parent, colorMode: .sRGB8))
        #expect(target.layer.pixelFormat == .bgra8Unorm)
        #expect(target.layer.colorspace?.name == CGColorSpace.sRGB)
        #expect(!target.layer.wantsExtendedDynamicRangeContent)
        #expect(target.layer.edrMetadata == nil)

        target.configure(colorMode: .p3_8)
        #expect(target.layer.pixelFormat == .bgra8Unorm)
        #expect(target.layer.colorspace?.name == CGColorSpace.displayP3)
        #expect(!target.layer.wantsExtendedDynamicRangeContent)

        target.configure(colorMode: .p3_10)
        #if os(macOS)
        #expect(target.layer.pixelFormat == .bgr10a2Unorm)
        #else
        #expect(target.layer.pixelFormat == .rgba16Float)
        #endif
        #expect(target.layer.colorspace?.name == CGColorSpace.displayP3)
        #expect(!target.layer.wantsExtendedDynamicRangeContent)

        target.configure(colorMode: .p3HDR10)
        #expect(target.layer.pixelFormat == .rgba16Float)
        #expect(target.layer.colorspace?.name == CGColorSpace.extendedLinearDisplayP3)
        #expect(target.layer.wantsExtendedDynamicRangeContent)
        if CAEDRMetadata.isAvailable {
            #expect(target.layer.edrMetadata != nil)
        }

        target.configure(colorMode: .sRGB8)
        #expect(target.layer.pixelFormat == .bgra8Unorm)
        #expect(target.layer.colorspace?.name == CGColorSpace.sRGB)
        #expect(!target.layer.wantsExtendedDynamicRangeContent)
        #expect(target.layer.edrMetadata == nil)
    }

    @Test func viewerSessionVideoToolboxDecodersAdvertiseTenBitAV1MatchingHardwareProbe() {
        let off = ViewerVideoDecoders.videoToolbox(av1: false)
        #expect(off.caps & WireCaps.videoAV1_10Bit == 0)
        let on = ViewerVideoDecoders.videoToolbox(av1: true)
        #expect((on.caps & WireCaps.videoAV1_10Bit != 0) == VTRegionDecoder.canDecodeAV1_10Bit)
    }
}
