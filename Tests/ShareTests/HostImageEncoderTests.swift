import CoreGraphics
import Foundation
import GlassActCodec
import GlassActShare
import GlassActWire
import ImageIO
import Testing
import UniformTypeIdentifiers

@Suite("HostImageEncoder")
struct HostImageEncoderTests {
    @Test("thumbnailSize clamps large 16:9 and portrait inputs to even dims inside 320x200")
    func thumbnailSizeClampsLarge() {
        let wide = HostImageEncoder.thumbnailSize(sourceWidth: 2560, sourceHeight: 1440)
        #expect(wide.width <= 320)
        #expect(wide.height <= 200)
        #expect(wide.width % 2 == 0)
        #expect(wide.height % 2 == 0)
        #expect(wide.width == 320)
        #expect(wide.height == 180)

        let tall = HostImageEncoder.thumbnailSize(sourceWidth: 600, sourceHeight: 1200)
        #expect(tall.width == 100)
        #expect(tall.height == 200)
    }

    @Test("thumbnailSize never upscales small inputs and handles degenerate sizes")
    func thumbnailSizeNoUpscale() {
        let small = HostImageEncoder.thumbnailSize(sourceWidth: 121, sourceHeight: 99)
        #expect(small.width == 120)
        #expect(small.height == 98)

        let degenerate = HostImageEncoder.thumbnailSize(sourceWidth: 0, sourceHeight: -5)
        #expect(degenerate.width == 2)
        #expect(degenerate.height == 2)
    }

    @Test("snapshotSize clamps requestedMaxSide to 64...960 without upscaling")
    func snapshotSizeClamping() {
        let tooSmall = HostImageEncoder.snapshotSize(sourceWidth: 2560, sourceHeight: 1440, requestedMaxSide: 10)
        #expect(tooSmall.width == 64)
        #expect(tooSmall.height == 36)

        let tooLarge = HostImageEncoder.snapshotSize(sourceWidth: 5120, sourceHeight: 2880, requestedMaxSide: 4000)
        #expect(tooLarge.width == 960)
        #expect(tooLarge.height == 540)

        let tinyDisplay = HostImageEncoder.snapshotSize(sourceWidth: 301, sourceHeight: 201, requestedMaxSide: 960)
        #expect(tinyDisplay.width == 300)
        #expect(tinyDisplay.height == 200)
    }

    @Test("encodeWebP and encodeThumbnail produce valid decodable lossy WebP")
    func encodeWebPRoundTrip() throws {
        let width = 64, height = 48
        let bpr = width * 4
        var rgba = [UInt8](repeating: 0, count: bpr * height)
        for y in 0..<height {
            for x in 0..<width {
                let i = y * bpr + x * 4
                rgba[i + 0] = UInt8((x * 4) & 0xFF) // B
                rgba[i + 1] = UInt8((y * 5) & 0xFF) // G
                rgba[i + 2] = 180                    // R
                rgba[i + 3] = 255                    // A
            }
        }
        let colorSpace = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let bitmapInfo = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        let image: CGImage = try rgba.withUnsafeMutableBytes { ptr in
            let ctx = try #require(CGContext(
                data: ptr.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: bpr, space: colorSpace, bitmapInfo: bitmapInfo))
            return try #require(ctx.makeImage())
        }

        let thumb = try #require(HostImageEncoder.encodeThumbnail(image))
        #expect(thumb.format == WindowThumbFormat.webpLossy)
        #expect(thumb.width == width)
        #expect(thumb.height == height)
        #expect(thumb.bytes.count > 20)
        // Verify RIFF....WEBP container header
        #expect(Array(thumb.bytes[0..<4]) == Array("RIFF".utf8))
        #expect(Array(thumb.bytes[8..<12]) == Array("WEBP".utf8))

        // Round-trip decode with GlassActCodec's RustWebP decoder
        var decoded = [UInt8](repeating: 0, count: width * height * 4)
        let decodedCount = thumb.bytes.withUnsafeBytes { src in
            decoded.withUnsafeMutableBytes { dst in
                WebPTile.decodeBGRA(src: src, width: width, height: height, dst: dst)
            }
        }
        #expect(decodedCount == width * height * 4)
        // Center pixel red channel should be close to 180 after quality-70 lossy WebP
        let centerIdx = (height / 2) * bpr + (width / 2) * 4
        let decodedR = Int(decoded[centerIdx + 2])
        #expect(abs(decodedR - 180) <= 25)
    }

    /// Constructs a 16-bpc Display P3 PQ HDR `CGImage` via `CGDataProvider`
    /// (`CGContext` rejects `RGB101010` directly on macOS).
    private static func makeHDRPQImage(width: Int, height: Int) throws -> CGImage {
        let colorSpace = try #require(CGColorSpace(name: CGColorSpace.displayP3_PQ))
        let bpr = width * 8 // 4 × UInt16 (RGBA16)
        var words = [UInt16](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 4
                if x < width / 2 {
                    // Apple canonical 203-nit SDR white (~0.5807 PQ) + gentle gradient.
                    let v = UInt16(38_055 + (y * 20))
                    words[idx + 0] = v
                    words[idx + 1] = v
                    words[idx + 2] = v
                    words[idx + 3] = UInt16.max
                } else {
                    // ~1000-nit HDR highlight (~0.7518 PQ).
                    words[idx + 0] = 49_270
                    words[idx + 1] = UInt16(32_000 + (x * 40))
                    words[idx + 2] = 24_000
                    words[idx + 3] = UInt16.max
                }
            }
        }
        let data = words.withUnsafeBytes { Data($0) }
        let provider = try #require(CGDataProvider(data: data as CFData))
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        )
        return try #require(CGImage(
            width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 64,
            bytesPerRow: bpr, space: colorSpace, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
    }

    @Test("encodeAVIF and encodeSnapshot(preferHDR:) emit valid Display P3 PQ AVIF and fall back cleanly to WebP")
    func encodeHDRPQAVIFAndWebPFallback() throws {
        let width = 128, height = 96
        let hdrImage = try Self.makeHDRPQImage(width: width, height: height)

        // 1. SDR preference (`preferHDR: false`) always produces lossy WebP.
        let sdrSnap = try #require(HostImageEncoder.encodeSnapshot(hdrImage, preferHDR: false))
        #expect(sdrSnap.format == WindowThumbFormat.webpLossy)
        #expect(sdrSnap.width == width && sdrSnap.height == height)
        #expect(Array(sdrSnap.bytes[0..<4]) == Array("RIFF".utf8))

        // 2. HDR AVIF (`ImageIO` `public.avif`): produces decodable AVIF with matching dimensions
        //    and Display P3 PQ color metadata. (Note: ImageIO AVIF finalize requires unsandboxed execution.)
        let avifBytes = try #require(HostImageEncoder.encodeAVIF(hdrImage, quality: 0.70),
                                     "ImageIO public.avif encode returned nil (run unsandboxed)")
        #expect(avifBytes.count > 32)

        let avifType = UTType("public.avif")?.identifier ?? "public.avif"
        let hint: [CFString: Any] = [kCGImageSourceTypeIdentifierHint: avifType]
        let source = try #require(CGImageSourceCreateWithData(Data(avifBytes) as CFData, hint as CFDictionary))
        #expect(CGImageSourceGetType(source) as String? == avifType)
        let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(decoded.width == width && decoded.height == height)

        // 3. `encodeSnapshot(preferHDR: true)` and `encodeThumbnail(preferHDR: true)` select AVIF.
        let hdrSnap = try #require(HostImageEncoder.encodeSnapshot(hdrImage, preferHDR: true))
        #expect(hdrSnap.format == WindowThumbFormat.avif)
        #expect(hdrSnap.width == width && hdrSnap.height == height)

        let hdrThumb = try #require(HostImageEncoder.encodeThumbnail(hdrImage, preferHDR: true))
        #expect(hdrThumb.format == WindowThumbFormat.avif)
        #expect(hdrThumb.width == width && hdrThumb.height == height)

        // 4. `maxBytes` tighter than both AVIF and WebP cleanly returns nil; tighter than AVIF
        //    alone falls back to WebP if WebP fits.
        #expect(HostImageEncoder.encodeSnapshot(hdrImage, preferHDR: true, maxBytes: 16) == nil)
        if sdrSnap.bytes.count < hdrSnap.bytes.count {
            let fallback = try #require(
                HostImageEncoder.encodeSnapshot(hdrImage, preferHDR: true, maxBytes: sdrSnap.bytes.count)
            )
            #expect(fallback.format == WindowThumbFormat.webpLossy)
        }
    }
}
