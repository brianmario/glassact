import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
import GlassActCodec

/// Standalone lossy WebP still encoding (`WebPTile.encodeLossyBytes`) used for
/// window/display thumbnails and overview snapshots (§4.10).
@Suite struct WebPImageTests {
    @Test func encodeLossyBytesDecodesInRustWebPAndImageIO() throws {
        let w = 240, h = 136
        let stride = w * 4 + 32 // padded row stride
        var bgra = [UInt8](repeating: 0xEE, count: stride * h)
        for y in 0..<h {
            for x in 0..<w {
                let o = y * stride + x * 4
                bgra[o] = UInt8((x * 255) / w)         // B
                bgra[o + 1] = UInt8((y * 255) / h)     // G
                bgra[o + 2] = UInt8(((x + y) * 127) / (w + h)) // R
                bgra[o + 3] = 0xFF                     // A
            }
        }
        let encoded = try #require(bgra.withUnsafeBytes {
            WebPTile.encodeLossyBytes(src: $0, width: w, height: h, bytesPerRow: stride, quality: 65)
        })
        // Standalone RIFF/WEBP container
        #expect(encoded.count >= 12)
        #expect(Array(encoded[0..<4]) == Array("RIFF".utf8))
        #expect(Array(encoded[8..<12]) == Array("WEBP".utf8))

        // Decodes back through rust/webp (WebPTile)
        var decoded = [UInt8](repeating: 0, count: w * h * 4)
        let n = encoded.withUnsafeBytes { src in
            decoded.withUnsafeMutableBytes { dst in
                WebPTile.decodeBGRA(src: src, width: w, height: h, dst: dst)
            }
        }
        #expect(n == w * h * 4)

        // Decodes through Apple ImageIO as UTType.webP (what macOS/iOS viewers and Duo's iPhone app use)
        let source = try #require(CGImageSourceCreateWithData(Data(encoded) as CFData, nil))
        #expect(CGImageSourceGetType(source) as String? == UTType.webP.identifier)
        let cg = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(cg.width == w && cg.height == h)
    }

    @Test func encodeLossyBytesRejectsBadInputs() {
        let px = [UInt8](repeating: 0, count: 64)
        #expect(px.withUnsafeBytes { WebPTile.encodeLossyBytes(src: $0, width: 0, height: 4, bytesPerRow: 16) } == nil)
        #expect(px.withUnsafeBytes { WebPTile.encodeLossyBytes(src: $0, width: 4, height: 0, bytesPerRow: 16) } == nil)
        #expect(px.withUnsafeBytes { WebPTile.encodeLossyBytes(src: $0, width: 4, height: 4, bytesPerRow: 12) } == nil)
        #expect(px.withUnsafeBytes { WebPTile.encodeLossyBytes(src: $0, width: 4, height: 5, bytesPerRow: 16) } == nil)
    }
}
