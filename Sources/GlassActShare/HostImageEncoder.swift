public import CoreGraphics
import GlassActCodec
import GlassActWire

/// Internal transfer box for non-Sendable framework objects (`SCContentFilter`,
/// `SCWindow`, `AXUIElement`) moved across explicit queue hops inside `GlassActShare`.
internal struct ShareSendableBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}

/// Encodes Host still images (window picker thumbnails, display list thumbnails,
/// and overview snapshots, §4.10) to lossy WebP via `rust/webp` (`WebPTile`),
/// plus computes aspect-preserving, even-dimension target sizes.
public enum HostImageEncoder {
    public struct EncodedThumbnail: Sendable, Equatable {
        public let format: UInt8
        public let width: Int
        public let height: Int
        public let bytes: [UInt8]

        public init(format: UInt8, width: Int, height: Int, bytes: [UInt8]) {
            self.format = format
            self.width = width
            self.height = height
            self.bytes = bytes
        }
    }

    /// Clamps a window or display size to fit inside `maxWidth × maxHeight`
    /// without upscaling, rounding both dimensions down to even integers >= 2.
    public static func thumbnailSize(
        sourceWidth: CGFloat,
        sourceHeight: CGFloat,
        maxWidth: CGFloat = 320,
        maxHeight: CGFloat = 200
    ) -> (width: Int, height: Int) {
        let fw = max(sourceWidth, 1), fh = max(sourceHeight, 1)
        let f = min(maxWidth / fw, maxHeight / fh, 1.0)
        let tw = max(2, Int(fw * f)) & ~1
        let th = max(2, Int(fh * f)) & ~1
        return (tw, th)
    }

    /// Clamps a display overview snapshot size (`DISPLAY_SNAPSHOT 0x66`) so the
    /// long side fits within `requestedMaxSide` clamped to `64...960` px,
    /// without upscaling, rounding both dimensions down to even integers >= 2.
    public static func snapshotSize(
        sourceWidth: CGFloat,
        sourceHeight: CGFloat,
        requestedMaxSide: Int
    ) -> (width: Int, height: Int) {
        let side = CGFloat(min(max(requestedMaxSide, 64), 960))
        let fw = max(sourceWidth, 1), fh = max(sourceHeight, 1)
        let f = min(side / max(fw, fh), 1.0)
        let tw = max(2, Int(fw * f)) & ~1
        let th = max(2, Int(fh * f)) & ~1
        return (tw, th)
    }

    /// Encodes a `CGImage` as a standalone lossy WebP (`RIFF/WEBP/VP8 `) using
    /// `rust/webp` via `WebPTile` (ImageIO is decode-only for WebP on macOS).
    public static func encodeWebP(_ image: CGImage, quality: Float) -> [UInt8]? {
        let w = image.width, h = image.height
        guard w > 0, h > 0 else { return nil }
        let bpr = w * 4
        var bgra = [UInt8](repeating: 0, count: bpr * h)
        let drew = bgra.withUnsafeMutableBytes { ptr -> Bool in
            guard let base = ptr.baseAddress,
                  let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
                  let ctx = CGContext(
                    data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
                        | CGBitmapInfo.byteOrder32Little.rawValue)
            else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drew else { return nil }
        return bgra.withUnsafeBytes { buf in
            WebPTile.encodeLossyBytes(src: buf, width: w, height: h, bytesPerRow: bpr, quality: quality)
        }
    }

    /// Encodes a `CGImage` as a lossy WebP thumbnail (`WindowThumbFormat.webpLossy`).
    public static func encodeThumbnail(_ image: CGImage, quality: Float = 70) -> EncodedThumbnail? {
        guard let bytes = encodeWebP(image, quality: quality) else { return nil }
        return EncodedThumbnail(
            format: WindowThumbFormat.webpLossy,
            width: image.width,
            height: image.height,
            bytes: bytes
        )
    }
}
