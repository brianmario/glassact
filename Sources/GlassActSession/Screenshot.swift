public import CoreGraphics
public import Foundation
import ImageIO
public import GlassActCore
public import GlassActWire
import UniformTypeIdentifiers

/// What the person at a viewer sees, as pixels: the exact canvas with any
/// live video overlay tiles laid over it (the same per-tile choice the
/// present path makes). BGRA8 (sRGB or Display P3) or RGB10A2 ('l10r'),
/// tightly packed at 4 bytes per pixel.
public struct ScreenFrame: Sendable {
    public let width: Int
    public let height: Int
    public let bgra: [UInt8]
    public let colorMode: ColorMode

    public init(width: Int, height: Int, bgra: [UInt8], colorMode: ColorMode = .sRGB8) {
        self.width = width
        self.height = height
        self.bgra = bgra
        self.colorMode = colorMode
    }

    /// `engine`'s queue only. Nil before the first HELLO configured a canvas.
    public static func capture(_ engine: ViewerEngine) -> ScreenFrame? {
        guard let grid = engine.grid else { return nil }
        let w = grid.width, h = grid.height, tile = TileGrid.tileSize
        let cols = (w + tile - 1) / tile
        let mode = engine.colorMode
        return engine.withPresentSources { canvas, overlay, showsOverlay in
            var out = [UInt8](repeating: 0, count: w * h * 4)
            out.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: canvas.baseAddress!, byteCount: w * h * 4)
                guard let overlay else { return }
                let rows = (h + tile - 1) / tile
                for t in 0..<(cols * rows) where showsOverlay(t) {
                    let x0 = (t % cols) * tile, y0 = (t / cols) * tile
                    let tw = min(tile, w - x0), th = min(tile, h - y0)
                    for y in y0..<(y0 + th) {
                        let off = (y * w + x0) * 4
                        dst.baseAddress!.advanced(by: off)
                            .copyMemory(from: overlay.baseAddress!.advanced(by: off), byteCount: tw * 4)
                    }
                }
            }
            return ScreenFrame(width: w, height: h, bgra: out, colorMode: mode)
        }
    }

    /// The frame as a CGImage tagged with its negotiated color space.
    public func image() -> CGImage? {
        if !colorMode.is10Bit {
            let csName: CFString = colorMode.isWideGamut ? CGColorSpace.displayP3 : CGColorSpace.sRGB
            guard let space = CGColorSpace(name: csName),
                  let provider = CGDataProvider(data: Data(bgra) as CFData) else { return nil }
            return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                           bytesPerRow: width * 4, space: space,
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue
                                                    | CGBitmapInfo.byteOrder32Little.rawValue),
                           provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        }
        // Unpack little-endian RGB10A2 ('l10r': A[31:30] R[29:20] G[19:10] B[9:0])
        // into 16-bit RGBA so full 10-bit Display P3 / PQ HDR precision survives export.
        let count = width * height
        guard bgra.count >= count * 4 else { return nil }
        let csName: CFString = colorMode.isHDR ? CGColorSpace.displayP3_PQ : CGColorSpace.displayP3
        guard let space = CGColorSpace(name: csName) else { return nil }
        var rgba16 = Data(count: count * 8)
        bgra.withUnsafeBytes { src in
            let words = src.bindMemory(to: UInt32.self)
            rgba16.withUnsafeMutableBytes { dst in
                let out = dst.bindMemory(to: UInt16.self)
                for i in 0..<count {
                    let w = words[i]
                    let r10 = UInt16((w >> 20) & 0x3FF)
                    let g10 = UInt16((w >> 10) & 0x3FF)
                    let b10 = UInt16(w & 0x3FF)
                    out[i * 4] = (r10 << 6) | (r10 >> 4)
                    out[i * 4 + 1] = (g10 << 6) | (g10 >> 4)
                    out[i * 4 + 2] = (b10 << 6) | (b10 >> 4)
                    out[i * 4 + 3] = 0xFFFF
                }
            }
        }
        guard let provider = CGDataProvider(data: rgba16 as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 64,
                       bytesPerRow: width * 8, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue
                                                | CGBitmapInfo.byteOrder16Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    /// 64-bit digest of a rect's pixels (canvas pixels), to tell whether a
    /// region changed between two frames.
    public func digest(x: Int, y: Int, width rw: Int, height rh: Int) -> Int {
        let x0 = max(0, min(width, x)), y0 = max(0, min(height, y))
        let x1 = max(x0, min(width, x + rw)), y1 = max(y0, min(height, y + rh))
        var hasher = Hasher()
        bgra.withUnsafeBytes { buf in
            for row in y0..<y1 {
                hasher.combine(bytes: UnsafeRawBufferPointer(rebasing: buf[((row * width + x0) * 4)..<((row * width + x1) * 4)]))
            }
        }
        return hasher.finalize()
    }
}

public enum ImageEncoding {
    /// Crop `image` to `rect` (its pixels; nil = whole), scale to
    /// `outWidth`×`outHeight` with high-quality filtering, encode as PNG.
    public static func png(_ image: CGImage, crop rect: CGRect? = nil, outWidth: Int, outHeight: Int) -> Data? {
        var source = image
        if let rect, let cropped = image.cropping(to: rect.integral) { source = cropped }
        let scaled: CGImage
        if source.width == outWidth && source.height == outHeight {
            scaled = source
        } else {
            let space = source.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
            let is16 = source.bitsPerComponent > 8
            guard let ctx = CGContext(data: nil, width: outWidth, height: outHeight,
                                      bitsPerComponent: is16 ? 16 : 8,
                                      bytesPerRow: 0, space: space,
                                      bitmapInfo: is16
                                        ? (CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
                                        : (CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)) else { return nil }
            ctx.interpolationQuality = .high
            ctx.draw(source, in: CGRect(x: 0, y: 0, width: outWidth, height: outHeight))
            guard let made = ctx.makeImage() else { return nil }
            scaled = made
        }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.png.identifier as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(dest, scaled, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
