import Accelerate
package import CoreVideo
import Foundation
import GlassActWire

/// A tile-aligned native video region (§4.6, §5) at canvas origin `(x, y)`.
/// The decoder owns this immutable image. Holding it keeps the
/// IOSurface out of the decoder's pool until the last reader (including Metal) is done.
package struct NativeVideoFrame: @unchecked Sendable {
    package let buffer: CVPixelBuffer
    package let x: Int
    package let y: Int
    package let width: Int
    package let height: Int
    package let isBGRA: Bool
    package let is10Bit: Bool
    package let fullRange: Bool
    package let isPQ: Bool
    package let chromaOffset: SIMD2<Float>
    /// Cr→R, Cr→G, Cb→G, Cb→B, before range expansion.
    package let coefficients: SIMD4<Float>
    /// Normalized Metal texture sample bias & scale: `(yBias, yScale, cbcrBias, cbcrScale)`.
    package let range: SIMD4<Float>

    package init?(_ buffer: CVPixelBuffer, x: Int = 0, y: Int = 0, width: Int, height: Int) {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        if format == kCVPixelFormatType_32BGRA {
            guard x >= 0, y >= 0, width > 0, height > 0,
                  CVPixelBufferGetWidth(buffer) == width,
                  CVPixelBufferGetHeight(buffer) == height,
                  CVPixelBufferGetPlaneCount(buffer) == 0,
                  CVPixelBufferGetBytesPerRow(buffer) >= width * 4
            else { return nil }
            self.buffer = buffer
            self.x = x
            self.y = y
            self.width = width
            self.height = height
            self.isBGRA = true
            self.is10Bit = false
            self.fullRange = true
            self.isPQ = false
            self.chromaOffset = .zero
            self.coefficients = .zero
            self.range = SIMD4(0, 1, 0, 1)
            return
        }
        isBGRA = false
        switch format {
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            is10Bit = false
            fullRange = true
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
            is10Bit = false
            fullRange = false
        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:
            is10Bit = true
            fullRange = true
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange:
            is10Bit = true
            fullRange = false
        default:
            return nil
        }
        guard x >= 0, y >= 0, x.isMultiple(of: 2), y.isMultiple(of: 2),
              width > 0, height > 0, width.isMultiple(of: 2), height.isMultiple(of: 2),
              CVPixelBufferGetWidth(buffer) == width, CVPixelBufferGetHeight(buffer) == height,
              CVPixelBufferGetPlaneCount(buffer) == 2,
              CVPixelBufferGetWidthOfPlane(buffer, 0) == width,
              CVPixelBufferGetHeightOfPlane(buffer, 0) == height,
              CVPixelBufferGetWidthOfPlane(buffer, 1) == width / 2,
              CVPixelBufferGetHeightOfPlane(buffer, 1) == height / 2 else { return nil }
        self.buffer = buffer
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        if is10Bit {
            // P010 stores each 10-bit sample in the top 10 bits of a UInt16
            // (shifted left 6 bits), read by Metal as normalized [0, 1] via /65535.
            range = fullRange
                ? SIMD4(0, 65535.0 / 65472.0, 32768.0 / 65535.0, 65535.0 / 65472.0)
                : SIMD4(4096.0 / 65535.0, 65535.0 / 56064.0, 32768.0 / 65535.0, 65535.0 / 57344.0)
        } else {
            range = fullRange
                ? SIMD4(0, 1, 128.0 / 255.0, 1)
                : SIMD4(16.0 / 255.0, 255.0 / 219.0, 128.0 / 255.0, 255.0 / 224.0)
        }
        let tf = CVBufferCopyAttachment(buffer, kCVImageBufferTransferFunctionKey, nil)
        isPQ = tf != nil && CFEqual(tf!, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ)
        // Metal samples at texel centres. Left-cosited 4:2:0 chroma
        // centres are half a luma pixel (1/4 chroma pixel) to the left.
        let site = CVBufferCopyAttachment(buffer, kCVImageBufferChromaLocationTopFieldKey, nil)
        if let site, CFEqual(site, kCVImageBufferChromaLocation_Left) {
            chromaOffset = SIMD2(0.25, 0)
        } else if let site, CFEqual(site, kCVImageBufferChromaLocation_TopLeft) {
            chromaOffset = SIMD2(0.25, 0.25)
        } else {
            chromaOffset = .zero
        }
        let tag = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil)
        let kr: Float, kb: Float
        if let tag, CFEqual(tag, kCVImageBufferYCbCrMatrix_ITU_R_601_4) {
            (kr, kb) = (0.299, 0.114)
        } else if let tag, CFEqual(tag, kCVImageBufferYCbCrMatrix_ITU_R_2020) {
            (kr, kb) = (0.2627, 0.0593)
        } else {
            (kr, kb) = (0.2126, 0.0722) // BT.709, including unspecified
        }
        let kg = 1 - kr - kb
        coefficients = SIMD4(2 * (1 - kr), -2 * kr * (1 - kr) / kg,
                             -2 * kb * (1 - kb) / kg, 2 * (1 - kb))
    }

    /// Cold path for a screenshot, resize seed, or transition to CPU overlay.
    /// Never lock the pixel buffer or visit its pixels for a Metal draw.
    func copyPixels(into overlay: UnsafeMutableRawBufferPointer, grid: TileGrid,
                    colorMode: ColorMode = .sRGB8) -> Bool {
        guard x + width <= grid.width, y + height <= grid.height, overlay.count >= grid.width * grid.height * 4,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return false }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        if isBGRA {
            guard let srcBase = CVPixelBufferGetBaseAddress(buffer) else { return false }
            let srcStride = CVPixelBufferGetBytesPerRow(buffer)
            guard srcStride >= width * 4 else { return false }
            if !colorMode.is10Bit {
                let dstOrigin = overlay.baseAddress!.advanced(by: (y * grid.width + x) * 4)
                let dstStride = grid.width * 4
                let rowBytes = width * 4
                for row in 0..<height {
                    dstOrigin.advanced(by: row * dstStride)
                        .copyMemory(from: srcBase.advanced(by: row * srcStride), byteCount: rowBytes)
                }
                return true
            }
            let dstWords = overlay.bindMemory(to: UInt32.self)
            for row in 0..<height {
                let srcRow = srcBase.advanced(by: row * srcStride).assumingMemoryBound(to: UInt8.self)
                let dstRow = (y + row) * grid.width + x
                for col in 0..<width {
                    let b = UInt32(srcRow[col * 4])
                    let g = UInt32(srcRow[col * 4 + 1])
                    let r = UInt32(srcRow[col * 4 + 2])
                    let ri = (r * 1023 + 127) / 255
                    let gi = (g * 1023 + 127) / 255
                    let bi = (b * 1023 + 127) / 255
                    dstWords[dstRow + col] = (3 << 30) | (ri << 20) | (gi << 10) | bi
                }
            }
            return true
        }

        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return false }

        if !is10Bit && !colorMode.is10Bit {
            var matrix = vImage_YpCbCrToARGBMatrix(Yp: 1, Cr_R: coefficients.x, Cr_G: coefficients.y,
                                                    Cb_G: coefficients.z, Cb_B: coefficients.w)
            var pxRange = fullRange
                ? vImage_YpCbCrPixelRange(Yp_bias: 0, CbCr_bias: 128, YpRangeMax: 255, CbCrRangeMax: 255,
                                          YpMax: 255, YpMin: 0, CbCrMax: 255, CbCrMin: 0)
                : vImage_YpCbCrPixelRange(Yp_bias: 16, CbCr_bias: 128, YpRangeMax: 235, CbCrRangeMax: 240,
                                          YpMax: 235, YpMin: 16, CbCrMax: 240, CbCrMin: 16)
            var conversion = vImage_YpCbCrToARGB()
            guard vImageConvert_YpCbCrToARGB_GenerateConversion(
                &matrix, &pxRange, &conversion, kvImage420Yp8_CbCr8, kvImageARGB8888, 0) == kvImageNoError
            else { return false }
            let w = vImagePixelCount(width), h = vImagePixelCount(height)
            var luma = vImage_Buffer(data: yBase, height: h, width: w,
                                     rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
            var chroma = vImage_Buffer(data: uvBase, height: h / 2, width: w / 2,
                                       rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 1))
            let dstOrigin = overlay.baseAddress!.advanced(by: (y * grid.width + x) * 4)
            var dst = vImage_Buffer(data: dstOrigin, height: h, width: w, rowBytes: grid.width * 4)
            var bgra: (UInt8, UInt8, UInt8, UInt8) = (3, 2, 1, 0)
            return withUnsafeBytes(of: &bgra) {
                vImageConvert_420Yp8_CbCr8ToARGB8888(&luma, &chroma, &dst, &conversion,
                                                     $0.baseAddress!.assumingMemoryBound(to: UInt8.self),
                                                     255, 0) == kvImageNoError
            }
        }

        // 10-bit P010 (or cross-depth fallback) → RGB10A2 ('l10r') or BGRA8.
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let k = coefficients
        let r = range
        let dstWords = overlay.bindMemory(to: UInt32.self)
        let dstBytes = overlay.bindMemory(to: UInt8.self)
        let dst10 = colorMode.is10Bit
        let invNorm: Float = is10Bit ? (1.0 / 65535.0) : (1.0 / 255.0)

        for row in 0..<height {
            let cy = row >> 1
            let dstRow = (y + row) * grid.width + x
            if is10Bit {
                let yPtr = yBase.advanced(by: row * yStride).assumingMemoryBound(to: UInt16.self)
                let uvPtr = uvBase.advanced(by: cy * uvStride).assumingMemoryBound(to: UInt16.self)
                for col in 0..<width {
                    let cx = col >> 1
                    let yv = (Float(yPtr[col]) * invNorm - r.x) * r.y
                    let cb = (Float(uvPtr[cx * 2]) * invNorm - r.z) * r.w
                    let cr = (Float(uvPtr[cx * 2 + 1]) * invNorm - r.z) * r.w
                    let rf = min(max(yv + k.x * cr, 0), 1)
                    let gf = min(max(yv + k.y * cr + k.z * cb, 0), 1)
                    let bf = min(max(yv + k.w * cb, 0), 1)
                    if dst10 {
                        let ri = UInt32((rf * 1023.0 + 0.5))
                        let gi = UInt32((gf * 1023.0 + 0.5))
                        let bi = UInt32((bf * 1023.0 + 0.5))
                        dstWords[dstRow + col] = (3 << 30) | (ri << 20) | (gi << 10) | bi
                    } else {
                        let o = (dstRow + col) * 4
                        dstBytes[o] = UInt8(bf * 255.0 + 0.5)
                        dstBytes[o + 1] = UInt8(gf * 255.0 + 0.5)
                        dstBytes[o + 2] = UInt8(rf * 255.0 + 0.5)
                        dstBytes[o + 3] = 255
                    }
                }
            } else {
                let yPtr = yBase.advanced(by: row * yStride).assumingMemoryBound(to: UInt8.self)
                let uvPtr = uvBase.advanced(by: cy * uvStride).assumingMemoryBound(to: UInt8.self)
                for col in 0..<width {
                    let cx = col >> 1
                    let yv = (Float(yPtr[col]) * invNorm - r.x) * r.y
                    let cb = (Float(uvPtr[cx * 2]) * invNorm - r.z) * r.w
                    let cr = (Float(uvPtr[cx * 2 + 1]) * invNorm - r.z) * r.w
                    let rf = min(max(yv + k.x * cr, 0), 1)
                    let gf = min(max(yv + k.y * cr + k.z * cb, 0), 1)
                    let bf = min(max(yv + k.w * cb, 0), 1)
                    let ri = UInt32((rf * 1023.0 + 0.5))
                    let gi = UInt32((gf * 1023.0 + 0.5))
                    let bi = UInt32((bf * 1023.0 + 0.5))
                    dstWords[dstRow + col] = (3 << 30) | (ri << 20) | (gi << 10) | bi
                }
            }
        }
        return true
    }

    func copyBGRA(into overlay: UnsafeMutableRawBufferPointer, grid: TileGrid) -> Bool {
        copyPixels(into: overlay, grid: grid, colorMode: .sRGB8)
    }
}
