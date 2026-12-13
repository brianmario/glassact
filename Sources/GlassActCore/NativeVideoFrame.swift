import Accelerate
import CoreVideo
import Foundation

/// The pinned region (§4.6) starts at (0,0) and ends on tile or canvas
/// edges. The decoder owns this immutable image. Holding it keeps the
/// IOSurface out of VT's pool until the last reader (including Metal) is done.
struct NativeVideoFrame: @unchecked Sendable {
    let buffer: CVPixelBuffer
    let width: Int
    let height: Int
    let fullRange: Bool
    let chromaOffset: SIMD2<Float>
    /// Cr→R, Cr→G, Cb→G, Cb→B, before range expansion.
    let coefficients: SIMD4<Float>

    init?(_ buffer: CVPixelBuffer, width: Int, height: Int) {
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: fullRange = true
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: fullRange = false
        default: return nil
        }
        guard width > 0, height > 0, width.isMultiple(of: 2), height.isMultiple(of: 2),
              CVPixelBufferGetWidth(buffer) == width, CVPixelBufferGetHeight(buffer) == height,
              CVPixelBufferGetPlaneCount(buffer) == 2,
              CVPixelBufferGetWidthOfPlane(buffer, 0) == width,
              CVPixelBufferGetHeightOfPlane(buffer, 0) == height,
              CVPixelBufferGetWidthOfPlane(buffer, 1) == width / 2,
              CVPixelBufferGetHeightOfPlane(buffer, 1) == height / 2 else { return nil }
        self.buffer = buffer
        self.width = width
        self.height = height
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

    /// Cold path for a screenshot, resize seed, or transition to BGRA.
    /// Never lock the pixel buffer or visit its pixels for a Metal draw.
    func copyBGRA(into overlay: UnsafeMutableRawBufferPointer, grid: TileGrid) -> Bool {
        guard width <= grid.width, height <= grid.height, overlay.count >= grid.width * grid.height * 4,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return false }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        var matrix = vImage_YpCbCrToARGBMatrix(Yp: 1, Cr_R: coefficients.x, Cr_G: coefficients.y,
                                                Cb_G: coefficients.z, Cb_B: coefficients.w)
        var range = fullRange
            ? vImage_YpCbCrPixelRange(Yp_bias: 0, CbCr_bias: 128, YpRangeMax: 255, CbCrRangeMax: 255,
                                      YpMax: 255, YpMin: 0, CbCrMax: 255, CbCrMin: 0)
            : vImage_YpCbCrPixelRange(Yp_bias: 16, CbCr_bias: 128, YpRangeMax: 235, CbCrRangeMax: 240,
                                      YpMax: 235, YpMin: 16, CbCrMax: 240, CbCrMin: 16)
        var conversion = vImage_YpCbCrToARGB()
        guard vImageConvert_YpCbCrToARGB_GenerateConversion(
            &matrix, &range, &conversion, kvImage420Yp8_CbCr8, kvImageARGB8888, 0) == kvImageNoError,
              let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let uv = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return false }
        let w = vImagePixelCount(width), h = vImagePixelCount(height)
        var luma = vImage_Buffer(data: y, height: h, width: w, rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
        var chroma = vImage_Buffer(data: uv, height: h / 2, width: w / 2,
                                  rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 1))
        var dst = vImage_Buffer(data: overlay.baseAddress, height: h, width: w, rowBytes: grid.width * 4)
        var bgra: (UInt8, UInt8, UInt8, UInt8) = (3, 2, 1, 0)
        return withUnsafeBytes(of: &bgra) {
            vImageConvert_420Yp8_CbCr8ToARGB8888(&luma, &chroma, &dst, &conversion,
                                                 $0.baseAddress!.assumingMemoryBound(to: UInt8.self), 255, 0) == kvImageNoError
        }
    }
}
