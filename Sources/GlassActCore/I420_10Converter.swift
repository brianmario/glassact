import Foundation

/// Zero-allocation SIMD converter between Glass Act's packed 10-bit `'l10r'`
/// (`kCVPixelFormatType_ARGB2101010LEPacked` / `.bgr10a2Unorm`: bits 0..9 = B,
/// 10..19 = G, 20..29 = R, 30..31 = A) and 10-bit planar YUV 4:2:0 (`UInt16`
/// samples in `0...1023`).
///
/// Supports BT.709, BT.601, and BT.2020 (non-constant luminance) in both full
/// range (`Y ∈ [0, 1023], Cb/Cr ∈ [0, 1023]`) and narrow video range
/// (`Y ∈ [64, 940], Cb/Cr ∈ [64, 960]`, centered at 512). Immutable value type:
/// safe to share across `DispatchQueue.concurrentPerform` bands with zero
/// per-frame allocations (INV-7).
public struct I420_10Converter: Sendable, Equatable {
    public enum Colour: String, Sendable, CaseIterable {
        case bt709Video, bt709Full
        case bt601Video, bt601Full
        case bt2020Video, bt2020Full

        public var isFullRange: Bool {
            switch self {
            case .bt709Full, .bt601Full, .bt2020Full: true
            case .bt709Video, .bt601Video, .bt2020Video: false
            }
        }

        /// Maps AV1/CICP `matrix_coefficients` and `color_range` to a converter colour.
        public static func from(matrix: UInt32, fullRange: Bool) -> Colour? {
            switch matrix {
            case 1, 2: fullRange ? .bt709Full : .bt709Video
            case 5, 6: fullRange ? .bt601Full : .bt601Video
            case 9: fullRange ? .bt2020Full : .bt2020Video
            default: nil
            }
        }
    }

    public let colour: Colour

    // Forward RGB10 -> YUV10 fixed-point coefficients.
    // Luma: Q15 (shift right 15); max product sum <= 32768 * 1023 = 33.5M << Int32.max.
    private let fYR: Int32, fYG: Int32, fYB: Int32, fYBias: Int32
    private let fYMin: Int32, fYMax: Int32
    // Chroma: Q15 applied to 2x2 sum (r00+r01+r10+r11 in 0..4092), so scaled by 1/4 before Q15.
    // Max magnitude <= 4092 * 4096 = 16.8M << Int32.max.
    private let fCbR: Int32, fCbG: Int32, fCbB: Int32
    private let fCrR: Int32, fCrG: Int32, fCrB: Int32
    private let fCBias: Int32
    private let fCMin: Int32, fCMax: Int32

    // Inverse YUV10 -> RGB10 fixed-point coefficients: Q14 (shift right 14).
    // Max magnitude <= 1023 * 36000 = 36.8M << Int32.max.
    private let iYOff: Int32
    private let iYScale: Int32
    private let iCrR: Int32, iCrG: Int32, iCbG: Int32, iCbB: Int32

    public init(_ colour: Colour = .bt709Full) {
        self.colour = colour
        let (kr, kb): (Double, Double) = switch colour {
        case .bt709Video, .bt709Full: (0.2126, 0.0722)
        case .bt601Video, .bt601Full: (0.299, 0.114)
        case .bt2020Video, .bt2020Full: (0.2627, 0.0593)
        }
        let kg = 1.0 - kr - kb
        let full = colour.isFullRange

        // Forward scaling: full range maps [0, 1023] -> [0, 1023];
        // video range maps luma [0, 1023] -> [64, 940] (span 876) and chroma -> [64, 960] (span 896).
        let ySpanScale = full ? 1.0 : (876.0 / 1023.0)
        let cSpanScale = full ? 1.0 : (896.0 / 1023.0)
        let q15 = 32768.0
        let yr = Int32((kr * ySpanScale * q15).rounded())
        let yb = Int32((kb * ySpanScale * q15).rounded())
        // Keep exact neutral-gray / peak white sum for full range (yr + yg + yb == 32768).
        let yTotal = Int32((ySpanScale * q15).rounded())
        let yg = yTotal - yr - yb
        fYR = yr
        fYG = yg
        fYB = yb
        fYBias = (full ? 0 : (64 << 15)) + (1 << 14)
        fYMin = full ? 0 : 64
        fYMax = full ? 1023 : 940

        // Chroma 2x2 box average folded into coefficient (/ 4.0) with exact neutral sum == 0
        // so gray (R == G == B) always yields Cb == 512 and Cr == 512 with zero chroma drift.
        let q15Quarter = q15 * 0.25 * cSpanScale
        let cbR = Int32((-kr / (2.0 * (1.0 - kb)) * q15Quarter).rounded())
        let cbB = Int32((0.5 * q15Quarter).rounded())
        let cbG = -(cbR + cbB)
        fCbR = cbR
        fCbG = cbG
        fCbB = cbB

        let crR = Int32((0.5 * q15Quarter).rounded())
        let crB = Int32((-kb / (2.0 * (1.0 - kr)) * q15Quarter).rounded())
        let crG = -(crR + crB)
        fCrR = crR
        fCrG = crG
        fCrB = crB

        fCBias = (512 << 15) + (1 << 14)
        fCMin = full ? 0 : 64
        fCMax = full ? 1023 : 960

        // Inverse YUV10 -> RGB10 in Q14, matching `NativeVideoFrame` / `MetalCanvasShader`.
        let q14 = 16384.0
        let invYScale = full ? 1.0 : (1023.0 / 876.0)
        let invCScale = full ? 1.0 : (1023.0 / 896.0)
        iYOff = full ? 0 : 64
        iYScale = Int32((invYScale * q14).rounded())
        iCrR = Int32((2.0 * (1.0 - kr) * invCScale * q14).rounded())
        iCrG = Int32((-2.0 * kr * (1.0 - kr) / kg * invCScale * q14).rounded())
        iCbG = Int32((-2.0 * kb * (1.0 - kb) / kg * invCScale * q14).rounded())
        iCbB = Int32((2.0 * (1.0 - kb) * invCScale * q14).rounded())
    }

    /// Converts a tightly packed `'l10r'` (`RGB10A2`, stride `width * 4` bytes; even width and height)
    /// frame into tightly packed 10-bit planar YUV 4:2:0 (`Y`: `width * height` `UInt16`,
    /// `U`/`V`: `(width/2) * (height/2)` `UInt16`). Fans out across row bands on large frames.
    public func convert(rgb10a2: UnsafeRawBufferPointer, width: Int, height: Int,
                        y: UnsafeMutablePointer<UInt16>, u: UnsafeMutablePointer<UInt16>,
                        v: UnsafeMutablePointer<UInt16>) -> Bool {
        guard width > 0, height > 0, (width & 1) == 0, (height & 1) == 0,
              rgb10a2.count >= width * height * 4, rgb10a2.baseAddress != nil
        else { return false }
        if width * height >= 262_144 && height >= 16 {
            let bands = min(8, height / 2)
            let rowsPerBand = (((height / 2) + bands - 1) / bands) * 2
            struct Job: @unchecked Sendable {
                let conv: I420_10Converter
                let src: UnsafeRawBufferPointer
                let width: Int, height: Int, rowsPerBand: Int
                let yDst: UnsafeMutablePointer<UInt16>
                let uDst: UnsafeMutablePointer<UInt16>
                let vDst: UnsafeMutablePointer<UInt16>
                func run(_ band: Int) {
                    let y0 = band * rowsPerBand
                    guard y0 < height else { return }
                    let rh = min(rowsPerBand, height - y0)
                    _ = conv.convertRect(rgb10a2: src, frameWidth: width, frameHeight: height,
                                         x: 0, y: y0, rectWidth: width, rectHeight: rh,
                                         yDst: yDst, uDst: uDst, vDst: vDst)
                }
            }
            let job = Job(conv: self, src: rgb10a2, width: width, height: height,
                          rowsPerBand: rowsPerBand, yDst: y, uDst: u, vDst: v)
            DispatchQueue.concurrentPerform(iterations: bands) { job.run($0) }
            return true
        }
        return convertRect(rgb10a2: rgb10a2, frameWidth: width, frameHeight: height,
                           x: 0, y: 0, rectWidth: width, rectHeight: height,
                           yDst: y, uDst: u, vDst: v)
    }

    /// Converts an even-aligned sub-rect `(x, y, rectWidth, rectHeight)` of a tightly packed
    /// `frameWidth × frameHeight` `'l10r'` (`RGB10A2`) frame into the corresponding sub-rect of
    /// tightly packed 10-bit planar YUV 4:2:0 planes (`Y` sample stride `frameWidth`,
    /// `U`/`V` sample stride `frameWidth / 2`).
    /// Safe to invoke concurrently across disjoint sub-rects.
    public func convertRect(rgb10a2: UnsafeRawBufferPointer, frameWidth: Int, frameHeight: Int,
                            x: Int, y: Int, rectWidth: Int, rectHeight: Int,
                            yDst: UnsafeMutablePointer<UInt16>, uDst: UnsafeMutablePointer<UInt16>,
                            vDst: UnsafeMutablePointer<UInt16>) -> Bool {
        guard frameWidth > 0, frameHeight > 0, (frameWidth & 1) == 0, (frameHeight & 1) == 0,
              (x & 1) == 0, (y & 1) == 0, (rectWidth & 1) == 0, (rectHeight & 1) == 0,
              rectWidth > 0, rectHeight > 0,
              x >= 0, y >= 0, x + rectWidth <= frameWidth, y + rectHeight <= frameHeight,
              rgb10a2.count >= frameWidth * frameHeight * 4,
              let srcBase = rgb10a2.baseAddress
        else { return false }

        let srcWords = srcBase.assumingMemoryBound(to: UInt32.self)
        let cw = frameWidth >> 1
        let cx0 = x >> 1

        let vYR = SIMD4<Int32>(repeating: fYR)
        let vYG = SIMD4<Int32>(repeating: fYG)
        let vYB = SIMD4<Int32>(repeating: fYB)
        let vYBias = SIMD4<Int32>(repeating: fYBias)
        let vYMin = SIMD4<Int32>(repeating: fYMin)
        let vYMax = SIMD4<Int32>(repeating: fYMax)

        let vCbR = SIMD4<Int32>(repeating: fCbR)
        let vCbG = SIMD4<Int32>(repeating: fCbG)
        let vCbB = SIMD4<Int32>(repeating: fCbB)
        let vCrR = SIMD4<Int32>(repeating: fCrR)
        let vCrG = SIMD4<Int32>(repeating: fCrG)
        let vCrB = SIMD4<Int32>(repeating: fCrB)
        let vCBias = SIMD4<Int32>(repeating: fCBias)
        let vCMin = SIMD4<Int32>(repeating: fCMin)
        let vCMax = SIMD4<Int32>(repeating: fCMax)
        let mask10 = SIMD4<UInt32>(repeating: 0x3FF)

        let vecEnd = rectWidth & ~7

        var row = 0
        while row < rectHeight {
            let py = y + row
            let cy = py >> 1
            let s0 = srcWords.advanced(by: py * frameWidth + x)
            let s1 = s0.advanced(by: frameWidth)
            let y0 = yDst.advanced(by: py * frameWidth + x)
            let y1 = y0.advanced(by: frameWidth)
            let uRow = uDst.advanced(by: cy * cw + cx0)
            let vRow = vDst.advanced(by: cy * cw + cx0)

            var col = 0
            while col < vecEnd {
                // Load 8 pixels on row 0 and 8 pixels on row 1 (two SIMD4<UInt32> per row).
                let p0a = SIMD4<UInt32>(s0[col], s0[col + 1], s0[col + 2], s0[col + 3])
                let p0b = SIMD4<UInt32>(s0[col + 4], s0[col + 5], s0[col + 6], s0[col + 7])
                let p1a = SIMD4<UInt32>(s1[col], s1[col + 1], s1[col + 2], s1[col + 3])
                let p1b = SIMD4<UInt32>(s1[col + 4], s1[col + 5], s1[col + 6], s1[col + 7])

                let r0a = SIMD4<Int32>(truncatingIfNeeded: (p0a &>> 20) & mask10)
                let g0a = SIMD4<Int32>(truncatingIfNeeded: (p0a &>> 10) & mask10)
                let b0a = SIMD4<Int32>(truncatingIfNeeded: p0a & mask10)
                let r0b = SIMD4<Int32>(truncatingIfNeeded: (p0b &>> 20) & mask10)
                let g0b = SIMD4<Int32>(truncatingIfNeeded: (p0b &>> 10) & mask10)
                let b0b = SIMD4<Int32>(truncatingIfNeeded: p0b & mask10)

                let r1a = SIMD4<Int32>(truncatingIfNeeded: (p1a &>> 20) & mask10)
                let g1a = SIMD4<Int32>(truncatingIfNeeded: (p1a &>> 10) & mask10)
                let b1a = SIMD4<Int32>(truncatingIfNeeded: p1a & mask10)
                let r1b = SIMD4<Int32>(truncatingIfNeeded: (p1b &>> 20) & mask10)
                let g1b = SIMD4<Int32>(truncatingIfNeeded: (p1b &>> 10) & mask10)
                let b1b = SIMD4<Int32>(truncatingIfNeeded: p1b & mask10)

                let y0a = ((vYR &* r0a &+ vYG &* g0a &+ vYB &* b0a &+ vYBias) &>> 15)
                    .clamped(lowerBound: vYMin, upperBound: vYMax)
                let y0b = ((vYR &* r0b &+ vYG &* g0b &+ vYB &* b0b &+ vYBias) &>> 15)
                    .clamped(lowerBound: vYMin, upperBound: vYMax)
                let y1a = ((vYR &* r1a &+ vYG &* g1a &+ vYB &* b1a &+ vYBias) &>> 15)
                    .clamped(lowerBound: vYMin, upperBound: vYMax)
                let y1b = ((vYR &* r1b &+ vYG &* g1b &+ vYB &* b1b &+ vYBias) &>> 15)
                    .clamped(lowerBound: vYMin, upperBound: vYMax)

                y0[col] = UInt16(truncatingIfNeeded: y0a[0])
                y0[col + 1] = UInt16(truncatingIfNeeded: y0a[1])
                y0[col + 2] = UInt16(truncatingIfNeeded: y0a[2])
                y0[col + 3] = UInt16(truncatingIfNeeded: y0a[3])
                y0[col + 4] = UInt16(truncatingIfNeeded: y0b[0])
                y0[col + 5] = UInt16(truncatingIfNeeded: y0b[1])
                y0[col + 6] = UInt16(truncatingIfNeeded: y0b[2])
                y0[col + 7] = UInt16(truncatingIfNeeded: y0b[3])

                y1[col] = UInt16(truncatingIfNeeded: y1a[0])
                y1[col + 1] = UInt16(truncatingIfNeeded: y1a[1])
                y1[col + 2] = UInt16(truncatingIfNeeded: y1a[2])
                y1[col + 3] = UInt16(truncatingIfNeeded: y1a[3])
                y1[col + 4] = UInt16(truncatingIfNeeded: y1b[0])
                y1[col + 5] = UInt16(truncatingIfNeeded: y1b[1])
                y1[col + 6] = UInt16(truncatingIfNeeded: y1b[2])
                y1[col + 7] = UInt16(truncatingIfNeeded: y1b[3])

                // 2x2 vertical + horizontal RGB sums for 4 chroma samples.
                let ra = r0a &+ r1a, rb = r0b &+ r1b
                let ga = g0a &+ g1a, gb = g0b &+ g1b
                let ba = b0a &+ b1a, bb = b0b &+ b1b
                let rSum = SIMD4<Int32>(ra[0] &+ ra[1], ra[2] &+ ra[3], rb[0] &+ rb[1], rb[2] &+ rb[3])
                let gSum = SIMD4<Int32>(ga[0] &+ ga[1], ga[2] &+ ga[3], gb[0] &+ gb[1], gb[2] &+ gb[3])
                let bSum = SIMD4<Int32>(ba[0] &+ ba[1], ba[2] &+ ba[3], bb[0] &+ bb[1], bb[2] &+ bb[3])

                let cb = ((vCbR &* rSum &+ vCbG &* gSum &+ vCbB &* bSum &+ vCBias) &>> 15)
                    .clamped(lowerBound: vCMin, upperBound: vCMax)
                let cr = ((vCrR &* rSum &+ vCrG &* gSum &+ vCrB &* bSum &+ vCBias) &>> 15)
                    .clamped(lowerBound: vCMin, upperBound: vCMax)

                let cc = col >> 1
                uRow[cc] = UInt16(truncatingIfNeeded: cb[0])
                uRow[cc + 1] = UInt16(truncatingIfNeeded: cb[1])
                uRow[cc + 2] = UInt16(truncatingIfNeeded: cb[2])
                uRow[cc + 3] = UInt16(truncatingIfNeeded: cb[3])
                vRow[cc] = UInt16(truncatingIfNeeded: cr[0])
                vRow[cc + 1] = UInt16(truncatingIfNeeded: cr[1])
                vRow[cc + 2] = UInt16(truncatingIfNeeded: cr[2])
                vRow[cc + 3] = UInt16(truncatingIfNeeded: cr[3])

                col += 8
            }

            // Scalar tail for remaining 2, 4, or 6 columns.
            while col < rectWidth {
                let p00 = s0[col], p01 = s0[col + 1]
                let p10 = s1[col], p11 = s1[col + 1]
                let r00 = Int32((p00 >> 20) & 0x3FF), g00 = Int32((p00 >> 10) & 0x3FF), b00 = Int32(p00 & 0x3FF)
                let r01 = Int32((p01 >> 20) & 0x3FF), g01 = Int32((p01 >> 10) & 0x3FF), b01 = Int32(p01 & 0x3FF)
                let r10 = Int32((p10 >> 20) & 0x3FF), g10 = Int32((p10 >> 10) & 0x3FF), b10 = Int32(p10 & 0x3FF)
                let r11 = Int32((p11 >> 20) & 0x3FF), g11 = Int32((p11 >> 10) & 0x3FF), b11 = Int32(p11 & 0x3FF)

                y0[col] = UInt16(truncatingIfNeeded: min(max((fYR &* r00 &+ fYG &* g00 &+ fYB &* b00 &+ fYBias) &>> 15, fYMin), fYMax))
                y0[col + 1] = UInt16(truncatingIfNeeded: min(max((fYR &* r01 &+ fYG &* g01 &+ fYB &* b01 &+ fYBias) &>> 15, fYMin), fYMax))
                y1[col] = UInt16(truncatingIfNeeded: min(max((fYR &* r10 &+ fYG &* g10 &+ fYB &* b10 &+ fYBias) &>> 15, fYMin), fYMax))
                y1[col + 1] = UInt16(truncatingIfNeeded: min(max((fYR &* r11 &+ fYG &* g11 &+ fYB &* b11 &+ fYBias) &>> 15, fYMin), fYMax))

                let rs = r00 &+ r01 &+ r10 &+ r11
                let gs = g00 &+ g01 &+ g10 &+ g11
                let bs = b00 &+ b01 &+ b10 &+ b11
                let cc = col >> 1
                uRow[cc] = UInt16(truncatingIfNeeded: min(max((fCbR &* rs &+ fCbG &* gs &+ fCbB &* bs &+ fCBias) &>> 15, fCMin), fCMax))
                vRow[cc] = UInt16(truncatingIfNeeded: min(max((fCrR &* rs &+ fCrG &* gs &+ fCrB &* bs &+ fCBias) &>> 15, fCMin), fCMax))

                col += 2
            }

            row += 2
        }
        return true
    }

    /// Converts 10-bit planar YUV 4:2:0 (`UInt16` samples in `0...1023`, row strides in **bytes**,
    /// supporting any positive `width` and `height` including odd dimensions) into packed `'l10r'`
    /// (`RGB10A2` `UInt32`, alpha = 3). Zero allocations (INV-7).
    public func convertToRGB10A2(y: UnsafeRawPointer, yByteStride: Int,
                                 u: UnsafeRawPointer, uByteStride: Int,
                                 v: UnsafeRawPointer, vByteStride: Int,
                                 width: Int, height: Int,
                                 dst: UnsafeMutableRawPointer, dstBytesPerRow: Int,
                                 parallel: Bool = true) -> Bool {
        let cw = (width + 1) >> 1
        guard width > 0, height > 0,
              yByteStride >= width * 2, (yByteStride & 1) == 0,
              uByteStride >= cw * 2, (uByteStride & 1) == 0,
              vByteStride >= cw * 2, (vByteStride & 1) == 0,
              dstBytesPerRow >= width * 4, (dstBytesPerRow & 3) == 0
        else { return false }

        if parallel && width * height >= 262_144 && height >= 16 {
            let bands = min(8, height / 2)
            let rowsPerBand = (((height / 2) + bands - 1) / bands) * 2
            struct Job: @unchecked Sendable {
                let conv: I420_10Converter
                let y: UnsafeRawPointer, yByteStride: Int
                let u: UnsafeRawPointer, uByteStride: Int
                let v: UnsafeRawPointer, vByteStride: Int
                let width: Int, height: Int, rowsPerBand: Int
                let dst: UnsafeMutableRawPointer, dstBytesPerRow: Int
                func run(_ band: Int) {
                    let r0 = band * rowsPerBand
                    guard r0 < height else { return }
                    let r1 = min(r0 + rowsPerBand, height)
                    conv.convertRowsToRGB10A2(y: y, yByteStride: yByteStride,
                                              u: u, uByteStride: uByteStride,
                                              v: v, vByteStride: vByteStride,
                                              width: width, rowStart: r0, rowEnd: r1,
                                              dst: dst, dstBytesPerRow: dstBytesPerRow)
                }
            }
            let job = Job(conv: self, y: y, yByteStride: yByteStride, u: u, uByteStride: uByteStride,
                          v: v, vByteStride: vByteStride, width: width, height: height,
                          rowsPerBand: rowsPerBand, dst: dst, dstBytesPerRow: dstBytesPerRow)
            DispatchQueue.concurrentPerform(iterations: bands) { job.run($0) }
            return true
        }
        convertRowsToRGB10A2(y: y, yByteStride: yByteStride, u: u, uByteStride: uByteStride,
                             v: v, vByteStride: vByteStride, width: width, rowStart: 0, rowEnd: height,
                             dst: dst, dstBytesPerRow: dstBytesPerRow)
        return true
    }

    private func convertRowsToRGB10A2(y: UnsafeRawPointer, yByteStride: Int,
                                      u: UnsafeRawPointer, uByteStride: Int,
                                      v: UnsafeRawPointer, vByteStride: Int,
                                      width: Int, rowStart: Int, rowEnd: Int,
                                      dst: UnsafeMutableRawPointer, dstBytesPerRow: Int) {
        let vYOff = SIMD4<Int32>(repeating: iYOff)
        let vYScale = SIMD4<Int32>(repeating: iYScale)
        let vCrR = SIMD4<Int32>(repeating: iCrR)
        let vCrG = SIMD4<Int32>(repeating: iCrG)
        let vCbG = SIMD4<Int32>(repeating: iCbG)
        let vCbB = SIMD4<Int32>(repeating: iCbB)
        let vHalf = SIMD4<Int32>(repeating: 1 << 13)
        let vZero = SIMD4<Int32>.zero
        let vMax10 = SIMD4<Int32>(repeating: 1023)
        let vAlpha = SIMD4<UInt32>(repeating: 3 << 30)

        let vecEnd = width & ~7

        for row in rowStart..<rowEnd {
            let cy = row >> 1
            let yRow = y.advanced(by: row * yByteStride).assumingMemoryBound(to: UInt16.self)
            let uRow = u.advanced(by: cy * uByteStride).assumingMemoryBound(to: UInt16.self)
            let vRow = v.advanced(by: cy * vByteStride).assumingMemoryBound(to: UInt16.self)
            let dRow = dst.advanced(by: row * dstBytesPerRow).assumingMemoryBound(to: UInt32.self)
            var col = 0
            while col < vecEnd {
                let cc = col >> 1
                let u0 = Int32(uRow[cc]) &- 512, u1 = Int32(uRow[cc + 1]) &- 512
                let u2 = Int32(uRow[cc + 2]) &- 512, u3 = Int32(uRow[cc + 3]) &- 512
                let v0 = Int32(vRow[cc]) &- 512, v1 = Int32(vRow[cc + 1]) &- 512
                let v2 = Int32(vRow[cc + 2]) &- 512, v3 = Int32(vRow[cc + 3]) &- 512

                let cbA = SIMD4<Int32>(u0, u0, u1, u1)
                let crA = SIMD4<Int32>(v0, v0, v1, v1)
                let cbB = SIMD4<Int32>(u2, u2, u3, u3)
                let crB = SIMD4<Int32>(v2, v2, v3, v3)

                let yA = (SIMD4<Int32>(Int32(yRow[col]), Int32(yRow[col + 1]),
                                       Int32(yRow[col + 2]), Int32(yRow[col + 3])) &- vYOff) &* vYScale &+ vHalf
                let yB = (SIMD4<Int32>(Int32(yRow[col + 4]), Int32(yRow[col + 5]),
                                       Int32(yRow[col + 6]), Int32(yRow[col + 7])) &- vYOff) &* vYScale &+ vHalf

                let rA = ((yA &+ vCrR &* crA) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)
                let gA = ((yA &+ vCrG &* crA &+ vCbG &* cbA) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)
                let bA = ((yA &+ vCbB &* cbA) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)

                let rB = ((yB &+ vCrR &* crB) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)
                let gB = ((yB &+ vCrG &* crB &+ vCbG &* cbB) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)
                let bB = ((yB &+ vCbB &* cbB) &>> 14).clamped(lowerBound: vZero, upperBound: vMax10)

                let wA = vAlpha | (SIMD4<UInt32>(truncatingIfNeeded: rA) &<< 20)
                    | (SIMD4<UInt32>(truncatingIfNeeded: gA) &<< 10)
                    | SIMD4<UInt32>(truncatingIfNeeded: bA)
                let wB = vAlpha | (SIMD4<UInt32>(truncatingIfNeeded: rB) &<< 20)
                    | (SIMD4<UInt32>(truncatingIfNeeded: gB) &<< 10)
                    | SIMD4<UInt32>(truncatingIfNeeded: bB)

                dRow[col] = wA[0]
                dRow[col + 1] = wA[1]
                dRow[col + 2] = wA[2]
                dRow[col + 3] = wA[3]
                dRow[col + 4] = wB[0]
                dRow[col + 5] = wB[1]
                dRow[col + 6] = wB[2]
                dRow[col + 7] = wB[3]
                col += 8
            }
            while col < width {
                let cc = col >> 1
                let yv = (Int32(yRow[col]) &- iYOff) &* iYScale &+ (1 << 13)
                let cb = Int32(uRow[cc]) &- 512
                let cr = Int32(vRow[cc]) &- 512
                let r = min(max((yv &+ iCrR &* cr) &>> 14, 0), 1023)
                let g = min(max((yv &+ iCrG &* cr &+ iCbG &* cb) &>> 14, 0), 1023)
                let b = min(max((yv &+ iCbB &* cb) &>> 14, 0), 1023)
                dRow[col] = (3 << 30) | (UInt32(truncatingIfNeeded: r) << 20)
                    | (UInt32(truncatingIfNeeded: g) << 10)
                    | UInt32(truncatingIfNeeded: b)
                col += 1
            }
        }
    }
}
