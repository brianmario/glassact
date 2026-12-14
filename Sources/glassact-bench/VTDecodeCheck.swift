// Copyright © 2026 Glass Act. All rights reserved.
//
// av1seq --vt-decode: the hybrid's stream through VideoToolbox's hardware AV1
// decoder, the one the Viewer uses (M3 and later), twice:
// - as the Viewer does: the av1C config built from the key frame's sequence
//   header (AV1Config.build, as VIDEO_START), each frame into VTRegionDecoder;
// - for exactness: a session with no output format requested, so the decoder's
//   own 4:2:0 output, compared sample for sample with the encoder's picture
//   (which libaom already matches).

import CoreMedia
import CoreVideo
import Foundation
import QuartzCore
import GlassActCore
import GlassActWire
import VideoToolbox

enum VTDecodeCheck {
    struct Frame {
        var obu: [UInt8]
        var key: Bool
        /// Y, U, V, cropped: Y width × height, chroma (w+1)/2 × (h+1)/2 (8-bit).
        var planes: [[UInt8]] = []
        /// 10-bit Y, U, V, cropped (`UInt16` in `0...1023`).
        var planes16: [[UInt16]] = []
    }

    static func run(_ frames: [Frame], width: Int, height: Int, colorMode: ColorMode = .sRGB8) -> [String] {
        var lines: [String] = []
        guard let first = frames.first, first.key, let seq = AV1Config.sequenceHeaderOBU(inTemporalUnit: first.obu) else {
            return ["vt-decode: the first frame isn't a key frame with a sequence header"]
        }
        guard let config = AV1Config.build(sequenceHeaderOBU: seq) else {
            return ["vt-decode: AV1Config.build refused this sequence header (\(seq.count) bytes) — "
                    + "the Viewer's VIDEO_START path would fail before VideoToolbox sees a frame"]
        }
        let is10Bit = (config[2] & 0x40) != 0 || colorMode.is10Bit
        let effectiveColorMode: ColorMode = is10Bit ? (colorMode.is10Bit ? colorMode : .p3_10) : colorMode
        let profile = Int(config[1] >> 5), level = Int(config[1] & 0x1F), tier = Int(config[2] >> 7)
        lines.append("vt-decode: av1C profile \(profile), seq_level_idx \(level), tier \(tier), \(is10Bit ? "10-bit (0x4C)" : "8-bit (0x0C)") · "
                     + "hardware AV1 decode \(VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) ? "reported" : "NOT reported") · "
                     + "canDecodeAV1 \(VTRegionDecoder.canDecodeAV1) · canDecodeAV1_10Bit \(VTRegionDecoder.canDecodeAV1_10Bit)")

        // 1. As the Viewer does.
        let viewer = VTRegionDecoder()
        viewer.setColorMode(effectiveColorMode)
        if !viewer.start(codec: VideoCodec.av1, config: config, width: width, height: height) {
            lines.append("  Viewer path: the session wasn't created (start failed)")
        } else {
            var failed: [Int] = []
            var interSeconds = 0.0, inter = 0
            for (i, f) in frames.enumerated() {
                let t0 = CACurrentMediaTime()
                if !viewer.decode(f.obu, sync: f.key, onPixels: { _, _ in }) { failed.append(i) }
                if !f.key { interSeconds += CACurrentMediaTime() - t0; inter += 1 }
            }
            viewer.stop()
            if failed.isEmpty {
                lines.append(String(format: "  Viewer path: all %d frames decoded · inter frames %.2f ms a frame (decode, %@ at %d×%d)",
                                    frames.count, interSeconds / Double(max(1, inter)) * 1000,
                                    is10Bit ? "'l10r' RGB10A2" : "BGRA", width, height))
            } else {
                let firstFail = failed[0]
                lines.append("  Viewer path: \(failed.count) of \(frames.count) frames failed; the first is frame \(firstFail) "
                             + "(\(frames[firstFail].key ? "key" : "inter")); failed: "
                             + failed.prefix(20).map(String.init).joined(separator: " "))
            }
        }

        // 2. Exactness: the decoder's own output format.
        var desc: CMVideoFormatDescription?
        var extensions: [CFString: Any] = [
            kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: ["av1C": Data(config)] as CFDictionary,
        ]
        if is10Bit {
            extensions[kCMFormatDescriptionExtension_ColorPrimaries] = kCVImageBufferColorPrimaries_P3_D65
            extensions[kCMFormatDescriptionExtension_TransferFunction] = effectiveColorMode.isHDR
                ? kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ : kCVImageBufferTransferFunction_sRGB
            extensions[kCMFormatDescriptionExtension_YCbCrMatrix] = effectiveColorMode.isHDR
                ? kCVImageBufferYCbCrMatrix_ITU_R_2020 : kCVImageBufferYCbCrMatrix_ITU_R_709_2
            extensions[kCMFormatDescriptionExtension_FullRangeVideo] = kCFBooleanTrue!
        }
        guard CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCMVideoCodecType_AV1,
                                             width: Int32(width), height: Int32(height),
                                             extensions: extensions as CFDictionary, formatDescriptionOut: &desc) == noErr,
              let desc else {
            lines.append("  exactness: no format description")
            return lines
        }
        var made: VTDecompressionSession?
        let nativeAttrs: CFDictionary? = is10Bit
            ? [kCVPixelBufferPixelFormatTypeKey: [
                kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            ]] as CFDictionary
            : nil
        guard VTDecompressionSessionCreate(allocator: nil, formatDescription: desc, decoderSpecification: nil,
                                           imageBufferAttributes: nativeAttrs, outputCallback: nil,
                                           decompressionSessionOut: &made) == noErr, let session = made else {
            lines.append("  exactness: the native-format session wasn't created")
            return lines
        }
        defer { VTDecompressionSessionInvalidate(session) }
        var exact = 0, outputs = 0, formats = Set<String>()
        var problems: [String] = []
        // Written by the output handler, which runs inside DecodeFrame (no async flag).
        final class Result: @unchecked Sendable {
            var status: OSStatus = noErr
            var image: CVImageBuffer?
            var dropped = false
        }
        for (i, f) in frames.enumerated() {
            let result = Result()
            let submitted: OSStatus = f.obu.withUnsafeBytes { src in
                var block: CMBlockBuffer?
                guard CMBlockBufferCreateWithMemoryBlock(
                    allocator: nil, memoryBlock: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                    blockLength: f.obu.count, blockAllocator: kCFAllocatorNull, customBlockSource: nil,
                    offsetToData: 0, dataLength: f.obu.count, flags: 0, blockBufferOut: &block) == noErr,
                      let block else { return -1 }
                var sample: CMSampleBuffer?
                var size = f.obu.count
                guard CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: desc,
                                                sampleCount: 1, sampleTimingEntryCount: 0, sampleTimingArray: nil,
                                                sampleSizeEntryCount: 1, sampleSizeArray: &size,
                                                sampleBufferOut: &sample) == noErr, let sample else { return -1 }
                return VTDecompressionSessionDecodeFrame(session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) {
                    s, info, buffer, _, _ in
                    result.status = s
                    result.image = buffer
                    result.dropped = info.contains(.frameDropped)
                }
            }
            guard submitted == noErr, result.status == noErr, let image = result.image, !result.dropped else {
                problems.append("frame \(i) (\(f.key ? "key" : "inter")): submit \(submitted), status \(result.status)"
                                + (result.dropped ? ", dropped" : "") + (result.image == nil ? ", no image" : ""))
                continue
            }
            outputs += 1
            let format = CVPixelBufferGetPixelFormatType(image)
            formats.insert(fourCC(format))
            if is10Bit {
                guard !f.planes16.isEmpty else { continue }
                if let diff = compare16(image, f.planes16, width: width, height: height) {
                    problems.append("frame \(i) (\(f.key ? "key" : "inter")): \(diff)")
                } else {
                    exact += 1
                }
            } else {
                guard !f.planes.isEmpty else { continue } // --no-planes: decode only
                if let diff = compare(image, f.planes, width: width, height: height) {
                    problems.append("frame \(i) (\(f.key ? "key" : "inter")): \(diff)")
                } else {
                    exact += 1
                }
            }
        }
        let checked = is10Bit ? (frames.first?.planes16.isEmpty == false) : (frames.first?.planes.isEmpty == false)
        lines.append("  exactness: \(outputs) of \(frames.count) frames output (\(formats.sorted().joined(separator: ", ")))"
                     + (checked ? ", \(exact) identical to the encoder's picture" : ", not compared (--no-planes)"))
        for p in problems.prefix(12) { lines.append("    \(p)") }
        if problems.count > 12 { lines.append("    … and \(problems.count - 12) more") }
        return lines
    }

    /// Reduced frames (`--stream-width`): the stream decoded by a session that asks for
    /// `width` × `height` output (VideoToolbox scales a smaller frame up itself), each frame's
    /// 4:2:0 planes at that size, for `--score-rgb` to score as the Viewer would show them; nil
    /// where a frame failed or came out another size.
    static func scaled(_ frames: [Frame], width: Int, height: Int) -> [YUV420?] {
        guard let first = frames.first, let seq = AV1Config.sequenceHeaderOBU(inTemporalUnit: first.obu),
              let config = AV1Config.build(sequenceHeaderOBU: seq) else { return frames.map { _ in nil } }
        var desc: CMVideoFormatDescription?
        let extensions: [CFString: Any] = [
            kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: ["av1C": Data(config)] as CFDictionary,
        ]
        guard CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCMVideoCodecType_AV1,
                                             width: Int32(width), height: Int32(height),
                                             extensions: extensions as CFDictionary, formatDescriptionOut: &desc) == noErr,
              let desc else { return frames.map { _ in nil } }
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
        ]
        var made: VTDecompressionSession?
        guard VTDecompressionSessionCreate(allocator: nil, formatDescription: desc, decoderSpecification: nil,
                                           imageBufferAttributes: attrs as CFDictionary, outputCallback: nil,
                                           decompressionSessionOut: &made) == noErr, let session = made
        else { return frames.map { _ in nil } }
        defer { VTDecompressionSessionInvalidate(session) }
        final class Result: @unchecked Sendable { var image: CVImageBuffer? }
        return frames.map { f in
            let result = Result()
            let submitted: OSStatus = f.obu.withUnsafeBytes { src in
                var block: CMBlockBuffer?
                guard CMBlockBufferCreateWithMemoryBlock(
                    allocator: nil, memoryBlock: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                    blockLength: f.obu.count, blockAllocator: kCFAllocatorNull, customBlockSource: nil,
                    offsetToData: 0, dataLength: f.obu.count, flags: 0, blockBufferOut: &block) == noErr,
                      let block else { return -1 }
                var sample: CMSampleBuffer?
                var size = f.obu.count
                guard CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: desc,
                                                sampleCount: 1, sampleTimingEntryCount: 0, sampleTimingArray: nil,
                                                sampleSizeEntryCount: 1, sampleSizeArray: &size,
                                                sampleBufferOut: &sample) == noErr, let sample else { return -1 }
                return VTDecompressionSessionDecodeFrame(session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) {
                    s, _, buffer, _, _ in if s == noErr { result.image = buffer }
                }
            }
            guard submitted == noErr, let image = result.image,
                  CVPixelBufferGetWidth(image) == width, CVPixelBufferGetHeight(image) == height,
                  CVPixelBufferGetPlaneCount(image) == 2 else { return nil }
            CVPixelBufferLockBaseAddress(image, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
            guard let yb = CVPixelBufferGetBaseAddressOfPlane(image, 0), let cb = CVPixelBufferGetBaseAddressOfPlane(image, 1)
            else { return nil }
            let ys = CVPixelBufferGetBytesPerRowOfPlane(image, 0), cs = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
            let cw = (width + 1) / 2, ch = (height + 1) / 2
            var y = [UInt8](repeating: 0, count: width * height), u = [UInt8](repeating: 0, count: cw * ch), v = u
            let yp = yb.assumingMemoryBound(to: UInt8.self), cp = cb.assumingMemoryBound(to: UInt8.self)
            for r in 0..<height { for c in 0..<width { y[r * width + c] = yp[r * ys + c] } }
            for r in 0..<ch { for c in 0..<cw { u[r * cw + c] = cp[r * cs + 2 * c]; v[r * cw + c] = cp[r * cs + 2 * c + 1] } }
            return YUV420(width: width, height: height, planes: [y, u, v])
        }
    }

    private static func fourCC(_ t: OSType) -> String {
        let chars = [24, 16, 8, 0].map { Character(UnicodeScalar(UInt8((t >> $0) & 0xFF))) }
        return String(chars)
    }

    /// nil if the decoded picture is the encoder's, else where it first differs.
    private static func compare(_ image: CVImageBuffer, _ planes: [[UInt8]], width: Int, height: Int) -> String? {
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard CVPixelBufferGetWidth(image) >= width, CVPixelBufferGetHeight(image) >= height else {
            return "output \(CVPixelBufferGetWidth(image))×\(CVPixelBufferGetHeight(image)), expected \(width)×\(height)"
        }
        let cw = (width + 1) / 2, ch = (height + 1) / 2
        let count = CVPixelBufferGetPlaneCount(image)
        func plane(_ k: Int) -> (UnsafePointer<UInt8>, Int)? {
            guard let base = CVPixelBufferGetBaseAddressOfPlane(image, k) else { return nil }
            return (UnsafePointer(base.assumingMemoryBound(to: UInt8.self)), CVPixelBufferGetBytesPerRowOfPlane(image, k))
        }
        guard count >= 2, let (y, ys) = plane(0), let (c1, c1s) = plane(1) else {
            return "output has \(count) planes (\(fourCC(CVPixelBufferGetPixelFormatType(image)))), not 4:2:0 planar"
        }
        var lumaRows = 0, chromaRows = 0, firstLuma = -1, firstChroma = -1
        for r in 0..<height {
            let row = y + r * ys
            let differs = planes[0].withUnsafeBufferPointer { memcmp(row, $0.baseAddress! + r * width, width) != 0 }
            if differs { lumaRows += 1; if firstLuma < 0 { firstLuma = r } }
        }
        if count == 2 {
            // biplanar: U and V interleaved
            for r in 0..<ch {
                let row = c1 + r * c1s
                var differs = false
                for c in 0..<cw where row[2 * c] != planes[1][r * cw + c] || row[2 * c + 1] != planes[2][r * cw + c] {
                    differs = true
                    break
                }
                if differs { chromaRows += 1; if firstChroma < 0 { firstChroma = r } }
            }
        } else if let (c2, c2s) = plane(2) {
            for r in 0..<ch {
                let u = planes[1].withUnsafeBufferPointer { memcmp(c1 + r * c1s, $0.baseAddress! + r * cw, cw) != 0 }
                let v = planes[2].withUnsafeBufferPointer { memcmp(c2 + r * c2s, $0.baseAddress! + r * cw, cw) != 0 }
                if u || v { chromaRows += 1; if firstChroma < 0 { firstChroma = r } }
            }
        }
        if lumaRows == 0 && chromaRows == 0 { return nil }
        return "luma differs on \(lumaRows) rows (first \(firstLuma)), chroma on \(chromaRows) (first \(firstChroma))"
    }

    /// 10-bit P010 (`sample >> 6`) sample-for-sample comparison against the encoder's 10-bit planes.
    private static func compare16(_ image: CVImageBuffer, _ planes: [[UInt16]], width: Int, height: Int) -> String? {
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard CVPixelBufferGetWidth(image) >= width, CVPixelBufferGetHeight(image) >= height else {
            return "output \(CVPixelBufferGetWidth(image))×\(CVPixelBufferGetHeight(image)), expected \(width)×\(height)"
        }
        let fmt = CVPixelBufferGetPixelFormatType(image)
        guard fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
            || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange else {
            return "unexpected 10-bit pixel format \(fourCC(fmt)), expected P010 (xf20/x420)"
        }
        let cw = (width + 1) / 2, ch = (height + 1) / 2
        let count = CVPixelBufferGetPlaneCount(image)
        guard count == 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(image, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(image, 1) else {
            return "output has \(count) planes (\(fourCC(fmt))), expected biplanar P010"
        }
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
        guard yStride >= width * 2, uvStride >= cw * 4 else {
            return "P010 stride too small (y \(yStride), uv \(uvStride) for \(width)×\(height))"
        }
        var lumaRows = 0, chromaRows = 0, firstLuma = -1, firstChroma = -1
        for r in 0..<height {
            let row = (yBase + r * yStride).assumingMemoryBound(to: UInt16.self)
            var differs = false
            for c in 0..<width where (row[c] >> 6) != planes[0][r * width + c] {
                differs = true
                break
            }
            if differs { lumaRows += 1; if firstLuma < 0 { firstLuma = r } }
        }
        for r in 0..<ch {
            let row = (uvBase + r * uvStride).assumingMemoryBound(to: UInt16.self)
            var differs = false
            for c in 0..<cw where (row[2 * c] >> 6) != planes[1][r * cw + c] || (row[2 * c + 1] >> 6) != planes[2][r * cw + c] {
                differs = true
                break
            }
            if differs { chromaRows += 1; if firstChroma < 0 { firstChroma = r } }
        }
        if lumaRows == 0 && chromaRows == 0 { return nil }
        return "10-bit luma differs on \(lumaRows) rows (first \(firstLuma)), chroma on \(chromaRows) (first \(firstChroma))"
    }
}
