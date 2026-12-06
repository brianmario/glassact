import GlassActWebPC
import os

/// Glass Act's in-house Rust RFC 9649 WebP codec (`rust/webp`, Stages 1–3).
///
/// Decodes lossless VP8L, lossy VP8 intra keyframes, and VP8X+ALPH into tight
/// BGRA (`GWebPDecoder`), and encodes both `exact = 1` lossless VP8L and lossy
/// VP8 intra keyframes (`GWebPEncoder`) with reusable scratch buffers (`INV-7`),
/// zero third-party crates, `#![forbid(unsafe_code)]` across every container,
/// bitstream, entropy, and transform module, and audited NEON (aarch64) + SSE2
/// (x86_64) SIMD kernels verified bit-exact against scalar references.
public enum RustWebP {
    public struct Features: Equatable, Sendable {
        public var width: Int
        public var height: Int
        /// `1` = lossy VP8, `2` = lossless VP8L.
        public var format: UInt8
        public var hasAlpha: Bool
        public var hasAnimation: Bool

        public init(width: Int, height: Int, format: UInt8, hasAlpha: Bool, hasAnimation: Bool) {
            self.width = width
            self.height = height
            self.format = format
            self.hasAlpha = hasAlpha
            self.hasAnimation = hasAnimation
        }
    }

    private struct Handle: @unchecked Sendable {
        let ptr: OpaquePointer
    }

    /// Small pool of reusable `GWebPDecoder` instances so concurrent callers
    /// share zero steady-state allocations (INV-7) without per-call heap churn.
    private static let pool = OSAllocatedUnfairLock(initialState: [Handle]())
    private static let encPool = OSAllocatedUnfairLock(initialState: [Handle]())
    private static let maxPooled = 16

    @inline(__always)
    private static func withPooledEncoder<R>(_ body: (OpaquePointer) -> R) -> R {
        let handle: Handle
        if let reused = encPool.withLock({ $0.popLast() }) {
            handle = reused
        } else {
            guard let raw = gwebp_encoder_new() else {
                fatalError("gwebp_encoder_new returned nil")
            }
            handle = Handle(ptr: raw)
        }
        defer {
            let kept = encPool.withLock { list -> Bool in
                guard list.count < maxPooled else { return false }
                list.append(handle)
                return true
            }
            if !kept {
                gwebp_encoder_free(handle.ptr)
            }
        }
        return body(handle.ptr)
    }

    @inline(__always)
    private static func withPooledDecoder<R>(_ body: (OpaquePointer) -> R) -> R {
        let handle: Handle
        if let reused = pool.withLock({ $0.popLast() }) {
            handle = reused
        } else {
            guard let raw = gwebp_decoder_new() else {
                fatalError("gwebp_decoder_new returned nil")
            }
            handle = Handle(ptr: raw)
        }
        defer {
            let kept = pool.withLock { list -> Bool in
                guard list.count < maxPooled else { return false }
                list.append(handle)
                return true
            }
            if !kept {
                gwebp_decoder_free(handle.ptr)
            }
        }
        return body(handle.ptr)
    }

    /// Probes WebP header features without decoding pixels.
    public static func probe(_ src: UnsafeRawBufferPointer) -> Features? {
        guard let base = src.baseAddress, src.count > 0 else { return nil }
        var raw = GWebPFeatures()
        guard gwebp_probe(base.assumingMemoryBound(to: UInt8.self), src.count, &raw) != 0 else {
            return nil
        }
        return Features(
            width: Int(raw.width),
            height: Int(raw.height),
            format: raw.format,
            hasAlpha: raw.has_alpha != 0,
            hasAnimation: raw.has_animation != 0
        )
    }

    /// Encodes tight BGRA pixels losslessly (`exact = 1`, RIFF/WEBP/VP8L) via a pooled
    /// `GWebPEncoder`. Returns bytes written to `dst`, or `0` on failure / when not
    /// strictly smaller than `src.count` or exceeding `dst.count`.
    public static func encodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        let tightLen = width * height * 4
        let limit = min(dst.count, tightLen - 1)
        guard limit > 0 else { return 0 }
        return withPooledEncoder { enc in
            gwebp_encode_lossless_bgra(
                enc,
                srcBase.assumingMemoryBound(to: UInt8.self),
                tightLen,
                UInt32(width),
                UInt32(height),
                effort,
                dstBase.assumingMemoryBound(to: UInt8.self),
                limit
            )
        }
    }

    /// Encodes tight BGRA pixels as a lossy VP8 intra keyframe (`RIFF/WEBP/VP8 `) at
    /// `quality` (0–100) via a pooled `GWebPEncoder`. Returns bytes written to `dst`,
    /// or `0` on failure / when output exceeds `dst.count`.
    public static func encodeLossy(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0 else { return 0 }
        return encodeLossyStrided(src: src, width: width, height: height,
                                  bytesPerRow: width * 4, quality: quality, dst: dst)
    }

    /// Encodes strided BGRA pixels (`bytesPerRow >= width * 4`) as a lossy VP8 intra
    /// keyframe (`RIFF/WEBP/VP8 `) at `quality` (0–100) via a pooled `GWebPEncoder`.
    public static func encodeLossyStrided(
        src: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0, bytesPerRow >= width * 4,
              let srcBase = src.baseAddress,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        let needed = (height - 1) * bytesPerRow + width * 4
        guard src.count >= needed else { return 0 }
        return withPooledEncoder { enc in
            gwebp_encode_lossy_bgra_strided(
                enc,
                srcBase.assumingMemoryBound(to: UInt8.self),
                src.count,
                UInt32(width),
                UInt32(height),
                bytesPerRow,
                quality,
                dstBase.assumingMemoryBound(to: UInt8.self),
                dst.count
            )
        }
    }

    /// Encodes strided BGRA pixels as a standalone lossy WebP (`RIFF/WEBP/VP8 `) at
    /// `quality` (0–100), returning the exact byte array (for thumbnails/snapshots).
    public static func encodeLossyBytes(
        src: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int,
        quality: Float = 70
    ) -> [UInt8]? {
        guard width > 0, height > 0, bytesPerRow >= width * 4,
              src.baseAddress != nil,
              src.count >= (height - 1) * bytesPerRow + width * 4 else { return nil }
        let pixels = width * height
        for cap in [max(4096, pixels * 2 + 4096), max(16384, pixels * 4 + 16384)] {
            var buf = [UInt8](repeating: 0, count: cap)
            let n = buf.withUnsafeMutableBytes { dst in
                encodeLossyStrided(src: src, width: width, height: height,
                                   bytesPerRow: bytesPerRow, quality: quality, dst: dst)
            }
            if n > 0 {
                return Array(buf.prefix(n))
            }
        }
        return nil
    }

    /// Decodes a lossless VP8L WebP payload into `dst` (tight BGRA).
    /// Returns `width * height * 4` on success, or `0` on any mismatch, lossy
    /// stream, animation, or corruption (INV-1 / INV-6).
    public static func decodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        decode(src: src, width: width, height: height, dst: dst, requireLossless: true)
    }

    /// Decodes either WebP flavour (VP8L, VP8 intra, or VP8X + ALPH) into `dst` (tight BGRA).
    /// Returns `width * height * 4` on success, or `0` on any mismatch or corruption.
    public static func decodeBGRA(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        decode(src: src, width: width, height: height, dst: dst, requireLossless: false)
    }

    private static func decode(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer, requireLossless: Bool
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count > 0,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        return withPooledDecoder { dec in
            gwebp_decode_bgra(
                dec,
                srcBase.assumingMemoryBound(to: UInt8.self),
                src.count,
                UInt32(width),
                UInt32(height),
                requireLossless ? 1 : 0,
                dstBase.assumingMemoryBound(to: UInt8.self),
                dst.count
            )
        }
    }
}

/// Dedicated single-owner reusable Rust WebP decoder for zero-lock callers
/// (e.g. a serial-queue-confined engine or benchmark loop).
public final class RustWebPDecoder {
    private let raw: OpaquePointer

    public init() {
        guard let ptr = gwebp_decoder_new() else {
            fatalError("gwebp_decoder_new returned nil")
        }
        self.raw = ptr
    }

    deinit {
        gwebp_decoder_free(raw)
    }

    public func decodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count > 0,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        return gwebp_decode_bgra(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            src.count,
            UInt32(width),
            UInt32(height),
            1,
            dstBase.assumingMemoryBound(to: UInt8.self),
            dst.count
        )
    }

    public func decodeBGRA(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count > 0,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        return gwebp_decode_bgra(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            src.count,
            UInt32(width),
            UInt32(height),
            0,
            dstBase.assumingMemoryBound(to: UInt8.self),
            dst.count
        )
    }
}

/// Dedicated single-owner reusable Rust WebP encoder (VP8L lossless + VP8 lossy)
/// for zero-lock callers (e.g. `HostEngine` per-worker encode contexts or benchmark loops, `INV-7`).
public final class RustWebPEncoder {
    private let raw: OpaquePointer

    public init() {
        guard let ptr = gwebp_encoder_new() else {
            fatalError("gwebp_encoder_new returned nil")
        }
        self.raw = ptr
    }

    deinit {
        gwebp_encoder_free(raw)
    }

    /// Encodes tight BGRA pixels losslessly (`exact = 1`). Returns bytes written to
    /// `dst`, or `0` when output is not strictly smaller than `width * height * 4`
    /// or does not fit in `dst`.
    public func encodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        let tightLen = width * height * 4
        let limit = min(dst.count, tightLen - 1)
        guard limit > 0 else { return 0 }
        return gwebp_encode_lossless_bgra(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            tightLen,
            UInt32(width),
            UInt32(height),
            effort,
            dstBase.assumingMemoryBound(to: UInt8.self),
            limit
        )
    }

    /// Encodes tight BGRA pixels losslessly without the strictly-smaller-than-RAW gate
    /// (for tests exercising incompressible or tiny inputs).
    public func encodeLosslessUnchecked(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        return gwebp_encode_lossless_bgra(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            width * height * 4,
            UInt32(width),
            UInt32(height),
            effort,
            dstBase.assumingMemoryBound(to: UInt8.self),
            dst.count
        )
    }

    /// Encodes tight BGRA pixels as a lossy VP8 intra keyframe (`RIFF/WEBP/VP8 `) at
    /// `quality` (0–100), zero-allocation in steady state (`INV-7`).
    public func encodeLossy(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        return gwebp_encode_lossy_bgra_strided(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            src.count,
            UInt32(width),
            UInt32(height),
            width * 4,
            quality,
            dstBase.assumingMemoryBound(to: UInt8.self),
            dst.count
        )
    }

    /// Fast single-pass I16x16 + deadzone lossy VP8 encoder for churning tiles (`#121`),
    /// zero-allocation in steady state (`INV-7`). Returns bytes written to `dst`, or `0`
    /// on failure / when not strictly smaller than `width * height * 4` or exceeding `dst.count`.
    public func encodeLossyFast(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress, dst.count > 0 else { return 0 }
        let tightLen = width * height * 4
        let limit = min(dst.count, tightLen - 1)
        guard limit > 0 else { return 0 }
        return gwebp_encode_lossy_fast_bgra(
            raw,
            srcBase.assumingMemoryBound(to: UInt8.self),
            tightLen,
            UInt32(width),
            UInt32(height),
            quality,
            dstBase.assumingMemoryBound(to: UInt8.self),
            limit
        )
    }
}
