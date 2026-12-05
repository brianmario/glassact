/// VP8L lossless tile codec — opcode `0x0A WEBPL`, and the striped
/// keyframes (lossless, plus the lossy cold-start first paint) and display/window
/// thumbnails, all powered by Glass Act's in-house Rust RFC 9649 WebP codec (`rust/webp`).
///
/// - **Decode (Stage 1):** RFC 9649 VP8L + VP8 + `VP8X`/`ALPH` decoder (`RustWebP` /
///   `RustWebPDecoder`): `#![forbid(unsafe_code)]` across all container/bitstream/entropy
///   modules, audited NEON/SSE2 SIMD kernels, zero steady-state per-tile allocations (`INV-7`).
/// - **Lossless encode (Stage 2):** RFC 9649 VP8L `exact = 1` encoder (`RustWebP` /
///   `RustWebPEncoder`): byte-lossless, NEON/SSE2 transform kernels, reusable per-worker
///   scratch buffers (`INV-7`).
/// - **Lossy encode (Stage 3):** RFC 6386 / RFC 9649 VP8 intra-only keyframe encoder
///   (`RustWebP` / `RustWebPEncoder`): NEON/SSE2 BGRA→YUV420, forward DCT, SSE & SATD,
///   trellis quantization, and adaptive coefficient probabilities.
public enum WebPTile {
    /// Encodes tight BGRA tile bytes losslessly (`exact = 1`, VP8L) via `RustWebP`.
    /// Returns the byte count written to `dst`, or 0 on failure or when not
    /// strictly smaller than the source (caller falls back).
    public static func encodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        RustWebP.encodeLossless(src: src, width: width, height: height, effort: effort, dst: dst)
    }

    /// VP8 lossy at `quality` (0–100): the transient striped first paint
    /// (`KeyframeCodec.webpLossyStriped`) and measurement tooling.
    /// Never used for canvas-exact content.
    public static func encodeLossy(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        RustWebP.encodeLossy(src: src, width: width, height: height, quality: quality, dst: dst)
    }

    /// Encodes a strided BGRA image as a standalone lossy WebP (`RIFF/WEBP/VP8 `) at `quality` (0–100).
    /// Used off the pixel hot path for display overview snapshots (`0x66`) and window/display
    /// thumbnails (so every macOS 14.4+ encodes WebP without relying on ImageIO's WebP writer).
    public static func encodeLossyBytes(
        src: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int, quality: Float = 70
    ) -> [UInt8]? {
        RustWebP.encodeLossyBytes(src: src, width: width, height: height,
                                  bytesPerRow: bytesPerRow, quality: quality)
    }

    /// Decodes a WEBPL payload into `dst` (tight BGRA), allocation-free in
    /// steady state via `RustWebP`. Returns the decoded byte count
    /// (`width*height*4`) or 0 on any mismatch/corruption (INV-6: callers skip,
    /// never trust). Lossless (VP8L) only: a lossy VP8 bitstream decodes
    /// "successfully" to approximate pixels, which would silently break INV-1
    /// for a WEBPL tile, a DELTA/STORE inner payload, or a lossless keyframe.
    public static func decodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        RustWebP.decodeLossless(src: src, width: width, height: height, dst: dst)
    }

    /// Decodes either WebP flavour (VP8L, VP8 intra, or VP8X+ALPH) via
    /// `RustWebP` — only for transient lossy paint and display thumbnails,
    /// which never become canvas truth (it doesn't advance tileSeq).
    public static func decodeBGRA(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        RustWebP.decodeBGRA(src: src, width: width, height: height, dst: dst)
    }
}
