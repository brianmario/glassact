import libwebp

/// VP8L lossless tile codec — opcode `0x0A WEBPL`, and the striped
/// keyframes (lossless, plus the lossy cold-start first paint).
///
/// - **Decode:** Glass Act's in-house Rust RFC 9649 decoder (`rust/webp` via
///   `RustWebP`, Stage 1): `#![forbid(unsafe_code)]` across all bitstream and
///   entropy modules, audited NEON/SSE2 SIMD kernels, zero steady-state
///   per-tile allocations (`INV-7`), and 100% bit-exact with `libwebp` v1.6.0.
///   Removes `libwebp`'s C decoder from the untrusted network path.
/// - **Encode:** vendored `libwebp` v1.6.0 until Stage 2 adds the Rust encoder
///   (see ThirdParty/THIRD_PARTY.md).
///
/// INV-7 note (documented deviation): `WebPEncode` allocates internally per
/// call. The ~2× bandwidth win is worth it; encode-side cost is included in
/// the measured throughput and the encode phase runs off the capture path.
/// Decode is allocation-free in steady state (`RustWebP` / `RustWebPDecoder`).
public enum WebPTile {
    /// Encodes tight BGRA tile bytes losslessly. Returns the byte count
    /// written to `dst`, or 0 on failure or when not strictly smaller than
    /// the source (caller falls back).
    public static func encodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress else { return 0 }
        var config = WebPConfig()
        guard WebPConfigInit(&config) != 0,
              WebPConfigLosslessPreset(&config, effort) != 0 else { return 0 }
        // BYTE-lossless, not visually lossless: libwebp's default (exact = 0)
        // may discard RGB values under alpha≈0 pixels. Real screen content is
        // opaque, so that rarely shows, but a keyframe golden with random
        // alpha would decode a correct stream into different bytes (an INV-1
        // violation).
        config.exact = 1
        var picture = WebPPicture()
        guard WebPPictureInit(&picture) != 0 else { return 0 }
        defer { WebPPictureFree(&picture) }
        picture.width = Int32(width)
        picture.height = Int32(height)
        picture.use_argb = 1
        guard WebPPictureImportBGRA(&picture, srcBase.assumingMemoryBound(to: UInt8.self),
                                    Int32(width * 4)) != 0 else { return 0 }
        var writer = WebPMemoryWriter()
        WebPMemoryWriterInit(&writer)
        defer { WebPMemoryWriterClear(&writer) }
        let encoded = withUnsafeMutablePointer(to: &writer) { writerPtr -> Bool in
            picture.writer = WebPMemoryWrite
            picture.custom_ptr = UnsafeMutableRawPointer(writerPtr)
            return WebPEncode(&config, &picture) != 0
        }
        guard encoded, writer.size > 0, writer.size < src.count, writer.size <= dst.count else {
            return 0
        }
        dstBase.copyMemory(from: writer.mem, byteCount: writer.size)
        return writer.size
    }

    /// VP8 lossy at `quality` (0–100): the transient striped first paint
    /// (`KeyframeCodec.webpLossyStriped`) and measurement
    /// tooling. Never used for canvas-exact content.
    public static func encodeLossy(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress else { return 0 }
        var config = WebPConfig()
        guard WebPConfigInit(&config) != 0,
              WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, quality) != 0 else { return 0 }
        config.method = 4
        var picture = WebPPicture()
        guard WebPPictureInit(&picture) != 0 else { return 0 }
        defer { WebPPictureFree(&picture) }
        picture.width = Int32(width)
        picture.height = Int32(height)
        guard WebPPictureImportBGRA(&picture, srcBase.assumingMemoryBound(to: UInt8.self),
                                    Int32(width * 4)) != 0 else { return 0 }
        var writer = WebPMemoryWriter()
        WebPMemoryWriterInit(&writer)
        defer { WebPMemoryWriterClear(&writer) }
        let encoded = withUnsafeMutablePointer(to: &writer) { writerPtr -> Bool in
            picture.writer = WebPMemoryWrite
            picture.custom_ptr = UnsafeMutableRawPointer(writerPtr)
            return WebPEncode(&config, &picture) != 0
        }
        guard encoded, writer.size > 0, writer.size <= dst.count else { return 0 }
        dstBase.copyMemory(from: writer.mem, byteCount: writer.size)
        return writer.size
    }

    /// Encodes a strided BGRA image as a standalone lossy WebP (`RIFF/WEBP`) at `quality` (0–100).
    /// Used off the pixel hot path for display overview snapshots (`0x66`) and window/display
    /// thumbnails (so every macOS 14.4+ encodes WebP without relying on ImageIO's WebP writer).
    public static func encodeLossyBytes(
        src: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int, quality: Float = 70
    ) -> [UInt8]? {
        guard width > 0, height > 0, bytesPerRow >= width * 4,
              let srcBase = src.baseAddress, src.count >= bytesPerRow * height else { return nil }
        var config = WebPConfig()
        guard WebPConfigInit(&config) != 0,
              WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, quality) != 0 else { return nil }
        config.method = 4
        var picture = WebPPicture()
        guard WebPPictureInit(&picture) != 0 else { return nil }
        defer { WebPPictureFree(&picture) }
        picture.width = Int32(width)
        picture.height = Int32(height)
        guard WebPPictureImportBGRA(&picture, srcBase.assumingMemoryBound(to: UInt8.self),
                                    Int32(bytesPerRow)) != 0 else { return nil }
        var writer = WebPMemoryWriter()
        WebPMemoryWriterInit(&writer)
        defer { WebPMemoryWriterClear(&writer) }
        let encoded = withUnsafeMutablePointer(to: &writer) { writerPtr -> Bool in
            picture.writer = WebPMemoryWrite
            picture.custom_ptr = UnsafeMutableRawPointer(writerPtr)
            return WebPEncode(&config, &picture) != 0
        }
        guard encoded, writer.size > 0, let mem = writer.mem else { return nil }
        return Array(UnsafeBufferPointer(start: mem, count: writer.size))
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
