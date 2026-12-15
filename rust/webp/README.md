# glassact-webp

Glass Act's in-house RFC 9649 WebP codec in `std`-only Rust (no external crates), linked into `.build/rust/libglassact_rust.a` via `rust/native` and exposed to Swift through `Sources/GlassActWebPC` and `RustWebP`.

## Scope

- **Stage 1 (Decoder — shipped):** RFC 9649 container (`RIFF/WEBP`, `VP8L`, `VP8 `, `VP8X` + `ALPH`), full VP8L lossless decoder (all 4 transforms, color cache, meta-Huffman, LZ77 + 2D distance map), and full VP8 intra-only keyframe decoder (RFC 6386 boolean coder, 16×16/8×8/4×4 intra prediction, iWHT + iDCT, normal/simple loop filter, BT.601 fancy upsampling to BGRA with fused alpha). Verified 100% bit-exact against `libwebp` v1.6.0 and Apple `ImageIO`.
- **Stage 2 (Lossless Encoder — shipped):** Full RFC 9649 VP8L `exact = 1` byte-lossless encoder (`bitwriter`, canonical length-limited Huffman, generation-stamped `PaletteDetector` + greedy NN tour + 1/2/4-bit packing, single-pass 14-mode NEON/SSE2 predictor search, analytical 2×2 `CrossColor`, fast non-RLE strategy analyzer, O(N) 2-pass cost-modeled optimal DP on small tiles, and 32-bucket chroma-aware meta-Huffman with k-means block reassignment on large stripes). Replaces `libwebp` on all Host tile and lossless keyframe paths; verified 100% bit-exact against `libwebp` v1.6.0, Apple `ImageIO`, and `RustWebPDecoder`.
- **Stage 3 (Lossy Encoder — shipped):** RFC 6386 / RFC 9649 VP8 intra-only lossy keyframe encoder (`vp8_bool_enc`, `vp8_enc_dsp`, `vp8_enc`, `simd_vp8_enc`: NEON/SSE2 BT.601 BGRA→YUV420, forward 4×4 DCT/WHT, DC-invariant `ac_sse16x16`, batched 128-bit `satd4x4_all10`, two-stage RDO mode screening + backward-DP trellis quantization on winners, 2-pass adaptive coefficient probabilities, and `use_skip_proba`). Replaces `libwebp` on transient first-paint keyframes, display snapshots, and thumbnails; verified bit-exact against `libwebp` v1.6.0 and Apple `ImageIO`.
- **Stage 4 (Cutover — shipped):** Dropped vendored `ThirdParty/libwebp`; differential tests verify against Apple `ImageIO` plus pinned `libwebp` v1.6.0 golden vectors (`Tests/CodecTests/WebPGoldenVectors.swift`).

## Architecture & Safety

- All container, bitstream, entropy, LZ77, and transform orchestration modules (`riff`, `bitreader`, `bitwriter`, `vp8l`, `vp8l_huffman`, `vp8l_huffman_enc`, `vp8l_transforms`, `vp8l_enc_transforms`, `vp8l_lz77`, `vp8l_enc`, `vp8`, `vp8_bool`, `vp8_bool_enc`, `vp8_dsp`, `vp8_enc_dsp`, `vp8_loopfilter`, `vp8_tables`, `vp8_yuv`, `vp8_enc`) compile with `#![forbid(unsafe_code)]`; `lib.rs` contains no `unsafe` blocks and enforces `#![forbid(unsafe_op_in_unsafe_fn)]` crate-wide.
- Hot-path SIMD kernels live in six audited modules (`simd_vp8l`, `simd_vp8l_enc`, `simd_vp8_dsp`, `simd_vp8_enc`, `simd_vp8_filter`, `simd_vp8_yuv`) with baseline `aarch64` NEON and `x86_64` SSE2 implementations, each carrying `// SAFETY:` comments and held bit-exact against a scalar reference by unit tests on both architectures.
- The C ABI (`capi.rs`) validates pointers/sizes and wraps calls in `std::panic::catch_unwind`.
- Both `WebPDecoder` and `Encoder` own reusable scratch buffers so steady-state tile and stripe decodes/encodes allocate nothing (`INV-7`).

## Dual CPU / Metal VP8L Tile Encoder Sync

On Apple-silicon macOS Hosts, large 64×64 VP8L tile batches (`>= 768` full tiles, such as heavy bursts and post-dissolve 5K settles) are encoded asynchronously by `MetalVP8LTileEncoder` (`Sources/GlassActCodec/MetalVP8LShaderSource.swift` + `MetalVP8LTileEncoder.swift`, MSL 3.1) while CPU workers run `extract + LZ4 + LZBITMAP + DELTA`. Small ticks, partial edge tiles, DELTA sub-rects, keyframes, and Intel/non-GPU hosts use `rust/webp`.

**Sync contract:** Whenever RFC 9649 container framing, `exact = 1` semantics, VP8L transform behaviour, or tile wire rules change in `rust/webp/src/vp8l_enc*.rs`, update `MetalVP8LShaderSource.swift` / `MetalVP8LTileEncoder.swift` in the same change and verify `MetalVP8LTileEncoderTests` and `MetalVP8LHostIntegrationTests` decode bit-exact against both `RustWebPDecoder` and Apple `ImageIO`.

## Testing

```sh
cargo test --release --all-features --manifest-path rust/webp/Cargo.toml
cargo test --release --all-features --target x86_64-apple-darwin --manifest-path rust/webp/Cargo.toml
cargo clippy --release --all-features --tests --manifest-path rust/webp/Cargo.toml -- -D warnings
```
