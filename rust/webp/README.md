# glassact-webp

Glass Act's in-house RFC 9649 WebP codec in `std`-only Rust (no external crates), linked into `.build/rust/libglassact_rust.a` via `rust/native` and exposed to Swift through `Sources/GlassActWebPC` and `RustWebP`.

## Scope

- **Stage 1 (Decoder — shipped):** RFC 9649 container (`RIFF/WEBP`, `VP8L`, `VP8 `, `VP8X` + `ALPH`), full VP8L lossless decoder (all 4 transforms, color cache, meta-Huffman, LZ77 + 2D distance map), and full VP8 intra-only keyframe decoder (RFC 6386 boolean coder, 16×16/8×8/4×4 intra prediction, iWHT + iDCT, normal/simple loop filter, BT.601 fancy upsampling to BGRA with fused alpha). Verified 100% bit-exact against `libwebp` v1.6.0.
- **Stage 2 (Lossless Encoder):** VP8L `exact = 1` encoder matching `libwebp` v1.6.0 z4 on Glass Act screen traces.
- **Stage 3 (Lossy Encoder):** VP8 intra-only lossy encoder for transient first-paint keyframes, display snapshots, and thumbnails.
- **Stage 4 (Cutover):** Drop vendored `ThirdParty/libwebp`.

## Architecture & Safety

- All container, bitstream, entropy, and transform orchestration modules (`riff`, `bitreader`, `vp8l`, `vp8l_huffman`, `vp8l_transforms`, `vp8`, `vp8_bool`, `vp8_dsp`, `vp8_loopfilter`, `vp8_tables`, `vp8_yuv`) compile with `#![forbid(unsafe_code)]`; `lib.rs` contains no `unsafe` blocks and enforces `#![forbid(unsafe_op_in_unsafe_fn)]` crate-wide.
- Hot-path SIMD kernels live in four audited modules (`simd_vp8l`, `simd_vp8_dsp`, `simd_vp8_filter`, `simd_vp8_yuv`) with baseline `aarch64` NEON and `x86_64` SSE2 implementations, each carrying `// SAFETY:` comments and held bit-exact against a scalar reference by unit tests on both architectures.
- The C ABI (`capi.rs`) validates pointers/sizes and wraps calls in `std::panic::catch_unwind`.
- Decoders own reusable scratch buffers (`WebPDecoder`) so steady-state tile and stripe decodes allocate nothing (`INV-7`).

## Testing

```sh
cargo test --release --all-features --manifest-path rust/webp/Cargo.toml
cargo test --release --all-features --target x86_64-apple-darwin --manifest-path rust/webp/Cargo.toml
cargo clippy --release --all-features --tests --manifest-path rust/webp/Cargo.toml -- -D warnings
```
