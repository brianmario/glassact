# glassact-webp

Glass Act's in-house RFC 9649 WebP codec in pure, `std`-only Rust (no external crates).

## Scope

- **Stage 1 (Decoder):** RFC 9649 container (`RIFF/WEBP`, `VP8L`, `VP8 `, `VP8X` + `ALPH`), full VP8L lossless decoder (all 4 transforms, color cache, meta-Huffman, LZ77 + 2D distance map), and full VP8 intra-only keyframe decoder (RFC 6386 boolean coder, 16x16/8x8/4x4 intra prediction, iWHT + iDCT, normal/simple loop filter, BT.601 fancy upsampling to BGRA). Safe Rust by default, bounds-checked against hostile inputs (INV-6), reusable scratch buffers (zero per-tile allocations in steady state, INV-7), verified bit-exact against `libwebp`.
- **Stage 2 (Lossless Encoder):** VP8L `exact = 1` encoder matching `libwebp` v1.6.0 z4 on Glass Act screen traces.
- **Stage 3 (Lossy Encoder):** VP8 intra-only lossy encoder for transient first-paint keyframes, display snapshots, and thumbnails.
- **Stage 4 (Cutover):** Drop vendored `ThirdParty/libwebp`.

## Testing

```sh
cargo test --release --manifest-path rust/webp/Cargo.toml
```
