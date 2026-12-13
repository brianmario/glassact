# glassact-opus

Glass Act's in-house RFC 6716 / RFC 8251 Opus codec in `std`-only Rust (no external crates), linked into `.build/rust/libglassact_rust.a` via `rust/native` and exposed to Swift through `Sources/GlassActOpusC` and `RustOpus`.

## Scope

- **Stage 1 (CELT Decoder + Encoder + Host Cutover — shipped):**
  - Complete RFC 6716 §3 / RFC 8251 §4 Opus packet framing and TOC parser (`packet.rs`, enforcing `[R1]`–`[R7]` and overflow-safe padding checks).
  - Full 48 kHz mono/stereo RFC 6716 §4.3 / §4.4 / RFC 8251 CELT decoder (`CeltDecoder` in `celt_dec.rs`) across all four CELT frame sizes (2.5, 5, 10, 20 ms), NB/WB/SWB/FB bandwidths, multi-frame code 0/1/2/3 packets, intensity & dual stereo, folding, Haar TF, anti-collapse, pitch postfilter (IIR comb), and pitch + LPC / comfort-noise PLC. Verified against Homebrew `libopus 1.6.1` across 21 diverse test streams (665 frames): **0 `OPUS_GET_FINAL_RANGE` mismatches** and **99.4–115.2 dB SNR** on all non-PLC streams.
  - Full 48 kHz mono/stereo RFC 6716 §5 CELT encoder (`CeltEncoder` in `celt_enc.rs`, `RESTRICTED_LOWDELAY`, 2.5 ms / 120-sample lookahead) across 2.5/5/10/20 ms, NB/WB/SWB/FB, VBR/CVBR/CBR rate control, pitch prefilter (FIR comb), high-pass transient analysis, Viterbi TF analysis, two-pass coarse energy, spreading/tonality analysis, dynamic allocation, allocation trim, stereo/intensity analysis, and VBR 3-byte `silence = 1` frames once `in_mem` drains (`INV-10`). Verified against `libopus 1.6.1` across 21 streams (680 frames): **0 `OPUS_GET_FINAL_RANGE` mismatches** and bit-exact decoder SNR parity.
  - Replaces Apple AudioToolbox on the Host Opus encode path (`SystemAudioCodec.opus.makeEncoder` → `RustOpusEncoder`, 48 kHz stereo, 10 ms, 96 kbit/s CVBR, 2.5 ms lookahead). Decoding stays on AudioToolbox in Stage 1 so Viewers stay compatible with older Hosts that emit SILK/Hybrid frames (`docs/DESIGN.md` §12).
- **Stage 2 (Planned):** RFC 6716 SILK + Hybrid decoder for Viewer cutover.

## Architecture & Safety

- All packet, range-coder, Laplace, CWRS, bit-allocation, PVQ, band-energy, FFT, MDCT, pitch, decoder, and encoder modules compile with `#![forbid(unsafe_code)]`; `lib.rs` enforces `#![forbid(unsafe_op_in_unsafe_fn)]` crate-wide.
- Audited baseline `aarch64` NEON and `x86_64` SSE2 DSP kernels live in `simd.rs` (`inner_prod`, 4-lag `pitch_xcorr`, 5-tap `comb_filter_fir_tail`), each carrying `// SAFETY:` comments and scalar-parity unit tests on both architectures.
- The C ABI (`capi.rs`, `capi` feature) validates pointers/sizes/overflows and wraps every entry point in `std::panic::catch_unwind`.
- Both `CeltEncoder` and `CeltDecoder` own fixed scratch buffers so steady-state encodes, decodes, and PLC perform zero heap allocations (`INV-7`).

## Testing

```sh
cargo test --release --all-features --manifest-path rust/opus/Cargo.toml
cargo test --release --all-features --target x86_64-apple-darwin --manifest-path rust/opus/Cargo.toml
cargo clippy --manifest-path rust/opus/Cargo.toml --all-targets --all-features -- -D warnings
```
