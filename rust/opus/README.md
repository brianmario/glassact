# glassact-opus

Glass Act's in-house RFC 6716 / RFC 8251 Opus codec in `std`-only Rust (no external crates), linked into `.build/rust/libglassact_rust.a` via `rust/native` and exposed to Swift through `Sources/GlassActOpusC` and `RustOpus`.

## Scope

- **Stage 1 (CELT Decoder + Encoder + Host Cutover — shipped):**
  - Complete RFC 6716 §3 / RFC 8251 §4 Opus packet framing and TOC parser (`packet.rs`, enforcing `[R1]`–`[R7]` and overflow-safe padding checks).
  - Full 48 kHz mono/stereo RFC 6716 §4.3 / §4.4 / RFC 8251 CELT decoder (`CeltDecoder` in `celt_dec.rs`) across all four CELT frame sizes (2.5, 5, 10, 20 ms), NB/WB/SWB/FB bandwidths, multi-frame code 0/1/2/3 packets, intensity & dual stereo, folding, Haar TF, anti-collapse, pitch postfilter (IIR comb), and pitch + LPC / comfort-noise PLC.
  - Full 48 kHz mono/stereo RFC 6716 §5 CELT encoder (`CeltEncoder` in `celt_enc.rs`, `RESTRICTED_LOWDELAY`, 2.5 ms / 120-sample lookahead) across 2.5/5/10/20 ms, NB/WB/SWB/FB, VBR/CVBR/CBR rate control, pitch prefilter (FIR comb), high-pass transient analysis, Viterbi TF analysis, two-pass coarse energy, spreading/tonality analysis, dynamic allocation, allocation trim, stereo/intensity analysis, and VBR 3-byte `silence = 1` frames once `in_mem` drains (`INV-10`). Verified against `libopus 1.6.1` across 21 streams (680 frames): **0 `OPUS_GET_FINAL_RANGE` mismatches** and bit-exact decoder SNR parity.
  - Replaces Apple AudioToolbox on the Host Opus encode path (`SystemAudioCodec.opus.makeEncoder` → `RustOpusEncoder`, 48 kHz stereo, 10 ms, 96 kbit/s CVBR, 2.5 ms lookahead).
- **Stage 2 (SILK + Hybrid Decoder + Viewer Cutover — shipped):**
  - Complete RFC 6716 §4.2 + RFC 8251 (§3/§5/§6/§7) fixed-point SILK decoder (`silk/`): NB (8 kHz), MB (12 kHz), and WB (16 kHz) across 10/20/40/60 ms frames, mono/stereo/M2S/S2M/channel-switching, NLSF codebook decode + stabilization + `NLSF2A`, shell pulse & sign decoding, LBRR skipping, LTP + LPC synthesis, adaptive mid/side stereo prediction (`stereo_MS_to_LR`), SILK PLC (`silk_PLC` + `silk_PLC_glue_frames`) + CNG (`silk_CNG`), and polyphase allpass/FIR upsampling (`8/12/16 → 48 kHz`).
  - Unified RFC 6716 §4.5 / RFC 8251 §9 `OpusDecoder` (`opus_dec.rs`) supporting SILK-only, Hybrid (SWB/FB 10/20 ms sharing `RangeDecoder` with CELT bands 17..19/21), CELT-only, RFC 6716 §4.5.1.3 5 ms CELT redundancy framing in both directions (`CELT→SILK` and `SILK→CELT`), seamless unassisted mode-switch cross-fades, `Hybrid→SILK` fade-out, and PLC across all modes.
  - Verified against Homebrew `libopus 1.6.1` on both `aarch64` and `x86_64` across 61 streams (1,855 frames: 40 SILK/Hybrid/mode-switch/multi-frame streams + 21 Stage 1 CELT streams): **0 `OPUS_GET_FINAL_RANGE` mismatches**, bit-exact (`0.0` max error) on all 23 SILK cases including PLC, DTX/CNG, LBRR, and channel switches, and 99.4–126.5 dB SNR on all non-PLC Hybrid, mode-switch, and CELT streams.
  - Replaces Apple AudioToolbox on the Viewer Opus decode path (`SystemAudioCodec.opus.makeDecoder` → `RustOpusDecoder`), retiring `AudioToolbox` from `GlassActCore` while retaining full §12 SILK/Hybrid compatibility with older Hosts.

## Architecture & Safety

- All packet, range-coder, SILK, unified Opus decoder, Laplace, CWRS, bit-allocation, PVQ, band-energy, FFT, MDCT, pitch, CELT decoder, and CELT encoder modules compile with `#![forbid(unsafe_code)]`; `lib.rs` enforces `#![forbid(unsafe_op_in_unsafe_fn)]` crate-wide.
- Audited baseline `aarch64` NEON and `x86_64` SSE2 DSP kernels live in `simd.rs` (`inner_prod`, 4-lag `pitch_xcorr`, 5-tap `comb_filter_fir_tail`), each carrying `// SAFETY:` comments and scalar-parity unit tests on both architectures.
- The C ABI (`capi.rs`, `capi` feature) validates pointers/sizes/overflows and wraps every entry point in `std::panic::catch_unwind`.
- Both `CeltEncoder` and `OpusDecoder` own fixed scratch buffers so steady-state encodes, decodes (SILK/Hybrid/CELT), and PLC perform zero heap allocations (`INV-7`).

## Testing

```sh
cargo test --release --all-features --manifest-path rust/opus/Cargo.toml
cargo test --release --all-features --target x86_64-apple-darwin --manifest-path rust/opus/Cargo.toml
cargo clippy --manifest-path rust/opus/Cargo.toml --all-targets --all-features -- -D warnings
```
