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

- **Stage 3 (RFC 7845 Multistream 5.1 / 7.1 Surround):**
  - Full RFC 6716 Appendix B self-delimiting packet framing (`parse_self_delimited_packet` across all 4 frame-count codes, CBR/VBR, and padding; `encode_frame_length`) and zero-allocation `validate_multistream_packet` (`INV-6`/`INV-7`).
  - `OpusMultistreamEncoder` and `OpusMultistreamDecoder` (`multistream.rs`, `#![forbid(unsafe_code)]`) supporting arbitrary RFC 7845 channel mappings plus Mapping Family 1 presets (5.1: 4 streams / 2 coupled, 256 kbit/s default; 7.1: 5 streams / 3 coupled, 450 kbit/s default), dedicated Narrowband LFE dynalloc coding on Bark bands 0–1, live bitrate adjustment (`set_bitrate`), per-substream SILK/Hybrid/CELT + PLC decoding, and `gopus_ms_*` C ABI (`capi.rs`).
  - Verified against Homebrew `libopus 1.6.1` (`opus_multistream_surround_encoder_create` / `opus_multistream_decoder_create`) on both `aarch64` and `x86_64`: 0 `OPUS_GET_FINAL_RANGE` mismatches across 200 encoded frames and 175 decoded frames (`0.000007` max PCM abs diff across CELT/Hybrid/SILK 5.1 & 7.1).

## Architecture & Safety

- All packet, range-coder, SILK, unified Opus decoder, Laplace, CWRS, bit-allocation, PVQ, band-energy, FFT, MDCT, pitch, CELT decoder, and CELT encoder modules compile with `#![forbid(unsafe_code)]`; `lib.rs` enforces `#![forbid(unsafe_op_in_unsafe_fn)]` crate-wide.
- Audited baseline `aarch64` NEON and `x86_64` SSE2 DSP kernels live in `simd.rs` (26 kernels total: 11 CELT DSP kernels including `inner_prod`, `dual_inner_prod_sum`, 8-lag `pitch_xcorr`, `pitch_downsample_2x`, `fir5_in_place`, `comb_filter_fir_tail`, `pvq_search`, `scale_i32_to_f32`, `exp_rotation1_strided`, `deemphasis_stereo`, and `preemphasis_stereo`; 7 KissFFT/MDCT/Hadamard kernels `fft_bfly5_m1`, `fft_bfly3_m5`, `fft_bfly2`, `fft_bfly4`, `cpx_mul_in_place`, `hadamard_deinterleave_2_4`, and `hadamard_interleave_2_4`; and 8 bit-exact SILK integer kernels `silk_resampler_fir12`, `silk_lpc_synth_order16`, `silk_lpc_synth_order10`, `silk_pxq_gain_sat16`, `silk_stereo_ms_to_lr_body`, `silk_stereo_ms_to_lr_sat16`, `silk_lpc_analysis`, and `interleave_stereo_i16`, with balanced-tree/unrolled scalar fallbacks on `x86_64` for the 3 `smulwb` kernels that baseline SSE2 lacks), each carrying `// SAFETY:` comments and scalar-parity unit tests on both architectures.
- Performance architecture: compile-time `const fn` CWRS (6.3 KiB) and `BITS2PULSES_TABLES` ROMs, exact `u128` reciprocal division (`UDIV256_RECIP`) and `TELL_FRAC_CORRECTION` in range coding, zero-`libm` transcendental polynomials (`celt_log2`/`celt_exp2`/`celt_cos_norm`/quadrant-1 `atan2`), sliding 8,192-sample `decode_mem` and `pre_buf` rings, and reused MDCT/bands/PVQ/SILK scratch buffers.
- The C ABI (`capi.rs`, `capi` feature) validates pointers/sizes/overflows and wraps every entry point in `std::panic::catch_unwind`.
- Both `CeltEncoder` and `OpusDecoder` own fixed scratch buffers so steady-state encodes, decodes (SILK/Hybrid/CELT), and PLC perform zero heap allocations (`INV-7`).

## Testing

```sh
cargo test --release --all-features --manifest-path rust/opus/Cargo.toml
cargo test --release --all-features --target x86_64-apple-darwin --manifest-path rust/opus/Cargo.toml
cargo clippy --manifest-path rust/opus/Cargo.toml --all-targets --all-features -- -D warnings
```
