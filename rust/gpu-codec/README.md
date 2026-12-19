# glassact-gpu-codec (Gated Prototype — Phases 1–4)

Std-only Rust CPU reference prototype and macOS Metal 3.1 GPU encoder & decoder for
Glass Act's GPU-native screen codec (`origin/gpu-codec:docs/GPU-CODEC.md`), gated from
`rust/native`, shipping apps, and wire formats.

- **Phase 3 CPU Prototype BD-rate Gate:** **24/24 PASS** across 720p and 5K (`BENCHMARKS.md`,
  snapshot `4_997_210_425_736_076_547`).
- **Phase 4 Metal GPU Encoder & Decoder Gate:** **24/24 BD-rate PASS** (PSNR-Y & SSIMULACRA2
  vs VT HEVC 4:2:0, VT HEVC 4:4:4, and `libaom` speed 9 across 720p and 5K), **4/4 5K speed
  PASS** vs `libaom` speed 9 (`4.41–12.81 ms/f` / `78.0–226.9 fps` encode; `2.24–5.49 ms/f` /
  `182–445 fps` decode at 5K, `0.33–1.05 ms/f` / `950–3,044 fps` decode at 720p), **0 CPU pixel
  diffs** across all `3,200` sweep frames, and **100 % byte-exact determinism** across runs.

## Zero-Chain GPU-Parallel Architecture (`GSC4` Bitstream)

Every intra-frame stage has constant O(1) dependency depth (no block-to-block serial
intra prediction chain, no symbol-by-symbol adaptive entropy coding chain):

1. **Reversible `YCoCg-R` (4:4:4) + Per-Block Adaptive Chroma** (`src/color.rs`,
   `shaders/gsc4_common.metal`): lossless reversible integer color transform where grayscale
   text has identically zero chroma, colored text keeps razor-sharp `4:4:4`, and smooth
   regions/photos pick `4:2:0` (bilinear 2×) by R-D cost.
2. **Hierarchy (`SB64 → SB32 → MB16 → B8`)** (`src/codec.rs`, `src/transform.rs`,
   `shaders/gsc4_encode.metal`): lossless `64×64` quad collapse for uniform
   `SkipZero`/`SkipGolden`/`InterGlobalSkip`/`Solid` superblocks; `32×32`, `16×16`, `8×8`,
   and `4×4` orthonormal fixed-point integer `DCT_DCT`/`H_DCT`/`V_DCT`, plus transform skip
   (`IDTX`/`DPCM-H`/`DPCM-V`), quantized with `4×4` coefficient-group (CG) reverse-scan RDOQ.
3. **Pass 1 — Parallel 1/8-Scale Adaptive Coarse Layer** (`src/predict.rs`,
   `k_enc_encode_coarse`): per-64×64 superblock `8×8` integer DCT of block means on key frames
   and dense uncovered inter frames (`inter32_poor_cnt`-gated; zero bytes on sparse UI scrolls).
4. **Pass 2 — Parallel Temporal & Cross-Frame Cache** (`src/predict.rs`, `src/screen.rs`,
   `k_enc_build_ref_hash` / `k_enc_global_mv_vote_*` / `k_enc_sb32_inter`): 6-slot
   phase-diverse multi-reference DPB (`LAST` + 4 recent/phase slots + `GOLDEN` backed by a
   7-slot zero-copy GPU `recon_dpb`/`src_bgr_dpb` pool), up to 15 dominant multi-ref global
   shift vectors discovered via `16×8` TG-SRAM tiled `8×8` BGR patch hashing, 8-tap sharp
   quarter-pel motion compensation (`±16383` qpel range), and a deterministic 1,024-slot
   persistent cross-frame `8×8` glyph/patch cache (`CACHE_8`).
5. **Pass 3A & 3B — Coarse-to-Fine + Checkerboard 4-Sided Intra** (`src/predict.rs`,
   `k_enc_pass3a_*` / `k_enc_pass3b_odd8`): Even `8×8`, `16×16`, and `32×32` blocks predict in
   parallel from the 3×3 coarse neighborhood (or Pass-2 borders on sparse inter frames); Odd
   `8×8` blocks predict in parallel from coarse OR all four decoded Even boundaries
   (Top/Bottom/Left/Right planar/H/V/DC, depth 2), alongside parallel in-block `2..=8` color
   palette (`PALETTE_8`).
6. **Pass 4 — Cycle-Free 2-Phase Parallel Intra Block Copy (`IBC_8`)** (`src/screen.rs`,
   `k_enc_key_ibc_*` / `k_enc_inter_ibc_*`): arbitrary 1-pixel `(dx, dy)` intra copies on both
   key and inter frames reading strictly from Pass 2/3A/3B non-IBC anchor blocks (cycle- and
   bounds-checked by the decoder, `INV-6`), using `16×8` TG-SRAM tiled O(1) Pin-Drop hashing
   into SLC-resident `24 MB` hash tables and a 32-entry per-frame displacement palette
   (`MAX_IBC_PALETTE = 32`).
7. **Pass 5 — Parallel Post-Filtering** (`src/filter.rs`, `shaders/gsc4_decode.metal`):
   2-pass H/V deblocking + directional edge-preserving deringing skipping palette, IBC, cache,
   skip, and transform-skip blocks.
8. **32-Lane Interleaved Static-Table rANS** (`src/rans.rs`): 32 independent 32-bit rANS lanes
   (`PROB_BITS = 12`, `M = 4096`), 71 parallel-safe contexts with per-context 1-bit prior reuse,
   parallel 8-worker × 4-lane reciprocal-multiply `FastRansEncoder`, and single-lookup 32-bit
   `packed_lut` `FastRansDecoder`.
9. **Std-Only Metal Runtime & Determinism** (`src/metal.rs`, `src/metal_encoder.rs`,
   `src/metal_decoder.rs`): zero external crates (direct `objc_msgSend` to `Metal.framework`,
   `MTLLanguageVersion3_1`, `MTLMathModeSafe`), 32-bit `Apple7+` `atomic_fetch_max_explicit`
   coordinate-ordered hash tables (`28 MiB` across 7 DPB slots), and coordinate-filtered
   global-MV voting produce 100 % byte-exact bitstreams across repeated GPU runs and 0 pixel
   diffs against `DecoderSession`.

## Building and testing

```sh
cargo fmt --check --manifest-path rust/gpu-codec/Cargo.toml
cargo clippy --manifest-path rust/gpu-codec/Cargo.toml --all-targets -- -D warnings
cargo clippy --target x86_64-apple-darwin --manifest-path rust/gpu-codec/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path rust/gpu-codec/Cargo.toml
cargo test --release --target x86_64-apple-darwin --manifest-path rust/gpu-codec/Cargo.toml
```

## Benchmarking on `.scap` traces

```sh
cargo build --release --manifest-path rust/gpu-codec/Cargo.toml --bin gpu-codec-bench

# Metal GPU encoder + Metal GPU decoder + 100 % bit-exact CPU verification & SSIMULACRA2:
rust/gpu-codec/target/release/gpu-codec-bench \
  --trace /tmp/gpu-codec-720p/scroll-win.scap --frames 100 --q 16,24,32,40 \
  --ssimulacra2-every 10 --metal --verify-cpu

# Standalone 5K real-time Metal GPU throughput + 64-bit FNV-1a bitstream digest:
rust/gpu-codec/target/release/gpu-codec-bench \
  --trace "$HOME/Library/Application Support/Glass Act/traces/glassact-1786116475.scap" \
  --frames 100 --q 24 --metal --no-score --digest
```
