# glassact-gpu-codec (Gated Prototype — Phases 1–3)

Std-only Rust CPU prototype of Glass Act's GPU-native screen codec
(`origin/gpu-codec:docs/GPU-CODEC.md`), gated from `rust/native`, shipping apps,
and wire formats while evaluating the Phase 3 BD-rate gate (**24/24 PASS** across
720p and 5K; see `BENCHMARKS.md`).

## Zero-Chain GPU-Parallel Architecture (`GSC4` Bitstream)

Every intra-frame stage has constant O(1) dependency depth (no block-to-block serial
intra prediction chain, no symbol-by-symbol adaptive entropy coding chain):

1. **Reversible `YCoCg-R` (4:4:4) + Per-Block Adaptive Chroma** (`src/color.rs`):
   lossless reversible integer color transform where grayscale text has identically
   zero chroma, colored text keeps razor-sharp `4:4:4` (`Q_444 = 2.5 * qstep`), and
   smooth regions/photos pick `4:2:0` (`Q_420 = Q_444 / 2`, bilinear 2×) by R-D cost.
2. **Hierarchy (`SB64 → SB32 → MB16 → B8`)** (`src/codec.rs`, `src/transform.rs`):
   lossless `64×64` quad collapse for uniform `SkipZero`/`SkipGolden`/`InterGlobalSkip`/
   `Solid` superblocks; `32×32`, `16×16`, `8×8`, and `4×4` orthonormal fixed-point
   integer `DCT_DCT`/`H_DCT`/`V_DCT`, plus transform skip (`IDTX`/`DPCM-H`/`DPCM-V`),
   quantized with `4×4` coefficient-group (CG) reverse-scan RDOQ.
3. **Pass 1 — Parallel 1/8-Scale Adaptive Coarse Layer** (`src/predict.rs`):
   per-64×64 superblock `8×8` integer DCT of block means on key frames and dense
   uncovered inter frames (`inter32_poor_cnt`-gated; zero bytes on sparse UI scrolls).
4. **Pass 2 — Parallel Temporal & Cross-Frame Cache** (`src/predict.rs`, `src/screen.rs`):
   6-slot phase-diverse multi-reference DPB (`LAST` + 4 recent/phase slots + `GOLDEN`),
   up to 15 dominant multi-ref global shift vectors, 8-tap sharp quarter-pel motion
   compensation (`±16383` qpel range for 5K/8K/16K), and a deterministic 1,024-slot
   persistent cross-frame `8×8` glyph/patch cache (`CACHE_8`).
5. **Pass 3A & 3B — Coarse-to-Fine + Checkerboard 4-Sided Intra** (`src/predict.rs`):
   Even `8×8`, `16×16`, and `32×32` blocks predict in parallel from the 3×3 coarse
   neighborhood (or Pass-2 borders on sparse inter frames); Odd `8×8` blocks predict
   in parallel from coarse OR all four decoded Even boundaries (Top/Bottom/Left/Right
   planar/H/V/DC, depth 2), alongside parallel in-block `2..=8` color palette (`PALETTE_8`).
6. **Pass 4 — Cycle-Free 2-Phase Parallel Intra Block Copy (`IBC_8`)** (`src/screen.rs`):
   arbitrary 1-pixel `(dx, dy)` intra copies on both key and inter frames reading
   strictly from Pass 2/3A/3B non-IBC anchor blocks (cycle- and bounds-checked by the
   decoder, `INV-6`), with a 32-entry per-frame displacement palette (`MAX_IBC_PALETTE = 32`).
7. **Pass 5 — Parallel Post-Filtering** (`src/filter.rs`):
   2-pass H/V deblocking + directional edge-preserving deringing gated by frame R-D,
   skipping palette, IBC, cache, skip, and transform-skip blocks.
8. **32-Lane Interleaved Static-Table rANS** (`src/rans.rs`):
   32 independent 32-bit rANS lanes (`PROB_BITS = 12`, `M = 4096`), 71 parallel-safe
   contexts (including `4×4` CG reverse-scan significance/level contexts) with
   per-context 1-bit prior reuse vs compact sparse/dense custom tables.
9. **Deterministic Parallelism** (`src/codec.rs`):
   chunked `std::thread::scope` worker dispatch (`--threads N`, default auto) produces
   100 % bit-identical bitstreams across all thread counts.

## Building and testing

```sh
cargo test --release --manifest-path rust/gpu-codec/Cargo.toml
cargo test --release --target x86_64-apple-darwin --manifest-path rust/gpu-codec/Cargo.toml
cargo clippy --manifest-path rust/gpu-codec/Cargo.toml --all-targets -- -D warnings
cargo clippy --target x86_64-apple-darwin --manifest-path rust/gpu-codec/Cargo.toml --all-targets -- -D warnings
cargo fmt --check --manifest-path rust/gpu-codec/Cargo.toml
```

## Benchmarking on `.scap` traces

```sh
cargo build --release --manifest-path rust/gpu-codec/Cargo.toml --bin gpu-codec-bench
rust/gpu-codec/target/release/gpu-codec-bench \
  --trace /tmp/gpu-codec-720p/typing-cc.scap --frames 100 --q 16,24,32,40 --ssimulacra2-every 10
```
