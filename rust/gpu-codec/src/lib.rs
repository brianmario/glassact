//! Gated std-only CPU prototype of Glass Act's GPU-native screen codec
//! (`origin/gpu-codec:docs/GPU-CODEC.md`, Phases 1-3, `GSC4` bitstream).
//!
//! Zero intra-frame serial prediction chain and zero serial adaptive entropy chain:
//! - Reversible `YCoCg-R` 4:4:4 with per-block adaptive chroma (`zero` / `4:2:0` / `4:4:4`)
//! - `SB64 -> SB32 -> MB16 -> B8` hierarchy with lossless 64x64 quad collapse and 32x32 DCT
//! - Parallel 1/8-scale adaptive coarse layer + coarse-to-fine directional/bilinear prediction
//! - Checkerboard 4-sided parallel boundary prediction (depth 2)
//! - 2-phase cycle-free parallel Intra Block Copy (`MAX_IBC_PALETTE = 32`, key & inter) +
//!   1,024-slot persistent cross-frame glyph cache
//! - Parallel in-block palette + transform skip (`IDTX` / `DPCM-H` / `DPCM-V`) + integer DCT/H/V-DCT
//! - 6-slot multi-reference DPB + 8-tap sharp quarter-pel motion compensation + global shift vectors
//! - 32-lane interleaved static-table rANS (71 contexts, 4x4 CG reverse-scan) with prior reuse
//! - Parallel 2-pass deblocking + directional deringing gated by frame R-D
//! - Deterministic `std::thread::scope` parallelism (100% bit-identical across thread counts)
//!
//! Not linked into `rust/native`, shipping apps, or wire formats.

pub mod codec;
pub mod color;
pub mod filter;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub mod metal_decoder;
#[cfg(target_os = "macos")]
pub mod metal_encoder;
pub mod predict;
pub mod rans;
pub mod scap;
pub mod screen;
pub mod transform;

pub use codec::{DecoderSession, EncoderConfig, EncoderSession, FrameModeBreakdown, FrameResult};
pub use color::{QualityMetrics, YCoCgFrame, score_bgra};
