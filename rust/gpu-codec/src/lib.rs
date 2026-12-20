//! Glass Act's GPU-native screen codec (`GSC4` bitstream, zero intra-frame serial prediction
//! chain and zero serial adaptive entropy chain):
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
//! - MSL 3.1 Metal GPU encoder (macOS) & decoder (macOS + iPadOS) + bit-exact CPU reference
//!
//! Linked into `rust/native` and exposed to Swift via `Sources/GlassActGSCC` (`capi` feature).

#[cfg(feature = "capi")]
pub mod capi;
pub mod codec;
pub mod color;
pub mod filter;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod metal;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod metal_decoder;
#[cfg(target_os = "macos")]
pub mod metal_encoder;
pub mod predict;
pub mod rans;
pub mod scap;
pub mod screen;
pub mod transform;

pub use codec::{
    BlockModeCell, BlockVisKind, DecoderSession, EncoderConfig, EncoderSession, FrameModeBreakdown,
    FrameModeMap, FrameResult, GSCC_BIT_DEPTH_8, GSCC_FLAG_PATCH_CACHE, GSCC_LEN, GSCC_VERSION,
    GscConfigRecord, ModeParserSession, encode_gscc, parse_gscc, render_mode_overlay_bgra,
    render_tile64_error_heatmap_bgra,
};
pub use color::{
    PERCEPTUAL_TIER1A_MIN_SCORE, PERCEPTUAL_TIER1B_MIN_SCORE, PERCEPTUAL_TIER2_MAX_SCORE,
    QualityMetrics, TILE64_SIZE, Tile64Stats, YCoCgFrame, isqrt_u64, score_bgra,
    score_single_tile_64, score_tiles_64_cpu, score_tiles_64_detailed_cpu,
};
