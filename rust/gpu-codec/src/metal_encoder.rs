//! Metal GPU encoder for Glass Act's GPU-native screen codec (`GSC4` bitstream).
//!
//! Architecture:
//! - **GPU-resident DPB pools**: 7-slot `recon_dpb` (`YCoCg-R` `i16`) + 7-slot `src_bgr_dpb`
//!   (packed 32-bit `BGR0` / lossless `YCoCg` key for 3x coalesced exact-match & GMV hashing)
//!   + 1-frame `cur_ycc` scratch, zero frame copies on `refresh_mask` updates.
//! - **Constant `RansModel` log2 cost LUT (~1.8 KiB)**: every GPU R-D decision (4x4 CG RDOQ,
//!   transform selection, adaptive 0/4:2:0/4:4:4 chroma, motion search, palette, IBC, splits)
//!   uses exact Laplace-smoothed Shannon symbol bit costs.
//! - **Stream-compacted active worklists + GPU indirect dispatch**:
//!   - Key frame: **1 `MTLCommandBuffer`** (Ingest+Solid -> O(1) Pin-Drop IBC -> Coarse
//!     -> Intra32 -> MB16 -> B8 -> Pass 3B Odd -> Pass 4 Key IBC commit).
//!   - Static inter frame: **1 `MTLCommandBuffer`** (~0.6 ms at 5K -> zero-copy DPB alias).
//!   - Active inter frame: **2 `MTLCommandBuffer`s** (`CB 1`: Ingest+Diff+RefHash+Multi-Ref GMV;
//!     `CB 2`: SB32 -> Inter32 -> Dynamic Coarse -> Intra32 -> MB16 -> B8 -> Pass 3A -> Pass 3B
//!     -> Pass 4 O(1) Pin-Drop Inter IBC).
//! - **Fast zero-alloc CPU 32-lane rANS serializer (`FastRansEncoder`)**: `SB64` quad collapse,
//!   unused coarse tile pruning, `IBC_PALETTE` ranking, deterministic `(y, x)` `PatchCache`
//!   update, and 6-slot DPB refresh.
//! - **100% bit-exact reconstruction**: `MetalEncoderSession` GPU recon matches both CPU
//!   `DecoderSession` and `MetalDecoderSession` bit-for-bit (0 pixel diffs).

use std::collections::HashMap;
use std::mem::size_of;
use std::time::Instant;

use crate::codec::{
    ALPHABET_SIZES, CTX_B8_MODE, CTX_CACHE_HI, CTX_CACHE_LO, CTX_CBP_C, CTX_CBP_Y, CTX_CHROMA_MODE,
    CTX_COARSE_ACTIVE, CTX_GLOBAL_MV_IDX, CTX_HAS_RESID, CTX_IBC_PAL_IDX, CTX_INTRA_EVEN,
    CTX_INTRA_ODD, CTX_MB16_MODE, CTX_PAL_COUNT, CTX_PAL_LIT, CTX_PAL_MATCH_L, CTX_PAL_MATCH_U,
    CTX_SB32_MODE, CTX_SB64_MODE, CTX_SPLIT_4X4, CTX_SUB_EOB, CTX_TX_INTER, CTX_TX_INTRA,
    ChromaMode, EncoderConfig, FrameModeBreakdown, GOLDEN_REF, IBC_CUSTOM_IDX, MAGIC,
    MAX_IBC_PALETTE, MvSpec, NUM_CTX, NUM_REFS, cg_coded_ctx, default_rans_model, emit_last_cg,
    emit_mv_comp, emit_mv_spec, emit_nonzero_level, emit_solid_color, emit_solid_val, lvl_ctx_cg,
    sig_ctx_cg,
};
use crate::color::YCoCgFrame;
use crate::filter::FilterMode;
use crate::metal::{
    AutoreleasePool, MTLSize, MetalBuffer, MetalContext, MetalLibrary, MetalPipeline, assemble_msl,
};
use crate::rans::{FastRansEncoder, Token};
use crate::screen::{MAX_GLOBAL_MVS, PATCH_CACHE_SIZE, PatchCache};
use crate::transform::{TX_SCALE, nb_mag_rev, scan_order};

const DPB_POOL_FRAMES: usize = NUM_REFS + 1; // 7 slots -> always >= 1 free buffer

const REF_HT_SIZE: usize = 1 << 20;
const GMV_VOTE_SIZE: usize = 4096;
const IBC_HT_SIZE: usize = 1 << 21;
const IBC_FREQ_SIZE: usize = 4096;
const CACHE_HT_SIZE: usize = 4096;
const CACHE_HT_MASK: usize = CACHE_HT_SIZE - 1;

// Decision kinds matching `gsc4_encode.metal`
const SB32_SKIP_ZERO: u8 = 0;
const SB32_GLOBAL_SKIP: u8 = 1;
const SB32_SOLID: u8 = 2;
const SB32_SPLIT16: u8 = 3;
const SB32_SKIP_GOLDEN: u8 = 4;
const SB32_INTER: u8 = 5;
const SB32_INTRA: u8 = 6;

const MB16_SKIP_ZERO: u8 = 0;
const MB16_INTER: u8 = 1;
const MB16_INTRA: u8 = 2;
const MB16_SOLID: u8 = 3;
const MB16_SPLIT8: u8 = 4;
const MB16_SKIP_GOLDEN: u8 = 5;

const B8_SKIP_ZERO: u8 = 0;
const B8_INTER: u8 = 1;
const B8_INTRA: u8 = 2;
const B8_IBC: u8 = 3;
const B8_CACHE: u8 = 4;
const B8_PALETTE: u8 = 5;
const B8_SKIP_GOLDEN: u8 = 6;

// Enable flag bits matching `gsc4_encode.metal`
const EF_IBC: u32 = 1 << 0;
const EF_PATCH_CACHE: u32 = 1 << 1;
const EF_PALETTE: u32 = 1 << 2;
const EF_CHECKERBOARD: u32 = 1 << 3;
const EF_TX_SKIP: u32 = 1 << 4;
const EF_ADAPTIVE_CHROMA: u32 = 1 << 5;
const EF_QPEL: u32 = 1 << 6;
const EF_GOLDEN: u32 = 1 << 7;

// Counter indices
const CNT_SB_CHANGED: usize = 0;
const CNT_HAS_COARSE: usize = 4;
const CNT_COEFF_CURSOR: usize = 12;
const CNT_PAL_CURSOR: usize = 13;
const CNT_EXACT_REF_BASE: usize = 16;
const NUM_COUNTERS: usize = 24;

// Indirect dispatch slot byte offsets (16 bytes per slot)
const IND_GMV_INT: usize = 0;
const IND_GMV_QPEL: usize = 16;
const IND_SB32_INTER: usize = 2 * 16;
const IND_MARK_COARSE: usize = 3 * 16;
const IND_ENCODE_COARSE: usize = 4 * 16;
const IND_SB32_INTRA: usize = 5 * 16;
const IND_EXPAND_MB16: usize = 6 * 16;
const IND_MB16_PASS2B: usize = 7 * 16;
const IND_B8_PASS2B: usize = 8 * 16;
const IND_ROUTE_DEFERRED: usize = 9 * 16;
const IND_PASS3A_MB16: usize = 10 * 16;
const IND_PASS3A_EVEN8: usize = 11 * 16;
const IND_PASS3A_MARK_READY: usize = 12 * 16;
const IND_PASS3B_ODD8: usize = 13 * 16;
const IND_PASS4_IBC: usize = 14 * 16;
const IND_INTER_IBC_HASH: usize = 15 * 16;
const IND_INTER_IBC_QUERY: usize = 16 * 16;
const IND_INTER_IBC_COMMIT: usize = 17 * 16;
const NUM_INDIRECT_SLOTS: usize = 18;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuGlobalMv {
    ridx: u8,
    _p0: u8,
    gx_q: i16,
    gy_q: i16,
    _p1: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EncodeUniforms {
    width: u32,
    height: u32,
    bw: u32,
    bh: u32,
    mb_cols: u32,
    mb_rows: u32,
    sb_cols: u32,
    sb_rows: u32,
    c_cols: u32,
    c_rows: u32,
    plane_stride: u32,
    frame_stride: u32,
    qstep: i32,
    chroma_qstep: i32,
    lambda: f32,
    q_px: f32,
    is_key: u32,
    cur_recon_idx: u32,
    cur_src_idx: u32,
    prev0_recon_idx: u32,
    prev0_src_idx: u32,
    golden_recon_idx: u32,
    golden_src_idx: u32,
    has_golden: u32,
    slot_recon_idx: [u32; 6],
    slot_src_idx: [u32; 6],
    active_ref_mask: u32,
    gmv_hash_step: u32,
    b8_vote_step: u32,
    num_gmvs: u32,
    enable_flags: u32,
    poor_thresh: u32,
    coeff_pool_cap: u32,
    pal_pool_cap: u32,
    cache_count: u32,
    blit_copied_prev0: u32,
    ibc_y_stride: u32,
    hash_build_slot: u32,
    gmvs: [GpuGlobalMv; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CostLut {
    ctx_off: [u16; 72],
    sym_bits: [f32; 448],
}

impl Default for CostLut {
    fn default() -> Self {
        Self {
            ctx_off: [0; 72],
            sym_bits: [0.0; 448],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuSb32Dec {
    kind: u8,
    param: u8,
    has_resid: u8,
    tx_y: u8,
    chroma_mode: u8,
    flags: u8,
    mv_dx_q: i16,
    mv_dy_q: i16,
    solid_y: i16,
    solid_co: i16,
    solid_cg: i16,
    solid_sse: f32,
    off_y: i32,
    off_co: i32,
    off_cg: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuMb16Dec {
    kind: u8,
    param: u8,
    has_resid: u8,
    tx_y: u8,
    chroma_mode: u8,
    _pad0: u8,
    mv_dx_q: i16,
    mv_dy_q: i16,
    solid_y: i16,
    solid_co: i16,
    solid_cg: i16,
    off_y: i32,
    off_co: i32,
    off_cg: i32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuB8Dec {
    kind: u8,
    param: u8,
    has_resid: u8,
    tx_y: u8,
    split_4x4: u8,
    chroma_mode: u8,
    mv_dx: i16,
    mv_dy: i16,
    _pad: u16,
    off_y: [i32; 4],
    off_co: i32,
    off_cg: i32,
    rd_cost: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuCoarseDec {
    active: u32,
    off_y: i32,
    off_co: i32,
    off_cg: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuPalettePayload {
    num_colors: u16,
    _pad0: u16,
    colors_y: [i16; 8],
    colors_co: [i16; 8],
    colors_cg: [i16; 8],
    indices: [u8; 64],
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuQpelVote {
    qx: i16,
    qy: i16,
    valid: u32,
}

const _: () = {
    assert!(size_of::<GpuGlobalMv>() == 8);
    assert!(size_of::<EncodeUniforms>() == 320);
    assert!(size_of::<CostLut>() == 1936);
    assert!(size_of::<GpuSb32Dec>() == 32);
    assert!(size_of::<GpuMb16Dec>() == 32);
    assert!(size_of::<GpuB8Dec>() == 40);
    assert!(size_of::<GpuCoarseDec>() == 16);
    assert!(size_of::<GpuPalettePayload>() == 120);
    assert!(size_of::<GpuQpelVote>() == 8);
};

/// Per-frame timing breakdown returned by `MetalEncoderSession`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalEncodeTiming {
    pub upload_s: f64,
    pub gpu_wall_s: f64,
    pub gpu_exec_s: f64,
    pub cpu_gmv_s: f64,
    pub cpu_serialize_s: f64,
    pub cache_update_s: f64,
    pub total_s: f64,
}

/// Output of `MetalEncoderSession::encode_bgra` / `encode_frame`.
#[derive(Clone, Debug)]
pub struct MetalEncodeResult {
    pub bytes: Vec<u8>,
    pub breakdown: FrameModeBreakdown,
    pub timing: MetalEncodeTiming,
}

/// Stateful Metal GPU `GSC4` encoder session.
pub struct MetalEncoderSession {
    pub config: EncoderConfig,
    ctx: MetalContext,
    _lib: MetalLibrary,

    // Compute pipelines
    pso_ingest_bgra: MetalPipeline,
    pso_ingest_ycc: MetalPipeline,
    pso_build_ref_hash: MetalPipeline,
    pso_prep_gmv: MetalPipeline,
    pso_gmv_vote_int: MetalPipeline,
    pso_gmv_vote_qpel: MetalPipeline,
    pso_sb32_prescreen: MetalPipeline,
    pso_prep_sb32_inter: MetalPipeline,
    pso_sb32_inter: MetalPipeline,
    pso_key_ibc_hash: MetalPipeline,
    pso_key_ibc_query: MetalPipeline,
    pso_key_ibc_drop: MetalPipeline,
    pso_prep_coarse: MetalPipeline,
    pso_clear_coarse: MetalPipeline,
    pso_mark_coarse: MetalPipeline,
    pso_encode_coarse: MetalPipeline,
    pso_sb32_intra: MetalPipeline,
    pso_expand_mb16: MetalPipeline,
    pso_prep_mb16: MetalPipeline,
    pso_mb16_pass2b: MetalPipeline,
    pso_prep_b8: MetalPipeline,
    pso_b8_pass2b: MetalPipeline,
    pso_prep_route_def: MetalPipeline,
    pso_route_def: MetalPipeline,
    pso_prep_p3a_mb16: MetalPipeline,
    pso_p3a_mb16: MetalPipeline,
    pso_prep_p3a_even8: MetalPipeline,
    pso_p3a_even8: MetalPipeline,
    pso_p3a_mark_ready: MetalPipeline,
    pso_prep_p3b: MetalPipeline,
    pso_p3b_odd8: MetalPipeline,
    pso_prep_p4_key: MetalPipeline,
    pso_p4_key_ibc: MetalPipeline,
    pso_inter_ibc_elig: MetalPipeline,
    pso_prep_inter_ibc: MetalPipeline,
    pso_inter_ibc_hash: MetalPipeline,
    pso_inter_ibc_query: MetalPipeline,
    pso_inter_ibc_drop: MetalPipeline,
    pso_inter_ibc_commit: MetalPipeline,

    // Session state
    rans_enc: FastRansEncoder,
    cost_lut: CostLut,
    cache: PatchCache,
    frame_w: usize,
    frame_h: usize,
    plane_stride: usize,
    frame_stride: usize,
    coeff_pool_cap: usize,
    pal_pool_cap: usize,
    slot_buf_idx: [Option<usize>; NUM_REFS],
    ref_ids: [u64; NUM_REFS],
    ref_last_used: [u64; NUM_REFS],
    ref_hash_dirty: [bool; DPB_POOL_FRAMES],
    last_stream_slot: usize,
    last_recon_buf_idx: usize,
    frame_index: usize,

    // Persistent unified-memory GPU buffers (zero steady-state allocs)
    bgra_in: MetalBuffer,
    recon_dpb: MetalBuffer,
    src_bgr_dpb: MetalBuffer,
    cur_ycc: MetalBuffer,
    ref_hash_tables: MetalBuffer,
    gmv_vote_keys: MetalBuffer,
    gmv_vote_counts: MetalBuffer,
    gmv_qpel_out: MetalBuffer,
    coarse_y: MetalBuffer,
    coarse_co: MetalBuffer,
    coarse_cg: MetalBuffer,
    coarse_needed: MetalBuffer,
    coarse_dec: MetalBuffer,
    ready_buf: MetalBuffer,
    sb32_dec: MetalBuffer,
    mb16_dec: MetalBuffer,
    b8_dec: MetalBuffer,
    wl_sb32_changed: MetalBuffer,
    wl_sb32_inter: MetalBuffer,
    wl_sb32_split: MetalBuffer,
    wl_mb16_active: MetalBuffer,
    wl_mb16_intra: MetalBuffer,
    wl_mb16_accepted: MetalBuffer,
    wl_b8_pass2b: MetalBuffer,
    wl_b8_even_intra: MetalBuffer,
    wl_b8_odd: MetalBuffer,
    wl_b8_ibc: MetalBuffer,
    wl_b8_ibc_elig: MetalBuffer,
    ibc_exact_ht: MetalBuffer,
    ibc_coarse_ht: MetalBuffer,
    ibc_cand_mv: MetalBuffer,
    ibc_pinned: MetalBuffer,
    ibc_mv_freq: MetalBuffer,
    ibc_elig: MetalBuffer,
    row_near: MetalBuffer,
    cache_buf: MetalBuffer,
    cache_exact_ht: MetalBuffer,
    cache_coarse_ht: MetalBuffer,
    coeff_pool: MetalBuffer,
    pal_pool: MetalBuffer,
    counters_buf: MetalBuffer,
    indirect_buf: MetalBuffer,

    // Reusable CPU scratch
    tokens: Vec<Token>,
    cache_inserts: Vec<(usize, usize)>,
    coarse_keep: Vec<bool>,
}

impl MetalEncoderSession {
    pub fn new(config: EncoderConfig) -> Result<Self, String> {
        let ctx = MetalContext::new()?;
        let source = assemble_msl(include_str!("../shaders/gsc4_encode.metal"));
        let lib = ctx.compile_library(&source)?;

        let pso_ingest_bgra = ctx.make_pipeline(&lib, "k_enc_ingest_bgra_and_diff")?;
        let pso_ingest_ycc = ctx.make_pipeline(&lib, "k_enc_ingest_ycc_and_diff")?;
        let pso_build_ref_hash = ctx.make_pipeline(&lib, "k_enc_build_ref_hash")?;
        let pso_prep_gmv = ctx.make_pipeline(&lib, "k_enc_prep_gmv_indirect")?;
        let pso_gmv_vote_int = ctx.make_pipeline(&lib, "k_enc_global_mv_vote_int")?;
        let pso_gmv_vote_qpel = ctx.make_pipeline(&lib, "k_enc_global_mv_vote_qpel")?;
        let pso_sb32_prescreen = ctx.make_pipeline(&lib, "k_enc_sb32_prescreen_and_init")?;
        let pso_prep_sb32_inter = ctx.make_pipeline(&lib, "k_enc_prep_sb32_inter")?;
        let pso_sb32_inter = ctx.make_pipeline(&lib, "k_enc_sb32_inter")?;
        let pso_key_ibc_hash = ctx.make_pipeline(&lib, "k_enc_key_ibc_hash")?;
        let pso_key_ibc_query = ctx.make_pipeline(&lib, "k_enc_key_ibc_query_pin")?;
        let pso_key_ibc_drop = ctx.make_pipeline(&lib, "k_enc_key_ibc_drop")?;
        let pso_prep_coarse = ctx.make_pipeline(&lib, "k_enc_prep_coarse_and_intra32")?;
        let pso_clear_coarse = ctx.make_pipeline(&lib, "k_enc_clear_coarse")?;
        let pso_mark_coarse = ctx.make_pipeline(&lib, "k_enc_mark_coarse_tiles")?;
        let pso_encode_coarse = ctx.make_pipeline(&lib, "k_enc_encode_coarse")?;
        let pso_sb32_intra = ctx.make_pipeline(&lib, "k_enc_sb32_intra")?;
        let pso_expand_mb16 = ctx.make_pipeline(&lib, "k_enc_expand_sb32_to_mb16")?;
        let pso_prep_mb16 = ctx.make_pipeline(&lib, "k_enc_prep_mb16")?;
        let pso_mb16_pass2b = ctx.make_pipeline(&lib, "k_enc_mb16_pass2b")?;
        let pso_prep_b8 = ctx.make_pipeline(&lib, "k_enc_prep_b8")?;
        let pso_b8_pass2b = ctx.make_pipeline(&lib, "k_enc_b8_pass2b")?;
        let pso_prep_route_def = ctx.make_pipeline(&lib, "k_enc_prep_route_deferred")?;
        let pso_route_def = ctx.make_pipeline(&lib, "k_enc_route_deferred")?;
        let pso_prep_p3a_mb16 = ctx.make_pipeline(&lib, "k_enc_prep_pass3a_mb16")?;
        let pso_p3a_mb16 = ctx.make_pipeline(&lib, "k_enc_pass3a_mb16")?;
        let pso_prep_p3a_even8 = ctx.make_pipeline(&lib, "k_enc_prep_pass3a_even8")?;
        let pso_p3a_even8 = ctx.make_pipeline(&lib, "k_enc_pass3a_even8")?;
        let pso_p3a_mark_ready = ctx.make_pipeline(&lib, "k_enc_pass3a_mark_ready")?;
        let pso_prep_p3b = ctx.make_pipeline(&lib, "k_enc_prep_pass3b")?;
        let pso_p3b_odd8 = ctx.make_pipeline(&lib, "k_enc_pass3b_odd8")?;
        let pso_prep_p4_key = ctx.make_pipeline(&lib, "k_enc_prep_pass4_key")?;
        let pso_p4_key_ibc = ctx.make_pipeline(&lib, "k_enc_key_ibc_commit")?;
        let pso_inter_ibc_elig = ctx.make_pipeline(&lib, "k_enc_inter_ibc_elig")?;
        let pso_prep_inter_ibc = ctx.make_pipeline(&lib, "k_enc_prep_inter_ibc")?;
        let pso_inter_ibc_hash = ctx.make_pipeline(&lib, "k_enc_inter_ibc_hash")?;
        let pso_inter_ibc_query = ctx.make_pipeline(&lib, "k_enc_inter_ibc_query_pin")?;
        let pso_inter_ibc_drop = ctx.make_pipeline(&lib, "k_enc_inter_ibc_drop")?;
        let pso_inter_ibc_commit = ctx.make_pipeline(&lib, "k_enc_inter_ibc_commit")?;

        let def = default_rans_model();
        let rans_enc = FastRansEncoder::new(&ALPHABET_SIZES, &def);

        // Fixed-size persistent hash/control buffers
        let ref_hash_tables = ctx.alloc_buffer(DPB_POOL_FRAMES * REF_HT_SIZE * size_of::<u64>())?;
        let gmv_vote_keys = ctx.alloc_buffer(GMV_VOTE_SIZE * size_of::<u32>())?;
        let gmv_vote_counts = ctx.alloc_buffer(GMV_VOTE_SIZE * size_of::<u32>())?;
        let gmv_qpel_out = ctx.alloc_buffer(80 * size_of::<GpuQpelVote>())?;
        let ibc_exact_ht = ctx.alloc_buffer(IBC_HT_SIZE * size_of::<u32>())?;
        let ibc_coarse_ht = ctx.alloc_buffer(IBC_HT_SIZE * size_of::<u32>())?;
        let ibc_mv_freq = ctx.alloc_buffer(IBC_FREQ_SIZE * size_of::<u32>())?;
        let cache_buf = ctx.alloc_buffer(PATCH_CACHE_SIZE * 192 * size_of::<i16>())?;
        let cache_exact_ht = ctx.alloc_buffer(CACHE_HT_SIZE * size_of::<u64>())?;
        let cache_coarse_ht = ctx.alloc_buffer(CACHE_HT_SIZE * size_of::<u64>())?;
        let counters_buf = ctx.alloc_buffer(NUM_COUNTERS * size_of::<u32>())?;
        let indirect_buf = ctx.alloc_buffer(NUM_INDIRECT_SLOTS * 16)?;

        Ok(Self {
            config,
            bgra_in: ctx.alloc_buffer(4096)?,
            recon_dpb: ctx.alloc_buffer(4096)?,
            src_bgr_dpb: ctx.alloc_buffer(4096)?,
            cur_ycc: ctx.alloc_buffer(4096)?,
            coarse_y: ctx.alloc_buffer(4096)?,
            coarse_co: ctx.alloc_buffer(4096)?,
            coarse_cg: ctx.alloc_buffer(4096)?,
            coarse_needed: ctx.alloc_buffer(4096)?,
            coarse_dec: ctx.alloc_buffer(4096)?,
            ready_buf: ctx.alloc_buffer(4096)?,
            sb32_dec: ctx.alloc_buffer(4096)?,
            mb16_dec: ctx.alloc_buffer(4096)?,
            b8_dec: ctx.alloc_buffer(4096)?,
            wl_sb32_changed: ctx.alloc_buffer(4096)?,
            wl_sb32_inter: ctx.alloc_buffer(4096)?,
            wl_sb32_split: ctx.alloc_buffer(4096)?,
            wl_mb16_active: ctx.alloc_buffer(4096)?,
            wl_mb16_intra: ctx.alloc_buffer(4096)?,
            wl_mb16_accepted: ctx.alloc_buffer(4096)?,
            wl_b8_pass2b: ctx.alloc_buffer(4096)?,
            wl_b8_even_intra: ctx.alloc_buffer(4096)?,
            wl_b8_odd: ctx.alloc_buffer(4096)?,
            wl_b8_ibc: ctx.alloc_buffer(4096)?,
            wl_b8_ibc_elig: ctx.alloc_buffer(4096)?,
            ibc_cand_mv: ctx.alloc_buffer(4096)?,
            ibc_pinned: ctx.alloc_buffer(4096)?,
            ibc_elig: ctx.alloc_buffer(4096)?,
            row_near: ctx.alloc_buffer(4096)?,
            coeff_pool: ctx.alloc_buffer(65536)?,
            pal_pool: ctx.alloc_buffer(65536)?,
            ref_hash_tables,
            gmv_vote_keys,
            gmv_vote_counts,
            gmv_qpel_out,
            ibc_exact_ht,
            ibc_coarse_ht,
            ibc_mv_freq,
            cache_buf,
            cache_exact_ht,
            cache_coarse_ht,
            counters_buf,
            indirect_buf,
            ctx,
            _lib: lib,
            pso_ingest_bgra,
            pso_ingest_ycc,
            pso_build_ref_hash,
            pso_prep_gmv,
            pso_gmv_vote_int,
            pso_gmv_vote_qpel,
            pso_sb32_prescreen,
            pso_prep_sb32_inter,
            pso_sb32_inter,
            pso_key_ibc_hash,
            pso_key_ibc_query,
            pso_key_ibc_drop,
            pso_prep_coarse,
            pso_clear_coarse,
            pso_mark_coarse,
            pso_encode_coarse,
            pso_sb32_intra,
            pso_expand_mb16,
            pso_prep_mb16,
            pso_mb16_pass2b,
            pso_prep_b8,
            pso_b8_pass2b,
            pso_prep_route_def,
            pso_route_def,
            pso_prep_p3a_mb16,
            pso_p3a_mb16,
            pso_prep_p3a_even8,
            pso_p3a_even8,
            pso_p3a_mark_ready,
            pso_prep_p3b,
            pso_p3b_odd8,
            pso_prep_p4_key,
            pso_p4_key_ibc,
            pso_inter_ibc_elig,
            pso_prep_inter_ibc,
            pso_inter_ibc_hash,
            pso_inter_ibc_query,
            pso_inter_ibc_drop,
            pso_inter_ibc_commit,
            rans_enc,
            cost_lut: CostLut::default(),
            cache: PatchCache::new(),
            frame_w: 0,
            frame_h: 0,
            plane_stride: 0,
            frame_stride: 0,
            coeff_pool_cap: 0,
            pal_pool_cap: 0,
            slot_buf_idx: [None; NUM_REFS],
            ref_ids: [0; NUM_REFS],
            ref_last_used: [0; NUM_REFS],
            ref_hash_dirty: [true; DPB_POOL_FRAMES],
            last_stream_slot: 1,
            last_recon_buf_idx: 0,
            frame_index: 0,
            tokens: Vec::with_capacity(262_144),
            cache_inserts: Vec::with_capacity(16_384),
            coarse_keep: Vec::new(),
        })
    }

    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Read back the latest GPU-reconstructed `YCoCgFrame` (used for verification/scoring).
    pub fn recon_ycc(&self) -> YCoCgFrame {
        let n = self.frame_w * self.frame_h;
        let base = self.last_recon_buf_idx * self.frame_stride;
        let all = self
            .recon_dpb
            .as_slice::<i16>(DPB_POOL_FRAMES * self.frame_stride);
        YCoCgFrame {
            width: self.frame_w,
            height: self.frame_h,
            y: all[base..base + n].to_vec(),
            co: all[base + self.plane_stride..base + self.plane_stride + n].to_vec(),
            cg: all[base + 2 * self.plane_stride..base + 2 * self.plane_stride + n].to_vec(),
        }
    }

    fn ensure_frame_buffers(&mut self, width: usize, height: usize) -> Result<(), String> {
        if self.frame_w == width && self.frame_h == height {
            return Ok(());
        }
        let plane_stride = (width * height).next_multiple_of(64);
        let frame_stride = plane_stride * 3;
        let bw = width.div_ceil(8);
        let bh = height.div_ceil(8);
        let nblocks = bw * bh;
        let mb_cols = bw.div_ceil(2);
        let mb_rows = bh.div_ceil(2);
        let total_mbs = mb_cols * mb_rows;
        let sb_cols = bw.div_ceil(4);
        let sb_rows = bh.div_ceil(4);
        let total_sbs = sb_cols * sb_rows;
        let c_cols = bw.div_ceil(8);
        let c_rows = bh.div_ceil(8);
        let total_ct = c_cols * c_rows;

        // Generous grow-only pools so even q=1 keyframes with multiple R-D probes never overflow
        let coeff_pool_cap = (plane_stride * 8).max(1_048_576);
        let pal_pool_cap = (nblocks / 2).max(16_384);

        self.ctx
            .ensure_buffer(&mut self.bgra_in, width * height * 4)?;
        self.ctx
            .ensure_buffer(&mut self.recon_dpb, DPB_POOL_FRAMES * frame_stride * 2)?;
        self.ctx
            .ensure_buffer(&mut self.src_bgr_dpb, DPB_POOL_FRAMES * plane_stride * 4)?;
        self.ctx
            .ensure_buffer(&mut self.cur_ycc, frame_stride * 2)?;
        self.ctx.ensure_buffer(&mut self.coarse_y, nblocks * 2)?;
        self.ctx.ensure_buffer(&mut self.coarse_co, nblocks * 2)?;
        self.ctx.ensure_buffer(&mut self.coarse_cg, nblocks * 2)?;
        self.ctx
            .ensure_buffer(&mut self.coarse_needed, total_ct.max(16))?;
        self.ctx.ensure_buffer(
            &mut self.coarse_dec,
            total_ct.max(1) * size_of::<GpuCoarseDec>(),
        )?;
        self.ctx
            .ensure_buffer(&mut self.ready_buf, nblocks.max(16))?;
        self.ctx.ensure_buffer(
            &mut self.sb32_dec,
            total_sbs.max(1) * size_of::<GpuSb32Dec>(),
        )?;
        self.ctx.ensure_buffer(
            &mut self.mb16_dec,
            total_mbs.max(1) * size_of::<GpuMb16Dec>(),
        )?;
        self.ctx
            .ensure_buffer(&mut self.b8_dec, nblocks.max(1) * size_of::<GpuB8Dec>())?;
        self.ctx
            .ensure_buffer(&mut self.wl_sb32_changed, total_sbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_sb32_inter, total_sbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_sb32_split, total_sbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_mb16_active, total_mbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_mb16_intra, total_mbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_mb16_accepted, total_mbs.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_b8_pass2b, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_b8_even_intra, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_b8_odd, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_b8_ibc, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.wl_b8_ibc_elig, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.ibc_cand_mv, nblocks.max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.ibc_pinned, nblocks.div_ceil(32).max(1) * 4)?;
        self.ctx
            .ensure_buffer(&mut self.ibc_elig, nblocks.max(16))?;
        self.ctx.ensure_buffer(&mut self.row_near, bh.max(16))?;
        self.ctx
            .ensure_buffer(&mut self.coeff_pool, coeff_pool_cap * 2)?;
        self.ctx.ensure_buffer(
            &mut self.pal_pool,
            pal_pool_cap * size_of::<GpuPalettePayload>(),
        )?;

        self.frame_w = width;
        self.frame_h = height;
        self.plane_stride = plane_stride;
        self.frame_stride = frame_stride;
        self.coeff_pool_cap = coeff_pool_cap;
        self.pal_pool_cap = pal_pool_cap;
        self.slot_buf_idx = [None; NUM_REFS];
        self.ref_hash_dirty = [true; DPB_POOL_FRAMES];
        Ok(())
    }

    fn pick_free_buf_idx(&self) -> usize {
        let mut used = [false; DPB_POOL_FRAMES];
        for idx in self.slot_buf_idx.iter().flatten() {
            used[*idx] = true;
        }
        for (i, &u) in used.iter().enumerate() {
            if !u {
                return i;
            }
        }
        unreachable!("DPB_POOL_FRAMES = NUM_REFS + 1 guarantees a free slot")
    }

    fn enable_flags(&self) -> u32 {
        let c = &self.config;
        let mut f = 0u32;
        if c.enable_ibc {
            f |= EF_IBC;
        }
        if c.enable_patch_cache {
            f |= EF_PATCH_CACHE;
        }
        if c.enable_palette {
            f |= EF_PALETTE;
        }
        if c.enable_checkerboard {
            f |= EF_CHECKERBOARD;
        }
        if c.enable_tx_skip {
            f |= EF_TX_SKIP;
        }
        if c.enable_adaptive_chroma {
            f |= EF_ADAPTIVE_CHROMA;
        }
        if c.enable_qpel {
            f |= EF_QPEL;
        }
        if c.enable_golden {
            f |= EF_GOLDEN;
        }
        f
    }

    /// Encode an 8-bit `BGRA8` frame on the Metal GPU into a legal `GSC4` bitstream.
    pub fn encode_bgra(
        &mut self,
        bgra: &[u8],
        width: usize,
        height: usize,
        force_key: bool,
    ) -> Result<MetalEncodeResult, String> {
        assert_eq!(bgra.len(), width * height * 4);
        let t_total = Instant::now();
        self.ensure_frame_buffers(width, height)?;
        let t_up = Instant::now();
        self.bgra_in.as_bytes_mut()[..bgra.len()].copy_from_slice(bgra);
        let upload_s = t_up.elapsed().as_secs_f64();
        self.encode_prepared(width, height, force_key, true, upload_s, t_total)
    }

    /// Encode a `YCoCgFrame` on the Metal GPU into a legal `GSC4` bitstream.
    pub fn encode_frame(
        &mut self,
        src: &YCoCgFrame,
        force_key: bool,
    ) -> Result<MetalEncodeResult, String> {
        let t_total = Instant::now();
        self.ensure_frame_buffers(src.width, src.height)?;
        let t_up = Instant::now();
        let n = src.width * src.height;
        let dst = self.cur_ycc.as_mut_slice::<i16>(self.frame_stride);
        dst[..n].copy_from_slice(&src.y);
        dst[self.plane_stride..self.plane_stride + n].copy_from_slice(&src.co);
        dst[2 * self.plane_stride..2 * self.plane_stride + n].copy_from_slice(&src.cg);
        let upload_s = t_up.elapsed().as_secs_f64();
        self.encode_prepared(src.width, src.height, force_key, false, upload_s, t_total)
    }

    fn encode_prepared(
        &mut self,
        width: usize,
        height: usize,
        force_key: bool,
        from_bgra: bool,
        upload_s: f64,
        t_total: Instant,
    ) -> Result<MetalEncodeResult, String> {
        let is_key = force_key || self.slot_buf_idx[0].is_none();
        if is_key {
            self.cache.reset();
            self.cache_exact_ht
                .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
            self.cache_coarse_ht
                .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
            self.rans_enc.reset();
            self.slot_buf_idx = [None; NUM_REFS];
            self.ref_ids = [0; NUM_REFS];
            self.ref_last_used = [0; NUM_REFS];
            self.ref_hash_dirty = [true; DPB_POOL_FRAMES];
            self.last_stream_slot = 1;
        }

        let bw = width.div_ceil(8);
        let bh = height.div_ceil(8);
        let nblocks = bw * bh;
        let mb_cols = bw.div_ceil(2);
        let mb_rows = bh.div_ceil(2);
        let sb_cols = bw.div_ceil(4);
        let sb_rows = bh.div_ceil(4);
        let total_sbs = sb_cols * sb_rows;
        let c_cols = bw.div_ceil(8);
        let c_rows = bh.div_ceil(8);

        let base_qstep = self.config.qstep();
        let qstep = if is_key && self.config.enable_key_boost {
            ((base_qstep * 4 + 2) / 5).max(4)
        } else {
            base_qstep
        };
        let chroma_qstep = EncoderConfig::chroma_qstep_for(qstep);
        let lambda = EncoderConfig::lambda_for(qstep) as f32;
        let q_px = qstep as f32 / TX_SCALE as f32;
        let poor_thresh = (total_sbs / 36).clamp(90, 320);

        // Fill Laplace-smoothed R-D cost LUT (zero heap alloc, ~15 us!)
        self.rans_enc.fill_rd_cost_lut(
            &mut self.cost_lut.ctx_off[..NUM_CTX],
            &mut self.cost_lut.sym_bits,
        );

        let cur_buf_idx = self.pick_free_buf_idx();
        let prev0_idx = self.slot_buf_idx[0].unwrap_or(0);
        let golden_opt = if self.config.enable_golden {
            self.slot_buf_idx[GOLDEN_REF]
        } else {
            None
        };
        let has_golden = golden_opt.is_some() && !is_key;
        let golden_idx = golden_opt.unwrap_or(prev0_idx);

        // Identify unique active reference slots for multi-ref GMV voting
        let mut slot_idx_arr = [0u32; 6];
        let mut active_ref_mask = 0u32;
        let mut dirty_slots: Vec<usize> = Vec::with_capacity(NUM_REFS);
        if !is_key {
            let mut seen_ids: Vec<u64> = Vec::with_capacity(NUM_REFS);
            for r in 0..NUM_REFS {
                if let Some(bidx) = self.slot_buf_idx[r] {
                    slot_idx_arr[r] = bidx as u32;
                    if r == GOLDEN_REF && !self.config.enable_golden {
                        continue;
                    }
                    let rid = self.ref_ids[r];
                    if !seen_ids.contains(&rid) {
                        seen_ids.push(rid);
                        active_ref_mask |= 1u32 << r;
                        if self.ref_hash_dirty[bidx] && !dirty_slots.contains(&bidx) {
                            dirty_slots.push(bidx);
                        }
                    }
                }
            }
        }

        let gmv_hash_step = if width >= 2560 { 4u32 } else { 2u32 };
        let b8_vote_step = if bw > 200 { 2u32 } else { 1u32 };
        let ibc_y_stride = if width >= 2560 && nblocks > 90_000 {
            2u32
        } else {
            1u32
        };

        let mut uniforms = EncodeUniforms {
            width: width as u32,
            height: height as u32,
            bw: bw as u32,
            bh: bh as u32,
            mb_cols: mb_cols as u32,
            mb_rows: mb_rows as u32,
            sb_cols: sb_cols as u32,
            sb_rows: sb_rows as u32,
            c_cols: c_cols as u32,
            c_rows: c_rows as u32,
            plane_stride: self.plane_stride as u32,
            frame_stride: self.frame_stride as u32,
            qstep,
            chroma_qstep,
            lambda,
            q_px,
            is_key: u32::from(is_key),
            cur_recon_idx: cur_buf_idx as u32,
            cur_src_idx: cur_buf_idx as u32,
            prev0_recon_idx: prev0_idx as u32,
            prev0_src_idx: prev0_idx as u32,
            golden_recon_idx: golden_idx as u32,
            golden_src_idx: golden_idx as u32,
            has_golden: u32::from(has_golden),
            slot_recon_idx: slot_idx_arr,
            slot_src_idx: slot_idx_arr,
            active_ref_mask,
            gmv_hash_step,
            b8_vote_step,
            num_gmvs: 0,
            enable_flags: self.enable_flags(),
            poor_thresh: poor_thresh as u32,
            coeff_pool_cap: self.coeff_pool_cap as u32,
            pal_pool_cap: self.pal_pool_cap as u32,
            cache_count: self.cache.count as u32,
            blit_copied_prev0: 0,
            ibc_y_stride,
            hash_build_slot: 0,
            gmvs: [GpuGlobalMv::default(); 16],
        };

        let mut gpu_wall_s = 0.0_f64;
        let mut gpu_exec_s = 0.0_f64;
        let mut cpu_gmv_s = 0.0_f64;
        let mut global_mvs: Vec<(u8, i16, i16)> = Vec::new();
        let sb_changed_count: usize;
        let has_coarse: bool;
        let mut exact_ref_hits = [0usize; NUM_REFS];

        if is_key {
            // =========================================================================
            // KEY FRAME: ENTIRE ENCODE IN ONE SINGLE MTLCommandBuffer!
            // =========================================================================
            let t_gw = Instant::now();
            let pool = AutoreleasePool::new();
            let cb = self.ctx.command_buffer(&pool)?;

            // Clear counters + IBC hash tables (if enabled)
            {
                let blit = cb.blit_encoder()?;
                blit.fill_buffer(&self.counters_buf, 0, NUM_COUNTERS * 4, 0);
                if self.config.enable_ibc {
                    blit.fill_buffer(&self.ibc_exact_ht, 0, IBC_HT_SIZE * 4, 0xFF);
                    blit.fill_buffer(&self.ibc_coarse_ht, 0, IBC_HT_SIZE * 4, 0xFF);
                    blit.fill_buffer(&self.ibc_pinned, 0, nblocks.div_ceil(32) * 4, 0);
                    blit.fill_buffer(&self.ibc_mv_freq, 0, IBC_FREQ_SIZE * 4, 0);
                }
                blit.end();
            }

            {
                let enc = cb.compute_encoder()?;
                // 1. Ingest + Solid32
                if from_bgra {
                    enc.set_pipeline(&self.pso_ingest_bgra);
                    enc.set_buffer(0, &self.bgra_in, 0);
                } else {
                    enc.set_pipeline(&self.pso_ingest_ycc);
                }
                enc.set_buffer(1, &self.src_bgr_dpb, 0);
                enc.set_buffer(2, &self.cur_ycc, 0);
                enc.set_buffer(3, &self.recon_dpb, 0);
                enc.set_buffer(4, &self.ready_buf, 0);
                enc.set_buffer(5, &self.sb32_dec, 0);
                enc.set_buffer(6, &self.wl_sb32_split, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, &uniforms);
                enc.dispatch_threadgroups(MTLSize::new(total_sbs, 1, 1), MTLSize::new(128, 1, 1));

                // 2. O(1) Pin-Drop Key IBC (if enabled)
                if self.config.enable_ibc && width >= 16 && height >= 16 {
                    enc.set_pipeline(&self.pso_key_ibc_hash);
                    enc.set_buffer(0, &self.cur_ycc, 0);
                    enc.set_buffer(1, &self.sb32_dec, 0);
                    enc.set_buffer(2, &self.ibc_exact_ht, 0);
                    enc.set_buffer(3, &self.ibc_coarse_ht, 0);
                    enc.set_bytes(4, &uniforms);
                    let gh = height.div_ceil(ibc_y_stride as usize);
                    enc.dispatch_threads(MTLSize::new(width, gh, 1), MTLSize::new(16, 8, 1));

                    enc.set_pipeline(&self.pso_key_ibc_query);
                    enc.set_buffer(0, &self.cur_ycc, 0);
                    enc.set_buffer(1, &self.sb32_dec, 0);
                    enc.set_buffer(2, &self.ibc_exact_ht, 0);
                    enc.set_buffer(3, &self.ibc_coarse_ht, 0);
                    enc.set_buffer(4, &self.ibc_cand_mv, 0);
                    enc.set_buffer(5, &self.ibc_pinned, 0);
                    enc.set_bytes(6, &uniforms);
                    enc.dispatch_threads(MTLSize::new(bw, bh, 1), MTLSize::new(16, 8, 1));

                    enc.set_pipeline(&self.pso_key_ibc_drop);
                    enc.set_buffer(0, &self.ibc_cand_mv, 0);
                    enc.set_buffer(1, &self.ibc_pinned, 0);
                    enc.set_buffer(2, &self.ibc_mv_freq, 0);
                    enc.set_bytes(3, &uniforms);
                    enc.dispatch_threads(MTLSize::new(nblocks, 1, 1), MTLSize::new(64, 1, 1));
                }

                // 3. Pass 1 Coarse + SB32 Intra + MB16 + B8 + Pass 3B Odd + Pass 4 Key IBC
                self.encode_pass_body_on_encoder(&enc, &uniforms, width, height, true);
                enc.end();
            }

            gpu_exec_s += cb.commit_and_wait()?;
            gpu_wall_s += t_gw.elapsed().as_secs_f64();

            let cnts = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
            sb_changed_count = cnts[CNT_SB_CHANGED] as usize;
            has_coarse = cnts[CNT_HAS_COARSE] != 0;
            assert!(
                cnts[CNT_COEFF_CURSOR] as usize <= self.coeff_pool_cap,
                "GPU coeff_pool overflow: {} > {}",
                cnts[CNT_COEFF_CURSOR],
                self.coeff_pool_cap
            );
            assert!(
                cnts[CNT_PAL_CURSOR] as usize <= self.pal_pool_cap,
                "GPU pal_pool overflow: {} > {}",
                cnts[CNT_PAL_CURSOR],
                self.pal_pool_cap
            );
            self.last_recon_buf_idx = cur_buf_idx;
        } else {
            // =========================================================================
            // INTER FRAME: CB 1 (Ingest + Diff + RefHash + GMV) -> optional CB 2!
            // =========================================================================
            let t_gw1 = Instant::now();
            {
                let pool = AutoreleasePool::new();
                let cb = self.ctx.command_buffer(&pool)?;
                {
                    let blit = cb.blit_encoder()?;
                    blit.fill_buffer(&self.counters_buf, 0, NUM_COUNTERS * 4, 0);
                    blit.fill_buffer(&self.gmv_vote_keys, 0, GMV_VOTE_SIZE * 4, 0);
                    blit.fill_buffer(&self.gmv_vote_counts, 0, GMV_VOTE_SIZE * 4, 0);
                    for &s in &dirty_slots {
                        blit.fill_buffer(
                            &self.ref_hash_tables,
                            s * REF_HT_SIZE * size_of::<u64>(),
                            REF_HT_SIZE * size_of::<u64>(),
                            0,
                        );
                    }
                    blit.end();
                }

                {
                    let enc = cb.compute_encoder()?;
                    // 1. Ingest + SB32 exact diff vs prev0 & golden
                    if from_bgra {
                        enc.set_pipeline(&self.pso_ingest_bgra);
                        enc.set_buffer(0, &self.bgra_in, 0);
                    } else {
                        enc.set_pipeline(&self.pso_ingest_ycc);
                    }
                    enc.set_buffer(1, &self.src_bgr_dpb, 0);
                    enc.set_buffer(2, &self.cur_ycc, 0);
                    enc.set_buffer(3, &self.recon_dpb, 0);
                    enc.set_buffer(4, &self.ready_buf, 0);
                    enc.set_buffer(5, &self.sb32_dec, 0);
                    enc.set_buffer(6, &self.wl_sb32_changed, 0);
                    enc.set_buffer(7, &self.counters_buf, 0);
                    enc.set_bytes(8, &uniforms);
                    enc.dispatch_threadgroups(
                        MTLSize::new(total_sbs, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // 2. Build hash tables ONLY for dirty active reference slots
                    if width >= 16 && height >= 16 {
                        let hw = width.div_ceil(gmv_hash_step as usize);
                        let hh = height.div_ceil(gmv_hash_step as usize);
                        for &s in &dirty_slots {
                            let mut u_build = uniforms;
                            u_build.hash_build_slot = s as u32;
                            enc.set_pipeline(&self.pso_build_ref_hash);
                            enc.set_buffer(0, &self.src_bgr_dpb, 0);
                            enc.set_buffer(1, &self.ref_hash_tables, 0);
                            enc.set_bytes(2, &u_build);
                            enc.dispatch_threads(MTLSize::new(hw, hh, 1), MTLSize::new(16, 8, 1));
                        }
                    }

                    // 3. Prepare indirect GMV dispatches & vote (0 TGs on static frames!)
                    enc.set_pipeline(&self.pso_prep_gmv);
                    enc.set_buffer(0, &self.counters_buf, 0);
                    enc.set_buffer(1, &self.indirect_buf, 0);
                    enc.set_bytes(2, &uniforms);
                    enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                    enc.set_pipeline(&self.pso_gmv_vote_int);
                    enc.set_buffer(0, &self.src_bgr_dpb, 0);
                    enc.set_buffer(1, &self.ref_hash_tables, 0);
                    enc.set_buffer(2, &self.wl_sb32_changed, 0);
                    enc.set_buffer(3, &self.gmv_vote_keys, 0);
                    enc.set_buffer(4, &self.gmv_vote_counts, 0);
                    enc.set_bytes(5, &uniforms);
                    enc.dispatch_threadgroups_indirect(
                        &self.indirect_buf,
                        IND_GMV_INT,
                        MTLSize::new(16, 1, 1),
                    );

                    enc.set_pipeline(&self.pso_gmv_vote_qpel);
                    enc.set_buffer(0, &self.cur_ycc, 0);
                    enc.set_buffer(1, &self.recon_dpb, 0);
                    enc.set_buffer(2, &self.sb32_dec, 0);
                    enc.set_buffer(3, &self.counters_buf, 0);
                    enc.set_buffer(4, &self.gmv_qpel_out, 0);
                    enc.set_bytes(5, &uniforms);
                    enc.dispatch_threadgroups_indirect(
                        &self.indirect_buf,
                        IND_GMV_QPEL,
                        MTLSize::new(32, 1, 1),
                    );
                    enc.end();
                }

                gpu_exec_s += cb.commit_and_wait()?;
            }
            gpu_wall_s += t_gw1.elapsed().as_secs_f64();
            for &s in &dirty_slots {
                self.ref_hash_dirty[s] = false;
            }

            let cnts1 = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
            sb_changed_count = cnts1[CNT_SB_CHANGED] as usize;

            if sb_changed_count == 0 {
                // Static inter frame fast path (zero CB 2, zero recon copy — alias prev0 if all SkipZero!)
                let all_skip_zero = self
                    .sb32_dec
                    .as_slice::<GpuSb32Dec>(total_sbs)
                    .iter()
                    .all(|d| d.kind == SB32_SKIP_ZERO);
                has_coarse = false;
                if all_skip_zero {
                    self.last_recon_buf_idx = prev0_idx;
                } else {
                    // Mix of SkipZero and SkipGolden (rare): copy on GPU in 1 tiny CB
                    let t_gw2 = Instant::now();
                    let pool = AutoreleasePool::new();
                    let cb = self.ctx.command_buffer(&pool)?;
                    {
                        let blit = cb.blit_encoder()?;
                        let fb = self.frame_stride * 2;
                        blit.copy_buffer(
                            &self.recon_dpb,
                            prev0_idx * fb,
                            &self.recon_dpb,
                            cur_buf_idx * fb,
                            fb,
                        );
                        blit.end();
                    }
                    uniforms.blit_copied_prev0 = 1;
                    {
                        let enc = cb.compute_encoder()?;
                        enc.set_pipeline(&self.pso_sb32_prescreen);
                        enc.set_buffer(0, &self.src_bgr_dpb, 0);
                        enc.set_buffer(1, &self.cur_ycc, 0);
                        enc.set_buffer(2, &self.recon_dpb, 0);
                        enc.set_buffer(3, &self.ready_buf, 0);
                        enc.set_buffer(4, &self.sb32_dec, 0);
                        enc.set_buffer(5, &self.wl_sb32_inter, 0);
                        enc.set_buffer(6, &self.wl_mb16_active, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.dispatch_threadgroups(
                            MTLSize::new(total_sbs, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );
                        enc.end();
                    }
                    gpu_exec_s += cb.commit_and_wait()?;
                    gpu_wall_s += t_gw2.elapsed().as_secs_f64();
                    self.last_recon_buf_idx = cur_buf_idx;
                }
            } else {
                // Rank top MAX_GLOBAL_MVS = 15 global shifts on CPU (~0.02 ms!)
                let t_gmv = Instant::now();
                global_mvs = self.rank_global_mvs();
                cpu_gmv_s = t_gmv.elapsed().as_secs_f64();

                uniforms.num_gmvs = global_mvs.len() as u32;
                for (i, &(ridx, gx_q, gy_q)) in global_mvs.iter().enumerate() {
                    uniforms.gmvs[i] = GpuGlobalMv {
                        ridx,
                        _p0: 0,
                        gx_q,
                        gy_q,
                        _p1: 0,
                    };
                }
                let use_blit_prev0 = sb_changed_count * 4 <= total_sbs * 3;
                uniforms.blit_copied_prev0 = u32::from(use_blit_prev0);

                // CB 2: Full Inter Pass 2A -> Dynamic Coarse -> Pass 2B -> Pass 3A -> Pass 3B -> Pass 4 Inter IBC!
                let t_gw2 = Instant::now();
                {
                    let pool = AutoreleasePool::new();
                    let cb = self.ctx.command_buffer(&pool)?;
                    {
                        let blit = cb.blit_encoder()?;
                        if use_blit_prev0 {
                            let fb = self.frame_stride * 2;
                            blit.copy_buffer(
                                &self.recon_dpb,
                                prev0_idx * fb,
                                &self.recon_dpb,
                                cur_buf_idx * fb,
                                fb,
                            );
                        }
                        if self.config.enable_ibc {
                            blit.fill_buffer(&self.ibc_exact_ht, 0, IBC_HT_SIZE * 4, 0xFF);
                            blit.fill_buffer(&self.ibc_coarse_ht, 0, IBC_HT_SIZE * 4, 0xFF);
                            blit.fill_buffer(&self.ibc_pinned, 0, nblocks.div_ceil(32) * 4, 0);
                            blit.fill_buffer(&self.ibc_mv_freq, 0, IBC_FREQ_SIZE * 4, 0);
                            blit.fill_buffer(&self.row_near, 0, bh, 0);
                        }
                        blit.end();
                    }

                    {
                        let enc = cb.compute_encoder()?;
                        // Pass 2A prescreen (SkipZero/SkipGolden/GlobalSkip/Solid32 -> wl_sb32_inter)
                        enc.set_pipeline(&self.pso_sb32_prescreen);
                        enc.set_buffer(0, &self.src_bgr_dpb, 0);
                        enc.set_buffer(1, &self.cur_ycc, 0);
                        enc.set_buffer(2, &self.recon_dpb, 0);
                        enc.set_buffer(3, &self.ready_buf, 0);
                        enc.set_buffer(4, &self.sb32_dec, 0);
                        enc.set_buffer(5, &self.wl_sb32_inter, 0);
                        enc.set_buffer(6, &self.wl_mb16_active, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.dispatch_threadgroups(
                            MTLSize::new(total_sbs, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );

                        // Prep + Inter32
                        enc.set_pipeline(&self.pso_prep_sb32_inter);
                        enc.set_buffer(0, &self.counters_buf, 0);
                        enc.set_buffer(1, &self.indirect_buf, 0);
                        enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                        enc.set_pipeline(&self.pso_sb32_inter);
                        enc.set_buffer(0, &self.cur_ycc, 0);
                        enc.set_buffer(1, &self.recon_dpb, 0);
                        enc.set_buffer(2, &self.ready_buf, 0);
                        enc.set_buffer(3, &self.sb32_dec, 0);
                        enc.set_buffer(4, &self.wl_sb32_inter, 0);
                        enc.set_buffer(5, &self.wl_sb32_split, 0);
                        enc.set_buffer(6, &self.coeff_pool, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.set_bytes(9, &self.cost_lut);
                        enc.dispatch_threadgroups_indirect(
                            &self.indirect_buf,
                            IND_SB32_INTER,
                            MTLSize::new(32, 1, 1),
                        );

                        // Shared Coarse -> Intra32 -> MB16 -> B8 -> Pass 3A -> Pass 3B -> Pass 4 Inter IBC
                        self.encode_pass_body_on_encoder(&enc, &uniforms, width, height, false);
                        enc.end();
                    }

                    gpu_exec_s += cb.commit_and_wait()?;
                }
                gpu_wall_s += t_gw2.elapsed().as_secs_f64();

                let cnts2 = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
                has_coarse = cnts2[CNT_HAS_COARSE] != 0;
                for (r, slot) in exact_ref_hits.iter_mut().enumerate() {
                    *slot = cnts2[CNT_EXACT_REF_BASE + r] as usize;
                }
                assert!(
                    cnts2[CNT_COEFF_CURSOR] as usize <= self.coeff_pool_cap,
                    "GPU coeff_pool overflow: {} > {}",
                    cnts2[CNT_COEFF_CURSOR],
                    self.coeff_pool_cap
                );
                assert!(
                    cnts2[CNT_PAL_CURSOR] as usize <= self.pal_pool_cap,
                    "GPU pal_pool overflow: {} > {}",
                    cnts2[CNT_PAL_CURSOR],
                    self.pal_pool_cap
                );
                self.last_recon_buf_idx = cur_buf_idx;
            }
        }

        // =========================================================================
        // CPU SERIALIZATION (zero-alloc FastRansEncoder) + PatchCache + DPB refresh
        // =========================================================================
        let t_ser = Instant::now();
        let refresh_mask =
            self.compute_refresh_mask(is_key, sb_changed_count, total_sbs, &exact_ref_hits);

        let (bytes, breakdown) = self.serialize_frame_from_gpu(
            width,
            height,
            is_key,
            has_coarse,
            refresh_mask,
            qstep,
            chroma_qstep,
            &global_mvs,
        );
        let cpu_serialize_s = t_ser.elapsed().as_secs_f64();

        // Deterministic end-of-frame PatchCache update (exact mirror of DecoderSession!)
        let t_cache = Instant::now();
        if self.config.enable_patch_cache && !self.cache_inserts.is_empty() {
            self.cache_inserts.sort_by_key(|&(x, y)| (y, x));
            let base = self.last_recon_buf_idx * self.frame_stride;
            let all = self
                .recon_dpb
                .as_slice::<i16>(DPB_POOL_FRAMES * self.frame_stride);
            let py = &all[base..base + width * height];
            let pco = &all[base + self.plane_stride..base + self.plane_stride + width * height];
            let pcg =
                &all[base + 2 * self.plane_stride..base + 2 * self.plane_stride + width * height];
            let gpu_cache = self.cache_buf.as_mut_slice::<i16>(PATCH_CACHE_SIZE * 192);
            let ex_ht = self.cache_exact_ht.as_mut_slice::<u64>(CACHE_HT_SIZE);
            let co_ht = self.cache_coarse_ht.as_mut_slice::<u64>(CACHE_HT_SIZE);
            for &(x0, y0) in &self.cache_inserts {
                if let Some(slot) = self
                    .cache
                    .maybe_insert_slices(py, pco, pcg, width, height, x0, y0, false)
                {
                    let off = slot * 192;
                    gpu_cache[off..off + 64].copy_from_slice(&self.cache.y[slot]);
                    gpu_cache[off + 64..off + 128].copy_from_slice(&self.cache.co[slot]);
                    gpu_cache[off + 128..off + 192].copy_from_slice(&self.cache.cg[slot]);
                    let eh = hash_arr_exact(
                        &self.cache.y[slot],
                        &self.cache.co[slot],
                        &self.cache.cg[slot],
                    );
                    let ch = hash_arr_coarse(
                        &self.cache.y[slot],
                        &self.cache.co[slot],
                        &self.cache.cg[slot],
                    );
                    let etag = ((eh >> 32) as u32) | 1u32;
                    let ctag = ((ch >> 32) as u32) | 1u32;
                    ex_ht[(eh as usize) & CACHE_HT_MASK] =
                        ((etag as u64) << 32) | (slot as u64 + 1);
                    co_ht[(ch as usize) & CACHE_HT_MASK] =
                        ((ctag as u64) << 32) | (slot as u64 + 1);
                }
            }
        }
        let cache_update_s = t_cache.elapsed().as_secs_f64();

        // Update 6-slot DPB aliases (zero frame copies!)
        let fid = self.frame_index as u64 + 1;
        if refresh_mask != 0 {
            self.ref_hash_dirty[self.last_recon_buf_idx] = true;
            for r in 0..NUM_REFS {
                if (refresh_mask & (1u8 << r)) != 0 {
                    self.slot_buf_idx[r] = Some(self.last_recon_buf_idx);
                    self.ref_ids[r] = fid;
                }
            }
        }
        self.frame_index += 1;

        Ok(MetalEncodeResult {
            bytes,
            breakdown,
            timing: MetalEncodeTiming {
                upload_s,
                gpu_wall_s,
                gpu_exec_s,
                cpu_gmv_s,
                cpu_serialize_s,
                cache_update_s,
                total_s: t_total.elapsed().as_secs_f64(),
            },
        })
    }

    fn encode_pass_body_on_encoder(
        &self,
        enc: &crate::metal::MetalComputeEncoder<'_>,
        uniforms: &EncodeUniforms,
        _width: usize,
        _height: usize,
        is_key: bool,
    ) {
        let bw = uniforms.bw as usize;
        let bh = uniforms.bh as usize;
        let nblocks = bw * bh;

        // Prep Coarse + Intra32 (or Expand MB16 if !has_coarse)
        enc.set_pipeline(&self.pso_prep_coarse);
        enc.set_buffer(0, &self.counters_buf, 0);
        enc.set_buffer(1, &self.indirect_buf, 0);
        enc.set_bytes(2, uniforms);
        enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

        // Clear coarse layer (trivial 230k threads; only needed if has_coarse, cheap unconditionally)
        enc.set_pipeline(&self.pso_clear_coarse);
        enc.set_buffer(0, &self.coarse_y, 0);
        enc.set_buffer(1, &self.coarse_co, 0);
        enc.set_buffer(2, &self.coarse_cg, 0);
        enc.set_buffer(3, &self.coarse_needed, 0);
        enc.set_bytes(4, uniforms);
        enc.dispatch_threads(MTLSize::new(nblocks, 1, 1), MTLSize::new(64, 1, 1));

        // Mark active 64x64 coarse tiles (inter + has_coarse only)
        enc.set_pipeline(&self.pso_mark_coarse);
        enc.set_buffer(0, &self.wl_sb32_split, 0);
        enc.set_buffer(1, &self.coarse_needed, 0);
        enc.set_buffer(2, &self.counters_buf, 0);
        enc.set_bytes(3, uniforms);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_MARK_COARSE,
            MTLSize::new(64, 1, 1),
        );

        // Encode + bit-exactly reconstruct coarse tiles
        enc.set_pipeline(&self.pso_encode_coarse);
        enc.set_buffer(0, &self.cur_ycc, 0);
        enc.set_buffer(1, &self.coarse_needed, 0);
        enc.set_buffer(2, &self.coarse_dec, 0);
        enc.set_buffer(3, &self.coarse_y, 0);
        enc.set_buffer(4, &self.coarse_co, 0);
        enc.set_buffer(5, &self.coarse_cg, 0);
        enc.set_buffer(6, &self.coeff_pool, 0);
        enc.set_buffer(7, &self.counters_buf, 0);
        enc.set_bytes(8, uniforms);
        enc.set_bytes(9, &self.cost_lut);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_ENCODE_COARSE,
            MTLSize::new(32, 1, 1),
        );

        // SB32 Coarse Intra (when has_coarse == 1)
        enc.set_pipeline(&self.pso_sb32_intra);
        enc.set_buffer(0, &self.cur_ycc, 0);
        enc.set_buffer(1, &self.src_bgr_dpb, 0);
        enc.set_buffer(2, &self.recon_dpb, 0);
        enc.set_buffer(3, &self.coarse_y, 0);
        enc.set_buffer(4, &self.coarse_co, 0);
        enc.set_buffer(5, &self.coarse_cg, 0);
        enc.set_buffer(6, &self.ready_buf, 0);
        enc.set_buffer(7, &self.sb32_dec, 0);
        enc.set_buffer(8, &self.wl_sb32_split, 0);
        enc.set_buffer(9, &self.wl_mb16_active, 0);
        enc.set_buffer(10, &self.ibc_cand_mv, 0);
        enc.set_buffer(11, &self.coeff_pool, 0);
        enc.set_buffer(12, &self.counters_buf, 0);
        enc.set_bytes(13, uniforms);
        enc.set_bytes(14, &self.cost_lut);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_SB32_INTRA,
            MTLSize::new(32, 1, 1),
        );

        // Expand SB32 -> MB16 directly when has_coarse == 0
        enc.set_pipeline(&self.pso_expand_mb16);
        enc.set_buffer(0, &self.wl_sb32_split, 0);
        enc.set_buffer(1, &self.wl_mb16_active, 0);
        enc.set_buffer(2, &self.counters_buf, 0);
        enc.set_bytes(3, uniforms);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_EXPAND_MB16,
            MTLSize::new(64, 1, 1),
        );

        // Pass 2B: MB16
        enc.set_pipeline(&self.pso_prep_mb16);
        enc.set_buffer(0, &self.counters_buf, 0);
        enc.set_buffer(1, &self.indirect_buf, 0);
        enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

        enc.set_pipeline(&self.pso_mb16_pass2b);
        enc.set_buffer(0, &self.src_bgr_dpb, 0);
        enc.set_buffer(1, &self.cur_ycc, 0);
        enc.set_buffer(2, &self.recon_dpb, 0);
        enc.set_buffer(3, &self.coarse_y, 0);
        enc.set_buffer(4, &self.coarse_co, 0);
        enc.set_buffer(5, &self.coarse_cg, 0);
        enc.set_buffer(6, &self.ready_buf, 0);
        enc.set_buffer(7, &self.mb16_dec, 0);
        enc.set_buffer(8, &self.wl_mb16_active, 0);
        enc.set_buffer(9, &self.wl_b8_pass2b, 0);
        enc.set_buffer(10, &self.ibc_cand_mv, 0);
        enc.set_buffer(11, &self.coeff_pool, 0);
        enc.set_buffer(12, &self.counters_buf, 0);
        enc.set_bytes(13, uniforms);
        enc.set_bytes(14, &self.cost_lut);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_MB16_PASS2B,
            MTLSize::new(32, 1, 1),
        );

        // Pass 2B: B8
        enc.set_pipeline(&self.pso_prep_b8);
        enc.set_buffer(0, &self.counters_buf, 0);
        enc.set_buffer(1, &self.indirect_buf, 0);
        enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

        enc.set_pipeline(&self.pso_b8_pass2b);
        enc.set_buffer(0, &self.src_bgr_dpb, 0);
        enc.set_buffer(1, &self.cur_ycc, 0);
        enc.set_buffer(2, &self.recon_dpb, 0);
        enc.set_buffer(3, &self.coarse_y, 0);
        enc.set_buffer(4, &self.coarse_co, 0);
        enc.set_buffer(5, &self.coarse_cg, 0);
        enc.set_buffer(6, &self.ready_buf, 0);
        enc.set_buffer(7, &self.b8_dec, 0);
        enc.set_buffer(8, &self.wl_b8_pass2b, 0);
        enc.set_buffer(9, &self.wl_b8_odd, 0);
        enc.set_buffer(10, &self.wl_b8_ibc, 0);
        enc.set_buffer(11, &self.ibc_cand_mv, 0);
        enc.set_buffer(12, &self.ibc_mv_freq, 0);
        enc.set_buffer(13, &self.cache_buf, 0);
        enc.set_buffer(14, &self.cache_exact_ht, 0);
        enc.set_buffer(15, &self.cache_coarse_ht, 0);
        enc.set_buffer(16, &self.coeff_pool, 0);
        enc.set_buffer(17, &self.pal_pool, 0);
        enc.set_buffer(18, &self.counters_buf, 0);
        enc.set_bytes(19, uniforms);
        enc.set_bytes(20, &self.cost_lut);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_B8_PASS2B,
            MTLSize::new(32, 1, 1),
        );

        // Pass 3A (inter + !has_coarse only; 0 TGs automatically when has_coarse == 1!)
        if !is_key {
            enc.set_pipeline(&self.pso_prep_route_def);
            enc.set_buffer(0, &self.counters_buf, 0);
            enc.set_buffer(1, &self.indirect_buf, 0);
            enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

            enc.set_pipeline(&self.pso_route_def);
            enc.set_buffer(0, &self.wl_mb16_active, 0);
            enc.set_buffer(1, &self.mb16_dec, 0);
            enc.set_buffer(2, &self.b8_dec, 0);
            enc.set_buffer(3, &self.wl_mb16_intra, 0);
            enc.set_buffer(4, &self.wl_b8_even_intra, 0);
            enc.set_buffer(5, &self.wl_b8_odd, 0);
            enc.set_buffer(6, &self.counters_buf, 0);
            enc.set_bytes(7, uniforms);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_ROUTE_DEFERRED,
                MTLSize::new(64, 1, 1),
            );

            enc.set_pipeline(&self.pso_prep_p3a_mb16);
            enc.set_buffer(0, &self.counters_buf, 0);
            enc.set_buffer(1, &self.indirect_buf, 0);
            enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

            enc.set_pipeline(&self.pso_p3a_mb16);
            enc.set_buffer(0, &self.cur_ycc, 0);
            enc.set_buffer(1, &self.recon_dpb, 0);
            enc.set_buffer(2, &self.ready_buf, 0);
            enc.set_buffer(3, &self.mb16_dec, 0);
            enc.set_buffer(4, &self.wl_mb16_intra, 0);
            enc.set_buffer(5, &self.wl_mb16_accepted, 0);
            enc.set_buffer(6, &self.wl_b8_even_intra, 0);
            enc.set_buffer(7, &self.wl_b8_odd, 0);
            enc.set_buffer(8, &self.coeff_pool, 0);
            enc.set_buffer(9, &self.counters_buf, 0);
            enc.set_bytes(10, uniforms);
            enc.set_bytes(11, &self.cost_lut);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_PASS3A_MB16,
                MTLSize::new(32, 1, 1),
            );

            enc.set_pipeline(&self.pso_prep_p3a_even8);
            enc.set_buffer(0, &self.counters_buf, 0);
            enc.set_buffer(1, &self.indirect_buf, 0);
            enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

            enc.set_pipeline(&self.pso_p3a_even8);
            enc.set_buffer(0, &self.cur_ycc, 0);
            enc.set_buffer(1, &self.recon_dpb, 0);
            enc.set_buffer(2, &self.ready_buf, 0);
            enc.set_buffer(3, &self.b8_dec, 0);
            enc.set_buffer(4, &self.wl_b8_even_intra, 0);
            enc.set_buffer(5, &self.coeff_pool, 0);
            enc.set_buffer(6, &self.counters_buf, 0);
            enc.set_bytes(7, uniforms);
            enc.set_bytes(8, &self.cost_lut);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_PASS3A_EVEN8,
                MTLSize::new(32, 1, 1),
            );

            enc.set_pipeline(&self.pso_p3a_mark_ready);
            enc.set_buffer(0, &self.wl_b8_even_intra, 0);
            enc.set_buffer(1, &self.wl_mb16_accepted, 0);
            enc.set_buffer(2, &self.ready_buf, 0);
            enc.set_buffer(3, &self.counters_buf, 0);
            enc.set_bytes(4, uniforms);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_PASS3A_MARK_READY,
                MTLSize::new(64, 1, 1),
            );
        }

        // Pass 3B: Odd 8x8 Checkerboard Intra
        enc.set_pipeline(&self.pso_prep_p3b);
        enc.set_buffer(0, &self.counters_buf, 0);
        enc.set_buffer(1, &self.indirect_buf, 0);
        enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

        enc.set_pipeline(&self.pso_p3b_odd8);
        enc.set_buffer(0, &self.cur_ycc, 0);
        enc.set_buffer(1, &self.recon_dpb, 0);
        enc.set_buffer(2, &self.coarse_y, 0);
        enc.set_buffer(3, &self.coarse_co, 0);
        enc.set_buffer(4, &self.coarse_cg, 0);
        enc.set_buffer(5, &self.ready_buf, 0);
        enc.set_buffer(6, &self.b8_dec, 0);
        enc.set_buffer(7, &self.wl_b8_odd, 0);
        enc.set_buffer(8, &self.cache_buf, 0);
        enc.set_buffer(9, &self.coeff_pool, 0);
        enc.set_buffer(10, &self.pal_pool, 0);
        enc.set_buffer(11, &self.counters_buf, 0);
        enc.set_bytes(12, uniforms);
        enc.set_bytes(13, &self.cost_lut);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_PASS3B_ODD8,
            MTLSize::new(32, 1, 1),
        );

        // Pass 4: Key IBC commit OR Inter O(1) Pin-Drop IBC
        if self.config.enable_ibc {
            if is_key {
                enc.set_pipeline(&self.pso_prep_p4_key);
                enc.set_buffer(0, &self.counters_buf, 0);
                enc.set_buffer(1, &self.indirect_buf, 0);
                enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                enc.set_pipeline(&self.pso_p4_key_ibc);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.b8_dec, 0);
                enc.set_buffer(3, &self.wl_b8_ibc, 0);
                enc.set_buffer(4, &self.ibc_mv_freq, 0);
                enc.set_buffer(5, &self.coeff_pool, 0);
                enc.set_buffer(6, &self.counters_buf, 0);
                enc.set_bytes(7, uniforms);
                enc.set_bytes(8, &self.cost_lut);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_PASS4_IBC,
                    MTLSize::new(32, 1, 1),
                );
            } else {
                enc.set_pipeline(&self.pso_inter_ibc_elig);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.sb32_dec, 0);
                enc.set_buffer(2, &self.mb16_dec, 0);
                enc.set_buffer(3, &self.b8_dec, 0);
                enc.set_buffer(4, &self.ibc_elig, 0);
                enc.set_buffer(5, &self.row_near, 0);
                enc.set_buffer(6, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, uniforms);
                enc.dispatch_threads(MTLSize::new(bw, bh, 1), MTLSize::new(16, 8, 1));

                enc.set_pipeline(&self.pso_prep_inter_ibc);
                enc.set_buffer(0, &self.counters_buf, 0);
                enc.set_buffer(1, &self.indirect_buf, 0);
                enc.set_bytes(2, uniforms);
                enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                enc.set_pipeline(&self.pso_inter_ibc_hash);
                enc.set_buffer(0, &self.recon_dpb, 0);
                enc.set_buffer(1, &self.ibc_elig, 0);
                enc.set_buffer(2, &self.row_near, 0);
                enc.set_buffer(3, &self.ibc_exact_ht, 0);
                enc.set_buffer(4, &self.ibc_coarse_ht, 0);
                enc.set_bytes(5, uniforms);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_HASH,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(&self.pso_inter_ibc_query);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(3, &self.ibc_elig, 0);
                enc.set_buffer(4, &self.ibc_exact_ht, 0);
                enc.set_buffer(5, &self.ibc_coarse_ht, 0);
                enc.set_buffer(6, &self.ibc_cand_mv, 0);
                enc.set_buffer(7, &self.ibc_pinned, 0);
                enc.set_buffer(8, &self.counters_buf, 0);
                enc.set_bytes(9, uniforms);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_QUERY,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(&self.pso_inter_ibc_drop);
                enc.set_buffer(0, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(1, &self.ibc_cand_mv, 0);
                enc.set_buffer(2, &self.ibc_pinned, 0);
                enc.set_buffer(3, &self.ibc_mv_freq, 0);
                enc.set_buffer(4, &self.counters_buf, 0);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_QUERY,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(&self.pso_inter_ibc_commit);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.b8_dec, 0);
                enc.set_buffer(3, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(4, &self.ibc_cand_mv, 0);
                enc.set_buffer(5, &self.ibc_mv_freq, 0);
                enc.set_buffer(6, &self.coeff_pool, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, uniforms);
                enc.set_bytes(9, &self.cost_lut);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_COMMIT,
                    MTLSize::new(32, 1, 1),
                );
            }
        }
    }

    fn rank_global_mvs(&self) -> Vec<(u8, i16, i16)> {
        let keys = self.gmv_vote_keys.as_slice::<u32>(GMV_VOTE_SIZE);
        let counts = self.gmv_vote_counts.as_slice::<u32>(GMV_VOTE_SIZE);
        let mut per_ref: [Vec<((i16, i16), u32)>; NUM_REFS] = std::array::from_fn(|_| Vec::new());

        for (&k, &c) in keys.iter().zip(counts.iter()) {
            if (k & 0x8000_0000) == 0 || c < 4 {
                continue;
            }
            let ridx = ((k >> 26) & 7) as usize;
            if ridx >= NUM_REFS {
                continue;
            }
            let dx = (((k >> 13) & 0x1FFF) as i32 - 2048) as i16;
            let dy = ((k & 0x1FFF) as i32 - 2048) as i16;
            per_ref[ridx].push(((dx, dy), c));
        }

        let mut ranked_all: Vec<((u8, i16, i16), u32)> = Vec::with_capacity(32);
        for (ridx, list) in per_ref.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let recency_bonus = (NUM_REFS.saturating_sub(ridx)) as u32 * 4;
            for &((dx, dy), c) in list.iter().take(4) {
                let score = c * 16 + if c >= 12 { 600 } else { 0 } + recency_bonus;
                ranked_all.push(((ridx as u8, dx * 4, dy * 4), score));
            }
        }

        // Add qpel votes from 80-sample 16x16 search on prev0
        let qvotes_gpu = self.gmv_qpel_out.as_slice::<GpuQpelVote>(80);
        let mut qvotes: HashMap<(i16, i16), u32> = HashMap::new();
        for v in qvotes_gpu {
            if v.valid != 0 {
                *qvotes.entry((v.qx, v.qy)).or_insert(0) += 20;
            }
        }
        let mut qranked: Vec<((i16, i16), u32)> =
            qvotes.into_iter().filter(|&(_, c)| c >= 40).collect();
        qranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for ((qx, qy), score) in qranked.into_iter().take(6) {
            if !ranked_all.iter().any(|&(k, _)| k == (0, qx, qy)) {
                ranked_all.push(((0, qx, qy), score));
            }
        }

        ranked_all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked_all.truncate(MAX_GLOBAL_MVS);
        ranked_all.into_iter().map(|(mv, _)| mv).collect()
    }

    fn compute_refresh_mask(
        &mut self,
        is_key: bool,
        sb_changed_count: usize,
        total_sbs: usize,
        exact_ref_hits: &[usize; NUM_REFS],
    ) -> u8 {
        if is_key {
            return (1u8 << NUM_REFS) - 1;
        }
        if sb_changed_count == 0 {
            return 0;
        }
        let mut mask = 1u8;
        let mut best_r: Option<(usize, usize)> = None;
        for (r, &hits) in exact_ref_hits.iter().enumerate().take(GOLDEN_REF) {
            if hits >= 8 && best_r.is_none_or(|b| hits > b.1) {
                best_r = Some((r, hits));
            }
        }
        if let Some((r, _)) = best_r {
            if (1..GOLDEN_REF).contains(&r) {
                mask |= 1u8 << r;
                self.last_stream_slot = r;
                self.ref_last_used[r] = self.frame_index as u64;
            } else {
                let s = self.last_stream_slot;
                mask |= 1u8 << s;
                self.ref_last_used[s] = self.frame_index as u64;
            }
        } else if sb_changed_count * 12 >= total_sbs {
            let mut victim = 1usize;
            let mut found_dup = false;
            for s in 1..GOLDEN_REF {
                let is_dup = (1..s).any(|o| self.ref_ids[o] == self.ref_ids[s]);
                if is_dup {
                    victim = s;
                    found_dup = true;
                    break;
                }
            }
            if !found_dup {
                let mut oldest = u64::MAX;
                for (s, &last_used) in self
                    .ref_last_used
                    .iter()
                    .enumerate()
                    .take(GOLDEN_REF)
                    .skip(1)
                {
                    if last_used < oldest {
                        oldest = last_used;
                        victim = s;
                    }
                }
            }
            mask |= 1u8 << victim;
            self.last_stream_slot = victim;
            self.ref_last_used[victim] = self.frame_index as u64;
        }
        if self.config.enable_golden
            && sb_changed_count * 5 >= total_sbs * 3
            && self.frame_index.is_multiple_of(16)
        {
            mask |= 1u8 << GOLDEN_REF;
        }
        mask
    }

    #[allow(clippy::too_many_arguments)]
    fn serialize_frame_from_gpu(
        &mut self,
        width: usize,
        height: usize,
        is_key: bool,
        has_coarse: bool,
        refresh_mask: u8,
        qstep: i32,
        chroma_qstep: i32,
        global_mvs: &[(u8, i16, i16)],
    ) -> (Vec<u8>, FrameModeBreakdown) {
        let bw = width.div_ceil(8);
        let bh = height.div_ceil(8);
        let mb_cols = bw.div_ceil(2);
        let mb_rows = bh.div_ceil(2);
        let sb_cols = bw.div_ceil(4);
        let sb_rows = bh.div_ceil(4);
        let total_sbs = sb_cols * sb_rows;
        let sb64_cols = sb_cols.div_ceil(2);
        let sb64_rows = sb_rows.div_ceil(2);
        let c_cols = bw.div_ceil(8);
        let c_rows = bh.div_ceil(8);
        let total_ct = c_cols * c_rows;

        let sb32s = self.sb32_dec.as_slice::<GpuSb32Dec>(total_sbs);
        let mb16s = self.mb16_dec.as_slice::<GpuMb16Dec>(mb_cols * mb_rows);
        let b8s = self.b8_dec.as_slice::<GpuB8Dec>(bw * bh);
        let coeffs = self.coeff_pool.as_slice::<i16>(self.coeff_pool_cap);
        let pals = self
            .pal_pool
            .as_slice::<GpuPalettePayload>(self.pal_pool_cap);
        let coarse_decs = self.coarse_dec.as_slice::<GpuCoarseDec>(total_ct);

        self.tokens.clear();
        self.cache_inserts.clear();

        let mut breakdown = FrameModeBreakdown {
            global_mvs: global_mvs.to_vec(),
            filter_mode: FilterMode::None as u8,
            ..Default::default()
        };

        // Pre-scan active Split16/Intra blocks ONLY for:
        // (a) ranking `ibc_palette` (top 32 frequent `(dx, dy)` among final B8_IBC blocks)
        // (b) pruning unused `coarse_tiles` (`coarse_keep`) when `has_coarse == true`
        let mut ibc_freq: HashMap<(i16, i16), u32> = HashMap::new();
        if has_coarse {
            self.coarse_keep.clear();
            self.coarse_keep.resize(total_ct, false);
        }
        let mark_halo = |keep: &mut [bool], bx: usize, by: usize| {
            let cy0 = by.saturating_sub(1);
            let cy1 = (by + 1).min(bh - 1);
            let cx0 = bx.saturating_sub(1);
            let cx1 = (bx + 1).min(bw - 1);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    keep[(cy / 8) * c_cols + (cx / 8)] = true;
                }
            }
        };

        for sby in 0..sb_rows {
            for sbx in 0..sb_cols {
                let sb = &sb32s[sby * sb_cols + sbx];
                if sb.kind == SB32_INTRA && has_coarse {
                    for dy in 0..4 {
                        if sby * 4 + dy >= bh {
                            break;
                        }
                        for dx in 0..4 {
                            if sbx * 4 + dx >= bw {
                                break;
                            }
                            mark_halo(&mut self.coarse_keep, sbx * 4 + dx, sby * 4 + dy);
                        }
                    }
                } else if sb.kind == SB32_SPLIT16 {
                    for my in 0..2 {
                        let by0 = sby * 4 + my * 2;
                        if by0 >= bh {
                            continue;
                        }
                        for mx in 0..2 {
                            let bx0 = sbx * 4 + mx * 2;
                            if bx0 >= bw {
                                continue;
                            }
                            let mb = &mb16s[(by0 / 2) * mb_cols + (bx0 / 2)];
                            if mb.kind == MB16_INTRA && has_coarse {
                                for dy in 0..2 {
                                    if by0 + dy >= bh {
                                        break;
                                    }
                                    for dx in 0..2 {
                                        if bx0 + dx >= bw {
                                            break;
                                        }
                                        mark_halo(&mut self.coarse_keep, bx0 + dx, by0 + dy);
                                    }
                                }
                            } else if mb.kind == MB16_SPLIT8 {
                                for dy in 0..2 {
                                    let by = by0 + dy;
                                    if by >= bh {
                                        continue;
                                    }
                                    for dx in 0..2 {
                                        let bx = bx0 + dx;
                                        if bx >= bw {
                                            continue;
                                        }
                                        let b8 = &b8s[by * bw + bx];
                                        if b8.kind == B8_IBC {
                                            *ibc_freq.entry((b8.mv_dx, b8.mv_dy)).or_insert(0) += 1;
                                        } else if b8.kind == B8_INTRA && has_coarse {
                                            mark_halo(&mut self.coarse_keep, bx, by);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut ibc_ranked: Vec<((i16, i16), u32)> =
            ibc_freq.into_iter().filter(|&(_, c)| c >= 2).collect();
        ibc_ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ibc_ranked.truncate(MAX_IBC_PALETTE);
        let ibc_palette: Vec<(i16, i16)> = ibc_ranked.into_iter().map(|(mv, _)| mv).collect();

        // 1. Emit Coarse Layer tokens (if has_coarse)
        if has_coarse {
            for (i, ct) in coarse_decs.iter().enumerate() {
                let active = ct.active != 0 && self.coarse_keep[i];
                self.tokens.push(Token {
                    ctx: CTX_COARSE_ACTIVE as u16,
                    sym: u8::from(active),
                });
                if active {
                    emit_coeff_from_pool(&mut self.tokens, coeffs, ct.off_y, 8, false);
                    emit_coeff_from_pool(&mut self.tokens, coeffs, ct.off_co, 8, true);
                    emit_coeff_from_pool(&mut self.tokens, coeffs, ct.off_cg, 8, true);
                }
            }
        }

        // 2. Emit SB64 -> SB32 -> MB16 -> B8 tree tokens!
        let has_globals = !global_mvs.is_empty();
        let mut child_sbs: [usize; 4] = [0; 4];
        for sb64y in 0..sb64_rows {
            for sb64x in 0..sb64_cols {
                let mut n_child = 0usize;
                for sy in 0..2 {
                    let sby = sb64y * 2 + sy;
                    if sby >= sb_rows {
                        continue;
                    }
                    for sx in 0..2 {
                        let sbx = sb64x * 2 + sx;
                        if sbx >= sb_cols {
                            continue;
                        }
                        child_sbs[n_child] = sby * sb_cols + sbx;
                        n_child += 1;
                    }
                }

                // Check lossless 64x64 quad collapse!
                let first = &sb32s[child_sbs[0]];
                let collapsed = match first.kind {
                    SB32_SKIP_ZERO
                        if child_sbs[..n_child]
                            .iter()
                            .all(|&idx| sb32s[idx].kind == SB32_SKIP_ZERO) =>
                    {
                        self.tokens.push(Token {
                            ctx: CTX_SB64_MODE as u16,
                            sym: 0,
                        });
                        breakdown.sb32_skip += n_child;
                        true
                    }
                    SB32_SKIP_GOLDEN
                        if child_sbs[..n_child]
                            .iter()
                            .all(|&idx| sb32s[idx].kind == SB32_SKIP_GOLDEN) =>
                    {
                        self.tokens.push(Token {
                            ctx: CTX_SB64_MODE as u16,
                            sym: 4,
                        });
                        breakdown.sb32_golden += n_child;
                        true
                    }
                    SB32_GLOBAL_SKIP
                        if child_sbs[..n_child].iter().all(|&idx| {
                            sb32s[idx].kind == SB32_GLOBAL_SKIP && sb32s[idx].param == first.param
                        }) =>
                    {
                        self.tokens.push(Token {
                            ctx: CTX_SB64_MODE as u16,
                            sym: 1,
                        });
                        self.tokens.push(Token {
                            ctx: CTX_GLOBAL_MV_IDX as u16,
                            sym: first.param,
                        });
                        breakdown.sb32_global += n_child;
                        true
                    }
                    SB32_SOLID
                        if child_sbs[..n_child].iter().all(|&idx| {
                            sb32s[idx].kind == SB32_SOLID
                                && sb32s[idx].solid_y == first.solid_y
                                && sb32s[idx].solid_co == first.solid_co
                                && sb32s[idx].solid_cg == first.solid_cg
                        }) =>
                    {
                        self.tokens.push(Token {
                            ctx: CTX_SB64_MODE as u16,
                            sym: 2,
                        });
                        emit_solid_color(
                            &mut self.tokens,
                            (first.solid_y, first.solid_co, first.solid_cg),
                        );
                        breakdown.sb32_solid += n_child;
                        true
                    }
                    _ => false,
                };
                if collapsed {
                    continue;
                }

                self.tokens.push(Token {
                    ctx: CTX_SB64_MODE as u16,
                    sym: 3,
                });

                for &sb_idx in &child_sbs[..n_child] {
                    let sby = sb_idx / sb_cols;
                    let sbx = sb_idx % sb_cols;
                    let sb = &sb32s[sb_idx];
                    match sb.kind {
                        SB32_SKIP_ZERO => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 0,
                            });
                            breakdown.sb32_skip += 1;
                        }
                        SB32_GLOBAL_SKIP => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 1,
                            });
                            self.tokens.push(Token {
                                ctx: CTX_GLOBAL_MV_IDX as u16,
                                sym: sb.param,
                            });
                            breakdown.sb32_global += 1;
                        }
                        SB32_SOLID => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 2,
                            });
                            emit_solid_color(
                                &mut self.tokens,
                                (sb.solid_y, sb.solid_co, sb.solid_cg),
                            );
                            breakdown.sb32_solid += 1;
                        }
                        SB32_SKIP_GOLDEN => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 4,
                            });
                            breakdown.sb32_golden += 1;
                        }
                        SB32_INTER => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 5,
                            });
                            let mv = MvSpec {
                                base_idx: sb.param,
                                dx_q: sb.mv_dx_q,
                                dy_q: sb.mv_dy_q,
                            };
                            emit_mv_spec(&mut self.tokens, &mv, has_globals);
                            self.tokens.push(Token {
                                ctx: CTX_HAS_RESID as u16,
                                sym: sb.has_resid,
                            });
                            breakdown.sb32_inter += 1;
                            if sb.has_resid != 0 {
                                emit_resid_from_pool(
                                    &mut self.tokens,
                                    coeffs,
                                    32,
                                    false,
                                    sb.tx_y,
                                    false,
                                    sb.chroma_mode,
                                    &[sb.off_y, -1, -1, -1],
                                    sb.off_co,
                                    sb.off_cg,
                                    &mut breakdown,
                                );
                            }
                        }
                        SB32_INTRA => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 6,
                            });
                            let mode_sym = if has_coarse { sb.param } else { sb.param - 6 };
                            self.tokens.push(Token {
                                ctx: CTX_INTRA_EVEN as u16,
                                sym: mode_sym,
                            });
                            breakdown.sb32_intra += 1;
                            emit_resid_from_pool(
                                &mut self.tokens,
                                coeffs,
                                32,
                                true,
                                sb.tx_y,
                                false,
                                sb.chroma_mode,
                                &[sb.off_y, -1, -1, -1],
                                sb.off_co,
                                sb.off_cg,
                                &mut breakdown,
                            );
                        }
                        SB32_SPLIT16 => {
                            self.tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 3,
                            });
                            for my in 0..2 {
                                let by0 = sby * 4 + my * 2;
                                if by0 >= bh {
                                    continue;
                                }
                                for mx in 0..2 {
                                    let bx0 = sbx * 4 + mx * 2;
                                    if bx0 >= bw {
                                        continue;
                                    }
                                    let mb = &mb16s[(by0 / 2) * mb_cols + (bx0 / 2)];
                                    match mb.kind {
                                        MB16_SKIP_ZERO => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 0,
                                            });
                                            breakdown.mb16_skip += 1;
                                        }
                                        MB16_SKIP_GOLDEN => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 5,
                                            });
                                            breakdown.mb16_skip += 1;
                                        }
                                        MB16_INTER => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 1,
                                            });
                                            let mv = MvSpec {
                                                base_idx: mb.param,
                                                dx_q: mb.mv_dx_q,
                                                dy_q: mb.mv_dy_q,
                                            };
                                            emit_mv_spec(&mut self.tokens, &mv, has_globals);
                                            self.tokens.push(Token {
                                                ctx: CTX_HAS_RESID as u16,
                                                sym: mb.has_resid,
                                            });
                                            breakdown.mb16_inter += 1;
                                            if mb.has_resid != 0 {
                                                emit_resid_from_pool(
                                                    &mut self.tokens,
                                                    coeffs,
                                                    16,
                                                    false,
                                                    mb.tx_y,
                                                    false,
                                                    mb.chroma_mode,
                                                    &[mb.off_y, -1, -1, -1],
                                                    mb.off_co,
                                                    mb.off_cg,
                                                    &mut breakdown,
                                                );
                                            }
                                        }
                                        MB16_INTRA => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 2,
                                            });
                                            let mode_sym =
                                                if has_coarse { mb.param } else { mb.param - 6 };
                                            self.tokens.push(Token {
                                                ctx: CTX_INTRA_EVEN as u16,
                                                sym: mode_sym,
                                            });
                                            breakdown.mb16_intra += 1;
                                            emit_resid_from_pool(
                                                &mut self.tokens,
                                                coeffs,
                                                16,
                                                true,
                                                mb.tx_y,
                                                false,
                                                mb.chroma_mode,
                                                &[mb.off_y, -1, -1, -1],
                                                mb.off_co,
                                                mb.off_cg,
                                                &mut breakdown,
                                            );
                                        }
                                        MB16_SOLID => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 3,
                                            });
                                            emit_solid_color(
                                                &mut self.tokens,
                                                (mb.solid_y, mb.solid_co, mb.solid_cg),
                                            );
                                            breakdown.mb16_solid += 1;
                                        }
                                        MB16_SPLIT8 => {
                                            self.tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 4,
                                            });
                                            for dy in 0..2 {
                                                let by = by0 + dy;
                                                if by >= bh {
                                                    continue;
                                                }
                                                for dx in 0..2 {
                                                    let bx = bx0 + dx;
                                                    if bx >= bw {
                                                        continue;
                                                    }
                                                    let b8 = &b8s[by * bw + bx];
                                                    let is_odd = ((bx + by) & 1) == 1;
                                                    match b8.kind {
                                                        B8_SKIP_ZERO => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 0,
                                                            });
                                                            breakdown.b8_skip += 1;
                                                        }
                                                        B8_SKIP_GOLDEN => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 6,
                                                            });
                                                            breakdown.b8_skip += 1;
                                                        }
                                                        B8_INTER => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 1,
                                                            });
                                                            let mv = MvSpec {
                                                                base_idx: b8.param,
                                                                dx_q: b8.mv_dx,
                                                                dy_q: b8.mv_dy,
                                                            };
                                                            emit_mv_spec(
                                                                &mut self.tokens,
                                                                &mv,
                                                                has_globals,
                                                            );
                                                            self.tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: b8.has_resid,
                                                            });
                                                            breakdown.b8_inter += 1;
                                                            if b8.has_resid != 0 {
                                                                emit_resid_from_pool(
                                                                    &mut self.tokens,
                                                                    coeffs,
                                                                    8,
                                                                    false,
                                                                    b8.tx_y,
                                                                    b8.split_4x4 != 0,
                                                                    b8.chroma_mode,
                                                                    &b8.off_y,
                                                                    b8.off_co,
                                                                    b8.off_cg,
                                                                    &mut breakdown,
                                                                );
                                                            }
                                                        }
                                                        B8_INTRA => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 2,
                                                            });
                                                            let (mctx, mode_sym) = if has_coarse {
                                                                if is_odd {
                                                                    (CTX_INTRA_ODD, b8.param)
                                                                } else {
                                                                    (CTX_INTRA_EVEN, b8.param)
                                                                }
                                                            } else {
                                                                (CTX_INTRA_EVEN, b8.param - 6)
                                                            };
                                                            self.tokens.push(Token {
                                                                ctx: mctx as u16,
                                                                sym: mode_sym,
                                                            });
                                                            if b8.param >= 6 {
                                                                breakdown.b8_intra_checker += 1;
                                                            } else {
                                                                breakdown.b8_intra_coarse += 1;
                                                            }
                                                            emit_resid_from_pool(
                                                                &mut self.tokens,
                                                                coeffs,
                                                                8,
                                                                true,
                                                                b8.tx_y,
                                                                b8.split_4x4 != 0,
                                                                b8.chroma_mode,
                                                                &b8.off_y,
                                                                b8.off_co,
                                                                b8.off_cg,
                                                                &mut breakdown,
                                                            );
                                                            self.cache_inserts
                                                                .push((bx * 8, by * 8));
                                                        }
                                                        B8_IBC => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 3,
                                                            });
                                                            let pal_idx = ibc_palette
                                                                .iter()
                                                                .position(|&m| {
                                                                    m == (b8.mv_dx, b8.mv_dy)
                                                                })
                                                                .map_or(IBC_CUSTOM_IDX, |i| {
                                                                    i as u8
                                                                });
                                                            self.tokens.push(Token {
                                                                ctx: CTX_IBC_PAL_IDX as u16,
                                                                sym: pal_idx,
                                                            });
                                                            if pal_idx == IBC_CUSTOM_IDX {
                                                                emit_mv_comp(
                                                                    &mut self.tokens,
                                                                    b8.mv_dx,
                                                                );
                                                                emit_mv_comp(
                                                                    &mut self.tokens,
                                                                    b8.mv_dy,
                                                                );
                                                            }
                                                            self.tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: b8.has_resid,
                                                            });
                                                            breakdown.b8_ibc += 1;
                                                            if b8.has_resid != 0 {
                                                                emit_resid_from_pool(
                                                                    &mut self.tokens,
                                                                    coeffs,
                                                                    8,
                                                                    false,
                                                                    b8.tx_y,
                                                                    b8.split_4x4 != 0,
                                                                    b8.chroma_mode,
                                                                    &b8.off_y,
                                                                    b8.off_co,
                                                                    b8.off_cg,
                                                                    &mut breakdown,
                                                                );
                                                            }
                                                        }
                                                        B8_CACHE => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 4,
                                                            });
                                                            let slot = b8.mv_dx as u16;
                                                            self.tokens.push(Token {
                                                                ctx: CTX_CACHE_HI as u16,
                                                                sym: (slot >> 5) as u8,
                                                            });
                                                            self.tokens.push(Token {
                                                                ctx: CTX_CACHE_LO as u16,
                                                                sym: (slot & 31) as u8,
                                                            });
                                                            self.tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: b8.has_resid,
                                                            });
                                                            breakdown.b8_cache += 1;
                                                            if b8.has_resid != 0 {
                                                                emit_resid_from_pool(
                                                                    &mut self.tokens,
                                                                    coeffs,
                                                                    8,
                                                                    false,
                                                                    b8.tx_y,
                                                                    b8.split_4x4 != 0,
                                                                    b8.chroma_mode,
                                                                    &b8.off_y,
                                                                    b8.off_co,
                                                                    b8.off_cg,
                                                                    &mut breakdown,
                                                                );
                                                            }
                                                        }
                                                        B8_PALETTE => {
                                                            self.tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 5,
                                                            });
                                                            emit_gpu_palette(
                                                                &mut self.tokens,
                                                                &pals[b8.off_y[0] as usize],
                                                            );
                                                            breakdown.b8_palette += 1;
                                                            self.cache_inserts
                                                                .push((bx * 8, by * 8));
                                                        }
                                                        other => panic!(
                                                            "undecided B8 kind {other} at ({bx}, {by})"
                                                        ),
                                                    }
                                                }
                                            }
                                        }
                                        other => {
                                            panic!("undecided MB16 kind {other} at ({bx0}, {by0})")
                                        }
                                    }
                                }
                            }
                        }
                        other => panic!("undecided SB32 kind {other} at ({sbx}, {sby})"),
                    }
                }
            }
        }

        // 3. Write GSC4 Frame Header + 32-lane rANS payload
        let header_bytes = 16 + global_mvs.len() * 5 + ibc_palette.len() * 4;
        let mut bytes = Vec::with_capacity(header_bytes + self.tokens.len() / 2 + 256);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(width as u16).to_le_bytes());
        bytes.extend_from_slice(&(height as u16).to_le_bytes());
        let flags =
            u8::from(is_key) | ((FilterMode::None as u8) << 1) | (u8::from(has_coarse) << 3);
        bytes.push(flags);
        bytes.push(refresh_mask);
        bytes.extend_from_slice(&(qstep as u16).to_le_bytes());
        bytes.extend_from_slice(&(chroma_qstep as u16).to_le_bytes());
        bytes.push(global_mvs.len() as u8);
        for &(ridx, gx, gy) in global_mvs {
            bytes.push(ridx);
            bytes.extend_from_slice(&gx.to_le_bytes());
            bytes.extend_from_slice(&gy.to_le_bytes());
        }
        bytes.push(ibc_palette.len() as u8);
        for &(dx, dy) in &ibc_palette {
            bytes.extend_from_slice(&dx.to_le_bytes());
            bytes.extend_from_slice(&dy.to_le_bytes());
        }
        self.rans_enc.encode_into(&self.tokens, &mut bytes);

        (bytes, breakdown)
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_resid_from_pool(
    tokens: &mut Vec<Token>,
    coeffs: &[i16],
    n: usize,
    is_intra: bool,
    tx_y: u8,
    split_4x4: bool,
    chroma_mode: u8,
    off_y: &[i32; 4],
    off_co: i32,
    off_cg: i32,
    breakdown: &mut FrameModeBreakdown,
) {
    if n == 8 {
        tokens.push(Token {
            ctx: CTX_SPLIT_4X4 as u16,
            sym: u8::from(split_4x4),
        });
    }
    let tx_ctx = if is_intra { CTX_TX_INTRA } else { CTX_TX_INTER };
    tokens.push(Token {
        ctx: tx_ctx as u16,
        sym: tx_y,
    });
    if split_4x4 && n == 8 {
        for &off in off_y {
            emit_coeff_from_pool(tokens, coeffs, off, 4, false);
        }
    } else {
        emit_coeff_from_pool(tokens, coeffs, off_y[0], n, false);
    }
    tokens.push(Token {
        ctx: CTX_CHROMA_MODE as u16,
        sym: chroma_mode,
    });
    match ChromaMode::from_u8(chroma_mode).expect("valid gpu chroma mode") {
        ChromaMode::Zero => breakdown.chroma_zero += 1,
        ChromaMode::Sub420 => {
            breakdown.chroma_420 += 1;
            emit_coeff_from_pool(tokens, coeffs, off_co, n / 2, true);
            emit_coeff_from_pool(tokens, coeffs, off_cg, n / 2, true);
        }
        ChromaMode::Full444 => {
            breakdown.chroma_444 += 1;
            emit_coeff_from_pool(tokens, coeffs, off_co, n, true);
            emit_coeff_from_pool(tokens, coeffs, off_cg, n, true);
        }
    }
}

fn emit_coeff_from_pool(
    tokens: &mut Vec<Token>,
    coeffs: &[i16],
    off: i32,
    n: usize,
    is_chroma: bool,
) {
    let cbp_ctx = if is_chroma { CTX_CBP_C } else { CTX_CBP_Y };
    if off < 0 {
        tokens.push(Token {
            ctx: cbp_ctx as u16,
            sym: 0,
        });
        return;
    }
    let q2d = &coeffs[off as usize..off as usize + n * n];
    let m = n / 4;
    let num_cgs = m * m;
    let cg_scan: &[usize] = if m == 1 { &[0] } else { scan_order(m) };
    let sub_scan = scan_order(4);

    let mut cg_has_nz = [false; 64];
    let mut last_cg = 0usize;
    let mut found_any = false;
    for cg_idx in 0..num_cgs {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        for &spos in sub_scan {
            let gx = cgx * 4 + (spos % 4);
            let gy = cgy * 4 + (spos / 4);
            if q2d[gy * n + gx] != 0 {
                cg_has_nz[cg_idx] = true;
                last_cg = cg_idx;
                found_any = true;
                break;
            }
        }
    }
    if !found_any {
        tokens.push(Token {
            ctx: cbp_ctx as u16,
            sym: 0,
        });
        return;
    }

    tokens.push(Token {
        ctx: cbp_ctx as u16,
        sym: 1,
    });
    emit_last_cg(tokens, n, last_cg);

    let lpos = cg_scan[last_cg];
    let lcgx = lpos % m;
    let lcgy = lpos / m;
    let mut sub_eob = 0usize;
    for sk in (0..16).rev() {
        let spos = sub_scan[sk];
        let gx = lcgx * 4 + (spos % 4);
        let gy = lcgy * 4 + (spos / 4);
        if q2d[gy * n + gx] != 0 {
            sub_eob = sk;
            break;
        }
    }
    tokens.push(Token {
        ctx: CTX_SUB_EOB as u16,
        sym: sub_eob as u8,
    });

    let mut mag_grid = [0u8; 1024];
    let mut cg_coded = [0u8; 64];
    for cg_idx in (0..=last_cg).rev() {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        let is_coded = cg_has_nz[cg_idx];
        if cg_idx < last_cg {
            let cg_nb = u8::from(cgx + 1 < m && cg_coded[cgy * m + (cgx + 1)] != 0)
                + u8::from(cgy + 1 < m && cg_coded[(cgy + 1) * m + cgx] != 0);
            tokens.push(Token {
                ctx: cg_coded_ctx(is_chroma, cg_nb) as u16,
                sym: u8::from(is_coded),
            });
        }
        if !is_coded {
            continue;
        }
        cg_coded[cg_pos] = 1;
        let start_sk = if cg_idx == last_cg { sub_eob } else { 15 };
        let mut any_nz_seen = false;
        for sk in (0..=start_sk).rev() {
            let spos = sub_scan[sk];
            let gx = cgx * 4 + (spos % 4);
            let gy = cgy * 4 + (spos / 4);
            let pos = gy * n + gx;
            let v = q2d[pos];
            let nb = nb_mag_rev(&mag_grid, n, gx, gy);
            let is_imp = (cg_idx == last_cg && sk == sub_eob)
                || (cg_idx < last_cg && sk == 0 && !any_nz_seen);
            if !is_imp {
                tokens.push(Token {
                    ctx: sig_ctx_cg(is_chroma, n, gx, gy, nb) as u16,
                    sym: u8::from(v != 0),
                });
            }
            if v != 0 {
                emit_nonzero_level(tokens, lvl_ctx_cg(is_chroma, gx, gy, nb), v);
                mag_grid[pos] = v.unsigned_abs().min(4) as u8;
                any_nz_seen = true;
            }
        }
    }
}

fn emit_gpu_palette(tokens: &mut Vec<Token>, pb: &GpuPalettePayload) {
    let k = pb.num_colors as usize;
    debug_assert!((2..=8).contains(&k));
    tokens.push(Token {
        ctx: CTX_PAL_COUNT as u16,
        sym: (k - 2) as u8,
    });
    let mut prev = (128i16, 0i16, 0i16);
    for i in 0..k {
        let (y, co, cg) = (pb.colors_y[i], pb.colors_co[i], pb.colors_cg[i]);
        emit_solid_val(tokens, y - prev.0);
        emit_solid_val(tokens, co - prev.1);
        emit_solid_val(tokens, cg - prev.2);
        prev = (y, co, cg);
    }
    for r in 0..8 {
        for c in 0..8 {
            let idx = pb.indices[r * 8 + c];
            if r == 0 && c == 0 {
                tokens.push(Token {
                    ctx: CTX_PAL_LIT as u16,
                    sym: idx,
                });
            } else if c > 0 && r > 0 {
                let left = pb.indices[r * 8 + (c - 1)];
                let up = pb.indices[(r - 1) * 8 + c];
                if idx == left {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_L as u16,
                        sym: 1,
                    });
                } else {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_L as u16,
                        sym: 0,
                    });
                    if left != up {
                        if idx == up {
                            tokens.push(Token {
                                ctx: CTX_PAL_MATCH_U as u16,
                                sym: 1,
                            });
                        } else {
                            tokens.push(Token {
                                ctx: CTX_PAL_MATCH_U as u16,
                                sym: 0,
                            });
                            tokens.push(Token {
                                ctx: CTX_PAL_LIT as u16,
                                sym: idx,
                            });
                        }
                    } else {
                        tokens.push(Token {
                            ctx: CTX_PAL_LIT as u16,
                            sym: idx,
                        });
                    }
                }
            } else if c > 0 {
                let left = pb.indices[r * 8 + (c - 1)];
                if idx == left {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_L as u16,
                        sym: 1,
                    });
                } else {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_L as u16,
                        sym: 0,
                    });
                    tokens.push(Token {
                        ctx: CTX_PAL_LIT as u16,
                        sym: idx,
                    });
                }
            } else {
                let up = pb.indices[(r - 1) * 8 + c];
                if idx == up {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_U as u16,
                        sym: 1,
                    });
                } else {
                    tokens.push(Token {
                        ctx: CTX_PAL_MATCH_U as u16,
                        sym: 0,
                    });
                    tokens.push(Token {
                        ctx: CTX_PAL_LIT as u16,
                        sym: idx,
                    });
                }
            }
        }
    }
}

#[inline]
fn hash_arr_exact(py: &[i16; 64], pco: &[i16; 64], pcg: &[i16; 64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..64 {
        let v = (py[i] as u16 as u64)
            | (((pco[i] + 256) as u16 as u64) << 10)
            | (((pcg[i] + 256) as u16 as u64) << 20);
        h = (h ^ v).wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[inline]
fn hash_arr_coarse(py: &[i16; 64], pco: &[i16; 64], pcg: &[i16; 64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for r in (0..8).step_by(2) {
        for c in (0..8).step_by(2) {
            let i = r * 8 + c;
            let yq = (((py[i] as u16) + 8) >> 4) as u64;
            let coq = ((((pco[i] + 256) as u16) + 16) >> 5) as u64;
            let cgq = ((((pcg[i] + 256) as u16) + 16) >> 5) as u64;
            let v = yq | (coq << 5) | (cgq << 10);
            h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::DecoderSession;
    use crate::color::score_bgra;
    use crate::metal_decoder::MetalDecoderSession;

    fn make_synthetic_desktop_bgra(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        let scroll = if (2..=4).contains(&frame_idx) {
            (frame_idx - 1) * 12
        } else if frame_idx == 5 {
            // Back to frame 0 (exercises golden / multi-ref)
            0
        } else {
            0
        };
        let sub_shift = if frame_idx == 6 { 1 } else { 0 };
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                // Left half: smooth colorful photo gradient + fine diagonal stripes
                // Right half: crisp UI with repeated glyph blocks (IBC + Palette + Cache)
                let (r, g, b) = if x < w / 2 {
                    let yy = (y + scroll + sub_shift) % h;
                    let r = ((x * 255 / (w / 2).max(1)) as u8).wrapping_add((yy / 4) as u8);
                    let g = ((yy * 255 / h.max(1)) as u8).wrapping_add(((x ^ yy) & 15) as u8);
                    let b = ((x + yy) / 3) as u8;
                    (r, g, b)
                } else {
                    let sy = y + scroll;
                    if (sy / 16) % 2 == 0 && ((x % 24) < 16) {
                        // Repeated monospace glyph-like pattern (8x8 periodic)
                        let gx = x % 8;
                        let gy = sy % 8;
                        let stroke = gx == 1
                            || gx == 6
                            || gy == 1
                            || (gy == 4 && gx > 1 && gx < 6)
                            || (frame_idx == 1
                                && x >= w / 2 + 32
                                && x < w / 2 + 80
                                && y < 48
                                && gx == gy);
                        if stroke {
                            (235, 240, 248)
                        } else {
                            (28, 32, 38)
                        }
                    } else {
                        // Solid window chrome
                        (40, 44, 52)
                    }
                };
                bgra[off] = b;
                bgra[off + 1] = g;
                bgra[off + 2] = r;
                bgra[off + 3] = 255;
            }
        }
        bgra
    }

    #[test]
    fn metal_encoder_matches_cpu_and_metal_decoder_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            eprintln!("skipping Metal encoder test: no Apple7+ Metal GPU in this environment");
            return;
        }
        let w = 256usize;
        let h = 160usize;
        let cfg = EncoderConfig {
            q: 24,
            ..Default::default()
        };
        let mut enc = MetalEncoderSession::new(cfg.clone()).expect("MetalEncoderSession::new");
        let mut cpu_dec = DecoderSession::new(cfg.enable_patch_cache);
        let mut gpu_dec =
            MetalDecoderSession::new(cfg.enable_patch_cache).expect("MetalDecoderSession::new");

        // 8 frames: key, typing edit, 3 scroll frames, return to frame 0 (golden), subpixel shift, static repeat
        for fi in 0..8 {
            let src_idx = if fi == 7 { 6 } else { fi };
            let bgra = make_synthetic_desktop_bgra(w, h, src_idx);
            let res = enc.encode_bgra(&bgra, w, h, fi == 0).expect("encode_bgra");
            let enc_recon = enc.recon_ycc();
            let cpu_recon = cpu_dec
                .decode_frame(&res.bytes)
                .expect("CPU decoder must decode GPU bitstream");
            let gpu_recon = gpu_dec
                .decode_frame(&res.bytes)
                .expect("Metal decoder must decode GPU bitstream");
            assert_eq!(
                enc_recon, cpu_recon,
                "MetalEncoder recon != CPU DecoderSession at frame {fi}"
            );
            assert_eq!(
                enc_recon, gpu_recon,
                "MetalEncoder recon != MetalDecoderSession at frame {fi}"
            );
            let m = score_bgra(&bgra, &cpu_recon.to_bgra(), w, h);
            assert!(
                m.luma_psnr > 34.0,
                "frame {fi} PSNR-Y unexpectedly low: {:.2}",
                m.luma_psnr
            );
            if fi == 7 {
                // Identical frame must compress to tiny all-skip inter frame!
                assert!(
                    res.bytes.len() < 128,
                    "static frame too large: {} bytes",
                    res.bytes.len()
                );
            }
        }
    }

    #[test]
    fn metal_encoder_non_mod8_and_determinism() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        for &(w, h) in &[(130usize, 74usize), (67, 53)] {
            let cfg = EncoderConfig {
                q: 20,
                ..Default::default()
            };
            let mut enc1 = MetalEncoderSession::new(cfg.clone()).unwrap();
            let mut enc2 = MetalEncoderSession::new(cfg.clone()).unwrap();
            let mut cpu_dec = DecoderSession::new(true);
            let mut gpu_dec = MetalDecoderSession::new(true).unwrap();

            for fi in 0..4 {
                let bgra = make_synthetic_desktop_bgra(w, h, fi);
                let r1 = enc1.encode_bgra(&bgra, w, h, fi == 0).unwrap();
                let r2 = enc2.encode_bgra(&bgra, w, h, fi == 0).unwrap();
                assert_eq!(
                    r1.bytes, r2.bytes,
                    "non-deterministic Metal encoder bytes at {w}x{h} f={fi}"
                );
                let c = cpu_dec.decode_frame(&r1.bytes).unwrap();
                let g = gpu_dec.decode_frame(&r1.bytes).unwrap();
                assert_eq!(enc1.recon_ycc(), c, "enc!=cpu at {w}x{h} f={fi}");
                assert_eq!(enc1.recon_ycc(), g, "enc!=gpu at {w}x{h} f={fi}");
            }
        }
    }

    #[test]
    fn metal_encoder_all_ablation_flags_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let w = 160usize;
        let h = 112usize;
        let frames: Vec<Vec<u8>> = (0..4)
            .map(|fi| make_synthetic_desktop_bgra(w, h, fi))
            .collect();

        type ConfigMut = fn(&mut EncoderConfig);
        let cases: &[(&str, ConfigMut)] = &[
            ("no_ibc", |c| c.enable_ibc = false),
            ("no_cache", |c| c.enable_patch_cache = false),
            ("no_palette", |c| c.enable_palette = false),
            ("no_checker", |c| c.enable_checkerboard = false),
            ("no_tx_skip", |c| c.enable_tx_skip = false),
            ("no_adaptive_chroma", |c| c.enable_adaptive_chroma = false),
            ("no_qpel", |c| c.enable_qpel = false),
            ("no_golden", |c| c.enable_golden = false),
            ("no_key_boost", |c| c.enable_key_boost = false),
        ];

        for &(name, tweak) in cases {
            let mut cfg = EncoderConfig {
                q: 24,
                ..Default::default()
            };
            tweak(&mut cfg);
            let mut enc = MetalEncoderSession::new(cfg.clone()).unwrap();
            let mut cpu_dec = DecoderSession::new(cfg.enable_patch_cache);
            let mut gpu_dec = MetalDecoderSession::new(cfg.enable_patch_cache).unwrap();
            for (fi, bgra) in frames.iter().enumerate() {
                let r = enc.encode_bgra(bgra, w, h, fi == 0).unwrap();
                let c = cpu_dec.decode_frame(&r.bytes).unwrap();
                let g = gpu_dec.decode_frame(&r.bytes).unwrap();
                assert_eq!(enc.recon_ycc(), c, "{name} enc!=cpu f={fi}");
                assert_eq!(enc.recon_ycc(), g, "{name} enc!=gpu f={fi}");
            }
        }
    }
}
