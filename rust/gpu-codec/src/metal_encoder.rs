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

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::codec::{
    ALPHABET_SIZES, CTX_B8_MODE, CTX_CACHE_HI, CTX_CACHE_LO, CTX_CBP_C, CTX_CBP_Y,
    CTX_CG_CODED_BASE, CTX_CHROMA_MODE, CTX_COARSE_ACTIVE, CTX_COEFF_SIGN, CTX_COEFF_TAIL,
    CTX_EOB_BIT, CTX_GLOBAL_MV_IDX, CTX_HAS_RESID, CTX_IBC_PAL_IDX, CTX_INTRA_EVEN, CTX_INTRA_ODD,
    CTX_LAST_CG_8, CTX_LAST_CG_16, CTX_LAST_CG_32, CTX_LVL_BASE, CTX_MB16_MODE, CTX_MV_BIT,
    CTX_MV_CLASS, CTX_MV_HAS_DELTA, CTX_MV_SIGN, CTX_PAL_COUNT, CTX_PAL_LIT, CTX_PAL_MATCH_L,
    CTX_PAL_MATCH_U, CTX_SB32_MODE, CTX_SB64_MODE, CTX_SIG_BASE, CTX_SOLID_VAL, CTX_SPLIT_4X4,
    CTX_SUB_EOB, CTX_TX_INTER, CTX_TX_INTRA, ChromaMode, EncoderConfig, FrameModeBreakdown,
    GOLDEN_REF, IBC_CUSTOM_IDX, MAGIC, MAX_IBC_PALETTE, NUM_CTX, NUM_REFS, default_rans_model,
};
use crate::color::YCoCgFrame;
use crate::filter::FilterMode;
use crate::metal::{
    AutoreleasePool, MTLSize, MetalBuffer, MetalComputeEncoder, MetalContext, MetalLibrary,
    MetalPipeline, assemble_msl,
};
use crate::rans::{ActiveSym, FastRansEncoder, RansPayloadScratch};
use crate::screen::{MAX_GLOBAL_MVS, PATCH_CACHE_SIZE, PatchCache};
use crate::transform::TX_SCALE;

const fn build_ctx_flat_off() -> ([u16; NUM_CTX], usize) {
    let mut off = [0u16; NUM_CTX];
    let mut acc = 0usize;
    let mut i = 0;
    while i < NUM_CTX {
        off[i] = acc as u16;
        acc += ALPHABET_SIZES[i];
        i += 1;
    }
    (off, acc)
}

const CTX_FLAT_META: ([u16; NUM_CTX], usize) = build_ctx_flat_off();
const CTX_FLAT_OFF: [u16; NUM_CTX] = CTX_FLAT_META.0;
const TOTAL_FLAT_SYMS: usize = CTX_FLAT_META.1;

const DPB_POOL_FRAMES: usize = NUM_REFS + 1; // 7 slots -> always >= 1 free buffer

const REF_HT_SIZE: usize = 1 << 20;
const GMV_VOTE_SIZE: usize = 4096;
const IBC_HT_SIZE: usize = 1 << 21;
const KEY_IBC_EXACT_HT_SIZE: usize = 1 << 22;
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
const SB32_UNDECIDED: u8 = 255;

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
const EF_FROM_BGRA: u32 = 1 << 8;
const EF_SKIP_UNCHANGED_BGR: u32 = 1 << 9;
const EF_SPARSE_IN_PLACE: u32 = 1 << 10;
const EF_PRESCREEN_ACTIVE_ONLY: u32 = 1 << 11;
const EF_REFINE_PASS: u32 = 1 << 12;
const EF_SUB420_ONLY: u32 = 1 << 13;
const EF_CHROMA_LF_ONLY: u32 = 1 << 14;
const EF_COMPACT_SYNC: u32 = 1 << 15;
const EF_HIGH_CHURN_FAST: u32 = 1 << 16;
const EF_EFFORT_FAST: u32 = 1 << 17;
const EF_EFFORT_FASTEST: u32 = 1 << 18;
const EF_LOSSLESS: u32 = 1 << 19;
const EF_REFINE_SLICE: u32 = 1 << 20;
/// `GpuSb32Dec::flags` of a block a refine slice woke (the frame's other blocks really changed).
const SB32_FLAG_REFINING: u8 = 3;

/// Dynamic rate-control flags matching `GGSC_RATE_FLAG_*` in `glassact_gsc.h`.
pub const RATE_FLAG_DISABLE_KEY_BOOST: u32 = 1 << 0;
pub const RATE_FLAG_CLAMP_CHROMA_420: u32 = 1 << 1;
pub const RATE_FLAG_CLAMP_CHROMA_LF: u32 = 1 << 2;
pub const RATE_FLAG_COMPACT_SYNC: u32 = 1 << 3;
pub const RATE_FLAG_HIGH_CHURN_FAST: u32 = 1 << 4;
pub const RATE_FLAG_EFFORT_FAST: u32 = 1 << 5;
pub const RATE_FLAG_EFFORT_FASTEST: u32 = 1 << 6;

// Threadgroup width for `k_enc_mb16_pass2b` / `k_enc_pass3a_mb16` (must match `MB16_TG` in `gsc4_encode.metal`)
const MB16_TG: usize = 32;

// Counter indices
const CNT_SB_CHANGED: usize = 0;
const CNT_HAS_COARSE: usize = 4;
const CNT_WL_B8_IBC: usize = 10;
const CNT_WL_B8_IBC_ELIG: usize = 11;
const CNT_COEFF_CURSOR: usize = 12;
const CNT_PAL_CURSOR: usize = 13;
const CNT_SB_GOLDEN: usize = 15;
const CNT_EXACT_REF_BASE: usize = 16;
const CNT_SB_NON_EXACT: usize = 22;
const NUM_COUNTERS: usize = 24;

// Persistent std-only worker pool for parallel CPU SB64 token emission (avoids per-frame pthread spawn/join).
const MAX_STRIP_THREADS: usize = 10;

#[derive(Clone, Copy)]
struct StripJob {
    run: fn(*const (), usize),
    ctx: *const (),
    n_workers: usize,
    total_tasks: usize,
}
unsafe impl Send for StripJob {}

struct WorkerPoolState {
    generation: u64,
    pending: usize,
    shutdown: bool,
    job: Option<StripJob>,
}

struct StripWorkerPool {
    shared: Arc<(Mutex<WorkerPoolState>, Condvar, Condvar, AtomicUsize)>,
    handles: Vec<std::thread::JoinHandle<()>>,
    max_threads: usize,
}

impl StripWorkerPool {
    fn new() -> Self {
        let max_threads = crate::codec::performance_parallelism().clamp(1, MAX_STRIP_THREADS);
        Self {
            shared: Arc::new((
                Mutex::new(WorkerPoolState {
                    generation: 0,
                    pending: 0,
                    shutdown: false,
                    job: None,
                }),
                Condvar::new(),
                Condvar::new(),
                AtomicUsize::new(0),
            )),
            handles: Vec::new(),
            max_threads,
        }
    }

    #[inline]
    fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn ensure_started(&mut self) {
        if !self.handles.is_empty() || self.max_threads <= 1 {
            return;
        }
        for worker_id in 1..self.max_threads {
            let shared = Arc::clone(&self.shared);
            let h = std::thread::spawn(move || {
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                {
                    unsafe extern "C" {
                        fn pthread_set_qos_class_self_np(
                            qos_class: u32,
                            relative_priority: core::ffi::c_int,
                        ) -> core::ffi::c_int;
                    }
                    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                    let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
                }
                struct PendingGuard<'a> {
                    shared: &'a (Mutex<WorkerPoolState>, Condvar, Condvar, AtomicUsize),
                }
                impl Drop for PendingGuard<'_> {
                    fn drop(&mut self) {
                        let (lock, _, cv_done, _) = self.shared;
                        let mut st = lock.lock().unwrap();
                        st.pending -= 1;
                        if st.pending == 0 {
                            cv_done.notify_one();
                        }
                    }
                }
                let mut seen_gen = 0u64;
                loop {
                    let task = {
                        let (lock, cv_work, _, _) = &*shared;
                        let mut st = lock.lock().unwrap();
                        while !st.shutdown && st.generation == seen_gen {
                            st = cv_work.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        match st.job {
                            Some(j) if worker_id <= j.n_workers => {
                                Some((j.run, j.ctx, j.total_tasks))
                            }
                            _ => None,
                        }
                    };
                    if let Some((run, ctx, total_tasks)) = task {
                        let _guard = PendingGuard { shared: &shared };
                        let (_, _, _, next_task) = &*shared;
                        loop {
                            let tid = next_task.fetch_add(1, Ordering::Relaxed);
                            if tid >= total_tasks {
                                break;
                            }
                            run(ctx, tid);
                        }
                    }
                }
            });
            self.handles.push(h);
        }
    }

    /// Execute `run(ctx, tid)` for `tid in 0..n_tasks` across up to `max_threads` P-cores via
    /// lock-free work-stealing, blocking until all tasks finish before returning.
    fn dispatch(&mut self, n_tasks: usize, ctx: *const (), run: fn(*const (), usize)) {
        let total_tasks = n_tasks.clamp(1, MAX_STRIP_THREADS);
        let active_threads = total_tasks.min(self.max_threads);
        if active_threads <= 1 {
            for tid in 0..total_tasks {
                run(ctx, tid);
            }
            return;
        }
        self.ensure_started();
        let n_workers = active_threads - 1;
        {
            let (lock, cv_work, _, next_task) = &*self.shared;
            let mut st = lock.lock().unwrap();
            next_task.store(0, Ordering::Relaxed);
            st.generation = st.generation.wrapping_add(1);
            st.pending = n_workers;
            st.job = Some(StripJob {
                run,
                ctx,
                n_workers,
                total_tasks,
            });
            cv_work.notify_all();
        }
        {
            let (_, _, _, next_task) = &*self.shared;
            loop {
                let tid = next_task.fetch_add(1, Ordering::Relaxed);
                if tid >= total_tasks {
                    break;
                }
                run(ctx, tid);
            }
        }
        {
            let (lock, _, cv_done, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            while st.pending > 0 {
                st = cv_done.wait(st).unwrap();
            }
            st.job = None;
        }
    }
}

impl Drop for StripWorkerPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let (lock, cv_work, _, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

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
const IND_CLEAR_COARSE: usize = 18 * 16;
const IND_BUILD_REF_HASH: usize = 19 * 16;
const IND_CLEAR_REF_HASH: usize = 20 * 16;
const IND_INTER_IBC_CLEAR: usize = 21 * 16;
const IND_INTER_IBC_ELIG: usize = 22 * 16;
const NUM_INDIRECT_SLOTS: usize = 23;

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
    src_row_bytes: u32,
    refine_sse_thresh: f32,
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
    assert!(size_of::<EncodeUniforms>() == 328);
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

/// Zero-allocation per-frame metadata returned by `MetalEncoderSession::encode_bgra_strided_borrow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalEncodeFastInfo {
    pub is_key: bool,
    pub q_used: u8,
    pub sb_changed: u32,
    pub sb_total: u32,
    pub sb_non_exact: u32,
    /// The armed refine ran in this frame (a whole one doesn't when much of the screen changed).
    pub refine_ran: bool,
    /// A budgeted refine sweep (`set_refine_wake_budget`) has blocks left to look at.
    pub refine_sweep_open: bool,
    pub timing: MetalEncodeTiming,
}

struct SharedEncoderPipelines {
    proto_ctx: MetalContext,
    lib: MetalLibrary,
    compile_s: f64,
    // 26 core BGRA pipelines compiled synchronously before `ENCODER_PIPELINES_READY` is published.
    pso_ingest_bgra: MetalPipeline,
    pso_clear_ref_hash: MetalPipeline,
    pso_build_ref_hash: MetalPipeline,
    pso_prep_gmv: MetalPipeline,
    pso_gmv_vote_int: MetalPipeline,
    pso_gmv_vote_qpel: MetalPipeline,
    pso_sparse_prep: MetalPipeline,
    pso_sparse_commit: MetalPipeline,
    pso_sb32_prescreen: MetalPipeline,
    pso_sb32_inter: MetalPipeline,
    pso_prep_coarse: MetalPipeline,
    pso_clear_coarse: MetalPipeline,
    pso_mark_coarse: MetalPipeline,
    pso_encode_coarse: MetalPipeline,
    pso_sb32_intra: MetalPipeline,
    pso_expand_mb16: MetalPipeline,
    pso_mb16_pass2b: MetalPipeline,
    pso_b8_pass2b: MetalPipeline,
    pso_route_def: MetalPipeline,
    pso_p3a_mb16: MetalPipeline,
    pso_p3a_even8: MetalPipeline,
    pso_p3a_mark_ready: MetalPipeline,
    pso_p3b_odd8: MetalPipeline,
    pso_build_allow_filter: MetalPipeline,
    pso_deblock_v: MetalPipeline,
    pso_deblock_h: MetalPipeline,
    // 16 optional pipelines (Tier-0 Key/Inter IBC, dering, post-motion settle & scoring, YCoCg API)
    // prewarmed immediately in the background and resolved lock-free via `OnceLock` (`INV-7`).
    opt_ingest_ycc: OnceLock<Result<MetalPipeline, String>>,
    opt_key_ibc_hash: OnceLock<Result<MetalPipeline, String>>,
    opt_key_ibc_query: OnceLock<Result<MetalPipeline, String>>,
    opt_key_ibc_drop: OnceLock<Result<MetalPipeline, String>>,
    opt_p4_key_ibc: OnceLock<Result<MetalPipeline, String>>,
    opt_inter_ibc_elig: OnceLock<Result<MetalPipeline, String>>,
    opt_prep_inter_ibc: OnceLock<Result<MetalPipeline, String>>,
    opt_clear_inter_ibc: OnceLock<Result<MetalPipeline, String>>,
    opt_inter_ibc_hash: OnceLock<Result<MetalPipeline, String>>,
    opt_inter_ibc_query: OnceLock<Result<MetalPipeline, String>>,
    opt_inter_ibc_drop: OnceLock<Result<MetalPipeline, String>>,
    opt_inter_ibc_commit: OnceLock<Result<MetalPipeline, String>>,
    opt_wake_refine: OnceLock<Result<MetalPipeline, String>>,
    opt_copy_dering_src: OnceLock<Result<MetalPipeline, String>>,
    opt_dering: OnceLock<Result<MetalPipeline, String>>,
    opt_score_tiles_64: OnceLock<Result<MetalPipeline, String>>,
}

static ENCODER_PIPELINES_READY: AtomicBool = AtomicBool::new(false);
static ENCODER_PIPELINES_CACHE: OnceLock<Result<Arc<SharedEncoderPipelines>, String>> =
    OnceLock::new();

impl SharedEncoderPipelines {
    #[inline]
    fn get_optional<'a>(
        &'a self,
        slot: &'a OnceLock<Result<MetalPipeline, String>>,
        name: &'static str,
    ) -> Result<&'a MetalPipeline, String> {
        slot.get_or_init(|| self.proto_ctx.make_pipeline(&self.lib, name))
            .as_ref()
            .map_err(Clone::clone)
    }

    #[inline]
    fn pso_ingest_ycc(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_ingest_ycc, "k_enc_ingest_ycc_and_diff")
    }
    #[inline]
    fn pso_key_ibc_hash(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_key_ibc_hash, "k_enc_key_ibc_hash")
    }
    #[inline]
    fn pso_key_ibc_query(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_key_ibc_query, "k_enc_key_ibc_query_pin")
    }
    #[inline]
    fn pso_key_ibc_drop(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_key_ibc_drop, "k_enc_key_ibc_drop")
    }
    #[inline]
    fn pso_p4_key_ibc(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_p4_key_ibc, "k_enc_key_ibc_commit")
    }
    #[inline]
    fn pso_inter_ibc_elig(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_inter_ibc_elig, "k_enc_inter_ibc_elig")
    }
    #[inline]
    fn pso_prep_inter_ibc(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_prep_inter_ibc, "k_enc_prep_inter_ibc")
    }
    #[inline]
    fn pso_clear_inter_ibc(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_clear_inter_ibc, "k_enc_clear_inter_ibc")
    }
    #[inline]
    fn pso_inter_ibc_hash(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_inter_ibc_hash, "k_enc_inter_ibc_hash")
    }
    #[inline]
    fn pso_inter_ibc_query(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_inter_ibc_query, "k_enc_inter_ibc_query_pin")
    }
    #[inline]
    fn pso_inter_ibc_drop(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_inter_ibc_drop, "k_enc_inter_ibc_drop")
    }
    #[inline]
    fn pso_inter_ibc_commit(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_inter_ibc_commit, "k_enc_inter_ibc_commit")
    }
    #[inline]
    fn pso_wake_refine(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_wake_refine, "k_enc_wake_refine_sbs")
    }
    #[inline]
    fn pso_copy_dering_src(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_copy_dering_src, "k_enc_copy_dering_src")
    }
    #[inline]
    fn pso_dering(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_dering, "k_enc_dering")
    }
    #[inline]
    fn pso_score_tiles_64(&self) -> Result<&MetalPipeline, String> {
        self.get_optional(&self.opt_score_tiles_64, "k_enc_score_tiles_64")
    }

    fn prewarm_optional(&self) {
        type WarmFn = fn(&SharedEncoderPipelines) -> Result<&MetalPipeline, String>;
        const JOBS: [WarmFn; 16] = [
            SharedEncoderPipelines::pso_inter_ibc_commit,
            SharedEncoderPipelines::pso_p4_key_ibc,
            SharedEncoderPipelines::pso_ingest_ycc,
            SharedEncoderPipelines::pso_key_ibc_hash,
            SharedEncoderPipelines::pso_key_ibc_query,
            SharedEncoderPipelines::pso_inter_ibc_query,
            SharedEncoderPipelines::pso_inter_ibc_hash,
            SharedEncoderPipelines::pso_inter_ibc_elig,
            SharedEncoderPipelines::pso_wake_refine,
            SharedEncoderPipelines::pso_dering,
            SharedEncoderPipelines::pso_copy_dering_src,
            SharedEncoderPipelines::pso_score_tiles_64,
            SharedEncoderPipelines::pso_prep_inter_ibc,
            SharedEncoderPipelines::pso_key_ibc_drop,
            SharedEncoderPipelines::pso_inter_ibc_drop,
            SharedEncoderPipelines::pso_clear_inter_ibc,
        ];
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| (n.get() / 2).max(2))
            .min(4);
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= JOBS.len() {
                            break;
                        }
                        let _ = JOBS[idx](self);
                    }
                });
            }
            loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= JOBS.len() {
                    break;
                }
                let _ = JOBS[idx](self);
            }
        });
    }

    fn compile() -> Result<Arc<Self>, String> {
        let t0 = Instant::now();
        let ctx = MetalContext::new()?;
        let source = assemble_msl(include_str!("../shaders/gsc4_encode.metal"));
        let lib = ctx.compile_library(&source)?;

        // Ordered longest-processing-time first across the 26 core BGRA pipelines so dynamic
        // `std::thread::scope` work-stealing never leaves a multi-second kernel straggling at the
        // tail of cold first-boot compilation.
        let [
            pso_mb16_pass2b,
            pso_b8_pass2b,
            pso_p3b_odd8,
            pso_sb32_inter,
            pso_sb32_intra,
            pso_p3a_mb16,
            pso_p3a_even8,
            pso_ingest_bgra,
            pso_sb32_prescreen,
            pso_gmv_vote_qpel,
            pso_encode_coarse,
            pso_p3a_mark_ready,
            pso_gmv_vote_int,
            pso_build_ref_hash,
            pso_sparse_prep,
            pso_route_def,
            pso_prep_gmv,
            pso_expand_mb16,
            pso_prep_coarse,
            pso_mark_coarse,
            pso_sparse_commit,
            pso_clear_coarse,
            pso_clear_ref_hash,
            pso_deblock_v,
            pso_deblock_h,
            pso_build_allow_filter,
        ] = ctx.make_pipelines(
            &lib,
            [
                "k_enc_mb16_pass2b",
                "k_enc_b8_pass2b",
                "k_enc_pass3b_odd8",
                "k_enc_sb32_inter",
                "k_enc_sb32_intra",
                "k_enc_pass3a_mb16",
                "k_enc_pass3a_even8",
                "k_enc_ingest_bgra_and_diff",
                "k_enc_sb32_prescreen_and_init",
                "k_enc_global_mv_vote_qpel",
                "k_enc_encode_coarse",
                "k_enc_pass3a_mark_ready",
                "k_enc_global_mv_vote_int",
                "k_enc_build_ref_hash",
                "k_enc_sparse_prep_recon",
                "k_enc_route_deferred",
                "k_enc_prep_gmv_indirect",
                "k_enc_expand_sb32_to_mb16",
                "k_enc_prep_coarse_and_intra32",
                "k_enc_mark_coarse_tiles",
                "k_enc_sparse_commit",
                "k_enc_clear_coarse",
                "k_enc_clear_ref_hash",
                "k_enc_deblock_v",
                "k_enc_deblock_h",
                "k_enc_build_allow_filter",
            ],
        )?;

        let arc = Arc::new(Self {
            proto_ctx: ctx,
            lib,
            compile_s: t0.elapsed().as_secs_f64(),
            pso_ingest_bgra,
            pso_clear_ref_hash,
            pso_build_ref_hash,
            pso_prep_gmv,
            pso_gmv_vote_int,
            pso_gmv_vote_qpel,
            pso_sparse_prep,
            pso_sparse_commit,
            pso_sb32_prescreen,
            pso_sb32_inter,
            pso_prep_coarse,
            pso_clear_coarse,
            pso_mark_coarse,
            pso_encode_coarse,
            pso_sb32_intra,
            pso_expand_mb16,
            pso_mb16_pass2b,
            pso_b8_pass2b,
            pso_route_def,
            pso_p3a_mb16,
            pso_p3a_even8,
            pso_p3a_mark_ready,
            pso_p3b_odd8,
            pso_build_allow_filter,
            pso_deblock_v,
            pso_deblock_h,
            opt_ingest_ycc: OnceLock::new(),
            opt_key_ibc_hash: OnceLock::new(),
            opt_key_ibc_query: OnceLock::new(),
            opt_key_ibc_drop: OnceLock::new(),
            opt_p4_key_ibc: OnceLock::new(),
            opt_inter_ibc_elig: OnceLock::new(),
            opt_prep_inter_ibc: OnceLock::new(),
            opt_clear_inter_ibc: OnceLock::new(),
            opt_inter_ibc_hash: OnceLock::new(),
            opt_inter_ibc_query: OnceLock::new(),
            opt_inter_ibc_drop: OnceLock::new(),
            opt_inter_ibc_commit: OnceLock::new(),
            opt_wake_refine: OnceLock::new(),
            opt_copy_dering_src: OnceLock::new(),
            opt_dering: OnceLock::new(),
            opt_score_tiles_64: OnceLock::new(),
        });
        ENCODER_PIPELINES_READY.store(true, Ordering::Release);
        let bg = Arc::clone(&arc);
        let _ = std::thread::Builder::new()
            .name("gsc4-pso-prewarm".to_string())
            .spawn(move || bg.prewarm_optional());
        Ok(arc)
    }
}

fn shared_encoder_pipelines() -> Result<Arc<SharedEncoderPipelines>, String> {
    match ENCODER_PIPELINES_CACHE.get_or_init(SharedEncoderPipelines::compile) {
        Ok(arc) => Ok(Arc::clone(arc)),
        Err(e) => Err(e.clone()),
    }
}

/// Pre-compile and cache all 41 Metal `GSC4` encoder compute pipelines process-wide,
/// returning `(device_name, compile_seconds)`.
pub fn warmup_encoder_pipelines() -> Result<(String, f64), String> {
    let psos = shared_encoder_pipelines()?;
    Ok((psos.proto_ctx.device_name().to_string(), psos.compile_s))
}

/// Non-blocking check for whether the 41 `GSC4` encoder compute pipelines have finished compiling.
#[inline]
pub fn encoder_pipelines_ready() -> bool {
    ENCODER_PIPELINES_READY.load(Ordering::Acquire)
}

/// Returns the cached Metal compiler / pipeline diagnostic if `warmup_encoder_pipelines` failed.
#[inline]
pub fn encoder_pipelines_error() -> Option<&'static str> {
    match ENCODER_PIPELINES_CACHE.get() {
        Some(Err(e)) => Some(e.as_str()),
        _ => None,
    }
}

/// Number of double-buffered token/header slots for overlapping GPU+tokenization with CPU rANS.
pub const NUM_RANS_SLOTS: usize = 2;

/// Self-contained prepared token + probability-table slot (`INV-7`: grow-only reusable buffers)
/// allowing Frame `N`'s CPU rANS payload pass to run concurrently with Frame `N + 1`'s GPU encode.
pub struct MetalRansSlot {
    out_bytes: Vec<u8>,
    flat_syms: Vec<u16>,
    row_syms: Vec<Vec<u16>>,
    coarse_row_syms: Vec<Vec<u16>>,
    tree_rows_used: usize,
    coarse_rows_used: usize,
    static_done: bool,
    sym_mask: usize,
    active_syms: [ActiveSym; 512],
}

impl Default for MetalRansSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalRansSlot {
    pub fn new() -> Self {
        Self {
            out_bytes: Vec::with_capacity(65_536),
            flat_syms: Vec::with_capacity(262_144),
            row_syms: Vec::with_capacity(64),
            coarse_row_syms: Vec::with_capacity(64),
            tree_rows_used: 0,
            coarse_rows_used: 0,
            static_done: false,
            sym_mask: 511,
            active_syms: [ActiveSym::default(); 512],
        }
    }

    pub fn ensure_capacity(&mut self, width: usize, height: usize) {
        if width == 0 || height == 0 {
            return;
        }
        let bw = width.div_ceil(8);
        let bh = height.div_ceil(8);
        let sb_cols = bw.div_ceil(4);
        let sb_rows = bh.div_ceil(4);
        let sb64_cols = sb_cols.div_ceil(2);
        let sb64_rows = sb_rows.div_ceil(2);
        let c_cols = bw.div_ceil(8);
        let c_rows = bh.div_ceil(8);
        let out_cap = (width * height).max(65_536);
        if self.out_bytes.capacity() < out_cap {
            self.out_bytes.reserve(out_cap - self.out_bytes.len());
        }
        let row_sym_cap = (sb64_cols * 256).max(1024);
        if self.row_syms.len() < sb64_rows {
            self.row_syms
                .resize_with(sb64_rows, || Vec::with_capacity(row_sym_cap));
        }
        let crow_sym_cap = (c_cols * 96).max(256);
        if self.coarse_row_syms.len() < c_rows {
            self.coarse_row_syms
                .resize_with(c_rows, || Vec::with_capacity(crow_sym_cap));
        }
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.out_bytes
    }

    fn finish_with(
        &mut self,
        scratch: &mut RansPayloadScratch,
        mut dispatch: impl FnMut(usize, *const (), fn(*const (), usize)),
    ) {
        if self.static_done {
            return;
        }
        let active_512 = &self.active_syms;
        let sym_mask = self.sym_mask;
        if self.tree_rows_used == 0 && self.coarse_rows_used == 0 {
            scratch.encode_strips_parallel_with_active(
                active_512,
                sym_mask,
                &[&self.flat_syms],
                &mut self.out_bytes,
                dispatch,
            );
        } else {
            let mut stack_strips: [&[u16]; 516] = [&[]; 516];
            let mut heap_strips: Vec<&[u16]> = Vec::new();
            let n_strips = usize::from(!self.flat_syms.is_empty())
                + self.coarse_rows_used
                + self.tree_rows_used;
            let strips_out: &mut [&[u16]] = if n_strips <= 516 {
                &mut stack_strips[..n_strips]
            } else {
                heap_strips.resize(n_strips, &[]);
                &mut heap_strips
            };
            let mut sp = 0usize;
            if !self.flat_syms.is_empty() {
                strips_out[sp] = &self.flat_syms;
                sp += 1;
            }
            for s in &self.coarse_row_syms[..self.coarse_rows_used] {
                strips_out[sp] = s;
                sp += 1;
            }
            for s in &self.row_syms[..self.tree_rows_used] {
                strips_out[sp] = s;
                sp += 1;
            }
            debug_assert_eq!(sp, n_strips);
            scratch.encode_strips_parallel_with_active(
                active_512,
                sym_mask,
                strips_out,
                &mut self.out_bytes,
                &mut dispatch,
            );
        }
        self.static_done = true;
    }
}

/// Dedicated serial-queue rANS payload worker backend (`INV-7`: zero steady-state allocs) so
/// `finish_slot` runs concurrently with `MetalEncoderSession`'s GPU & strip-tokenization pool.
pub struct MetalRansBackend {
    scratch: RansPayloadScratch,
    pool: StripWorkerPool,
}

impl Default for MetalRansBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalRansBackend {
    pub fn new() -> Self {
        Self {
            scratch: RansPayloadScratch::new(),
            pool: StripWorkerPool::new(),
        }
    }

    pub fn finish_slot(&mut self, slot: &mut MetalRansSlot) -> f64 {
        let t0 = Instant::now();
        let pool = &mut self.pool;
        slot.finish_with(&mut self.scratch, |n, ctx, f| pool.dispatch(n, ctx, f));
        t0.elapsed().as_secs_f64()
    }
}

/// Stateful Metal GPU `GSC4` encoder session.
pub struct MetalEncoderSession {
    pub config: EncoderConfig,
    ctx: MetalContext,
    psos: Arc<SharedEncoderPipelines>,

    // Session state
    rans_enc: FastRansEncoder,
    cost_lut: CostLut,
    cost_lut_gpu_valid: bool,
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
    last_sb_changed_count: usize,
    arm_refine_pass: bool,
    lossless_max_wake_sbs: u32,
    lossless_wake_cursor: usize,
    refine_max_wake_sbs: u32,
    refine_wake_cursor: usize,
    refine_sweep_open: bool,
    last_sb_non_exact: u32,
    /// Blocks the last frame's GPU passes left without a valid decision (none, unless the GPU faulted).
    bad_blocks: usize,
    /// Tests: what the next frame's first superblock holds instead of its decision, as a faulting
    /// GPU leaves it.
    #[cfg(test)]
    next_stale_decision: Option<GpuSb32Dec>,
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
    allow_filter_buf: MetalBuffer,
    sb32_dec: MetalBuffer,
    mb16_dec: MetalBuffer,
    b8_dec: MetalBuffer,
    wl_sb32_changed: MetalBuffer,
    wl_sb32_golden: MetalBuffer,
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
    cost_lut_buf: MetalBuffer,
    tile_scores_buf: MetalBuffer,

    // Reusable CPU scratch (`INV-7`: zero per-frame heap allocations)
    sync_slot: MetalRansSlot,
    sync_rans_scratch: RansPayloadScratch,
    flat_counts: [u64; TOTAL_FLAT_SYMS],
    row_inserts: Vec<Vec<(usize, usize)>>,
    cache_inserts: Vec<(usize, usize)>,
    coarse_keep_bits: Vec<u64>,
    gmv_per_ref: [Vec<((i16, i16), u32)>; NUM_REFS],
    gmv_ranked: Vec<((u8, i16, i16), u32)>,
    ibc_mvs_scratch: Vec<(i16, i16)>,
    ibc_ranked_scratch: Vec<((i16, i16), u32)>,
    strip_pool: StripWorkerPool,
}

impl MetalEncoderSession {
    pub fn new(config: EncoderConfig) -> Result<Self, String> {
        let psos = shared_encoder_pipelines()?;
        let ctx = psos.proto_ctx.clone_with_new_queue()?;

        let def = default_rans_model();
        let rans_enc = FastRansEncoder::new(&ALPHABET_SIZES, &def);

        // Fixed-size persistent hash/control buffers (`ref_hash_tables` uses 32-bit `atomic_uint`
        // entries across 7 DPB slots = 28 MiB for Apple7+ M1 compatibility).
        let ref_hash_tables = ctx.alloc_buffer(DPB_POOL_FRAMES * REF_HT_SIZE * size_of::<u32>())?;
        let gmv_vote_keys = ctx.alloc_buffer(GMV_VOTE_SIZE * size_of::<u32>())?;
        let gmv_vote_counts = ctx.alloc_buffer(GMV_VOTE_SIZE * size_of::<u32>())?;
        let gmv_qpel_out = ctx.alloc_buffer(80 * size_of::<GpuQpelVote>())?;
        let ibc_exact_ht = ctx.alloc_buffer(KEY_IBC_EXACT_HT_SIZE * size_of::<u32>())?;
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
            allow_filter_buf: ctx.alloc_buffer(4096)?,
            sb32_dec: ctx.alloc_buffer(4096)?,
            mb16_dec: ctx.alloc_buffer(4096)?,
            b8_dec: ctx.alloc_buffer(4096)?,
            wl_sb32_changed: ctx.alloc_buffer(4096)?,
            wl_sb32_golden: ctx.alloc_buffer(4096)?,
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
            cost_lut_buf: ctx.alloc_buffer(size_of::<CostLut>().next_multiple_of(4096))?,
            tile_scores_buf: ctx.alloc_buffer(4096)?,
            ctx,
            psos,
            rans_enc,
            cost_lut: CostLut::default(),
            cost_lut_gpu_valid: false,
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
            last_sb_changed_count: 0,
            arm_refine_pass: false,
            lossless_max_wake_sbs: 0,
            lossless_wake_cursor: 0,
            refine_max_wake_sbs: 0,
            refine_wake_cursor: 0,
            refine_sweep_open: false,
            last_sb_non_exact: 0,
            bad_blocks: 0,
            #[cfg(test)]
            next_stale_decision: None,
            frame_index: 0,
            sync_slot: MetalRansSlot::new(),
            sync_rans_scratch: RansPayloadScratch::new(),
            flat_counts: [0u64; TOTAL_FLAT_SYMS],
            row_inserts: Vec::with_capacity(64),
            cache_inserts: Vec::with_capacity(16_384),
            coarse_keep_bits: Vec::new(),
            gmv_per_ref: std::array::from_fn(|_| Vec::with_capacity(128)),
            gmv_ranked: Vec::with_capacity(32),
            ibc_mvs_scratch: Vec::with_capacity(8_192),
            ibc_ranked_scratch: Vec::with_capacity(1_024),
            strip_pool: StripWorkerPool::new(),
        })
    }

    /// Create an encoder session and pre-allocate all GPU DPB, CPU scratch, and worker threads
    /// for `(width, height)` up front (`INV-7`).
    pub fn new_sized(config: EncoderConfig, width: usize, height: usize) -> Result<Self, String> {
        let mut sess = Self::new(config)?;
        if width > 0 && height > 0 {
            sess.ensure_frame_buffers(width, height)?;
        }
        sess.strip_pool.ensure_started();
        Ok(sess)
    }

    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.ctx.recommended_max_working_set_size()
    }

    /// Resets all per-stream encoder state (DPB reference slots, glyph cache, rANS priors,
    /// rate/refine flags, and frame counter) in place without reallocating GPU `MTLBuffer`s,
    /// CPU scratch `Vec`s, or `StripWorkerPool` threads (`INV-7`, `< 10 µs`).
    pub fn reset(&mut self, initial_q: u8, enable_patch_cache: bool) {
        self.config = EncoderConfig {
            q: initial_q.clamp(1, 63),
            enable_patch_cache,
            ..Default::default()
        };
        self.cache.reset();
        self.cache_exact_ht
            .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
        self.cache_coarse_ht
            .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
        self.rans_enc.reset();
        self.cost_lut_gpu_valid = false;
        self.slot_buf_idx = [None; NUM_REFS];
        self.ref_ids = [0; NUM_REFS];
        self.ref_last_used = [0; NUM_REFS];
        self.ref_hash_dirty = [true; DPB_POOL_FRAMES];
        self.last_stream_slot = 1;
        self.last_recon_buf_idx = 0;
        self.last_sb_changed_count = 0;
        self.arm_refine_pass = false;
        self.lossless_max_wake_sbs = 0;
        self.lossless_wake_cursor = 0;
        self.refine_wake_cursor = 0;
        self.refine_sweep_open = false;
        self.last_sb_non_exact = 0;
        self.frame_index = 0;
    }

    /// Dynamically adjust quantizer index (`1..=63`) between frames for rate control.
    #[inline]
    pub fn set_q(&mut self, q: u8) {
        self.config.q = q.clamp(1, 63);
    }

    /// Arms a one-shot post-motion settle refinement wakeup (`k_enc_wake_refine_sbs`) for the
    /// next non-key frame so unchanged superblocks carrying high-`Q` motion distortion are healed.
    #[inline]
    pub fn set_refine_next_inter(&mut self, enable: bool) {
        self.arm_refine_pass = enable;
    }

    /// Limits the next refine pass (`set_refine_next_inter`) to `max_wake_sbs` `32x32` superblocks
    /// (`0` = wake all, and only on a nearly still frame). A limited pass may share its frame with
    /// real changes: each one continues a single sweep down the screen from where the last stopped,
    /// and `refine_sweep_open` says whether the sweep has more to do. `restart` begins a new one.
    #[inline]
    pub fn set_refine_wake_budget(&mut self, max_wake_sbs: u32, restart: bool) {
        self.refine_max_wake_sbs = max_wake_sbs;
        if restart {
            self.refine_wake_cursor = 0;
            self.refine_sweep_open = false;
        }
    }

    /// Sets the maximum number of non-exact `32x32` superblocks (`0` = wake all) to wake per
    /// lossless (`q == 1`) inter frame during progressive in-stream settle (`INV-7`).
    #[inline]
    pub fn set_lossless_wake_budget(&mut self, max_wake_sbs: u32) {
        self.lossless_max_wake_sbs = max_wake_sbs;
    }

    /// Updates per-frame constrained-link rate-control flags (`RATE_FLAG_*`) without reallocating (`INV-7`).
    #[inline]
    pub fn set_rate_flags(&mut self, flags: u32) {
        self.config.enable_key_boost = (flags & RATE_FLAG_DISABLE_KEY_BOOST) == 0;
        self.config.clamp_chroma_420 = (flags & RATE_FLAG_CLAMP_CHROMA_420) != 0;
        self.config.clamp_chroma_lf = (flags & RATE_FLAG_CLAMP_CHROMA_LF) != 0;
        self.config.compact_sync = (flags & RATE_FLAG_COMPACT_SYNC) != 0;
        self.config.high_churn_fast = (flags & RATE_FLAG_HIGH_CHURN_FAST) != 0;
        self.config.effort = if (flags & RATE_FLAG_EFFORT_FASTEST) != 0 {
            2
        } else if (flags & RATE_FLAG_EFFORT_FAST) != 0 {
            1
        } else {
            0
        };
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

    /// Score each `64x64` tile of `src_bgra` (`src_row_bytes >= width * 4`) against the latest
    /// GPU-reconstructed reference frame (`recon_dpb[last_recon_buf_idx]`) on the Metal GPU
    /// (`k_enc_score_tiles_64`), writing `tcols * trows` bit-exact `u16` perceptual scores into
    /// `out_scores` with zero heap allocations (`INV-7`). Returns GPU execution time in seconds.
    pub fn score_tiles_64_bgra(
        &mut self,
        src_bgra: &[u8],
        src_row_bytes: usize,
        out_scores: &mut [u16],
    ) -> Result<f64, String> {
        if self.frame_index == 0 || self.frame_w == 0 || self.frame_h == 0 {
            return Err("no encoded reference frame available for tile scoring".to_string());
        }
        let w = self.frame_w;
        let h = self.frame_h;
        let row_bytes = w
            .checked_mul(4)
            .ok_or_else(|| "row byte overflow".to_string())?;
        if src_row_bytes < row_bytes {
            return Err("src_row_bytes smaller than width * 4".to_string());
        }
        let min_src_len = (h - 1)
            .checked_mul(src_row_bytes)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| "src_bgra length overflow".to_string())?;
        if src_bgra.len() < min_src_len {
            return Err("src_bgra buffer too small".to_string());
        }
        let tcols = w.div_ceil(64);
        let trows = h.div_ceil(64);
        let ntiles = tcols * trows;
        if out_scores.len() < ntiles {
            return Err("out_scores buffer too small".to_string());
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct TileScoreUniforms {
            width: u32,
            height: u32,
            plane_stride: u32,
            recon_buf_idx: u32,
            tcols: u32,
            trows: u32,
            _pad0: u32,
            _pad1: u32,
        }

        let bgra_wrap = if src_row_bytes == row_bytes {
            unsafe { self.ctx.wrap_bytes_no_copy(&src_bgra[..w * h * 4]) }
        } else {
            None
        };
        if bgra_wrap.is_none() {
            self.ctx.ensure_buffer(&mut self.bgra_in, w * h * 4)?;
            let dst_bgra = self.bgra_in.as_mut_slice::<u8>(w * h * 4);
            if src_row_bytes == row_bytes {
                dst_bgra.copy_from_slice(&src_bgra[..w * h * 4]);
            } else {
                for r in 0..h {
                    let s_off = r * src_row_bytes;
                    let d_off = r * row_bytes;
                    dst_bgra[d_off..d_off + row_bytes]
                        .copy_from_slice(&src_bgra[s_off..s_off + row_bytes]);
                }
            }
        }
        let score_bgra_buf = bgra_wrap.as_ref().unwrap_or(&self.bgra_in);

        let u = TileScoreUniforms {
            width: w as u32,
            height: h as u32,
            plane_stride: self.plane_stride as u32,
            recon_buf_idx: self.last_recon_buf_idx as u32,
            tcols: tcols as u32,
            trows: trows as u32,
            _pad0: 0,
            _pad1: 0,
        };

        let gpu_s = {
            let pso_score = self.psos.pso_score_tiles_64()?;
            let pool = AutoreleasePool::new();
            let cb = self.ctx.command_buffer(&pool)?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(pso_score);
            enc.set_buffer(0, score_bgra_buf, 0);
            enc.set_buffer(1, &self.recon_dpb, 0);
            enc.set_buffer(2, &self.tile_scores_buf, 0);
            enc.set_bytes(3, &u);
            enc.dispatch_threadgroups(MTLSize::new(tcols, trows, 1), MTLSize::new(64, 1, 1));
            enc.end();
            cb.commit_and_wait()?
        };

        let gpu_scores = self.tile_scores_buf.as_slice::<u16>(ntiles);
        out_scores[..ntiles].copy_from_slice(gpu_scores);
        Ok(gpu_s)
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

        // Generous grow-only pools so even q=1 keyframes or 100%-palette UI panels never overflow
        let coeff_pool_cap = (nblocks * 64 * 8).max(plane_stride * 8).max(1_048_576);
        let pal_pool_cap = nblocks.max(16_384);

        // Keep `self.bgra_in` lazy (4 KiB stub unless an unaligned/non-external BGRA slice is
        // passed), saving 35-59 MB when callers use pre-wired `GGSCExternalBuffer` ring slots!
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
        self.ctx
            .ensure_buffer(&mut self.allow_filter_buf, nblocks.max(16))?;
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
            .ensure_buffer(&mut self.wl_sb32_golden, total_sbs.max(1) * 4)?;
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

        let sb64_cols = sb_cols.div_ceil(2);
        let sb64_rows = sb_rows.div_ceil(2);
        self.ctx.ensure_buffer(
            &mut self.tile_scores_buf,
            (sb64_cols * sb64_rows).max(16) * size_of::<u16>(),
        )?;
        self.sync_slot.ensure_capacity(width, height);
        if self.row_inserts.len() < sb64_rows {
            self.row_inserts
                .resize_with(sb64_rows, || Vec::with_capacity(64));
        }
        let ct_words = total_ct.div_ceil(64);
        if self.coarse_keep_bits.capacity() < ct_words {
            self.coarse_keep_bits
                .reserve(ct_words - self.coarse_keep_bits.len());
        }

        self.frame_w = width;
        self.frame_h = height;
        self.plane_stride = plane_stride;
        self.frame_stride = frame_stride;
        self.coeff_pool_cap = coeff_pool_cap;
        self.pal_pool_cap = pal_pool_cap;
        self.slot_buf_idx = [None; NUM_REFS];
        self.ref_hash_dirty = [true; DPB_POOL_FRAMES];
        self.arm_refine_pass = false;
        self.lossless_wake_cursor = 0;
        self.refine_wake_cursor = 0;
        self.refine_sweep_open = false;
        self.last_sb_non_exact = 0;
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
        if c.enable_ibc && c.effort == 0 {
            f |= EF_IBC;
        }
        if c.enable_patch_cache {
            f |= EF_PATCH_CACHE;
        }
        if c.enable_palette {
            f |= EF_PALETTE;
        }
        if c.enable_checkerboard && c.effort < 2 {
            f |= EF_CHECKERBOARD;
        }
        if c.enable_tx_skip {
            f |= EF_TX_SKIP;
        }
        if c.enable_adaptive_chroma {
            f |= EF_ADAPTIVE_CHROMA;
        }
        if c.enable_qpel && c.effort < 2 {
            f |= EF_QPEL;
        }
        if c.enable_golden {
            f |= EF_GOLDEN;
        }
        if c.effort >= 1 {
            f |= EF_EFFORT_FAST;
        }
        if c.effort >= 2 {
            f |= EF_EFFORT_FASTEST;
        }
        f
    }

    fn chroma_clamp_flags(&self, qstep: i32, is_refine: bool) -> u32 {
        if !self.config.enable_adaptive_chroma {
            return 0;
        }
        let mut f = 0u32;
        if self.config.clamp_chroma_420 || (!is_refine && self.config.effort >= 1) || qstep >= 83 {
            f |= EF_SUB420_ONLY;
        }
        if self.config.clamp_chroma_lf || qstep >= 330 {
            f |= EF_CHROMA_LF_ONLY;
        }
        f
    }

    /// Wrap a caller-owned page-aligned, page-multiple `BGRA8` allocation (such as `GSCRegionEncoder`'s
    /// 3-slot input ring) in a persistent zero-copy `MetalBuffer` (`newBufferWithBytesNoCopy:`).
    ///
    /// # Safety
    /// The caller must keep `[ptr, ptr + byte_len)` alive, unmoved, and immutable while any GPU
    /// command buffer referencing the returned `MetalBuffer` is in flight.
    pub unsafe fn wrap_external_bgra(&self, ptr: *mut u8, byte_len: usize) -> Option<MetalBuffer> {
        if ptr.is_null() || byte_len == 0 {
            return None;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, byte_len) };
        unsafe { self.ctx.wrap_bytes_no_copy(slice) }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn bgra_in_len(&self) -> usize {
        self.bgra_in.len_bytes()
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
        let row_bytes = width.checked_mul(4).ok_or("bgra row byte width overflow")?;
        let (info, breakdown) =
            self.encode_bgra_strided_impl(bgra, row_bytes, width, height, force_key, true)?;
        Ok(MetalEncodeResult {
            bytes: self.sync_slot.out_bytes.clone(),
            breakdown,
            timing: info.timing,
        })
    }

    /// Zero-allocation strided `BGRA8` Metal GPU encode (`src_row_bytes >= width * 4`).
    /// Returns a slice borrowing the session's reusable output buffer (`INV-7`) plus `MetalEncodeFastInfo`.
    pub fn encode_bgra_strided_borrow(
        &mut self,
        bgra: &[u8],
        src_row_bytes: usize,
        width: usize,
        height: usize,
        force_key: bool,
    ) -> Result<(&[u8], MetalEncodeFastInfo), String> {
        let (info, _bd) =
            self.encode_bgra_strided_impl(bgra, src_row_bytes, width, height, force_key, false)?;
        Ok((&self.sync_slot.out_bytes, info))
    }

    /// Stage 1 of 2-slot GPU/rANS overlap using a pre-wired persistent `MetalBuffer`: runs GPU
    /// CB1 (+ CB2) WITHOUT locking `slot_lock`, then locks `slot_lock` only during `< 0.4 ms` CPU
    /// strip tokenization + probability-table header emission, and updates `PatchCache` + DPB.
    pub fn prepare_external_buffer_into_slot(
        &mut self,
        ext_buf: &MetalBuffer,
        src_row_bytes: usize,
        width: usize,
        height: usize,
        force_key: bool,
        slot_lock: &Mutex<MetalRansSlot>,
    ) -> Result<MetalEncodeFastInfo, String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("invalid frame dimensions".to_string());
        }
        let row_min = width.checked_mul(4).ok_or("bgra row byte width overflow")?;
        if src_row_bytes < row_min || src_row_bytes > u32::MAX as usize {
            return Err("invalid src_row_bytes".to_string());
        }
        let min_bytes = (height - 1)
            .checked_mul(src_row_bytes)
            .and_then(|v| v.checked_add(row_min))
            .ok_or("bgra buffer size overflow")?;
        if ext_buf.len_bytes() < min_bytes {
            return Err("external bgra MetalBuffer too small".to_string());
        }
        let t_total = Instant::now();
        self.ensure_frame_buffers(width, height)?;
        let (info, _bd) = self.encode_prepared_into(
            width,
            height,
            src_row_bytes,
            force_key,
            true,
            Some(ext_buf),
            0.0,
            t_total,
            false,
            Some(slot_lock),
        )?;
        Ok(info)
    }

    /// Stage 1 fallback for non-external strided `BGRA8` slices (e.g. overflow frames).
    pub fn prepare_bgra_strided_into_slot(
        &mut self,
        bgra: &[u8],
        src_row_bytes: usize,
        width: usize,
        height: usize,
        force_key: bool,
        slot_lock: &Mutex<MetalRansSlot>,
    ) -> Result<MetalEncodeFastInfo, String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("invalid frame dimensions".to_string());
        }
        let row_min = width.checked_mul(4).ok_or("bgra row byte width overflow")?;
        if src_row_bytes < row_min || src_row_bytes > u32::MAX as usize {
            return Err("invalid src_row_bytes".to_string());
        }
        let min_bytes = (height - 1)
            .checked_mul(src_row_bytes)
            .and_then(|v| v.checked_add(row_min))
            .ok_or("bgra buffer size overflow")?;
        if bgra.len() < min_bytes {
            return Err("bgra input buffer too small".to_string());
        }
        let t_total = Instant::now();
        self.ensure_frame_buffers(width, height)?;
        let t_up = Instant::now();
        let bgra_wrap = unsafe { self.ctx.wrap_bytes_no_copy(bgra) };
        if bgra_wrap.is_none() {
            self.ctx.ensure_buffer(&mut self.bgra_in, min_bytes)?;
            self.bgra_in.as_bytes_mut()[..min_bytes].copy_from_slice(&bgra[..min_bytes]);
        }
        let upload_s = t_up.elapsed().as_secs_f64();
        let (info, _bd) = self.encode_prepared_into(
            width,
            height,
            src_row_bytes,
            force_key,
            true,
            bgra_wrap.as_ref(),
            upload_s,
            t_total,
            false,
            Some(slot_lock),
        )?;
        Ok(info)
    }

    fn encode_bgra_strided_impl(
        &mut self,
        bgra: &[u8],
        src_row_bytes: usize,
        width: usize,
        height: usize,
        force_key: bool,
        compute_breakdown: bool,
    ) -> Result<(MetalEncodeFastInfo, FrameModeBreakdown), String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("invalid frame dimensions".to_string());
        }
        let row_min = width.checked_mul(4).ok_or("bgra row byte width overflow")?;
        if src_row_bytes < row_min || src_row_bytes > u32::MAX as usize {
            return Err("invalid src_row_bytes".to_string());
        }
        let min_bytes = (height - 1)
            .checked_mul(src_row_bytes)
            .and_then(|v| v.checked_add(row_min))
            .ok_or("bgra buffer size overflow")?;
        if bgra.len() < min_bytes {
            return Err("bgra input buffer too small".to_string());
        }

        let t_total = Instant::now();
        self.ensure_frame_buffers(width, height)?;
        let t_up = Instant::now();
        // Zero-copy wrap when page-aligned & page-multiple (true for IOSurface and regionPixels);
        // safe because all CBs referencing `bgra_wrap` complete before `encode_prepared_into` returns.
        let bgra_wrap = unsafe { self.ctx.wrap_bytes_no_copy(bgra) };
        if bgra_wrap.is_none() {
            self.ctx.ensure_buffer(&mut self.bgra_in, min_bytes)?;
            self.bgra_in.as_bytes_mut()[..min_bytes].copy_from_slice(&bgra[..min_bytes]);
        }
        let upload_s = t_up.elapsed().as_secs_f64();
        self.encode_prepared_into(
            width,
            height,
            src_row_bytes,
            force_key,
            true,
            bgra_wrap.as_ref(),
            upload_s,
            t_total,
            compute_breakdown,
            None,
        )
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
        let (info, breakdown) = self.encode_prepared_into(
            src.width,
            src.height,
            src.width * 4,
            force_key,
            false,
            None,
            upload_s,
            t_total,
            true,
            None,
        )?;
        Ok(MetalEncodeResult {
            bytes: self.sync_slot.out_bytes.clone(),
            breakdown,
            timing: info.timing,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prepared_into(
        &mut self,
        width: usize,
        height: usize,
        src_row_bytes: usize,
        force_key: bool,
        from_bgra: bool,
        bgra_override: Option<&MetalBuffer>,
        upload_s: f64,
        t_total: Instant,
        compute_breakdown: bool,
        async_slot: Option<&Mutex<MetalRansSlot>>,
    ) -> Result<(MetalEncodeFastInfo, FrameModeBreakdown), String> {
        let is_key = force_key || self.slot_buf_idx[0].is_none();
        if is_key {
            self.cache.reset();
            self.cache_exact_ht
                .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
            self.cache_coarse_ht
                .zero_prefix(CACHE_HT_SIZE * size_of::<u64>());
            self.rans_enc.reset();
            self.cost_lut_gpu_valid = false;
            self.slot_buf_idx = [None; NUM_REFS];
            self.ref_ids = [0; NUM_REFS];
            self.ref_last_used = [0; NUM_REFS];
            self.ref_hash_dirty = [true; DPB_POOL_FRAMES];
            self.last_stream_slot = 1;
            self.last_sb_changed_count = 0;
            self.arm_refine_pass = false;
            self.lossless_wake_cursor = 0;
            self.refine_wake_cursor = 0;
            self.refine_sweep_open = false;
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

        let lossless = self.config.q <= 1;
        let base_qstep = self.config.qstep();
        let mut qstep = if lossless {
            4
        } else if is_key && self.config.enable_key_boost && self.config.effort == 0 {
            if base_qstep <= 30 {
                ((base_qstep * 4 + 2) / 5).max(4)
            } else if base_qstep <= 60 {
                24 + ((base_qstep - 30) * 3 + 5) / 11
            } else {
                32 + ((base_qstep - 60) * 2 + 3) / 7
            }
        } else {
            base_qstep
        };
        let mut chroma_qstep = if lossless {
            4
        } else {
            EncoderConfig::chroma_qstep_for(qstep)
        };
        let mut lambda = EncoderConfig::lambda_for(qstep) as f32;
        let mut q_px = qstep as f32 / TX_SCALE as f32;
        let poor_thresh = (total_sbs / 36).clamp(16, 320);
        let effort = self.config.effort;
        let select_filter_mode = |enable_pf: bool, qs: i32| -> FilterMode {
            if !enable_pf || qs < if effort >= 2 { 32 } else { 16 } {
                FilterMode::None
            } else if qs < 48 || effort >= 2 {
                FilterMode::DeblockOnly
            } else {
                FilterMode::DeblockAndDering
            }
        };

        // Fill Laplace-smoothed R-D cost LUT (zero heap alloc, ~5 us with precomputed log LUTs!)
        let lut_updated = self.rans_enc.fill_rd_cost_lut(
            &mut self.cost_lut.ctx_off[..NUM_CTX],
            &mut self.cost_lut.sym_bits,
        );
        if lut_updated || !self.cost_lut_gpu_valid {
            self.cost_lut_buf
                .write_slice(core::slice::from_ref(&self.cost_lut));
            self.cost_lut_gpu_valid = true;
        }

        let cur_buf_idx = self.pick_free_buf_idx();
        let prev0_idx = self.slot_buf_idx[0].unwrap_or(0);
        let sparse_cap = (total_sbs / 6).max(256);
        let prev0_exclusive = !is_key && !self.slot_buf_idx[1..NUM_REFS].contains(&Some(prev0_idx));
        let skip_unchanged_bgr =
            !lossless && prev0_exclusive && from_bgra && self.last_sb_changed_count <= sparse_cap;
        let bgra_buf = bgra_override.unwrap_or(&self.bgra_in);
        let golden_opt = if self.config.enable_golden && !lossless {
            self.slot_buf_idx[GOLDEN_REF]
        } else {
            None
        };
        let has_golden = golden_opt.is_some() && !is_key;
        let golden_idx = golden_opt.unwrap_or(prev0_idx);

        // Identify unique active reference slots for multi-ref GMV voting (zero heap alloc)
        let mut slot_idx_arr = [0u32; 6];
        let mut active_ref_mask = 0u32;
        let mut dirty_slots = [0usize; NUM_REFS];
        let mut dirty_len = 0usize;
        if !is_key {
            let mut seen_ids = [0u64; NUM_REFS];
            let mut seen_len = 0usize;
            for r in 0..NUM_REFS {
                if let Some(bidx) = self.slot_buf_idx[r] {
                    slot_idx_arr[r] = bidx as u32;
                    if r == GOLDEN_REF && !self.config.enable_golden {
                        continue;
                    }
                    let rid = self.ref_ids[r];
                    if !seen_ids[..seen_len].contains(&rid) {
                        seen_ids[seen_len] = rid;
                        seen_len += 1;
                        active_ref_mask |= 1u32 << r;
                        if self.ref_hash_dirty[bidx] && !dirty_slots[..dirty_len].contains(&bidx) {
                            dirty_slots[dirty_len] = bidx;
                            dirty_len += 1;
                        }
                    }
                }
            }
        }
        let dirty_slots = &dirty_slots[..dirty_len];

        let gmv_hash_step = if self.config.effort >= 2 {
            8u32
        } else if width >= 2560 || self.config.effort >= 1 {
            4u32
        } else {
            2u32
        };
        let b8_vote_step = if bw > 200 { 2u32 } else { 1u32 };
        let ibc_y_stride = if !is_key && width >= 2560 && nblocks > 90_000 {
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
            enable_flags: (self.enable_flags()
                | if lossless {
                    EF_LOSSLESS | EF_TX_SKIP | if !is_key { EF_REFINE_PASS } else { 0 }
                } else {
                    self.chroma_clamp_flags(qstep, false)
                }
                | if from_bgra { EF_FROM_BGRA } else { 0 }
                | if skip_unchanged_bgr {
                    EF_SKIP_UNCHANGED_BGR
                } else {
                    0
                })
                & !if lossless {
                    EF_SUB420_ONLY | EF_CHROMA_LF_ONLY | EF_COMPACT_SYNC | EF_HIGH_CHURN_FAST
                } else {
                    0
                },
            poor_thresh: poor_thresh as u32,
            coeff_pool_cap: self.coeff_pool_cap as u32,
            pal_pool_cap: self.pal_pool_cap as u32,
            cache_count: self.cache.count as u32,
            blit_copied_prev0: 0,
            ibc_y_stride,
            hash_build_slot: 0,
            src_row_bytes: src_row_bytes as u32,
            refine_sse_thresh: 0.0,
            gmvs: [GpuGlobalMv::default(); 16],
        };

        let mut gpu_wall_s = 0.0_f64;
        let mut gpu_exec_s = 0.0_f64;
        let mut cpu_gmv_s = 0.0_f64;
        let mut global_mvs_buf = [(0u8, 0i16, 0i16); MAX_GLOBAL_MVS];
        let mut global_mvs_len = 0usize;
        let mut sb_changed_count: usize;
        let sb_golden_count: usize;
        let has_coarse: bool;
        let filter_mode: FilterMode;
        let mut exact_ref_hits = [0usize; NUM_REFS];

        let total_ct = c_cols * c_rows;

        // Pre-initialize all indirect dispatch slots to `{0, 1, 1, 0}` on the CPU while GPU is idle
        // (~15 ns in unified memory), allowing producer kernels to atomically increment `.x` directly
        // with zero 1-thread `prep_*` dispatches and zero intra-kernel TG initialization races!
        for slot in self
            .indirect_buf
            .as_mut_slice::<[u32; 4]>(NUM_INDIRECT_SLOTS)
        {
            *slot = [0, 1, 1, 0];
        }

        if is_key {
            // =========================================================================
            // KEY FRAME: ENTIRE ENCODE IN ONE SINGLE MTLCommandBuffer!
            // =========================================================================
            let skip_key_ibc =
                (!lossless && self.config.compact_sync) || self.config.effort >= 1 || qstep >= 550;
            let run_key_ibc = self.config.enable_ibc && !skip_key_ibc;
            if skip_key_ibc {
                uniforms.enable_flags &= !EF_IBC;
            }
            if self.config.compact_sync && !lossless {
                uniforms.enable_flags |= EF_COMPACT_SYNC;
            }
            let t_gw = Instant::now();
            let pool = AutoreleasePool::new();
            let cb = self.ctx.command_buffer(&pool)?;

            // Clear tiny control buffers in unified L1/SLC on CPU while GPU is idle; use Blit only for 24 MB IBC hash tables!
            self.counters_buf.zero_prefix(NUM_COUNTERS * 4);
            self.coarse_needed.as_mut_slice::<u8>(total_ct).fill(1);
            if run_key_ibc {
                self.ibc_pinned.zero_prefix(nblocks.div_ceil(32) * 4);
                self.ibc_mv_freq.zero_prefix(IBC_FREQ_SIZE * 4);
                if width < 16 || height < 16 {
                    self.ibc_cand_mv.zero_prefix(nblocks * 4);
                }
                let blit = cb.blit_encoder()?;
                blit.fill_buffer(&self.ibc_exact_ht, 0, KEY_IBC_EXACT_HT_SIZE * 4, 0xFF);
                blit.fill_buffer(&self.ibc_coarse_ht, 0, IBC_HT_SIZE * 4, 0xFF);
                blit.end();
            }

            {
                // 1. Ingest + Solid32 in a serial compute encoder
                let enc = cb.compute_encoder()?;
                if from_bgra {
                    enc.set_pipeline(&self.psos.pso_ingest_bgra);
                    enc.set_buffer(0, bgra_buf, 0);
                } else {
                    enc.set_pipeline(self.psos.pso_ingest_ycc()?);
                }
                enc.set_buffer(1, &self.src_bgr_dpb, 0);
                enc.set_buffer(2, &self.cur_ycc, 0);
                enc.set_buffer(3, &self.recon_dpb, 0);
                enc.set_buffer(4, &self.ready_buf, 0);
                enc.set_buffer(5, &self.sb32_dec, 0);
                enc.set_buffer(6, &self.wl_sb32_split, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, &uniforms);
                enc.set_buffer(9, &self.wl_sb32_golden, 0);
                enc.set_buffer(10, &self.indirect_buf, 0);
                enc.dispatch_threadgroups(MTLSize::new(total_sbs, 1, 1), MTLSize::new(128, 1, 1));
                enc.end();
            }

            {
                // 2. Overlap Pass 1 Coarse encode concurrently with SLC-resident Key O(1) Pin-Drop IBC!
                let enc = cb.compute_encoder_concurrent()?;
                enc.set_pipeline(&self.psos.pso_encode_coarse);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.coarse_needed, 0);
                enc.set_buffer(2, &self.coarse_dec, 0);
                enc.set_buffer(3, &self.coarse_y, 0);
                enc.set_buffer(4, &self.coarse_co, 0);
                enc.set_buffer(5, &self.coarse_cg, 0);
                enc.set_buffer(6, &self.coeff_pool, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, &uniforms);
                enc.set_buffer(9, &self.cost_lut_buf, 0);
                enc.set_buffer(10, &self.src_bgr_dpb, 0);
                enc.set_buffer(11, &self.sb32_dec, 0);
                enc.dispatch_threadgroups(MTLSize::new(total_ct, 1, 1), MTLSize::new(32, 1, 1));

                if run_key_ibc && width >= 16 && height >= 16 {
                    let pso_k_hash = self.psos.pso_key_ibc_hash()?;
                    let pso_k_query = self.psos.pso_key_ibc_query()?;
                    let pso_k_drop = self.psos.pso_key_ibc_drop()?;
                    enc.set_pipeline(pso_k_hash);
                    enc.set_buffer(0, &self.cur_ycc, 0);
                    enc.set_buffer(1, &self.sb32_dec, 0);
                    enc.set_buffer(2, &self.ibc_exact_ht, 0);
                    enc.set_buffer(3, &self.ibc_coarse_ht, 0);
                    enc.set_bytes(4, &uniforms);
                    let tg_x = width.div_ceil(16);
                    let tg_y = height.div_ceil(8 * ibc_y_stride as usize);
                    enc.dispatch_threadgroups(MTLSize::new(tg_x, tg_y, 1), MTLSize::new(16, 8, 1));
                    enc.memory_barrier_resources(&[&self.ibc_exact_ht, &self.ibc_coarse_ht]);

                    enc.set_pipeline(pso_k_query);
                    enc.set_buffer(0, &self.cur_ycc, 0);
                    enc.set_buffer(1, &self.sb32_dec, 0);
                    enc.set_buffer(2, &self.ibc_exact_ht, 0);
                    enc.set_buffer(3, &self.ibc_coarse_ht, 0);
                    enc.set_buffer(4, &self.ibc_cand_mv, 0);
                    enc.set_buffer(5, &self.ibc_pinned, 0);
                    enc.set_bytes(6, &uniforms);
                    enc.dispatch_threads(MTLSize::new(bw, bh, 1), MTLSize::new(16, 8, 1));
                    enc.memory_barrier_resources(&[&self.ibc_cand_mv, &self.ibc_pinned]);

                    enc.set_pipeline(pso_k_drop);
                    enc.set_buffer(0, &self.ibc_cand_mv, 0);
                    enc.set_buffer(1, &self.ibc_pinned, 0);
                    enc.set_buffer(2, &self.ibc_mv_freq, 0);
                    enc.set_bytes(3, &uniforms);
                    enc.dispatch_threads(MTLSize::new(nblocks, 1, 1), MTLSize::new(64, 1, 1));
                }
                enc.end();
            }

            filter_mode = select_filter_mode(self.config.enable_postfilter, qstep);
            {
                // 3. SB32 Intra + MB16 + B8 + Pass 3B Odd + Pass 4 Key IBC + Pass 5 Postfilter in a serial compute encoder!
                let enc = cb.compute_encoder()?;
                let body_res = self.encode_pass_body_on_encoder(
                    &enc,
                    &uniforms,
                    true,
                    true,
                    run_key_ibc,
                    None,
                    filter_mode,
                );
                enc.end();
                body_res?;
            }

            gpu_exec_s += cb.commit_and_wait()?;
            gpu_wall_s += t_gw.elapsed().as_secs_f64();

            let cnts = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
            sb_changed_count = cnts[CNT_SB_CHANGED] as usize;
            sb_golden_count = 0;
            has_coarse = cnts[CNT_HAS_COARSE] != 0;
            if cnts[CNT_COEFF_CURSOR] as usize > self.coeff_pool_cap {
                return Err(format!(
                    "GPU coeff_pool overflow: {} > {}",
                    cnts[CNT_COEFF_CURSOR], self.coeff_pool_cap
                ));
            }
            if cnts[CNT_PAL_CURSOR] as usize > self.pal_pool_cap {
                return Err(format!(
                    "GPU pal_pool overflow: {} > {}",
                    cnts[CNT_PAL_CURSOR], self.pal_pool_cap
                ));
            }
            self.last_recon_buf_idx = cur_buf_idx;
            self.arm_refine_pass = false;
            self.last_sb_non_exact = if lossless { 0 } else { total_sbs as u32 };
            self.refine_wake_cursor = 0;
            self.refine_sweep_open = false;
        } else {
            // =========================================================================
            // INTER FRAME: CB 1 (Ingest + Diff + RefHash + GMV) -> optional CB 2!
            // =========================================================================
            let t_gw1 = Instant::now();
            {
                let pool = AutoreleasePool::new();
                let cb = self.ctx.command_buffer(&pool)?;
                // Zero 32 KB of counters + GMV vote tables in unified memory while GPU is idle (~0.4 us,
                // eliminating an entire `MTLBlitCommandEncoder` + Blit->Compute engine switch on every frame!)
                self.counters_buf.zero_prefix(NUM_COUNTERS * 4);
                self.gmv_vote_keys.zero_prefix(GMV_VOTE_SIZE * 4);
                self.gmv_vote_counts.zero_prefix(GMV_VOTE_SIZE * 4);

                {
                    let enc = cb.compute_encoder()?;
                    // 1. Ingest + SB32 exact diff vs prev0 & golden
                    if from_bgra {
                        enc.set_pipeline(&self.psos.pso_ingest_bgra);
                        enc.set_buffer(0, bgra_buf, 0);
                    } else {
                        let pso_ycc = match self.psos.pso_ingest_ycc() {
                            Ok(p) => p,
                            Err(e) => {
                                enc.end();
                                return Err(e);
                            }
                        };
                        enc.set_pipeline(pso_ycc);
                    }
                    enc.set_buffer(1, &self.src_bgr_dpb, 0);
                    enc.set_buffer(2, &self.cur_ycc, 0);
                    enc.set_buffer(3, &self.recon_dpb, 0);
                    enc.set_buffer(4, &self.ready_buf, 0);
                    enc.set_buffer(5, &self.sb32_dec, 0);
                    enc.set_buffer(6, &self.wl_sb32_changed, 0);
                    enc.set_buffer(7, &self.counters_buf, 0);
                    enc.set_bytes(8, &uniforms);
                    enc.set_buffer(9, &self.wl_sb32_golden, 0);
                    enc.set_buffer(10, &self.indirect_buf, 0);
                    enc.dispatch_threadgroups(
                        MTLSize::new(total_sbs, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // 2. Prepare indirect GMV + ref-hash dispatches (0 TGs on static frames!)
                    enc.set_pipeline(&self.psos.pso_prep_gmv);
                    enc.set_buffer(0, &self.counters_buf, 0);
                    enc.set_buffer(1, &self.indirect_buf, 0);
                    enc.set_bytes(2, &uniforms);
                    enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                    // 3–5. GMV qpel vote + dirty reference hash tables + GMV int vote
                    if self.config.enable_qpel && self.config.effort < 2 {
                        enc.set_pipeline(&self.psos.pso_gmv_vote_qpel);
                        enc.set_buffer(0, &self.cur_ycc, 0);
                        enc.set_buffer(1, &self.recon_dpb, 0);
                        enc.set_buffer(2, &self.sb32_dec, 0);
                        enc.set_buffer(3, &self.counters_buf, 0);
                        enc.set_buffer(4, &self.gmv_qpel_out, 0);
                        enc.set_bytes(5, &uniforms);
                        enc.set_buffer(6, &self.src_bgr_dpb, 0);
                        enc.dispatch_threadgroups_indirect(
                            &self.indirect_buf,
                            IND_GMV_QPEL,
                            MTLSize::new(32, 1, 1),
                        );
                    }

                    if width >= 16 && height >= 16 && !dirty_slots.is_empty() {
                        for &s in dirty_slots {
                            let mut u_build = uniforms;
                            u_build.hash_build_slot = s as u32;
                            enc.set_pipeline(&self.psos.pso_clear_ref_hash);
                            enc.set_buffer(0, &self.ref_hash_tables, 0);
                            enc.set_bytes(1, &u_build);
                            enc.dispatch_threadgroups_indirect(
                                &self.indirect_buf,
                                IND_CLEAR_REF_HASH,
                                MTLSize::new(256, 1, 1),
                            );
                        }

                        for &s in dirty_slots {
                            let mut u_build = uniforms;
                            u_build.hash_build_slot = s as u32;
                            enc.set_pipeline(&self.psos.pso_build_ref_hash);
                            enc.set_buffer(0, &self.src_bgr_dpb, 0);
                            enc.set_buffer(1, &self.ref_hash_tables, 0);
                            enc.set_bytes(2, &u_build);
                            enc.dispatch_threadgroups_indirect(
                                &self.indirect_buf,
                                IND_BUILD_REF_HASH,
                                MTLSize::new(16, 8, 1),
                            );
                        }
                    }

                    enc.set_pipeline(&self.psos.pso_gmv_vote_int);
                    enc.set_buffer(0, &self.src_bgr_dpb, 0);
                    enc.set_buffer(1, &self.ref_hash_tables, 0);
                    enc.set_buffer(2, &self.wl_sb32_changed, 0);
                    enc.set_buffer(3, &self.gmv_vote_keys, 0);
                    enc.set_buffer(4, &self.gmv_vote_counts, 0);
                    enc.set_bytes(5, &uniforms);
                    enc.set_buffer(6, bgra_buf, 0);
                    enc.set_buffer(7, &self.counters_buf, 0);
                    enc.dispatch_threadgroups_indirect(
                        &self.indirect_buf,
                        IND_GMV_INT,
                        MTLSize::new(32, 1, 1),
                    );
                    enc.end();
                }

                gpu_exec_s += cb.commit_and_wait()?;
            }
            gpu_wall_s += t_gw1.elapsed().as_secs_f64();

            let cnts1 = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
            let cb1_sb_changed = cnts1[CNT_SB_CHANGED] as usize;
            sb_changed_count = cb1_sb_changed;
            sb_golden_count = cnts1[CNT_SB_GOLDEN] as usize;
            let gmv_min_changed = (total_sbs / 900).max(4);
            let ran_gmv = cb1_sb_changed >= gmv_min_changed;
            if ran_gmv && width >= 16 && height >= 16 {
                for &s in dirty_slots {
                    self.ref_hash_dirty[s] = false;
                }
            }

            // Explicit one-shot post-motion settle refinement wakeup (`set_refine_next_inter`):
            // when armed by `GSCRegionEncoder` after >= 180 ms of post-motion stillness (with
            // `GSCRateController` already budgeting `coded64` for the refinement pass), wake
            // `SB32_SKIP_ZERO` superblocks whose `prev0_recon` carries high-Q motion distortion.
            let do_refine = std::mem::take(&mut self.arm_refine_pass);
            let settle_sb_cap = (total_sbs / 24).max(4);
            let refine_slice = do_refine && self.refine_max_wake_sbs > 0;
            if lossless {
                // Bit-exact progressive in-stream `q = 1` settle wakeup: inspect all `SB32_SKIP_ZERO`
                // superblocks against `prev0_recon` on the GPU, then deterministically wake up to
                // `lossless_max_wake_sbs` (`0` = wake all) non-exact superblocks from `lossless_wake_cursor`.
                let t_gw_ref = Instant::now();
                {
                    let pso_wake = self.psos.pso_wake_refine()?;
                    let pool = AutoreleasePool::new();
                    let cb = self.ctx.command_buffer(&pool)?;
                    let enc = cb.compute_encoder()?;
                    enc.set_pipeline(pso_wake);
                    enc.set_buffer(0, &self.src_bgr_dpb, 0);
                    enc.set_buffer(1, &self.cur_ycc, 0);
                    enc.set_buffer(2, &self.recon_dpb, 0);
                    enc.set_buffer(3, &self.sb32_dec, 0);
                    enc.set_buffer(4, &self.wl_sb32_changed, 0);
                    enc.set_buffer(5, &self.counters_buf, 0);
                    enc.set_bytes(6, &uniforms);
                    enc.dispatch_threadgroups(
                        MTLSize::new(total_sbs, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                    enc.end();
                    gpu_exec_s += cb.commit_and_wait()?;
                }
                gpu_wall_s += t_gw_ref.elapsed().as_secs_f64();
                let non_exact =
                    self.counters_buf.as_slice::<u32>(NUM_COUNTERS)[CNT_SB_NON_EXACT] as usize;
                let mut woken = 0usize;
                if non_exact > 0 && total_sbs > 0 {
                    let wake_budget = if self.lossless_max_wake_sbs == 0 {
                        non_exact
                    } else {
                        (self.lossless_max_wake_sbs as usize)
                            .saturating_sub(cb1_sb_changed)
                            .min(non_exact)
                    };
                    let start = self.lossless_wake_cursor % total_sbs;
                    let decs = self.sb32_dec.as_mut_slice::<GpuSb32Dec>(total_sbs);
                    let wl = self.wl_sb32_changed.as_mut_slice::<u32>(total_sbs);
                    let mut last_woken = start;
                    for step in 0..total_sbs {
                        let idx = (start + step) % total_sbs;
                        if decs[idx].flags == 2 {
                            if woken < wake_budget {
                                decs[idx].kind = SB32_UNDECIDED;
                                decs[idx].flags = 1;
                                decs[idx].solid_sse = 1e30;
                                wl[sb_changed_count] = idx as u32;
                                sb_changed_count += 1;
                                woken += 1;
                                last_woken = idx;
                            } else {
                                decs[idx].flags = 0;
                            }
                        }
                    }
                    if woken > 0 {
                        self.lossless_wake_cursor = (last_woken + 1) % total_sbs;
                        self.counters_buf.as_mut_slice::<u32>(NUM_COUNTERS)[CNT_SB_CHANGED] =
                            sb_changed_count as u32;
                    }
                }
                self.last_sb_non_exact = (non_exact - woken) as u32;
            } else if do_refine && (refine_slice || cb1_sb_changed <= settle_sb_cap) {
                qstep = qstep.max(8);
                chroma_qstep = EncoderConfig::chroma_qstep_for(qstep);
                lambda = EncoderConfig::lambda_for(qstep) as f32;
                q_px = qstep as f32 / TX_SCALE as f32;
                uniforms.qstep = qstep;
                uniforms.chroma_qstep = chroma_qstep;
                uniforms.lambda = lambda;
                uniforms.q_px = q_px;
                uniforms.enable_flags = (uniforms.enable_flags
                    & !(EF_SUB420_ONLY | EF_CHROMA_LF_ONLY))
                    | self.chroma_clamp_flags(qstep, true)
                    | EF_REFINE_PASS
                    | if refine_slice { EF_REFINE_SLICE } else { 0 };
                uniforms.refine_sse_thresh = (lambda * 12.0).max(96.0);
                let t_gw_ref = Instant::now();
                {
                    let pso_wake = self.psos.pso_wake_refine()?;
                    let pool = AutoreleasePool::new();
                    let cb = self.ctx.command_buffer(&pool)?;
                    let enc = cb.compute_encoder()?;
                    enc.set_pipeline(pso_wake);
                    enc.set_buffer(0, &self.src_bgr_dpb, 0);
                    enc.set_buffer(1, &self.cur_ycc, 0);
                    enc.set_buffer(2, &self.recon_dpb, 0);
                    enc.set_buffer(3, &self.sb32_dec, 0);
                    enc.set_buffer(4, &self.wl_sb32_changed, 0);
                    enc.set_buffer(5, &self.counters_buf, 0);
                    enc.set_bytes(6, &uniforms);
                    enc.dispatch_threadgroups(
                        MTLSize::new(total_sbs, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                    enc.end();
                    gpu_exec_s += cb.commit_and_wait()?;
                }
                gpu_wall_s += t_gw_ref.elapsed().as_secs_f64();
                if refine_slice {
                    let marked =
                        self.counters_buf.as_slice::<u32>(NUM_COUNTERS)[CNT_SB_NON_EXACT] as usize;
                    let budget = self.refine_max_wake_sbs as usize;
                    let start = self.refine_wake_cursor;
                    self.refine_wake_cursor = 0;
                    self.refine_sweep_open = false;
                    if marked > 0 {
                        let decs = self.sb32_dec.as_mut_slice::<GpuSb32Dec>(total_sbs);
                        let wl = self.wl_sb32_changed.as_mut_slice::<u32>(total_sbs);
                        let mut woken = 0usize;
                        for (idx, dec) in decs.iter_mut().enumerate() {
                            if dec.flags != 2 {
                                continue;
                            }
                            if idx >= start && woken < budget {
                                dec.kind = SB32_UNDECIDED;
                                dec.flags = SB32_FLAG_REFINING;
                                dec.solid_sse = 1e30;
                                wl[sb_changed_count] = idx as u32;
                                sb_changed_count += 1;
                                woken += 1;
                            } else {
                                dec.flags = 0;
                                if idx >= start && !self.refine_sweep_open {
                                    self.refine_wake_cursor = idx;
                                    self.refine_sweep_open = true;
                                }
                            }
                        }
                        self.counters_buf.as_mut_slice::<u32>(NUM_COUNTERS)[CNT_SB_CHANGED] =
                            sb_changed_count as u32;
                    }
                } else {
                    let cnts_ref = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
                    sb_changed_count = cnts_ref[CNT_SB_CHANGED] as usize;
                }
            }
            if !lossless && sb_changed_count > 0 {
                self.last_sb_non_exact = self
                    .last_sb_non_exact
                    .max(sb_changed_count as u32)
                    .min(total_sbs as u32);
            }

            if sb_changed_count == 0 {
                // Static inter frame fast path (zero CB 2, zero recon copy — alias prev0 if all SkipZero!)
                let all_skip_zero = sb_golden_count == 0;
                has_coarse = false;
                filter_mode = FilterMode::None;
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
                        blit.fill_buffer(&self.ready_buf, 0, nblocks, 1);
                        blit.end();
                    }
                    uniforms.blit_copied_prev0 = 1;
                    uniforms.enable_flags &= !EF_SKIP_UNCHANGED_BGR;
                    uniforms.enable_flags |= EF_PRESCREEN_ACTIVE_ONLY;
                    {
                        let enc = cb.compute_encoder()?;
                        enc.set_pipeline(&self.psos.pso_sb32_prescreen);
                        enc.set_buffer(0, &self.src_bgr_dpb, 0);
                        enc.set_buffer(1, &self.cur_ycc, 0);
                        enc.set_buffer(2, &self.recon_dpb, 0);
                        enc.set_buffer(3, &self.ready_buf, 0);
                        enc.set_buffer(4, &self.sb32_dec, 0);
                        enc.set_buffer(5, &self.wl_sb32_inter, 0);
                        enc.set_buffer(6, &self.wl_mb16_active, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.set_buffer(9, &self.wl_sb32_changed, 0);
                        enc.set_buffer(10, &self.wl_sb32_golden, 0);
                        enc.set_buffer(11, &self.indirect_buf, 0);
                        enc.dispatch_threadgroups(
                            MTLSize::new(sb_golden_count, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );
                        enc.end();
                    }
                    gpu_exec_s += cb.commit_and_wait()?;
                    gpu_wall_s += t_gw2.elapsed().as_secs_f64();
                    self.last_recon_buf_idx = cur_buf_idx;
                }
            } else {
                // Rank top MAX_GLOBAL_MVS = 15 global shifts on CPU (~0.02 ms; skipped when !ran_gmv!)
                let mut max_nz_int = 0u32;
                if ran_gmv {
                    let t_gmv = Instant::now();
                    let qpel_n = if !self.config.enable_qpel || self.config.effort >= 2 {
                        0
                    } else if width >= 2560 {
                        48
                    } else {
                        80
                    };
                    let (n_gmvs, nz_i) = self.rank_global_mvs_into(qpel_n, &mut global_mvs_buf);
                    global_mvs_len = n_gmvs;
                    max_nz_int = nz_i;
                    cpu_gmv_s = t_gmv.elapsed().as_secs_f64();
                }

                let high_churn_fast = (uniforms.enable_flags & EF_REFINE_PASS) == 0
                    && (self.config.high_churn_fast
                        || (total_sbs >= 3600
                            && cb1_sb_changed * 3 >= total_sbs * 2
                            && max_nz_int < 96));
                if high_churn_fast {
                    uniforms.enable_flags = (uniforms.enable_flags & !EF_IBC) | EF_HIGH_CHURN_FAST;
                    uniforms.poor_thresh = (total_sbs / 5).max(poor_thresh) as u32;
                }

                let global_mvs = &global_mvs_buf[..global_mvs_len];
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
                let sparse_in_place = prev0_exclusive
                    && from_bgra
                    && (sb_changed_count + sb_golden_count) <= sparse_cap;
                let use_blit_prev0 = !sparse_in_place && (sb_changed_count * 2 <= total_sbs);
                let prescreen_active_only =
                    !sparse_in_place && use_blit_prev0 && !skip_unchanged_bgr;
                if sparse_in_place {
                    uniforms.enable_flags |= EF_SPARSE_IN_PLACE;
                } else if prescreen_active_only {
                    uniforms.enable_flags |= EF_PRESCREEN_ACTIVE_ONLY;
                }
                uniforms.blit_copied_prev0 = u32::from(use_blit_prev0);
                let eff_poor_thresh = uniforms.poor_thresh as usize;
                let may_have_coarse = sb_changed_count >= eff_poor_thresh;
                let may_run_inter_ibc = self.config.enable_ibc
                    && self.config.effort == 0
                    && !high_churn_fast
                    && (ibc_y_stride == 1 || sb_changed_count >= 6);

                // Clear small control buffers in unified memory while GPU is idle between CB 1 and CB 2
                // (~2.5 us max, so CB 2 only creates a `MTLBlitCommandEncoder` when `use_blit_prev0` copies `recon_dpb`!)
                if sparse_in_place || (use_blit_prev0 && prescreen_active_only) {
                    self.ready_buf.as_mut_slice::<u8>(nblocks).fill(1);
                }
                if may_have_coarse {
                    self.coarse_needed.zero_prefix(total_ct);
                }
                if may_run_inter_ibc {
                    self.ibc_elig.zero_prefix(nblocks);
                    self.row_near.zero_prefix(bh);
                }

                // CB 2: Full Inter Pass 2A -> Dynamic Coarse -> Pass 2B -> Pass 3A -> Pass 3B -> Pass 4 Inter IBC!
                let t_gw2 = Instant::now();
                {
                    let pool = AutoreleasePool::new();
                    let cb = self.ctx.command_buffer(&pool)?;
                    if use_blit_prev0 {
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

                    {
                        let enc = cb.compute_encoder()?;
                        if sparse_in_place {
                            let n_prep = sb_changed_count + sb_golden_count;
                            enc.set_pipeline(&self.psos.pso_sparse_prep);
                            enc.set_buffer(0, &self.recon_dpb, 0);
                            enc.set_buffer(1, &self.sb32_dec, 0);
                            enc.set_buffer(2, &self.wl_sb32_changed, 0);
                            enc.set_buffer(3, &self.wl_sb32_golden, 0);
                            enc.set_buffer(4, &self.counters_buf, 0);
                            enc.set_bytes(5, &uniforms);
                            enc.dispatch_threadgroups(
                                MTLSize::new(n_prep, 1, 1),
                                MTLSize::new(128, 1, 1),
                            );
                        }
                        // Pass 2A prescreen (SkipZero/SkipGolden/GlobalSkip/Solid32 -> wl_sb32_inter + IND_SB32_INTER)
                        enc.set_pipeline(&self.psos.pso_sb32_prescreen);
                        enc.set_buffer(0, &self.src_bgr_dpb, 0);
                        enc.set_buffer(1, &self.cur_ycc, 0);
                        enc.set_buffer(2, &self.recon_dpb, 0);
                        enc.set_buffer(3, &self.ready_buf, 0);
                        enc.set_buffer(4, &self.sb32_dec, 0);
                        enc.set_buffer(5, &self.wl_sb32_inter, 0);
                        enc.set_buffer(6, &self.wl_mb16_active, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.set_buffer(9, &self.wl_sb32_changed, 0);
                        enc.set_buffer(10, &self.wl_sb32_golden, 0);
                        enc.set_buffer(11, &self.indirect_buf, 0);
                        let grid_n = if sparse_in_place {
                            sb_changed_count
                        } else if prescreen_active_only {
                            sb_changed_count + sb_golden_count
                        } else {
                            total_sbs
                        };
                        enc.dispatch_threadgroups(
                            MTLSize::new(grid_n, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );

                        // Inter32 (indirect `IND_SB32_INTER` directly populated by `sb32_prescreen`!)
                        enc.set_pipeline(&self.psos.pso_sb32_inter);
                        enc.set_buffer(0, &self.cur_ycc, 0);
                        enc.set_buffer(1, &self.recon_dpb, 0);
                        enc.set_buffer(2, &self.ready_buf, 0);
                        enc.set_buffer(3, &self.sb32_dec, 0);
                        enc.set_buffer(4, &self.wl_sb32_inter, 0);
                        enc.set_buffer(5, &self.wl_sb32_split, 0);
                        enc.set_buffer(6, &self.coeff_pool, 0);
                        enc.set_buffer(7, &self.counters_buf, 0);
                        enc.set_bytes(8, &uniforms);
                        enc.set_buffer(9, &self.cost_lut_buf, 0);
                        enc.set_buffer(10, &self.indirect_buf, 0);
                        enc.dispatch_threadgroups_indirect(
                            &self.indirect_buf,
                            IND_SB32_INTER,
                            MTLSize::new(32, 1, 1),
                        );

                        // Shared Coarse -> Intra32 -> MB16 -> B8 -> Pass 3A -> Pass 3B -> [Sparse Commit] -> Pass 4 Inter IBC -> Pass 5 Postfilter
                        let sparse_commit_n = if sparse_in_place {
                            Some(sb_changed_count + sb_golden_count)
                        } else {
                            None
                        };
                        let inter_pf = select_filter_mode(self.config.enable_postfilter, qstep);
                        let body_res = self.encode_pass_body_on_encoder(
                            &enc,
                            &uniforms,
                            false,
                            may_have_coarse,
                            may_run_inter_ibc,
                            sparse_commit_n,
                            inter_pf,
                        );
                        enc.end();
                        body_res?;
                    }

                    gpu_exec_s += cb.commit_and_wait()?;
                }
                gpu_wall_s += t_gw2.elapsed().as_secs_f64();
                filter_mode = select_filter_mode(self.config.enable_postfilter, qstep);

                let cnts2 = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
                has_coarse = cnts2[CNT_HAS_COARSE] != 0;
                for (r, slot) in exact_ref_hits.iter_mut().enumerate() {
                    *slot = cnts2[CNT_EXACT_REF_BASE + r] as usize;
                }
                if cnts2[CNT_COEFF_CURSOR] as usize > self.coeff_pool_cap {
                    return Err(format!(
                        "GPU coeff_pool overflow: {} > {}",
                        cnts2[CNT_COEFF_CURSOR], self.coeff_pool_cap
                    ));
                }
                if cnts2[CNT_PAL_CURSOR] as usize > self.pal_pool_cap {
                    return Err(format!(
                        "GPU pal_pool overflow: {} > {}",
                        cnts2[CNT_PAL_CURSOR], self.pal_pool_cap
                    ));
                }
                self.last_recon_buf_idx = if sparse_in_place {
                    prev0_idx
                } else {
                    cur_buf_idx
                };
            }
        }

        // =========================================================================
        // CPU SERIALIZATION (zero-alloc FastRansEncoder) + PatchCache + DPB refresh
        // =========================================================================
        let t_ser = Instant::now();
        let mut refresh_mask =
            self.compute_refresh_mask(is_key, sb_changed_count, total_sbs, &exact_ref_hits);
        if !is_key
            && lossless
            && self.last_sb_non_exact == 0
            && sb_changed_count > 0
            && self.config.enable_golden
        {
            refresh_mask |= 1u8 << GOLDEN_REF;
        }
        let global_mvs = &global_mvs_buf[..global_mvs_len];
        #[cfg(test)]
        if let Some(stale) = self.next_stale_decision.take() {
            self.sb32_dec.as_mut_slice::<GpuSb32Dec>(1)[0] = stale;
        }

        let breakdown = if let Some(slot_lock) = async_slot {
            let mut slot = slot_lock
                .lock()
                .map_err(|_| "poisoned MetalRansSlot mutex".to_string())?;
            self.tokenize_frame_from_gpu_into_slot(
                &mut slot,
                width,
                height,
                is_key,
                has_coarse,
                filter_mode,
                sb_changed_count,
                sb_golden_count,
                refresh_mask,
                qstep,
                chroma_qstep,
                global_mvs,
                compute_breakdown,
            )
        } else {
            let mut sync_slot = std::mem::take(&mut self.sync_slot);
            let bd = self.tokenize_frame_from_gpu_into_slot(
                &mut sync_slot,
                width,
                height,
                is_key,
                has_coarse,
                filter_mode,
                sb_changed_count,
                sb_golden_count,
                refresh_mask,
                qstep,
                chroma_qstep,
                global_mvs,
                compute_breakdown,
            );
            if self.bad_blocks == 0 {
                let pool = &mut self.strip_pool;
                sync_slot.finish_with(&mut self.sync_rans_scratch, |n, ctx, f| {
                    pool.dispatch(n, ctx, f)
                });
            }
            self.sync_slot = sync_slot;
            bd
        };
        let cpu_serialize_s = t_ser.elapsed().as_secs_f64();
        // Fail the frame before the patch cache and references take it: the caller starts over on a
        // key frame, which resets both.
        if self.bad_blocks > 0 {
            return Err(format!(
                "GPU left {} blocks without a valid decision",
                self.bad_blocks
            ));
        }

        // Deterministic end-of-frame PatchCache update (exact mirror of DecoderSession!)
        let t_cache = Instant::now();
        if self.config.enable_patch_cache && !self.cache_inserts.is_empty() {
            // `par_tree` pre-sorts each `64`-px `SB64` row band in parallel on P-cores (disjoint
            // `y` ranges, so concatenation is already globally `(y, x)`-sorted); only single-thread
            // frames need a zero-alloc `sort_unstable_by_key` (distinct block coordinates).
            if !self.cache_inserts.is_sorted_by_key(|&(x, y)| (y, x)) {
                self.cache_inserts.sort_unstable_by_key(|&(x, y)| (y, x));
            }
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
        self.last_sb_changed_count = sb_changed_count;
        self.frame_index += 1;

        let info = MetalEncodeFastInfo {
            is_key,
            q_used: self.config.q,
            sb_changed: sb_changed_count as u32,
            sb_total: total_sbs as u32,
            sb_non_exact: self.last_sb_non_exact,
            refine_ran: (uniforms.enable_flags & EF_REFINE_PASS) != 0,
            refine_sweep_open: self.refine_sweep_open,
            timing: MetalEncodeTiming {
                upload_s,
                gpu_wall_s,
                gpu_exec_s,
                cpu_gmv_s,
                cpu_serialize_s,
                cache_update_s,
                total_s: t_total.elapsed().as_secs_f64(),
            },
        };
        Ok((info, breakdown))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_pass_body_on_encoder(
        &self,
        enc: &MetalComputeEncoder<'_>,
        uniforms: &EncodeUniforms,
        is_key: bool,
        may_have_coarse: bool,
        run_ibc: bool,
        sparse_commit_count: Option<usize>,
        filter_mode: FilterMode,
    ) -> Result<(), String> {
        if is_key {
            enc.set_pipeline(&self.psos.pso_sb32_intra);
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
            enc.set_buffer(14, &self.cost_lut_buf, 0);
            enc.set_buffer(15, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_SB32_INTRA,
                MTLSize::new(32, 1, 1),
            );
        } else if may_have_coarse {
            enc.set_pipeline(&self.psos.pso_prep_coarse);
            enc.set_buffer(0, &self.counters_buf, 0);
            enc.set_buffer(1, &self.indirect_buf, 0);
            enc.set_bytes(2, uniforms);
            enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

            enc.set_pipeline(&self.psos.pso_clear_coarse);
            enc.set_buffer(0, &self.coarse_y, 0);
            enc.set_buffer(1, &self.coarse_co, 0);
            enc.set_buffer(2, &self.coarse_cg, 0);
            enc.set_bytes(3, uniforms);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_CLEAR_COARSE,
                MTLSize::new(64, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_mark_coarse);
            enc.set_buffer(0, &self.wl_sb32_split, 0);
            enc.set_buffer(1, &self.coarse_needed, 0);
            enc.set_buffer(2, &self.counters_buf, 0);
            enc.set_bytes(3, uniforms);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_MARK_COARSE,
                MTLSize::new(64, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_expand_mb16);
            enc.set_buffer(0, &self.wl_sb32_split, 0);
            enc.set_buffer(1, &self.wl_mb16_active, 0);
            enc.set_buffer(2, &self.counters_buf, 0);
            enc.set_bytes(3, uniforms);
            enc.set_buffer(4, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_EXPAND_MB16,
                MTLSize::new(64, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_encode_coarse);
            enc.set_buffer(0, &self.cur_ycc, 0);
            enc.set_buffer(1, &self.coarse_needed, 0);
            enc.set_buffer(2, &self.coarse_dec, 0);
            enc.set_buffer(3, &self.coarse_y, 0);
            enc.set_buffer(4, &self.coarse_co, 0);
            enc.set_buffer(5, &self.coarse_cg, 0);
            enc.set_buffer(6, &self.coeff_pool, 0);
            enc.set_buffer(7, &self.counters_buf, 0);
            enc.set_bytes(8, uniforms);
            enc.set_buffer(9, &self.cost_lut_buf, 0);
            enc.set_buffer(10, &self.src_bgr_dpb, 0);
            enc.set_buffer(11, &self.sb32_dec, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_ENCODE_COARSE,
                MTLSize::new(32, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_sb32_intra);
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
            enc.set_buffer(14, &self.cost_lut_buf, 0);
            enc.set_buffer(15, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_SB32_INTRA,
                MTLSize::new(32, 1, 1),
            );
        } else {
            enc.set_pipeline(&self.psos.pso_expand_mb16);
            enc.set_buffer(0, &self.wl_sb32_split, 0);
            enc.set_buffer(1, &self.wl_mb16_active, 0);
            enc.set_buffer(2, &self.counters_buf, 0);
            enc.set_bytes(3, uniforms);
            enc.set_buffer(4, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_EXPAND_MB16,
                MTLSize::new(64, 1, 1),
            );
        }

        // Pass 2B: MB16 (indirect `IND_MB16_PASS2B` directly populated by producers!)
        enc.set_pipeline(&self.psos.pso_mb16_pass2b);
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
        enc.set_buffer(14, &self.cost_lut_buf, 0);
        enc.set_buffer(15, &self.indirect_buf, 0);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_MB16_PASS2B,
            MTLSize::new(MB16_TG, 1, 1),
        );

        // Pass 2B: B8 (indirect `IND_B8_PASS2B` directly populated by `mb16_pass2b`!)
        enc.set_pipeline(&self.psos.pso_b8_pass2b);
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
        enc.set_buffer(20, &self.cost_lut_buf, 0);
        enc.set_buffer(21, &self.indirect_buf, 0);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_B8_PASS2B,
            MTLSize::new(32, 1, 1),
        );

        // Pass 3A (inter + !has_coarse only; 0 TGs automatically when has_coarse == 1!)
        if !is_key {
            enc.set_pipeline(&self.psos.pso_route_def);
            enc.set_buffer(0, &self.wl_mb16_active, 0);
            enc.set_buffer(1, &self.mb16_dec, 0);
            enc.set_buffer(2, &self.b8_dec, 0);
            enc.set_buffer(3, &self.wl_mb16_intra, 0);
            enc.set_buffer(4, &self.wl_b8_even_intra, 0);
            enc.set_buffer(5, &self.wl_b8_odd, 0);
            enc.set_buffer(6, &self.counters_buf, 0);
            enc.set_bytes(7, uniforms);
            enc.set_buffer(8, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_ROUTE_DEFERRED,
                MTLSize::new(64, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_p3a_mb16);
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
            enc.set_buffer(11, &self.cost_lut_buf, 0);
            enc.set_buffer(12, &self.indirect_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_PASS3A_MB16,
                MTLSize::new(MB16_TG, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_p3a_even8);
            enc.set_buffer(0, &self.cur_ycc, 0);
            enc.set_buffer(1, &self.recon_dpb, 0);
            enc.set_buffer(2, &self.ready_buf, 0);
            enc.set_buffer(3, &self.b8_dec, 0);
            enc.set_buffer(4, &self.wl_b8_even_intra, 0);
            enc.set_buffer(5, &self.coeff_pool, 0);
            enc.set_buffer(6, &self.counters_buf, 0);
            enc.set_bytes(7, uniforms);
            enc.set_buffer(8, &self.cost_lut_buf, 0);
            enc.dispatch_threadgroups_indirect(
                &self.indirect_buf,
                IND_PASS3A_EVEN8,
                MTLSize::new(32, 1, 1),
            );

            enc.set_pipeline(&self.psos.pso_p3a_mark_ready);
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
        enc.set_pipeline(&self.psos.pso_p3b_odd8);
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
        enc.set_buffer(13, &self.cost_lut_buf, 0);
        enc.dispatch_threadgroups_indirect(
            &self.indirect_buf,
            IND_PASS3B_ODD8,
            MTLSize::new(32, 1, 1),
        );

        // Sparse in-place commit: copy changed + SkipGolden SBs cur -> prev0 BEFORE Pass 4 Inter IBC
        let mut u_ibc = *uniforms;
        if let Some(n_commit) = sparse_commit_count {
            enc.set_pipeline(&self.psos.pso_sparse_commit);
            enc.set_buffer(0, &self.recon_dpb, 0);
            enc.set_buffer(1, &self.src_bgr_dpb, 0);
            enc.set_buffer(2, &self.wl_sb32_changed, 0);
            enc.set_buffer(3, &self.wl_sb32_golden, 0);
            enc.set_buffer(4, &self.counters_buf, 0);
            enc.set_bytes(5, uniforms);
            enc.dispatch_threadgroups(MTLSize::new(n_commit, 1, 1), MTLSize::new(128, 1, 1));
            u_ibc.cur_recon_idx = uniforms.prev0_recon_idx;
        }

        // Pass 4: Key IBC commit OR Inter O(1) Pin-Drop IBC
        if self.config.enable_ibc && run_ibc {
            if is_key {
                enc.set_pipeline(self.psos.pso_p4_key_ibc()?);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.b8_dec, 0);
                enc.set_buffer(3, &self.wl_b8_ibc, 0);
                enc.set_buffer(4, &self.ibc_mv_freq, 0);
                enc.set_buffer(5, &self.coeff_pool, 0);
                enc.set_buffer(6, &self.counters_buf, 0);
                enc.set_bytes(7, uniforms);
                enc.set_buffer(8, &self.cost_lut_buf, 0);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_PASS4_IBC,
                    MTLSize::new(32, 1, 1),
                );
            } else {
                enc.set_pipeline(self.psos.pso_inter_ibc_elig()?);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.sb32_dec, 0);
                enc.set_buffer(2, &self.mb16_dec, 0);
                enc.set_buffer(3, &self.b8_dec, 0);
                enc.set_buffer(4, &self.ibc_elig, 0);
                enc.set_buffer(5, &self.row_near, 0);
                enc.set_buffer(6, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, &u_ibc);
                enc.set_buffer(9, &self.wl_mb16_active, 0);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_ELIG,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(self.psos.pso_prep_inter_ibc()?);
                enc.set_buffer(0, &self.counters_buf, 0);
                enc.set_buffer(1, &self.indirect_buf, 0);
                enc.set_bytes(2, &u_ibc);
                enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));

                enc.set_pipeline(self.psos.pso_clear_inter_ibc()?);
                enc.set_buffer(0, &self.ibc_exact_ht, 0);
                enc.set_buffer(1, &self.ibc_coarse_ht, 0);
                enc.set_buffer(2, &self.ibc_pinned, 0);
                enc.set_buffer(3, &self.ibc_mv_freq, 0);
                enc.set_bytes(4, &u_ibc);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_CLEAR,
                    MTLSize::new(256, 1, 1),
                );

                enc.set_pipeline(self.psos.pso_inter_ibc_hash()?);
                enc.set_buffer(0, &self.recon_dpb, 0);
                enc.set_buffer(1, &self.ibc_elig, 0);
                enc.set_buffer(2, &self.row_near, 0);
                enc.set_buffer(3, &self.ibc_exact_ht, 0);
                enc.set_buffer(4, &self.ibc_coarse_ht, 0);
                enc.set_bytes(5, &u_ibc);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_HASH,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(self.psos.pso_inter_ibc_query()?);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(3, &self.ibc_elig, 0);
                enc.set_buffer(4, &self.ibc_exact_ht, 0);
                enc.set_buffer(5, &self.ibc_coarse_ht, 0);
                enc.set_buffer(6, &self.ibc_cand_mv, 0);
                enc.set_buffer(7, &self.ibc_pinned, 0);
                enc.set_buffer(8, &self.counters_buf, 0);
                enc.set_bytes(9, &u_ibc);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_QUERY,
                    MTLSize::new(64, 1, 1),
                );

                enc.set_pipeline(self.psos.pso_inter_ibc_drop()?);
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

                enc.set_pipeline(self.psos.pso_inter_ibc_commit()?);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.b8_dec, 0);
                enc.set_buffer(3, &self.wl_b8_ibc_elig, 0);
                enc.set_buffer(4, &self.ibc_cand_mv, 0);
                enc.set_buffer(5, &self.ibc_mv_freq, 0);
                enc.set_buffer(6, &self.coeff_pool, 0);
                enc.set_buffer(7, &self.counters_buf, 0);
                enc.set_bytes(8, &u_ibc);
                enc.set_buffer(9, &self.cost_lut_buf, 0);
                enc.dispatch_threadgroups_indirect(
                    &self.indirect_buf,
                    IND_INTER_IBC_COMMIT,
                    MTLSize::new(32, 1, 1),
                );
            }
        }

        // Pass 5: Parallel Post-Filter (exact bit-for-bit mirror of `filter.rs` & `gsc4_decode.metal`)
        let pf_strength = (u_ibc.qstep / 4).clamp(1, 48);
        if filter_mode != FilterMode::None && pf_strength >= 2 {
            let bw = u_ibc.bw as usize;
            let bh = u_ibc.bh as usize;
            let bw_full = (u_ibc.width as usize) / 8;
            let bh_full = (u_ibc.height as usize) / 8;
            enc.set_pipeline(&self.psos.pso_build_allow_filter);
            enc.set_buffer(0, &self.sb32_dec, 0);
            enc.set_buffer(1, &self.mb16_dec, 0);
            enc.set_buffer(2, &self.b8_dec, 0);
            enc.set_buffer(3, &self.allow_filter_buf, 0);
            enc.set_bytes(4, &u_ibc);
            enc.dispatch_threads(MTLSize::new(bw, bh, 1), MTLSize::new(16, 8, 1));

            if bw_full >= 2 && bh_full >= 2 {
                enc.set_pipeline(&self.psos.pso_deblock_v);
                enc.set_buffer(0, &self.recon_dpb, 0);
                enc.set_buffer(1, &self.allow_filter_buf, 0);
                enc.set_bytes(2, &u_ibc);
                enc.dispatch_threads(
                    MTLSize::new(bw_full - 1, bh_full * 8, 3),
                    MTLSize::new(8, 8, 1),
                );

                enc.set_pipeline(&self.psos.pso_deblock_h);
                enc.set_buffer(0, &self.recon_dpb, 0);
                enc.set_buffer(1, &self.allow_filter_buf, 0);
                enc.set_bytes(2, &u_ibc);
                enc.dispatch_threads(
                    MTLSize::new(bw_full * 8, bh_full - 1, 3),
                    MTLSize::new(8, 8, 1),
                );
            }

            if filter_mode == FilterMode::DeblockAndDering
                && u_ibc.width >= 4
                && u_ibc.height >= 4
                && bw_full > 0
                && bh_full > 0
            {
                enc.set_pipeline(self.psos.pso_copy_dering_src()?);
                enc.set_buffer(0, &self.recon_dpb, 0);
                enc.set_buffer(1, &self.cur_ycc, 0);
                enc.set_buffer(2, &self.allow_filter_buf, 0);
                enc.set_bytes(3, &u_ibc);
                enc.dispatch_threadgroups(
                    MTLSize::new(bw.div_ceil(4), bh.div_ceil(2), 1),
                    MTLSize::new(256, 1, 1),
                );

                enc.set_pipeline(self.psos.pso_dering()?);
                enc.set_buffer(0, &self.cur_ycc, 0);
                enc.set_buffer(1, &self.recon_dpb, 0);
                enc.set_buffer(2, &self.allow_filter_buf, 0);
                enc.set_bytes(3, &u_ibc);
                enc.dispatch_threadgroups(
                    MTLSize::new(bw_full.div_ceil(4), bh_full.div_ceil(2), 1),
                    MTLSize::new(256, 1, 1),
                );
            }
        }
        Ok(())
    }

    fn rank_global_mvs_into(
        &mut self,
        qpel_n: usize,
        out: &mut [(u8, i16, i16); MAX_GLOBAL_MVS],
    ) -> (usize, u32) {
        let keys = self.gmv_vote_keys.as_slice::<u32>(GMV_VOTE_SIZE);
        let counts = self.gmv_vote_counts.as_slice::<u32>(GMV_VOTE_SIZE);
        for list in &mut self.gmv_per_ref {
            list.clear();
        }
        self.gmv_ranked.clear();
        let mut max_nz_int = 0u32;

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
            if ridx != 0 || dx != 0 || dy != 0 {
                max_nz_int = max_nz_int.max(c);
            }
            self.gmv_per_ref[ridx].push(((dx, dy), c));
        }

        for (ridx, list) in self.gmv_per_ref.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let recency_bonus = (NUM_REFS.saturating_sub(ridx)) as u32 * 4;
            for &((dx, dy), c) in list.iter().take(4) {
                let score = c * 16 + if c >= 12 { 600 } else { 0 } + recency_bonus;
                self.gmv_ranked.push(((ridx as u8, dx * 4, dy * 4), score));
            }
        }

        // Add qpel votes from 48/80-sample 16x16 search on prev0 using stack arrays (zero allocs!)
        let qvotes_gpu = self.gmv_qpel_out.as_slice::<GpuQpelVote>(qpel_n);
        let mut raw_q = [(0i16, 0i16); 80];
        let mut raw_q_len = 0usize;
        for v in qvotes_gpu {
            if v.valid != 0 && raw_q_len < raw_q.len() {
                raw_q[raw_q_len] = (v.qx, v.qy);
                raw_q_len += 1;
            }
        }
        raw_q[..raw_q_len].sort_unstable();
        let mut qranked = [((0i16, 0i16), 0u32); 80];
        let mut qranked_len = 0usize;
        let mut idx = 0usize;
        while idx < raw_q_len {
            let cur = raw_q[idx];
            let mut run = 1u32;
            while idx + (run as usize) < raw_q_len && raw_q[idx + (run as usize)] == cur {
                run += 1;
            }
            let score = run * 20;
            if score >= 40 {
                qranked[qranked_len] = (cur, score);
                qranked_len += 1;
            }
            idx += run as usize;
        }
        qranked[..qranked_len].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &((qx, qy), score) in qranked[..qranked_len].iter().take(6) {
            if !self.gmv_ranked.iter().any(|&(k, _)| k == (0, qx, qy)) {
                self.gmv_ranked.push(((0, qx, qy), score));
            }
        }

        self.gmv_ranked
            .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let n = self.gmv_ranked.len().min(MAX_GLOBAL_MVS);
        for (dst, &(mv, _)) in out[..n].iter_mut().zip(self.gmv_ranked.iter().take(n)) {
            *dst = mv;
        }
        (n, max_nz_int)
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
                // Only mirror LAST into `last_stream_slot` on large-change motion frames;
                // keeping slot 0 exclusive on sparse scroll frames enables `sparse_in_place`
                // and `EF_SKIP_UNCHANGED_BGR` (and avoids wasting slot 1 as a duplicate of slot 0).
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
    fn tokenize_frame_from_gpu_into_slot(
        &mut self,
        slot: &mut MetalRansSlot,
        width: usize,
        height: usize,
        is_key: bool,
        has_coarse: bool,
        filter_mode: FilterMode,
        sb_changed_count: usize,
        sb_golden_count: usize,
        refresh_mask: u8,
        qstep: i32,
        chroma_qstep: i32,
        global_mvs: &[(u8, i16, i16)],
        compute_breakdown: bool,
    ) -> FrameModeBreakdown {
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

        let cnts_slice = self.counters_buf.as_slice::<u32>(NUM_COUNTERS);
        let coeff_cursor = (cnts_slice[CNT_COEFF_CURSOR] as usize).min(self.coeff_pool_cap);
        let key_ibc_count = cnts_slice[CNT_WL_B8_IBC] as usize;
        let ibc_elig_count = cnts_slice[CNT_WL_B8_IBC_ELIG] as usize;
        slot.flat_syms.clear();
        self.flat_counts.fill(0);
        self.cache_inserts.clear();
        slot.out_bytes.clear();
        slot.tree_rows_used = 0;
        slot.coarse_rows_used = 0;
        slot.static_done = false;
        self.bad_blocks = 0;

        let mut breakdown = FrameModeBreakdown {
            global_mvs: if compute_breakdown {
                global_mvs.to_vec()
            } else {
                Vec::new()
            },
            filter_mode: filter_mode as u8,
            ..Default::default()
        };

        // Static inter frame fast path: all SB32s are SkipZero, zero GPU buffer reads needed!
        if !is_key && !has_coarse && sb_changed_count == 0 && sb_golden_count == 0 {
            let n_sb64 = sb64_cols * sb64_rows;
            let sym_id = CTX_FLAT_OFF[CTX_SB64_MODE];
            slot.flat_syms.resize(n_sb64, sym_id);
            self.flat_counts[sym_id as usize] = n_sb64 as u64;
            breakdown.sb32_skip = total_sbs;
            slot.out_bytes.extend_from_slice(MAGIC);
            slot.out_bytes
                .extend_from_slice(&(width as u16).to_le_bytes());
            slot.out_bytes
                .extend_from_slice(&(height as u16).to_le_bytes());
            let flags = (FilterMode::None as u8) << 1;
            slot.out_bytes.push(flags);
            slot.out_bytes.push(refresh_mask);
            slot.out_bytes
                .extend_from_slice(&(qstep as u16).to_le_bytes());
            slot.out_bytes
                .extend_from_slice(&(chroma_qstep as u16).to_le_bytes());
            slot.out_bytes.push(0u8); // global_mvs
            slot.out_bytes.push(0u8); // ibc_palette
            self.rans_enc
                .encode_flat_into(&slot.flat_syms, &self.flat_counts, &mut slot.out_bytes);
            slot.static_done = true;
            return breakdown;
        }

        let sb32s = self.sb32_dec.as_slice::<GpuSb32Dec>(total_sbs);
        let mb16s = self.mb16_dec.as_slice::<GpuMb16Dec>(mb_cols * mb_rows);
        let b8s = self.b8_dec.as_slice::<GpuB8Dec>(bw * bh);
        let coeffs = self.coeff_pool.as_slice::<i16>(self.coeff_pool_cap);
        let pals = self
            .pal_pool
            .as_slice::<GpuPalettePayload>(self.pal_pool_cap);
        let coarse_decs = self.coarse_dec.as_slice::<GpuCoarseDec>(total_ct);

        // Build `ibc_palette` directly from the GPU's exact IBC worklists (`wl_b8_ibc` on keyframes,
        // `wl_b8_ibc_elig` on inter frames) using reusable sorted scratch buffers (`INV-7` zero allocs!).
        self.ibc_mvs_scratch.clear();
        self.ibc_ranked_scratch.clear();
        if self.config.enable_ibc {
            if is_key {
                if key_ibc_count >= 2 {
                    let ibc_wl = self.wl_b8_ibc.as_slice::<u32>(key_ibc_count);
                    for &bi_u32 in ibc_wl {
                        let b8 = &b8s[bi_u32 as usize];
                        if b8.kind == B8_IBC {
                            self.ibc_mvs_scratch.push((b8.mv_dx, b8.mv_dy));
                        }
                    }
                }
            } else if ibc_elig_count >= 2 {
                let elig_wl = self.wl_b8_ibc_elig.as_slice::<u32>(ibc_elig_count);
                for &bi_u32 in elig_wl {
                    let b8 = &b8s[bi_u32 as usize];
                    if b8.kind == B8_IBC {
                        self.ibc_mvs_scratch.push((b8.mv_dx, b8.mv_dy));
                    }
                }
            }
        }
        self.ibc_mvs_scratch.sort_unstable();
        let mut mi = 0usize;
        while mi < self.ibc_mvs_scratch.len() {
            let cur = self.ibc_mvs_scratch[mi];
            let mut cnt = 1u32;
            while mi + (cnt as usize) < self.ibc_mvs_scratch.len()
                && self.ibc_mvs_scratch[mi + (cnt as usize)] == cur
            {
                cnt += 1;
            }
            if cnt >= 2 {
                self.ibc_ranked_scratch.push((cur, cnt));
            }
            mi += cnt as usize;
        }
        self.ibc_ranked_scratch
            .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut ibc_palette_buf = [(0i16, 0i16); MAX_IBC_PALETTE];
        let ibc_pal_len = self.ibc_ranked_scratch.len().min(MAX_IBC_PALETTE);
        for (dst, &(mv, _)) in ibc_palette_buf[..ibc_pal_len]
            .iter_mut()
            .zip(self.ibc_ranked_scratch.iter().take(ibc_pal_len))
        {
            *dst = mv;
        }
        let ibc_palette = &ibc_palette_buf[..ibc_pal_len];

        let ct_words = if has_coarse { total_ct.div_ceil(64) } else { 0 };
        if has_coarse {
            self.coarse_keep_bits.clear();
            self.coarse_keep_bits.resize(ct_words, 0);
        }

        // 1. Emit SB64 -> SB32 -> MB16 -> B8 tree tokens AND fuse `coarse_keep_bits` halo marking
        //    via lock-free per-SB64-row work-stealing across `StripWorkerPool`! Dynamic 1-row
        //    granularity eliminates middle-of-screen window/photo load imbalance while preserving
        //    100% deterministic row order `0..sb64_rows`.
        let has_globals = !global_mvs.is_empty();
        let limits = DecisionLimits {
            is_key,
            has_coarse,
            global_mvs: global_mvs.len(),
            cache_slots: self.cache.count,
            coeffs: coeffs.len(),
        };
        let par_tree =
            (has_coarse || coeff_cursor >= 4_096 || sb_changed_count >= 256) && sb64_rows >= 4;
        if par_tree {
            if slot.row_syms.len() < sb64_rows {
                slot.row_syms.resize_with(sb64_rows, Vec::new);
            }
            if self.row_inserts.len() < sb64_rows {
                self.row_inserts.resize_with(sb64_rows, Vec::new);
            }
            for s in &mut slot.row_syms[..sb64_rows] {
                s.clear();
            }
            for ins in &mut self.row_inserts[..sb64_rows] {
                ins.clear();
            }
            let max_workers = self.strip_pool.max_threads();
            let n_threads = if has_coarse || coeff_cursor >= 32_768 {
                max_workers
            } else {
                4.min(max_workers)
            }
            .min(sb64_rows);
            let next_row = AtomicUsize::new(0);
            let bad_blocks = AtomicUsize::new(0);
            let mut strip_counts = [[0u64; TOTAL_FLAT_SYMS]; MAX_STRIP_THREADS];
            let mut strip_bds: [FrameModeBreakdown; MAX_STRIP_THREADS] =
                std::array::from_fn(|_| FrameModeBreakdown::default());
            let mut strip_keep_stack = [[0u64; 128]; MAX_STRIP_THREADS];
            let mut strip_keep_heap: [Vec<u64>; MAX_STRIP_THREADS] =
                std::array::from_fn(|_| Vec::new());

            struct TreeStealCtx<'a> {
                next_row: &'a AtomicUsize,
                bad_blocks: &'a AtomicUsize,
                sb64_rows: usize,
                sb64_cols: usize,
                sb_cols: usize,
                sb_rows: usize,
                mb_cols: usize,
                c_cols: usize,
                ct_words: usize,
                bw: usize,
                bh: usize,
                has_coarse: bool,
                has_globals: bool,
                limits: DecisionLimits,
                enable_patch_cache: bool,
                sb32s: &'a [GpuSb32Dec],
                mb16s: &'a [GpuMb16Dec],
                b8s: &'a [GpuB8Dec],
                coeffs: &'a [i16],
                pals: &'a [GpuPalettePayload],
                ibc_palette: &'a [(i16, i16)],
                row_syms_ptr: *mut Vec<u16>,
                row_ins_ptr: *mut Vec<(usize, usize)>,
                strip_counts_ptr: *mut [u64; TOTAL_FLAT_SYMS],
                strip_bds_ptr: *mut FrameModeBreakdown,
                strip_keep_stack_ptr: *mut [u64; 128],
                strip_keep_heap_ptr: *mut Vec<u64>,
            }

            fn run_tree_worker(raw: *const (), t: usize) {
                let ctx = unsafe { &*(raw as *const TreeStealCtx<'_>) };
                let local_cnts = unsafe { &mut *ctx.strip_counts_ptr.add(t) };
                let local_bd = unsafe { &mut *ctx.strip_bds_ptr.add(t) };
                let mut local_keep_stack = [0u64; 128];
                let mut local_keep_heap = Vec::new();
                if ctx.ct_words > 128 {
                    local_keep_heap.resize(ctx.ct_words, 0);
                }
                loop {
                    let r = ctx.next_row.fetch_add(1, Ordering::Relaxed);
                    if r >= ctx.sb64_rows {
                        break;
                    }
                    let syms_slot = unsafe { &mut *ctx.row_syms_ptr.add(r) };
                    let ins_slot = unsafe { &mut *ctx.row_ins_ptr.add(r) };
                    let mut local_syms = std::mem::take(syms_slot);
                    let mut local_ins = std::mem::take(ins_slot);
                    let local_keep: &mut [u64] = if ctx.ct_words == 0 {
                        &mut []
                    } else if ctx.ct_words <= 128 {
                        &mut local_keep_stack[..ctx.ct_words]
                    } else {
                        &mut local_keep_heap
                    };
                    let mut em = FlatEmitter {
                        syms: &mut local_syms,
                        counts: local_cnts,
                    };
                    let bad = emit_sb64_row_range(
                        r,
                        r + 1,
                        ctx.sb64_cols,
                        ctx.sb_cols,
                        ctx.sb_rows,
                        ctx.mb_cols,
                        ctx.c_cols,
                        ctx.bw,
                        ctx.bh,
                        ctx.has_coarse,
                        ctx.has_globals,
                        ctx.limits,
                        ctx.sb32s,
                        ctx.mb16s,
                        ctx.b8s,
                        ctx.coeffs,
                        ctx.pals,
                        ctx.ibc_palette,
                        &mut em,
                        local_bd,
                        &mut local_ins,
                        local_keep,
                    );
                    if bad > 0 {
                        ctx.bad_blocks.fetch_add(bad, Ordering::Relaxed);
                    }
                    if ctx.enable_patch_cache && local_ins.len() > 1 {
                        local_ins.sort_unstable_by_key(|&(x, y)| (y, x));
                    }
                    *syms_slot = local_syms;
                    *ins_slot = local_ins;
                }
                if ctx.ct_words > 0 {
                    if ctx.ct_words <= 128 {
                        let ks_slot = unsafe { &mut *ctx.strip_keep_stack_ptr.add(t) };
                        ks_slot[..ctx.ct_words].copy_from_slice(&local_keep_stack[..ctx.ct_words]);
                    } else {
                        let kh_slot = unsafe { &mut *ctx.strip_keep_heap_ptr.add(t) };
                        *kh_slot = local_keep_heap;
                    }
                }
            }

            let task_ctx = TreeStealCtx {
                next_row: &next_row,
                bad_blocks: &bad_blocks,
                sb64_rows,
                sb64_cols,
                sb_cols,
                sb_rows,
                mb_cols,
                c_cols,
                ct_words,
                bw,
                bh,
                has_coarse,
                has_globals,
                limits,
                enable_patch_cache: self.config.enable_patch_cache,
                sb32s,
                mb16s,
                b8s,
                coeffs,
                pals,
                ibc_palette,
                row_syms_ptr: slot.row_syms.as_mut_ptr(),
                row_ins_ptr: self.row_inserts.as_mut_ptr(),
                strip_counts_ptr: strip_counts.as_mut_ptr(),
                strip_bds_ptr: strip_bds.as_mut_ptr(),
                strip_keep_stack_ptr: strip_keep_stack.as_mut_ptr(),
                strip_keep_heap_ptr: strip_keep_heap.as_mut_ptr(),
            };
            self.strip_pool.dispatch(
                n_threads,
                (&task_ctx as *const TreeStealCtx<'_>).cast(),
                run_tree_worker,
            );
            self.bad_blocks = bad_blocks.into_inner();

            if self.config.enable_patch_cache {
                for r in 0..sb64_rows {
                    self.cache_inserts.extend_from_slice(&self.row_inserts[r]);
                }
            }
            for t in 0..n_threads {
                for k in 0..TOTAL_FLAT_SYMS {
                    self.flat_counts[k] += strip_counts[t][k];
                }
                if compute_breakdown {
                    add_breakdown(&mut breakdown, &strip_bds[t]);
                }
            }
            if has_coarse {
                if ct_words <= 128 {
                    for strip_k in &strip_keep_stack[..n_threads] {
                        for (dst, &src) in
                            self.coarse_keep_bits.iter_mut().zip(&strip_k[..ct_words])
                        {
                            *dst |= src;
                        }
                    }
                } else {
                    for strip_k in &strip_keep_heap[..n_threads] {
                        for (dst, &src) in self.coarse_keep_bits.iter_mut().zip(strip_k) {
                            *dst |= src;
                        }
                    }
                }
            }
        } else if has_coarse {
            if slot.row_syms.is_empty() {
                slot.row_syms.push(Vec::new());
            }
            slot.row_syms[0].clear();
            let mut em = FlatEmitter {
                syms: &mut slot.row_syms[0],
                counts: &mut self.flat_counts,
            };
            self.bad_blocks = emit_sb64_row_range(
                0,
                sb64_rows,
                sb64_cols,
                sb_cols,
                sb_rows,
                mb_cols,
                c_cols,
                bw,
                bh,
                true,
                has_globals,
                limits,
                sb32s,
                mb16s,
                b8s,
                coeffs,
                pals,
                ibc_palette,
                &mut em,
                &mut breakdown,
                &mut self.cache_inserts,
                &mut self.coarse_keep_bits,
            );
        } else {
            let mut em = FlatEmitter {
                syms: &mut slot.flat_syms,
                counts: &mut self.flat_counts,
            };
            self.bad_blocks = emit_sb64_row_range(
                0,
                sb64_rows,
                sb64_cols,
                sb_cols,
                sb_rows,
                mb_cols,
                c_cols,
                bw,
                bh,
                false,
                has_globals,
                limits,
                sb32s,
                mb16s,
                b8s,
                coeffs,
                pals,
                ibc_palette,
                &mut em,
                &mut breakdown,
                &mut self.cache_inserts,
                &mut [],
            );
        }

        // 2. Emit Coarse Layer tokens (pruned to `eff_has_coarse = false` on inter frames that
        //    emitted zero Intra blocks, saving all `CTX_COARSE_ACTIVE` flags!).
        let eff_has_coarse =
            is_key || (has_coarse && self.coarse_keep_bits.iter().any(|&w| w != 0));
        let par_coarse = eff_has_coarse && c_rows >= 8;
        if par_coarse {
            if slot.coarse_row_syms.len() < c_rows {
                slot.coarse_row_syms.resize_with(c_rows, Vec::new);
            }
            for s in &mut slot.coarse_row_syms[..c_rows] {
                s.clear();
            }
            let n_cthreads = self.strip_pool.max_threads().min(c_rows);
            let next_crow = AtomicUsize::new(0);
            let mut c_counts = [[0u64; TOTAL_FLAT_SYMS]; MAX_STRIP_THREADS];

            struct CoarseStealCtx<'a> {
                next_crow: &'a AtomicUsize,
                c_rows: usize,
                c_cols: usize,
                coarse_decs: &'a [GpuCoarseDec],
                coarse_keep_bits: &'a [u64],
                coeffs: &'a [i16],
                coarse_syms_ptr: *mut Vec<u16>,
                c_counts_ptr: *mut [u64; TOTAL_FLAT_SYMS],
            }

            fn run_coarse_worker(raw: *const (), t: usize) {
                let ctx = unsafe { &*(raw as *const CoarseStealCtx<'_>) };
                let local_cnts = unsafe { &mut *ctx.c_counts_ptr.add(t) };
                let mut mag_scratch = [0u8; 81];
                loop {
                    let cy = ctx.next_crow.fetch_add(1, Ordering::Relaxed);
                    if cy >= ctx.c_rows {
                        break;
                    }
                    let syms_slot = unsafe { &mut *ctx.coarse_syms_ptr.add(cy) };
                    let mut local_syms = std::mem::take(syms_slot);
                    let mut em = FlatEmitter {
                        syms: &mut local_syms,
                        counts: local_cnts,
                    };
                    let row_start = cy * ctx.c_cols;
                    for i in row_start..row_start + ctx.c_cols {
                        let ct = &ctx.coarse_decs[i];
                        let active =
                            ct.active != 0 && ((ctx.coarse_keep_bits[i >> 6] >> (i & 63)) & 1) != 0;
                        em.push(CTX_COARSE_ACTIVE, u8::from(active));
                        if active {
                            emit_coeff_from_pool_const::<8, 64, 2, 4, 9, false>(
                                &mut em,
                                ctx.coeffs,
                                ct.off_y,
                                &mut mag_scratch,
                            );
                            emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                                &mut em,
                                ctx.coeffs,
                                ct.off_co,
                                &mut mag_scratch,
                            );
                            emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                                &mut em,
                                ctx.coeffs,
                                ct.off_cg,
                                &mut mag_scratch,
                            );
                        }
                    }
                    *syms_slot = local_syms;
                }
            }

            let c_ctx = CoarseStealCtx {
                next_crow: &next_crow,
                c_rows,
                c_cols,
                coarse_decs,
                coarse_keep_bits: &self.coarse_keep_bits,
                coeffs,
                coarse_syms_ptr: slot.coarse_row_syms.as_mut_ptr(),
                c_counts_ptr: c_counts.as_mut_ptr(),
            };
            self.strip_pool.dispatch(
                n_cthreads,
                (&c_ctx as *const CoarseStealCtx<'_>).cast(),
                run_coarse_worker,
            );
            for c_cnt in &c_counts[..n_cthreads] {
                for k in 0..TOTAL_FLAT_SYMS {
                    self.flat_counts[k] += c_cnt[k];
                }
            }
        } else if eff_has_coarse {
            let mut em = FlatEmitter {
                syms: &mut slot.flat_syms,
                counts: &mut self.flat_counts,
            };
            let mut mag_scratch = [0u8; 81];
            for (i, ct) in coarse_decs.iter().enumerate() {
                let active =
                    ct.active != 0 && ((self.coarse_keep_bits[i >> 6] >> (i & 63)) & 1) != 0;
                em.push(CTX_COARSE_ACTIVE, u8::from(active));
                if active {
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, false>(
                        &mut em,
                        coeffs,
                        ct.off_y,
                        &mut mag_scratch,
                    );
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        &mut em,
                        coeffs,
                        ct.off_co,
                        &mut mag_scratch,
                    );
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        &mut em,
                        coeffs,
                        ct.off_cg,
                        &mut mag_scratch,
                    );
                }
            }
        }

        // 3. Write GSC4 Frame Header + probability-table header (`rans_enc` state updated now
        //    so Frame `N + 1` sees exact priors while `MetalRansBackend::finish_slot` encodes
        //    the 32-lane rANS payload concurrently!).
        let tree_rows_used = if par_tree {
            sb64_rows
        } else {
            usize::from(has_coarse)
        };
        let coarse_rows_used = if par_coarse { c_rows } else { 0 };
        let total_tok_len = slot.flat_syms.len()
            + slot.coarse_row_syms[..coarse_rows_used]
                .iter()
                .map(Vec::len)
                .sum::<usize>()
            + slot.row_syms[..tree_rows_used]
                .iter()
                .map(Vec::len)
                .sum::<usize>();
        let header_bytes = 16 + global_mvs.len() * 5 + ibc_palette.len() * 4;
        let need_cap = header_bytes + total_tok_len / 2 + 256;
        if slot.out_bytes.capacity() < need_cap {
            slot.out_bytes.reserve(need_cap - slot.out_bytes.len());
        }
        slot.out_bytes.extend_from_slice(MAGIC);
        slot.out_bytes
            .extend_from_slice(&(width as u16).to_le_bytes());
        slot.out_bytes
            .extend_from_slice(&(height as u16).to_le_bytes());
        let flags = u8::from(is_key) | ((filter_mode as u8) << 1) | (u8::from(eff_has_coarse) << 3);
        slot.out_bytes.push(flags);
        slot.out_bytes.push(refresh_mask);
        slot.out_bytes
            .extend_from_slice(&(qstep as u16).to_le_bytes());
        slot.out_bytes
            .extend_from_slice(&(chroma_qstep as u16).to_le_bytes());
        slot.out_bytes.push(global_mvs.len() as u8);
        for &(ridx, gx, gy) in global_mvs {
            slot.out_bytes.push(ridx);
            slot.out_bytes.extend_from_slice(&gx.to_le_bytes());
            slot.out_bytes.extend_from_slice(&gy.to_le_bytes());
        }
        slot.out_bytes.push(ibc_palette.len() as u8);
        for &(dx, dy) in ibc_palette {
            slot.out_bytes.extend_from_slice(&dx.to_le_bytes());
            slot.out_bytes.extend_from_slice(&dy.to_le_bytes());
        }
        slot.tree_rows_used = tree_rows_used;
        slot.coarse_rows_used = coarse_rows_used;
        slot.sym_mask = self.rans_enc.prepare_tables_and_header(
            &self.flat_counts,
            &mut slot.out_bytes,
            &mut slot.active_syms,
        );

        breakdown
    }
}

struct FlatEmitter<'a> {
    syms: &'a mut Vec<u16>,
    counts: &'a mut [u64; TOTAL_FLAT_SYMS],
}

impl FlatEmitter<'_> {
    #[inline(always)]
    fn push(&mut self, ctx: usize, sym: u8) {
        let id = CTX_FLAT_OFF[ctx] + sym as u16;
        self.syms.push(id);
        self.counts[id as usize] += 1;
    }

    #[inline(always)]
    fn push_id(&mut self, id: u16) {
        self.syms.push(id);
        self.counts[id as usize] += 1;
    }
}

#[inline]
fn add_breakdown(dst: &mut FrameModeBreakdown, src: &FrameModeBreakdown) {
    dst.sb32_skip += src.sb32_skip;
    dst.sb32_golden += src.sb32_golden;
    dst.sb32_global += src.sb32_global;
    dst.sb32_inter += src.sb32_inter;
    dst.sb32_intra += src.sb32_intra;
    dst.sb32_solid += src.sb32_solid;
    dst.mb16_skip += src.mb16_skip;
    dst.mb16_inter += src.mb16_inter;
    dst.mb16_intra += src.mb16_intra;
    dst.mb16_solid += src.mb16_solid;
    dst.b8_skip += src.b8_skip;
    dst.b8_inter += src.b8_inter;
    dst.b8_intra_coarse += src.b8_intra_coarse;
    dst.b8_intra_checker += src.b8_intra_checker;
    dst.b8_ibc += src.b8_ibc;
    dst.b8_cache += src.b8_cache;
    dst.b8_palette += src.b8_palette;
    dst.chroma_zero += src.chroma_zero;
    dst.chroma_420 += src.chroma_420;
    dst.chroma_444 += src.chroma_444;
}

#[inline(always)]
fn lvl_class_and_bits_fast(am1: u16) -> (u8, u16, u8) {
    if am1 < 7 {
        (am1 as u8, 0, 0)
    } else if am1 < 515 {
        let d = am1 - 3;
        let nbits = (15 - d.leading_zeros()) as u8;
        (nbits + 5, d - (1u16 << nbits), nbits)
    } else {
        (14, (am1 - 515).min(4095), 12)
    }
}

#[inline(always)]
fn solid_class_and_bits_fast(abs_v: u16) -> (u8, u16, u8) {
    if abs_v < 8 {
        (abs_v as u8, 0, 0)
    } else if abs_v < 516 {
        let d = abs_v - 4;
        let nbits = (15 - d.leading_zeros()) as u8;
        (nbits + 6, d - (1u16 << nbits), nbits)
    } else {
        (15, (abs_v - 516).min(4095), 12)
    }
}

#[inline(always)]
fn emit_last_cg_flat(em: &mut FlatEmitter<'_>, n: usize, last_cg: usize) {
    match n {
        4 => {}
        8 => em.push(CTX_LAST_CG_8, last_cg as u8),
        16 => em.push(CTX_LAST_CG_16, last_cg as u8),
        32 => {
            if last_cg < 4 {
                em.push(CTX_LAST_CG_32, last_cg as u8);
            } else {
                let b = 31 - (last_cg as u32).leading_zeros();
                let ebits = b - 1;
                let half = (last_cg >> ebits) & 1;
                let cls = (b as usize * 2 + half) as u8;
                let base = (2 + half) << ebits;
                let rem = (last_cg - base) as u16;
                em.push(CTX_LAST_CG_32, cls);
                for bit in 0..ebits {
                    em.push(CTX_EOB_BIT, ((rem >> bit) & 1) as u8);
                }
            }
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn emit_solid_val_flat(em: &mut FlatEmitter<'_>, v: i16) {
    let abs = v.unsigned_abs();
    let (cls, rem, nbits) = solid_class_and_bits_fast(abs);
    em.push(CTX_SOLID_VAL, cls);
    for b in 0..nbits {
        em.push(CTX_COEFF_TAIL, ((rem >> b) & 1) as u8);
    }
    if abs > 0 {
        em.push(CTX_COEFF_SIGN, u8::from(v < 0));
    }
}

#[inline(always)]
fn emit_solid_color_flat(em: &mut FlatEmitter<'_>, color: (i16, i16, i16)) {
    emit_solid_val_flat(em, color.0 - 128);
    emit_solid_val_flat(em, color.1);
    emit_solid_val_flat(em, color.2);
}

#[inline(always)]
fn emit_mv_comp_flat(em: &mut FlatEmitter<'_>, v: i16) {
    let abs = v.unsigned_abs();
    if abs == 0 {
        em.push(CTX_MV_CLASS, 0);
        return;
    }
    debug_assert!(
        abs <= 16383,
        "mv component {v} exceeds max codable magnitude 16383"
    );
    let cls = ((16 - abs.leading_zeros()) as u8).min(14);
    em.push(CTX_MV_CLASS, cls);
    let extra_bits = cls - 1;
    let rem = abs - (1u16 << extra_bits);
    for b in 0..extra_bits {
        em.push(CTX_MV_BIT, ((rem >> b) & 1) as u8);
    }
    em.push(CTX_MV_SIGN, u8::from(v < 0));
}

#[inline(always)]
fn emit_mv_spec_flat(
    em: &mut FlatEmitter<'_>,
    base_idx: u8,
    dx_q: i16,
    dy_q: i16,
    has_globals: bool,
) {
    if has_globals {
        em.push(CTX_GLOBAL_MV_IDX, base_idx);
    }
    let has_delta = dx_q != 0 || dy_q != 0;
    em.push(CTX_MV_HAS_DELTA, u8::from(has_delta));
    if has_delta {
        emit_mv_comp_flat(em, dx_q);
        emit_mv_comp_flat(em, dy_q);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mark_coarse_halo_rect(
    keep_bits: &mut [u64],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    bw: usize,
    bh: usize,
    c_cols: usize,
) {
    let tx0 = bx0.saturating_sub(1) >> 3;
    let tx1 = (bx1 + 1).min(bw - 1) >> 3;
    let ty0 = by0.saturating_sub(1) >> 3;
    let ty1 = (by1 + 1).min(bh - 1) >> 3;
    for ty in ty0..=ty1 {
        let row = ty * c_cols;
        for tx in tx0..=tx1 {
            let idx = row + tx;
            keep_bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
}

/// What a frame's GPU decisions may hold. A GPU that skipped a block's commit leaves an earlier
/// frame's decision there, which can name a reference this frame doesn't have: the Viewer would
/// reject the frame, or indexing with it would panic.
#[derive(Clone, Copy)]
struct DecisionLimits {
    is_key: bool,
    has_coarse: bool,
    global_mvs: usize,
    cache_slots: usize,
    coeffs: usize,
}

impl DecisionLimits {
    fn reference(&self, base: u8) -> bool {
        !self.is_key && (base == 15 || (base as usize) < self.global_mvs)
    }

    fn intra(&self, mode: u8, odd8: bool) -> bool {
        if self.has_coarse {
            mode < if odd8 { 12 } else { 6 }
        } else {
            (6..12).contains(&mode)
        }
    }

    fn coeffs(&self, off: i32, n: usize) -> bool {
        off < 0 || off as usize + n * n <= self.coeffs
    }

    fn resid(&self, n: usize, intra: bool, tx: u8, chroma: u8, [y, co, cg]: [i32; 3]) -> bool {
        let c = if chroma == ChromaMode::Sub420 as u8 {
            n / 2
        } else {
            n
        };
        tx < if intra { 6 } else { 4 }
            && ChromaMode::from_u8(chroma).is_ok()
            && self.coeffs(y, n)
            && self.coeffs(co, c)
            && self.coeffs(cg, c)
    }

    fn sb32(&self, d: &GpuSb32Dec) -> bool {
        let resid = |intra| {
            self.resid(
                32,
                intra,
                d.tx_y,
                d.chroma_mode,
                [d.off_y, d.off_co, d.off_cg],
            )
        };
        match d.kind {
            SB32_SOLID | SB32_SPLIT16 => true,
            SB32_SKIP_ZERO | SB32_SKIP_GOLDEN => !self.is_key,
            SB32_GLOBAL_SKIP => !self.is_key && (d.param as usize) < self.global_mvs,
            SB32_INTER => self.reference(d.param) && (d.has_resid == 0 || resid(false)),
            SB32_INTRA => self.intra(d.param, false) && resid(true),
            _ => false,
        }
    }

    fn mb16(&self, d: &GpuMb16Dec) -> bool {
        let resid = |intra| {
            self.resid(
                16,
                intra,
                d.tx_y,
                d.chroma_mode,
                [d.off_y, d.off_co, d.off_cg],
            )
        };
        match d.kind {
            MB16_SOLID | MB16_SPLIT8 => true,
            MB16_SKIP_ZERO | MB16_SKIP_GOLDEN => !self.is_key,
            MB16_INTER => self.reference(d.param) && (d.has_resid == 0 || resid(false)),
            MB16_INTRA => self.intra(d.param, false) && resid(true),
            _ => false,
        }
    }

    fn b8(&self, d: &GpuB8Dec, odd: bool, pals: &[GpuPalettePayload]) -> bool {
        let resid = |intra| {
            self.resid(
                8,
                intra,
                d.tx_y,
                d.chroma_mode,
                [d.off_y[0], d.off_co, d.off_cg],
            ) && (d.split_4x4 == 0 || d.off_y.iter().all(|&o| self.coeffs(o, 4)))
        };
        let inter = d.has_resid == 0 || resid(false);
        match d.kind {
            B8_SKIP_ZERO | B8_SKIP_GOLDEN => !self.is_key,
            B8_INTER => self.reference(d.param) && inter,
            B8_INTRA => self.intra(d.param, odd) && resid(true),
            B8_IBC => inter,
            B8_CACHE => (d.mv_dx as u16 as usize) < self.cache_slots && inter,
            B8_PALETTE => pals.get(d.off_y[0] as usize).is_some_and(|p| {
                (2..=8).contains(&p.num_colors)
                    && u16::from(p.indices.iter().fold(0, |m, &i| m.max(i))) < p.num_colors
            }),
            _ => false,
        }
    }
}

/// Emits the rows' tokens. Returns how many blocks the GPU left without a valid decision: their
/// tokens are missing, so with any the frame can't be sent.
#[allow(clippy::too_many_arguments)]
fn emit_sb64_row_range(
    row_start: usize,
    row_end: usize,
    sb64_cols: usize,
    sb_cols: usize,
    sb_rows: usize,
    mb_cols: usize,
    c_cols: usize,
    bw: usize,
    bh: usize,
    has_coarse: bool,
    has_globals: bool,
    limits: DecisionLimits,
    sb32s: &[GpuSb32Dec],
    mb16s: &[GpuMb16Dec],
    b8s: &[GpuB8Dec],
    coeffs: &[i16],
    pals: &[GpuPalettePayload],
    ibc_palette: &[(i16, i16)],
    em: &mut FlatEmitter<'_>,
    breakdown: &mut FrameModeBreakdown,
    cache_inserts: &mut Vec<(usize, usize)>,
    coarse_keep_bits: &mut [u64],
) -> usize {
    let mut bad = 0usize;
    let mut child_sbs: [usize; 4] = [0; 4];
    let mut mag_scratch = [0u8; 33 * 33];
    for sb64y in row_start..row_end {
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

            let ok = |&&idx: &&usize| limits.sb32(&sb32s[idx]);
            let good = child_sbs[..n_child].iter().filter(ok).count();
            if good < n_child {
                bad += n_child - good;
                continue;
            }

            // Check lossless 64x64 quad collapse!
            let first = &sb32s[child_sbs[0]];
            let collapsed = match first.kind {
                SB32_SKIP_ZERO
                    if child_sbs[..n_child]
                        .iter()
                        .all(|&idx| sb32s[idx].kind == SB32_SKIP_ZERO) =>
                {
                    em.push(CTX_SB64_MODE, 0);
                    breakdown.sb32_skip += n_child;
                    true
                }
                SB32_SKIP_GOLDEN
                    if child_sbs[..n_child]
                        .iter()
                        .all(|&idx| sb32s[idx].kind == SB32_SKIP_GOLDEN) =>
                {
                    em.push(CTX_SB64_MODE, 4);
                    breakdown.sb32_golden += n_child;
                    true
                }
                SB32_GLOBAL_SKIP
                    if child_sbs[..n_child].iter().all(|&idx| {
                        sb32s[idx].kind == SB32_GLOBAL_SKIP && sb32s[idx].param == first.param
                    }) =>
                {
                    em.push(CTX_SB64_MODE, 1);
                    em.push(CTX_GLOBAL_MV_IDX, first.param);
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
                    em.push(CTX_SB64_MODE, 2);
                    emit_solid_color_flat(em, (first.solid_y, first.solid_co, first.solid_cg));
                    breakdown.sb32_solid += n_child;
                    true
                }
                _ => false,
            };
            if collapsed {
                continue;
            }

            em.push(CTX_SB64_MODE, 3);

            for &sb_idx in &child_sbs[..n_child] {
                let sby = sb_idx / sb_cols;
                let sbx = sb_idx % sb_cols;
                let sb = &sb32s[sb_idx];
                match sb.kind {
                    SB32_SKIP_ZERO => {
                        em.push(CTX_SB32_MODE, 0);
                        breakdown.sb32_skip += 1;
                    }
                    SB32_GLOBAL_SKIP => {
                        em.push(CTX_SB32_MODE, 1);
                        em.push(CTX_GLOBAL_MV_IDX, sb.param);
                        breakdown.sb32_global += 1;
                    }
                    SB32_SOLID => {
                        em.push(CTX_SB32_MODE, 2);
                        emit_solid_color_flat(em, (sb.solid_y, sb.solid_co, sb.solid_cg));
                        breakdown.sb32_solid += 1;
                    }
                    SB32_SKIP_GOLDEN => {
                        em.push(CTX_SB32_MODE, 4);
                        breakdown.sb32_golden += 1;
                    }
                    SB32_INTER => {
                        em.push(CTX_SB32_MODE, 5);
                        emit_mv_spec_flat(em, sb.param, sb.mv_dx_q, sb.mv_dy_q, has_globals);
                        em.push(CTX_HAS_RESID, sb.has_resid);
                        breakdown.sb32_inter += 1;
                        if sb.has_resid != 0 {
                            emit_resid_from_pool(
                                em,
                                coeffs,
                                32,
                                false,
                                sb.tx_y,
                                false,
                                sb.chroma_mode,
                                &[sb.off_y, -1, -1, -1],
                                sb.off_co,
                                sb.off_cg,
                                breakdown,
                                &mut mag_scratch,
                            );
                        }
                    }
                    SB32_INTRA => {
                        if has_coarse && sbx * 4 < bw && sby * 4 < bh {
                            let bx0 = sbx * 4;
                            let by0 = sby * 4;
                            mark_coarse_halo_rect(
                                coarse_keep_bits,
                                bx0,
                                by0,
                                (bx0 + 3).min(bw - 1),
                                (by0 + 3).min(bh - 1),
                                bw,
                                bh,
                                c_cols,
                            );
                        }
                        em.push(CTX_SB32_MODE, 6);
                        let mode_sym = if has_coarse { sb.param } else { sb.param - 6 };
                        em.push(CTX_INTRA_EVEN, mode_sym);
                        breakdown.sb32_intra += 1;
                        emit_resid_from_pool(
                            em,
                            coeffs,
                            32,
                            true,
                            sb.tx_y,
                            false,
                            sb.chroma_mode,
                            &[sb.off_y, -1, -1, -1],
                            sb.off_co,
                            sb.off_cg,
                            breakdown,
                            &mut mag_scratch,
                        );
                    }
                    SB32_SPLIT16 => {
                        em.push(CTX_SB32_MODE, 3);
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
                                if !limits.mb16(mb) {
                                    bad += 1;
                                    continue;
                                }
                                match mb.kind {
                                    MB16_SKIP_ZERO => {
                                        em.push(CTX_MB16_MODE, 0);
                                        breakdown.mb16_skip += 1;
                                    }
                                    MB16_SKIP_GOLDEN => {
                                        em.push(CTX_MB16_MODE, 5);
                                        breakdown.mb16_skip += 1;
                                    }
                                    MB16_INTER => {
                                        em.push(CTX_MB16_MODE, 1);
                                        emit_mv_spec_flat(
                                            em,
                                            mb.param,
                                            mb.mv_dx_q,
                                            mb.mv_dy_q,
                                            has_globals,
                                        );
                                        em.push(CTX_HAS_RESID, mb.has_resid);
                                        breakdown.mb16_inter += 1;
                                        if mb.has_resid != 0 {
                                            emit_resid_from_pool(
                                                em,
                                                coeffs,
                                                16,
                                                false,
                                                mb.tx_y,
                                                false,
                                                mb.chroma_mode,
                                                &[mb.off_y, -1, -1, -1],
                                                mb.off_co,
                                                mb.off_cg,
                                                breakdown,
                                                &mut mag_scratch,
                                            );
                                        }
                                    }
                                    MB16_INTRA => {
                                        if has_coarse {
                                            mark_coarse_halo_rect(
                                                coarse_keep_bits,
                                                bx0,
                                                by0,
                                                (bx0 + 1).min(bw - 1),
                                                (by0 + 1).min(bh - 1),
                                                bw,
                                                bh,
                                                c_cols,
                                            );
                                        }
                                        em.push(CTX_MB16_MODE, 2);
                                        let mode_sym =
                                            if has_coarse { mb.param } else { mb.param - 6 };
                                        em.push(CTX_INTRA_EVEN, mode_sym);
                                        breakdown.mb16_intra += 1;
                                        emit_resid_from_pool(
                                            em,
                                            coeffs,
                                            16,
                                            true,
                                            mb.tx_y,
                                            false,
                                            mb.chroma_mode,
                                            &[mb.off_y, -1, -1, -1],
                                            mb.off_co,
                                            mb.off_cg,
                                            breakdown,
                                            &mut mag_scratch,
                                        );
                                    }
                                    MB16_SOLID => {
                                        em.push(CTX_MB16_MODE, 3);
                                        emit_solid_color_flat(
                                            em,
                                            (mb.solid_y, mb.solid_co, mb.solid_cg),
                                        );
                                        breakdown.mb16_solid += 1;
                                    }
                                    MB16_SPLIT8 => {
                                        em.push(CTX_MB16_MODE, 4);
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
                                                if !limits.b8(b8, is_odd, pals) {
                                                    bad += 1;
                                                    continue;
                                                }
                                                match b8.kind {
                                                    B8_SKIP_ZERO => {
                                                        em.push(CTX_B8_MODE, 0);
                                                        breakdown.b8_skip += 1;
                                                    }
                                                    B8_SKIP_GOLDEN => {
                                                        em.push(CTX_B8_MODE, 6);
                                                        breakdown.b8_skip += 1;
                                                    }
                                                    B8_INTER => {
                                                        em.push(CTX_B8_MODE, 1);
                                                        emit_mv_spec_flat(
                                                            em,
                                                            b8.param,
                                                            b8.mv_dx,
                                                            b8.mv_dy,
                                                            has_globals,
                                                        );
                                                        em.push(CTX_HAS_RESID, b8.has_resid);
                                                        breakdown.b8_inter += 1;
                                                        if b8.has_resid != 0 {
                                                            emit_resid_from_pool(
                                                                em,
                                                                coeffs,
                                                                8,
                                                                false,
                                                                b8.tx_y,
                                                                b8.split_4x4 != 0,
                                                                b8.chroma_mode,
                                                                &b8.off_y,
                                                                b8.off_co,
                                                                b8.off_cg,
                                                                breakdown,
                                                                &mut mag_scratch,
                                                            );
                                                        }
                                                    }
                                                    B8_INTRA => {
                                                        if has_coarse {
                                                            mark_coarse_halo_rect(
                                                                coarse_keep_bits,
                                                                bx,
                                                                by,
                                                                bx,
                                                                by,
                                                                bw,
                                                                bh,
                                                                c_cols,
                                                            );
                                                        }
                                                        em.push(CTX_B8_MODE, 2);
                                                        let (mctx, mode_sym) = if has_coarse {
                                                            if is_odd {
                                                                (CTX_INTRA_ODD, b8.param)
                                                            } else {
                                                                (CTX_INTRA_EVEN, b8.param)
                                                            }
                                                        } else {
                                                            (CTX_INTRA_EVEN, b8.param - 6)
                                                        };
                                                        em.push(mctx, mode_sym);
                                                        if b8.param >= 6 {
                                                            breakdown.b8_intra_checker += 1;
                                                        } else {
                                                            breakdown.b8_intra_coarse += 1;
                                                        }
                                                        emit_resid_from_pool(
                                                            em,
                                                            coeffs,
                                                            8,
                                                            true,
                                                            b8.tx_y,
                                                            b8.split_4x4 != 0,
                                                            b8.chroma_mode,
                                                            &b8.off_y,
                                                            b8.off_co,
                                                            b8.off_cg,
                                                            breakdown,
                                                            &mut mag_scratch,
                                                        );
                                                        cache_inserts.push((bx * 8, by * 8));
                                                    }
                                                    B8_IBC => {
                                                        em.push(CTX_B8_MODE, 3);
                                                        let pal_idx = ibc_palette
                                                            .iter()
                                                            .position(|&m| {
                                                                m == (b8.mv_dx, b8.mv_dy)
                                                            })
                                                            .map_or(IBC_CUSTOM_IDX, |i| i as u8);
                                                        em.push(CTX_IBC_PAL_IDX, pal_idx);
                                                        if pal_idx == IBC_CUSTOM_IDX {
                                                            emit_mv_comp_flat(em, b8.mv_dx);
                                                            emit_mv_comp_flat(em, b8.mv_dy);
                                                        }
                                                        em.push(CTX_HAS_RESID, b8.has_resid);
                                                        breakdown.b8_ibc += 1;
                                                        if b8.has_resid != 0 {
                                                            emit_resid_from_pool(
                                                                em,
                                                                coeffs,
                                                                8,
                                                                false,
                                                                b8.tx_y,
                                                                b8.split_4x4 != 0,
                                                                b8.chroma_mode,
                                                                &b8.off_y,
                                                                b8.off_co,
                                                                b8.off_cg,
                                                                breakdown,
                                                                &mut mag_scratch,
                                                            );
                                                        }
                                                    }
                                                    B8_CACHE => {
                                                        em.push(CTX_B8_MODE, 4);
                                                        let slot = b8.mv_dx as u16;
                                                        em.push(CTX_CACHE_HI, (slot >> 5) as u8);
                                                        em.push(CTX_CACHE_LO, (slot & 31) as u8);
                                                        em.push(CTX_HAS_RESID, b8.has_resid);
                                                        breakdown.b8_cache += 1;
                                                        if b8.has_resid != 0 {
                                                            emit_resid_from_pool(
                                                                em,
                                                                coeffs,
                                                                8,
                                                                false,
                                                                b8.tx_y,
                                                                b8.split_4x4 != 0,
                                                                b8.chroma_mode,
                                                                &b8.off_y,
                                                                b8.off_co,
                                                                b8.off_cg,
                                                                breakdown,
                                                                &mut mag_scratch,
                                                            );
                                                        }
                                                    }
                                                    B8_PALETTE => {
                                                        em.push(CTX_B8_MODE, 5);
                                                        emit_gpu_palette(
                                                            em,
                                                            &pals[b8.off_y[0] as usize],
                                                        );
                                                        breakdown.b8_palette += 1;
                                                        cache_inserts.push((bx * 8, by * 8));
                                                    }
                                                    _ => bad += 1,
                                                }
                                            }
                                        }
                                    }
                                    _ => bad += 1,
                                }
                            }
                        }
                    }
                    _ => bad += 1,
                }
            }
        }
    }
    bad
}

const fn make_diag_scan_arr<const M: usize, const MM: usize>() -> [u8; MM] {
    let mut out = [0u8; MM];
    if M == 1 {
        return out;
    }
    if M == 2 {
        out[0] = 0;
        out[1] = 1;
        out[2] = 2;
        out[3] = 3;
        return out;
    }
    let mut idx = 0;
    let mut s = 0;
    while s < 2 * M - 1 {
        let y_start = if s >= M { s - (M - 1) } else { 0 };
        let y_end = if s < M - 1 { s } else { M - 1 };
        if s % 2 == 0 {
            let mut y = y_end + 1;
            while y > y_start {
                y -= 1;
                let x = s - y;
                out[idx] = (y * M + x) as u8;
                idx += 1;
            }
        } else {
            let mut y = y_start;
            while y <= y_end {
                let x = s - y;
                out[idx] = (y * M + x) as u8;
                idx += 1;
                y += 1;
            }
        }
        s += 1;
    }
    out
}

const CG_SCAN_1: [u8; 1] = make_diag_scan_arr::<1, 1>();
const CG_SCAN_2: [u8; 4] = make_diag_scan_arr::<2, 4>();
const CG_SCAN_4: [u8; 16] = make_diag_scan_arr::<4, 16>();
const CG_SCAN_8: [u8; 64] = make_diag_scan_arr::<8, 64>();
const SUB_SCAN_4: [u8; 16] = CG_SCAN_4;

const fn make_diag_scan_inv<const MM: usize>(scan: &[u8; MM]) -> [u8; MM] {
    let mut inv = [0u8; MM];
    let mut i = 0;
    while i < MM {
        inv[scan[i] as usize] = i as u8;
        i += 1;
    }
    inv
}

const CG_SCAN_INV_1: [u8; 1] = make_diag_scan_inv::<1>(&CG_SCAN_1);
const CG_SCAN_INV_2: [u8; 4] = make_diag_scan_inv::<4>(&CG_SCAN_2);
const CG_SCAN_INV_4: [u8; 16] = make_diag_scan_inv::<16>(&CG_SCAN_4);
const CG_SCAN_INV_8: [u8; 64] = make_diag_scan_inv::<64>(&CG_SCAN_8);

#[allow(clippy::too_many_arguments)]
#[inline]
fn emit_resid_from_pool(
    em: &mut FlatEmitter<'_>,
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
    mag_scratch: &mut [u8; 33 * 33],
) {
    if n == 8 {
        em.push(CTX_SPLIT_4X4, u8::from(split_4x4));
    }
    let tx_ctx = if is_intra { CTX_TX_INTRA } else { CTX_TX_INTER };
    em.push(tx_ctx, tx_y);
    if split_4x4 && n == 8 {
        for &off in off_y {
            emit_coeff_from_pool_const::<4, 16, 1, 1, 5, false>(em, coeffs, off, mag_scratch);
        }
    } else {
        match n {
            8 => emit_coeff_from_pool_const::<8, 64, 2, 4, 9, false>(
                em,
                coeffs,
                off_y[0],
                mag_scratch,
            ),
            16 => emit_coeff_from_pool_const::<16, 256, 4, 16, 17, false>(
                em,
                coeffs,
                off_y[0],
                mag_scratch,
            ),
            32 => emit_coeff_from_pool_const::<32, 1024, 8, 64, 33, false>(
                em,
                coeffs,
                off_y[0],
                mag_scratch,
            ),
            _ => unreachable!(),
        }
    }
    em.push(CTX_CHROMA_MODE, chroma_mode);
    match ChromaMode::from_u8(chroma_mode).expect("valid gpu chroma mode") {
        ChromaMode::Zero => breakdown.chroma_zero += 1,
        ChromaMode::Sub420 => {
            breakdown.chroma_420 += 1;
            match n {
                8 => {
                    emit_coeff_from_pool_const::<4, 16, 1, 1, 5, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<4, 16, 1, 1, 5, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                16 => {
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                32 => {
                    emit_coeff_from_pool_const::<16, 256, 4, 16, 17, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<16, 256, 4, 16, 17, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                _ => unreachable!(),
            }
        }
        ChromaMode::Full444 => {
            breakdown.chroma_444 += 1;
            match n {
                8 => {
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<8, 64, 2, 4, 9, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                16 => {
                    emit_coeff_from_pool_const::<16, 256, 4, 16, 17, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<16, 256, 4, 16, 17, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                32 => {
                    emit_coeff_from_pool_const::<32, 1024, 8, 64, 33, true>(
                        em,
                        coeffs,
                        off_co,
                        mag_scratch,
                    );
                    emit_coeff_from_pool_const::<32, 1024, 8, 64, 33, true>(
                        em,
                        coeffs,
                        off_cg,
                        mag_scratch,
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}

const _: () = {
    let mut i = CTX_CG_CODED_BASE;
    while i < CTX_SIG_BASE {
        assert!(ALPHABET_SIZES[i] == 2);
        i += 1;
    }
    while i < CTX_LVL_BASE {
        assert!(ALPHABET_SIZES[i] == 2);
        i += 1;
    }
    while i < CTX_SB64_MODE {
        assert!(ALPHABET_SIZES[i] == 15);
        i += 1;
    }
};

fn emit_coeff_from_pool_const<
    const N: usize,
    const NN: usize,
    const M: usize,
    const MM: usize,
    const NP1: usize,
    const IS_CHROMA: bool,
>(
    em: &mut FlatEmitter<'_>,
    coeffs: &[i16],
    off: i32,
    mag_grid: &mut [u8],
) {
    let cbp_ctx = if IS_CHROMA { CTX_CBP_C } else { CTX_CBP_Y };
    if off < 0 {
        em.push(cbp_ctx, 0);
        return;
    }
    let shift_n = N.trailing_zeros();
    let shift_m = M.trailing_zeros();
    let mask_m = M - 1;
    let (cg_scan, cg_scan_inv): (&[u8], &[u8]) = match M {
        1 => (&CG_SCAN_1, &CG_SCAN_INV_1),
        2 => (&CG_SCAN_2, &CG_SCAN_INV_2),
        4 => (&CG_SCAN_4, &CG_SCAN_INV_4),
        8 => (&CG_SCAN_8, &CG_SCAN_INV_8),
        _ => unreachable!(),
    };

    let q2d: &[i16; NN] = coeffs[off as usize..off as usize + NN].try_into().unwrap();

    // Fast single-instruction 64-bit load per 4-coeff row, scanned sequentially in cache-line order.
    #[inline(always)]
    fn row4_u64(q: &[i16], idx: usize) -> u64 {
        debug_assert!(idx + 4 <= q.len());
        unsafe { q.as_ptr().add(idx).cast::<u64>().read_unaligned() }
    }

    let mut cg_has_nz_mask = 0u64;
    let mut max_cgy = 0usize;
    for cgy in 0..M {
        let row_base = cgy << (shift_n + 2);
        let pos_row = cgy << shift_m;
        for cgx in 0..M {
            let base = row_base | (cgx << 2);
            let any_nz = row4_u64(q2d, base)
                | row4_u64(q2d, base + N)
                | row4_u64(q2d, base + 2 * N)
                | row4_u64(q2d, base + 3 * N);
            if any_nz != 0 {
                let cg_idx = cg_scan_inv[pos_row | cgx] as usize;
                cg_has_nz_mask |= 1u64 << cg_idx;
                max_cgy = cgy;
            }
        }
    }
    if cg_has_nz_mask == 0 {
        em.push(cbp_ctx, 0);
        return;
    }
    let last_cg = (63 - cg_has_nz_mask.leading_zeros()) as usize;

    em.push(cbp_ctx, 1);
    emit_last_cg_flat(em, N, last_cg);

    let lpos = cg_scan[last_cg] as usize;
    let lcgx = (lpos & mask_m) << 2;
    let lcgy = (lpos >> shift_m) << 2;
    let mut sub_eob = 0usize;
    for sk in (0..16).rev() {
        let spos = SUB_SCAN_4[sk] as usize;
        let gx = lcgx | (spos & 3);
        let gy = lcgy | (spos >> 2);
        if q2d[(gy << shift_n) | gx] != 0 {
            sub_eob = sk;
            break;
        }
    }
    em.push(CTX_SUB_EOB, sub_eob as u8);

    // Direct compile-time flat offsets + per-CG stack batching eliminate per-symbol Vec capacity checks.
    let cg_coded_base = if IS_CHROMA {
        CTX_FLAT_OFF[CTX_CG_CODED_BASE + 3]
    } else {
        CTX_FLAT_OFF[CTX_CG_CODED_BASE]
    };
    let sig_base = if IS_CHROMA {
        CTX_FLAT_OFF[CTX_SIG_BASE + 15]
    } else {
        CTX_FLAT_OFF[CTX_SIG_BASE]
    };
    let lvl_base = if IS_CHROMA {
        CTX_FLAT_OFF[CTX_LVL_BASE + 3]
    } else {
        CTX_FLAT_OFF[CTX_LVL_BASE]
    };
    let tail_off = CTX_FLAT_OFF[CTX_COEFF_TAIL];
    let sign_off = CTX_FLAT_OFF[CTX_COEFF_SIGN];
    let half_n = (N / 2).max(2);

    // `mag_grid` is pre-zeroed on entry; we clear ONLY the written rows at exit!
    debug_assert!(mag_grid.len() >= ((max_cgy << 2) + 5) * NP1);
    let mut cg_coded_mask = 0u64;
    let mut cg_buf = [0u16; 256];
    for cg_idx in (0..=last_cg).rev() {
        let cg_pos = cg_scan[cg_idx] as usize;
        let cgx = cg_pos & mask_m;
        let cgy = cg_pos >> shift_m;
        let is_coded = ((cg_has_nz_mask >> cg_idx) & 1) != 0;
        let mut n_cg = 0usize;
        if M > 1 && cg_idx < last_cg {
            let mut cg_nb = 0u16;
            if cgx + 1 < M && ((cg_coded_mask >> (cg_pos + 1)) & 1) != 0 {
                cg_nb += 1;
            }
            if cgy + 1 < M && ((cg_coded_mask >> (cg_pos + M)) & 1) != 0 {
                cg_nb += 1;
            }
            let id = cg_coded_base + (cg_nb << 1) + u16::from(is_coded);
            if !is_coded {
                em.push_id(id);
                continue;
            }
            cg_buf[n_cg] = id;
            n_cg += 1;
            em.counts[id as usize] += 1;
        } else if !is_coded {
            continue;
        }
        cg_coded_mask |= 1u64 << cg_pos;
        let start_sk = if cg_idx == last_cg { sub_eob } else { 15 };
        let cgx4 = cgx << 2;
        let cgy4 = cgy << 2;
        let mut any_nz_seen = false;
        for sk in (0..=start_sk).rev() {
            let spos = SUB_SCAN_4[sk] as usize;
            let gx = cgx4 | (spos & 3);
            let gy = cgy4 | (spos >> 2);
            let pos = (gy << shift_n) | gx;
            let v = q2d[pos];
            let mp = gy * NP1 + gx;
            let nb = (mag_grid[mp + 1] + mag_grid[mp + NP1] + mag_grid[mp + NP1 + 1]).min(4);
            let is_imp = (cg_idx == last_cg && sk == sub_eob)
                || (cg_idx < last_cg && sk == 0 && !any_nz_seen);
            if !is_imp {
                let band = if IS_CHROMA {
                    usize::from((gx | gy) != 0)
                } else if (gx | gy) == 0 {
                    0
                } else if gx + gy <= half_n {
                    1
                } else {
                    2
                };
                let id = sig_base + ((band * 5 + nb as usize) << 1) as u16 + u16::from(v != 0);
                cg_buf[n_cg] = id;
                n_cg += 1;
                em.counts[id as usize] += 1;
            }
            if v != 0 {
                let abs = v.unsigned_abs();
                let (cls, rem, nbits) = lvl_class_and_bits_fast(abs - 1);
                let sub = if (gx | gy) == 0 {
                    0
                } else if nb <= 1 {
                    1
                } else {
                    2
                };
                let lid = lvl_base + (sub * 15) as u16 + cls as u16;
                cg_buf[n_cg] = lid;
                n_cg += 1;
                em.counts[lid as usize] += 1;
                for b in 0..nbits {
                    let tid = tail_off + ((rem >> b) & 1);
                    cg_buf[n_cg] = tid;
                    n_cg += 1;
                    em.counts[tid as usize] += 1;
                }
                let sid = sign_off + u16::from(v < 0);
                cg_buf[n_cg] = sid;
                n_cg += 1;
                em.counts[sid as usize] += 1;
                mag_grid[mp] = abs.min(4) as u8;
                any_nz_seen = true;
            }
        }
        em.syms.extend_from_slice(&cg_buf[..n_cg]);
    }
    mag_grid[..((max_cgy << 2) + 4) * NP1].fill(0);
}

fn emit_gpu_palette(em: &mut FlatEmitter<'_>, pb: &GpuPalettePayload) {
    let k = pb.num_colors as usize;
    debug_assert!((2..=8).contains(&k));
    em.push(CTX_PAL_COUNT, (k - 2) as u8);
    let mut prev = (128i16, 0i16, 0i16);
    for i in 0..k {
        let (y, co, cg) = (pb.colors_y[i], pb.colors_co[i], pb.colors_cg[i]);
        emit_solid_val_flat(em, y - prev.0);
        emit_solid_val_flat(em, co - prev.1);
        emit_solid_val_flat(em, cg - prev.2);
        prev = (y, co, cg);
    }
    for r in 0..8 {
        for c in 0..8 {
            let idx = pb.indices[r * 8 + c];
            if r == 0 && c == 0 {
                em.push(CTX_PAL_LIT, idx);
            } else if c > 0 && r > 0 {
                let left = pb.indices[r * 8 + (c - 1)];
                let up = pb.indices[(r - 1) * 8 + c];
                if idx == left {
                    em.push(CTX_PAL_MATCH_L, 1);
                } else {
                    em.push(CTX_PAL_MATCH_L, 0);
                    if left != up {
                        if idx == up {
                            em.push(CTX_PAL_MATCH_U, 1);
                        } else {
                            em.push(CTX_PAL_MATCH_U, 0);
                            em.push(CTX_PAL_LIT, idx);
                        }
                    } else {
                        em.push(CTX_PAL_LIT, idx);
                    }
                }
            } else if c > 0 {
                let left = pb.indices[r * 8 + (c - 1)];
                if idx == left {
                    em.push(CTX_PAL_MATCH_L, 1);
                } else {
                    em.push(CTX_PAL_MATCH_L, 0);
                    em.push(CTX_PAL_LIT, idx);
                }
            } else {
                let up = pb.indices[(r - 1) * 8 + c];
                if idx == up {
                    em.push(CTX_PAL_MATCH_U, 1);
                } else {
                    em.push(CTX_PAL_MATCH_U, 0);
                    em.push(CTX_PAL_LIT, idx);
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
    fn fast_class_helpers_match_codec_bit_exact() {
        assert_eq!(TOTAL_FLAT_SYMS, ALPHABET_SIZES.iter().sum::<usize>());
        for am1 in 0u16..=4095 {
            let expected = if am1 < 7 {
                (am1 as u8, 0, 0)
            } else if am1 < 11 {
                (7, am1 - 7, 2)
            } else if am1 < 19 {
                (8, am1 - 11, 3)
            } else if am1 < 35 {
                (9, am1 - 19, 4)
            } else if am1 < 67 {
                (10, am1 - 35, 5)
            } else if am1 < 131 {
                (11, am1 - 67, 6)
            } else if am1 < 259 {
                (12, am1 - 131, 7)
            } else if am1 < 515 {
                (13, am1 - 259, 8)
            } else {
                (14, (am1 - 515).min(4095), 12)
            };
            assert_eq!(lvl_class_and_bits_fast(am1), expected, "lvl am1={am1}");
        }
        for abs_v in 0u16..=4095 {
            let expected = if abs_v < 8 {
                (abs_v as u8, 0, 0)
            } else if abs_v < 12 {
                (8, abs_v - 8, 2)
            } else if abs_v < 20 {
                (9, abs_v - 12, 3)
            } else if abs_v < 36 {
                (10, abs_v - 20, 4)
            } else if abs_v < 68 {
                (11, abs_v - 36, 5)
            } else if abs_v < 132 {
                (12, abs_v - 68, 6)
            } else if abs_v < 260 {
                (13, abs_v - 132, 7)
            } else if abs_v < 516 {
                (14, abs_v - 260, 8)
            } else {
                (15, (abs_v - 516).min(4095), 12)
            };
            assert_eq!(solid_class_and_bits_fast(abs_v), expected, "solid {abs_v}");
        }
    }

    #[test]
    fn const_diag_scan_matches_transform_scan_order() {
        use crate::transform::scan_order;
        assert_eq!(
            make_diag_scan_arr::<1, 1>().map(|v| v as usize).as_slice(),
            scan_order(1)
        );
        assert_eq!(
            make_diag_scan_arr::<2, 4>().map(|v| v as usize).as_slice(),
            scan_order(2)
        );
        assert_eq!(
            make_diag_scan_arr::<4, 16>().map(|v| v as usize).as_slice(),
            scan_order(4)
        );
        assert_eq!(
            make_diag_scan_arr::<8, 64>().map(|v| v as usize).as_slice(),
            scan_order(8)
        );
    }

    #[test]
    fn metal_encoder_matches_cpu_and_metal_decoder_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            eprintln!("skipping Metal encoder test: no Apple7+ Metal GPU in this environment");
            return;
        }
        let w = 256usize;
        let h = 160usize;
        for &q in &[24u8, 32] {
            let cfg = EncoderConfig {
                q,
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
                    "MetalEncoder recon != CPU DecoderSession at q={q} frame {fi}"
                );
                assert_eq!(
                    enc_recon, gpu_recon,
                    "MetalEncoder recon != MetalDecoderSession at q={q} frame {fi}"
                );
                let m = score_bgra(&bgra, &cpu_recon.to_bgra(), w, h);
                let min_psnr = if q <= 24 { 34.0 } else { 31.0 };
                assert!(
                    m.luma_psnr > min_psnr,
                    "q={q} frame {fi} PSNR-Y unexpectedly low: {:.2}",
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
            ("no_postfilter", |c| c.enable_postfilter = false),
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

    #[test]
    fn metal_encoder_dynamic_set_q_and_strided_bgra_parity() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        assert!(warmup_encoder_pipelines().is_ok());
        assert!(encoder_pipelines_ready());
        assert!(MetalContext::default_recommended_max_working_set_size() > 0);

        for &(w, h, pad) in &[(192usize, 128usize, 64usize), (130, 74, 24), (99, 67, 17)] {
            let stride = w * 4 + pad;
            let cfg = EncoderConfig {
                q: 32,
                ..Default::default()
            };
            let mut enc_tight = MetalEncoderSession::new_sized(cfg.clone(), w, h).unwrap();
            let mut enc_strided = MetalEncoderSession::new_sized(cfg, w, h).unwrap();
            let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            let mut gpu_dec = MetalDecoderSession::new_capped(true, w as u32, h as u32).unwrap();

            let qs = [44u8, 32, 20, 38, 16, 28];
            for (fi, &q) in qs.iter().enumerate() {
                enc_tight.set_q(q);
                enc_strided.set_q(q);
                let tight = make_synthetic_desktop_bgra(w, h, fi);
                let mut strided = vec![0xCCu8; stride * h];
                for r in 0..h {
                    strided[r * stride..r * stride + w * 4]
                        .copy_from_slice(&tight[r * w * 4..(r + 1) * w * 4]);
                }
                let r_tight = enc_tight.encode_bgra(&tight, w, h, fi == 0).unwrap();
                let (bytes_strided, info) = enc_strided
                    .encode_bgra_strided_borrow(&strided, stride, w, h, fi == 0)
                    .unwrap();
                assert_eq!(info.is_key, fi == 0);
                assert_eq!(info.q_used, q);
                assert_eq!(
                    bytes_strided,
                    &r_tight.bytes[..],
                    "strided encode diverged from tight at {w}x{h} pad={pad} q={q} f={fi}"
                );
                let c_rec = cpu_dec.decode_frame(bytes_strided).unwrap();
                let g_rec = gpu_dec.decode_frame(bytes_strided).unwrap();
                assert_eq!(c_rec, g_rec, "dynamic set_q cpu!=gpu at q={q} f={fi}");
            }
        }
    }

    #[test]
    fn metal_encoder_refine_pass_and_gradient_postfilter_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let (w, h) = (192usize, 128usize);
        let mut enc = MetalEncoderSession::new_sized(
            EncoderConfig {
                q: 42,
                ..Default::default()
            },
            w,
            h,
        )
        .unwrap();
        let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
        let mut gpu_dec = MetalDecoderSession::new_capped(true, w as u32, h as u32).unwrap();

        let f0 = make_synthetic_desktop_bgra(w, h, 0);
        let f1 = make_synthetic_desktop_bgra(w, h, 3);
        let r0 = enc.encode_bgra(&f0, w, h, true).unwrap();
        assert_eq!(
            cpu_dec.decode_frame(&r0.bytes).unwrap(),
            gpu_dec.decode_frame(&r0.bytes).unwrap()
        );

        // High-Q inter motion frame (`q = 42`, `DeblockAndDering` active).
        let r1 = enc.encode_bgra(&f1, w, h, false).unwrap();
        let dec1_cpu = cpu_dec.decode_frame(&r1.bytes).unwrap();
        let dec1_gpu = gpu_dec.decode_frame(&r1.bytes).unwrap();
        assert_eq!(dec1_cpu, dec1_gpu);
        let bgra1 = dec1_cpu.to_bgra();
        let sse_before: u64 = bgra1
            .iter()
            .zip(f1.iter())
            .enumerate()
            .filter(|&(i, _)| (i & 3) != 3)
            .map(|(_, (&a, &b))| {
                let d = a as i64 - b as i64;
                (d * d) as u64
            })
            .sum();
        assert!(sse_before > 0);

        // Without `set_refine_next_inter(true)`, stepping down `q` on an unchanged frame must NOT
        // wake unchanged superblocks behind rate control's back.
        enc.set_q(18);
        let (b_idle, info_idle) = enc
            .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
            .unwrap();
        assert_eq!(info_idle.sb_changed, 0);
        let dec_idle_cpu = cpu_dec.decode_frame(b_idle).unwrap();
        let dec_idle_gpu = gpu_dec.decode_frame(b_idle).unwrap();
        assert_eq!(dec_idle_cpu, dec_idle_gpu);

        // Arming `set_refine_next_inter(true)` wakes distorted reference superblocks, heals RGB SSE,
        // decodes bit-exact on CPU & Metal (`DeblockOnly` at `q = 18`), and auto-disarms afterwards.
        enc.set_refine_next_inter(true);
        let (b_ref, info_ref) = enc
            .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
            .unwrap();
        assert!(info_ref.sb_changed > 0);
        let dec_ref_cpu = cpu_dec.decode_frame(b_ref).unwrap();
        let dec_ref_gpu = gpu_dec.decode_frame(b_ref).unwrap();
        assert_eq!(dec_ref_cpu, dec_ref_gpu);
        let bgra_ref = dec_ref_cpu.to_bgra();
        let sse_after: u64 = bgra_ref
            .iter()
            .zip(f1.iter())
            .enumerate()
            .filter(|&(i, _)| (i & 3) != 3)
            .map(|(_, (&a, &b))| {
                let d = a as i64 - b as i64;
                (d * d) as u64
            })
            .sum();
        assert!(
            sse_after < sse_before,
            "expected refine pass to cut SSE ({sse_after} vs {sse_before})"
        );

        let (_, info_after) = enc
            .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
            .unwrap();
        assert_eq!(info_after.sb_changed, 0);
    }

    /// At coarse steps the fastest effort once kept only the lowest frequencies of a block, which erased text
    /// on a shaded background: it must stay close to the next effort.
    #[test]
    fn metal_encoder_fastest_effort_keeps_text_on_shading() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let (w, h) = (512usize, 384usize);
        // Soft-edged glyphs on a textured page, `shift` half pixels along.
        let page = |shift: usize| {
            let ink = |x2: usize, y: usize| {
                let (cx, cy) = (x2 / 18, y / 16);
                let (gx, gy) = (x2 % 18 / 4, y % 16 / 2);
                let bits = (cx * 0x9E37 + cy * 0x79B9 + 0x5A7) ^ ((cx * cy) << 3);
                usize::from(gx < 4 && gy < 6 && (bits >> ((gx + gy * 3) % 16)) & 1 == 1)
            };
            let mut f = vec![255u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let x2 = 2 * x + shift;
                    let tone = 215 + (x2 * 5 + y * 7) % 23 + (x2 / 24 + y / 16) % 12;
                    let v = tone - 45 * (ink(x2, y) + ink(x2 + 1, y));
                    f[(y * w + x) * 4..][..3].fill(v as u8);
                }
            }
            f
        };
        let error = |q: u8, flags: u32| {
            let cfg = EncoderConfig {
                q,
                ..Default::default()
            };
            let mut enc = MetalEncoderSession::new_sized(cfg, w, h).unwrap();
            let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            enc.set_rate_flags(flags);
            let mut sse = 0u64;
            for n in 0..4 {
                let f = page(n * 3);
                let bytes = enc.encode_bgra(&f, w, h, n == 0).unwrap().bytes;
                let got = dec.decode_frame(&bytes).unwrap().to_bgra();
                for (a, b) in got.iter().zip(&f) {
                    sse += u64::from(a.abs_diff(*b)).pow(2);
                }
            }
            sse
        };
        for q in [36, 42, 46] {
            let fast = error(q, RATE_FLAG_EFFORT_FAST);
            let fastest = error(q, RATE_FLAG_EFFORT_FAST | RATE_FLAG_EFFORT_FASTEST);
            assert!(fastest * 2 < fast * 3, "q {q}: {fastest} against {fast}");
        }
    }

    /// A refine beside real changes: more of the frame changes than a whole refine rides on, and
    /// slices still work down the screen to every block, keep the changing part, and stop.
    #[test]
    fn metal_encoder_refine_slices_beside_changes_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        for &(w, h) in &[(256usize, 192usize), (258, 194)] {
            let mut enc = MetalEncoderSession::new_sized(
                EncoderConfig {
                    q: 46,
                    ..Default::default()
                },
                w,
                h,
            )
            .unwrap();
            let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            let mut gpu_dec = MetalDecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            let moving_w = 64;
            // The left 64 pixels keep changing over a still picture.
            let base = make_synthetic_desktop_bgra(w, h, 3);
            let frame = |n: usize| {
                let mut f = base.clone();
                for y in 0..h {
                    for x in 0..moving_w {
                        let v = ((x + n * 7) * 3 + y * 2) as u8;
                        f[(y * w + x) * 4..][..3].copy_from_slice(&[v, v ^ 0x35, 255 - v]);
                    }
                }
                f
            };
            // Squared error of the changing part and of the rest.
            let sse = |got: &[u8], want: &[u8]| {
                let mut out = [0u64; 2];
                for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
                    if i & 3 != 3 {
                        let d = i64::from(a) - i64::from(b);
                        out[usize::from((i / 4) % w >= moving_w)] += (d * d) as u64;
                    }
                }
                out
            };
            let mut show = |bytes: &[u8]| {
                let cpu = cpu_dec.decode_frame(bytes).unwrap();
                assert_eq!(cpu, gpu_dec.decode_frame(bytes).unwrap());
                cpu.to_bgra()
            };
            let first = make_synthetic_desktop_bgra(w, h, 0);
            show(&enc.encode_bgra(&first, w, h, true).unwrap().bytes);
            let before = sse(
                &show(&enc.encode_bgra(&frame(0), w, h, false).unwrap().bytes),
                &frame(0),
            );
            enc.set_q(20);

            // A whole refine leaves a frame with this much change alone, and says so.
            enc.set_refine_wake_budget(0, false);
            enc.set_refine_next_inter(true);
            let (bytes, info) = enc
                .encode_bgra_strided_borrow(&frame(1), w * 4, w, h, false)
                .unwrap();
            assert!(!info.refine_ran);
            let changing = info.sb_changed;
            let untouched = sse(&show(bytes), &frame(1));
            // (the post-filter reaches a little past the changing part)
            assert!(untouched[1].abs_diff(before[1]) * 100 < before[1]);

            let mut left = untouched[1];
            let mut slices = 0;
            loop {
                let f = frame(2 + slices);
                enc.set_refine_wake_budget(4, slices == 0);
                enc.set_refine_next_inter(true);
                let (bytes, info) = enc
                    .encode_bgra_strided_borrow(&f, w * 4, w, h, false)
                    .unwrap();
                assert!(info.refine_ran);
                assert!(
                    info.sb_changed <= changing + 4,
                    "{} blocks",
                    info.sb_changed
                );
                let now = sse(&show(bytes), &f);
                assert!(
                    now[1] <= left + left / 100,
                    "slice {slices}: {} after {left}",
                    now[1]
                );
                assert!(
                    now[0] <= untouched[0] * 3 / 2,
                    "the changing part: {} against {}",
                    now[0],
                    untouched[0]
                );
                left = now[1];
                slices += 1;
                if !info.refine_sweep_open {
                    break;
                }
                assert!(slices < 40, "the sweep never ends");
            }
            assert!(slices > 2, "{slices} slices");
            assert!(left * 2 < before[1], "{left} left of {}", before[1]);
        }
    }

    #[test]
    fn metal_encoder_thin_link_flags_compact_sync_and_high_churn_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Test both 32-aligned (192x128) and unaligned partial-edge (194x130) frames!
        for &(w, h) in &[(192usize, 128usize), (194, 130)] {
            let mut enc = MetalEncoderSession::new_sized(
                EncoderConfig {
                    q: 32,
                    ..Default::default()
                },
                w,
                h,
            )
            .unwrap();
            let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            let mut gpu_dec = MetalDecoderSession::new_capped(true, w as u32, h as u32).unwrap();

            let f0 = make_synthetic_desktop_bgra(w, h, 0);
            let f1 = make_synthetic_desktop_bgra(w, h, 2);
            let f2 = make_synthetic_desktop_bgra(w, h, 5);

            // 1. Sub420-only clamp at q = 30 (below q = 36 threshold, forced via rate flags)
            enc.set_q(30);
            enc.set_rate_flags(RATE_FLAG_DISABLE_KEY_BOOST | RATE_FLAG_CLAMP_CHROMA_420);
            let r0 = enc.encode_bgra(&f0, w, h, true).unwrap();
            assert_eq!(r0.breakdown.chroma_444, 0);
            let c0 = cpu_dec.decode_frame(&r0.bytes).unwrap();
            let g0 = gpu_dec.decode_frame(&r0.bytes).unwrap();
            assert_eq!(enc.recon_ycc(), c0);
            assert_eq!(c0, g0);

            // 2. LF chroma clamp + high-churn fast inter at q = 54
            enc.set_q(54);
            enc.set_rate_flags(
                RATE_FLAG_DISABLE_KEY_BOOST
                    | RATE_FLAG_CLAMP_CHROMA_420
                    | RATE_FLAG_CLAMP_CHROMA_LF
                    | RATE_FLAG_HIGH_CHURN_FAST,
            );
            let r1 = enc.encode_bgra(&f1, w, h, false).unwrap();
            assert_eq!(r1.breakdown.chroma_444, 0);
            assert_eq!(r1.breakdown.b8_ibc, 0);
            let c1 = cpu_dec.decode_frame(&r1.bytes).unwrap();
            let g1 = gpu_dec.decode_frame(&r1.bytes).unwrap();
            assert_eq!(enc.recon_ycc(), c1);
            assert_eq!(c1, g1);

            // 3. Compact sync keyframe at q = 63 (`qstep = 861`) + subsequent inter frame
            enc.set_q(63);
            enc.set_rate_flags(
                RATE_FLAG_DISABLE_KEY_BOOST
                    | RATE_FLAG_CLAMP_CHROMA_420
                    | RATE_FLAG_CLAMP_CHROMA_LF
                    | RATE_FLAG_COMPACT_SYNC,
            );
            let rk = enc.encode_bgra(&f1, w, h, true).unwrap();
            assert_eq!(rk.breakdown.b8_ibc, 0);
            assert_eq!(rk.breakdown.chroma_444, 0);
            assert!(rk.bytes.len() < r0.bytes.len());
            let ck = cpu_dec.decode_frame(&rk.bytes).unwrap();
            let gk = gpu_dec.decode_frame(&rk.bytes).unwrap();
            assert_eq!(enc.recon_ycc(), ck);
            assert_eq!(ck, gk);

            enc.set_q(48);
            enc.set_rate_flags(RATE_FLAG_DISABLE_KEY_BOOST | RATE_FLAG_CLAMP_CHROMA_420);
            let r2 = enc.encode_bgra(&f2, w, h, false).unwrap();
            assert_eq!(r2.breakdown.chroma_444, 0);
            let c2 = cpu_dec.decode_frame(&r2.bytes).unwrap();
            let g2 = gpu_dec.decode_frame(&r2.bytes).unwrap();
            assert_eq!(enc.recon_ycc(), c2);
            assert_eq!(c2, g2);

            // 4. Adaptive effort Tier 1 (`RATE_FLAG_EFFORT_FAST`) & Tier 2 (`RATE_FLAG_EFFORT_FASTEST`)
            //    key + inter frames decode bit-exact across CPU & Metal decoders, and clear cleanly back to Tier 0.
            for &effort_flag in &[RATE_FLAG_EFFORT_FAST, RATE_FLAG_EFFORT_FASTEST] {
                enc.set_q(28);
                enc.set_rate_flags(effort_flag);
                let rek = enc.encode_bgra(&f0, w, h, true).unwrap();
                assert_eq!(rek.breakdown.b8_ibc, 0);
                assert_eq!(rek.breakdown.chroma_444, 0);
                let cek = cpu_dec.decode_frame(&rek.bytes).unwrap();
                let gek = gpu_dec.decode_frame(&rek.bytes).unwrap();
                assert_eq!(enc.recon_ycc(), cek);
                assert_eq!(cek, gek);

                let rei = enc.encode_bgra(&f2, w, h, false).unwrap();
                assert_eq!(rei.breakdown.b8_ibc, 0);
                assert_eq!(rei.breakdown.chroma_444, 0);
                let cei = cpu_dec.decode_frame(&rei.bytes).unwrap();
                let gei = gpu_dec.decode_frame(&rei.bytes).unwrap();
                assert_eq!(enc.recon_ycc(), cei);
                assert_eq!(cei, gei);
            }

            enc.set_q(24);
            enc.set_rate_flags(0);
            let r_back = enc.encode_bgra(&f1, w, h, false).unwrap();
            let c_back = cpu_dec.decode_frame(&r_back.bytes).unwrap();
            let g_back = gpu_dec.decode_frame(&r_back.bytes).unwrap();
            assert_eq!(enc.recon_ycc(), c_back);
            assert_eq!(c_back, g_back);
        }
    }

    fn strip_c_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let bytes = src.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
        out
    }

    fn contains_ident(code: &str, ident: &str) -> bool {
        let cb = code.as_bytes();
        let ib = ident.as_bytes();
        if ib.is_empty() || cb.len() < ib.len() {
            return false;
        }
        let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let mut pos = 0usize;
        while let Some(rel) = code[pos..].find(ident) {
            let start = pos + rel;
            let end = start + ib.len();
            let prev_ok = start == 0 || !is_word(cb[start - 1]);
            let next_ok = end == cb.len() || !is_word(cb[end]);
            if prev_ok && next_ok {
                return true;
            }
            pos = start + 1;
        }
        false
    }

    #[test]
    fn shaders_stay_within_apple7_feature_set() {
        // Sanity-check comment stripping + identifier matching first.
        let sample =
            "// atomic_ulong in comment\n/* atomic_max_explicit */\ndevice atomic_uint* p;\n";
        let stripped_sample = strip_c_comments(sample);
        assert!(!contains_ident(&stripped_sample, "atomic_ulong"));
        assert!(!contains_ident(&stripped_sample, "atomic_max_explicit"));
        assert!(contains_ident(&stripped_sample, "atomic_uint"));

        // `MTLGPUFamilyApple7` (all M1 Macs and A14 iPads) supports 32-bit `atomic_uint` /
        // `atomic_int` (`atomic_fetch_{add,sub,min,max,and,or,xor}_explicit`), whereas 64-bit
        // `atomic_ulong` / `atomic_long` (`atomic_max_explicit` / `atomic_min_explicit`) and
        // `bfloat` require `MTLGPUFamilyApple8+` (M2+). Guard both assembled MSL libraries so CI
        // and Apple8+ dev machines catch any Apple7-incompatible regression immediately.
        let forbidden = [
            "atomic_ulong",
            "atomic_long",
            "atomic_max_explicit",
            "atomic_min_explicit",
            "bfloat",
            "bfloat2",
            "bfloat3",
            "bfloat4",
            "simdgroup_bfloat8x8",
        ];
        for (label, raw) in [
            (
                "gsc4_encode.metal",
                assemble_msl(include_str!("../shaders/gsc4_encode.metal")),
            ),
            (
                "gsc4_decode.metal",
                assemble_msl(include_str!("../shaders/gsc4_decode.metal")),
            ),
        ] {
            let code = strip_c_comments(&raw);
            for tok in forbidden {
                assert!(
                    !contains_ident(&code, tok),
                    "{label} uses Apple8+-only identifier '{tok}' (breaks M1 MTLGPUFamilyApple7)"
                );
            }
        }
    }

    #[test]
    fn ref_hash_entry_32bit_packing_and_tiebreak_invariants() {
        let pack = |tag4: u32, px: u32, py: u32| -> u32 {
            ((tag4 & 0xF) << 28) | ((0x3FFF - py) << 14) | (0x3FFF - px)
        };
        let unpack = |entry: u32| -> (u32, u32, u32) {
            let tag4 = entry >> 28;
            let sx = 0x3FFF - (entry & 0x3FFF);
            let sy = 0x3FFF - ((entry >> 14) & 0x3FFF);
            (tag4, sx, sy)
        };

        // Maximum valid 8x8 patch origin for 16384x16384 (`px + 8 <= 16384`) is 16376.
        for tag4 in 0..=15u32 {
            for &(px, py) in &[
                (0u32, 0u32),
                (4, 12),
                (5112, 2872),
                (16376, 0),
                (0, 16376),
                (16376, 16376),
            ] {
                let e = pack(tag4, px, py);
                assert_ne!(
                    e, 0,
                    "valid entry must never collide with empty 0u sentinel"
                );
                assert_eq!(unpack(e), (tag4, px, py));
            }
        }

        // Deterministic `atomic_fetch_max_explicit` ordering: higher tag4 wins; on equal tag4,
        // smaller `py` (top-most) wins; on equal `(tag4, py)`, smaller `px` (left-most) wins.
        assert!(pack(5, 100, 100) > pack(4, 0, 0));
        assert!(pack(7, 500, 12) > pack(7, 4, 16));
        assert!(pack(7, 8, 20) > pack(7, 12, 20));
    }

    #[test]
    fn metal_tile64_perceptual_scorer_matches_cpu_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Exercise non-mod-64 & non-mod-8 dimensions + strided row pitch across Q sweep.
        for &(w, h, pad_bytes) in &[(160usize, 112usize, 0usize), (210, 146, 32), (325, 197, 16)] {
            for &q in &[8u8, 16, 24, 38] {
                let mut enc = MetalEncoderSession::new_sized(
                    EncoderConfig {
                        q,
                        ..Default::default()
                    },
                    w,
                    h,
                )
                .expect("MetalEncoderSession::new_sized");
                let tcols = w.div_ceil(64);
                let trows = h.div_ceil(64);
                let ntiles = tcols * trows;
                let mut gpu_scores = vec![0u16; ntiles];
                let mut cpu_scores = vec![0u16; ntiles];

                for f in 0..3 {
                    let tight = make_synthetic_desktop_bgra(w, h, f);
                    let _ = enc.encode_bgra(&tight, w, h, f == 0).expect("encode_bgra");
                    // Score against both the encoded frame itself and a freshly mutated screen
                    // (simulating a pacing-skipped caret/text edit right before dissolve).
                    for probe_f in [f, f + 1] {
                        let probe_tight = make_synthetic_desktop_bgra(w, h, probe_f);
                        let stride = w * 4 + pad_bytes;
                        let mut strided = vec![0xA5u8; stride * h];
                        for r in 0..h {
                            strided[r * stride..r * stride + w * 4]
                                .copy_from_slice(&probe_tight[r * w * 4..(r + 1) * w * 4]);
                        }
                        enc.score_tiles_64_bgra(&strided, stride, &mut gpu_scores)
                            .expect("score_tiles_64_bgra");
                        let recon = enc.recon_ycc();
                        crate::color::score_tiles_64_cpu(&strided, stride, &recon, &mut cpu_scores)
                            .expect("score_tiles_64_cpu");
                        assert_eq!(
                            gpu_scores, cpu_scores,
                            "GPU vs CPU perceptual tile64 score mismatch at {w}x{h} q={q} f={f} probe={probe_f}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tier2_fast_refine_pass_heals_444_transform_chroma() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let (w, h) = (128usize, 128usize);
        // Build a continuous gradient + 1px red/cyan subpixel pattern (> 16 colors per 8x8 block
        // so palette mode cannot bypass DCT transform chroma coding).
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let base = ((x * 5 + y * 3) & 63) as u8;
                let odd = ((x ^ y) & 1) != 0;
                let (r, g, b) = if odd {
                    (220u8.saturating_add(base / 4), 40 + base, 45 + base / 2)
                } else {
                    (
                        35 + base / 2,
                        195u8.saturating_add(base / 3),
                        215u8.saturating_add(base / 4),
                    )
                };
                let off = (y * w + x) * 4;
                bgra[off] = b;
                bgra[off + 1] = g;
                bgra[off + 2] = r;
                bgra[off + 3] = 255;
            }
        }
        let src_ycc = YCoCgFrame::from_bgra(&bgra, w, h);
        let chroma_sse = |recon: &YCoCgFrame| -> u64 {
            src_ycc
                .co
                .iter()
                .zip(recon.co.iter())
                .chain(src_ycc.cg.iter().zip(recon.cg.iter()))
                .map(|(&a, &b)| {
                    let d = i64::from(a) - i64::from(b);
                    (d * d) as u64
                })
                .sum()
        };

        let mut enc = MetalEncoderSession::new_sized(
            EncoderConfig {
                q: 18,
                ..Default::default()
            },
            w,
            h,
        )
        .expect("MetalEncoderSession::new_sized");
        let mut cpu_dec = DecoderSession::new(true);

        // Frame 0: Tier-2 Sub420 keyframe (`CLAMP_CHROMA_420 | EFFORT_FAST | EFFORT_FASTEST`).
        enc.set_rate_flags(
            RATE_FLAG_CLAMP_CHROMA_420 | RATE_FLAG_EFFORT_FAST | RATE_FLAG_EFFORT_FASTEST,
        );
        let key_res = enc.encode_bgra(&bgra, w, h, true).expect("encode key");
        let cpu_key = cpu_dec
            .decode_frame(&key_res.bytes)
            .expect("cpu decode key");
        assert_eq!(enc.recon_ycc(), cpu_key);
        let key_chroma_sse = chroma_sse(&cpu_key);
        assert!(
            key_chroma_sse > 1_000_000,
            "1px colored pattern under Sub420 must exhibit high initial chroma SSE (got {key_chroma_sse})"
        );

        // Frame 1: Tier-2 fast 4:4:4 refine (`EFFORT_FAST | EFFORT_FASTEST`, `CLAMP_CHROMA_420` cleared).
        enc.set_rate_flags(RATE_FLAG_EFFORT_FAST | RATE_FLAG_EFFORT_FASTEST);
        enc.set_refine_next_inter(true);
        let ref_res = enc.encode_bgra(&bgra, w, h, false).expect("encode refine");
        let cpu_ref = cpu_dec
            .decode_frame(&ref_res.bytes)
            .expect("cpu decode refine");
        assert_eq!(enc.recon_ycc(), cpu_ref);
        let refined_chroma_sse = chroma_sse(&cpu_ref);
        assert!(
            refined_chroma_sse * 4 < key_chroma_sse,
            "Tier-2 fast refine must heal 4:2:0 -> 4:4:4 transform chroma (before={key_chroma_sse}, after={refined_chroma_sse})"
        );

        // Conversely, if `CLAMP_CHROMA_420` stays set (e.g. < 6 Mbps link), refine honors the 4:2:0 clamp.
        let mut enc_clamped = MetalEncoderSession::new_sized(
            EncoderConfig {
                q: 18,
                ..Default::default()
            },
            w,
            h,
        )
        .expect("MetalEncoderSession::new_sized");
        enc_clamped.set_rate_flags(
            RATE_FLAG_CLAMP_CHROMA_420 | RATE_FLAG_EFFORT_FAST | RATE_FLAG_EFFORT_FASTEST,
        );
        let _ = enc_clamped
            .encode_bgra(&bgra, w, h, true)
            .expect("clamped key");
        enc_clamped.set_refine_next_inter(true);
        let _ = enc_clamped
            .encode_bgra(&bgra, w, h, false)
            .expect("clamped refine");
        let clamped_chroma_sse = chroma_sse(&enc_clamped.recon_ycc());
        assert!(
            refined_chroma_sse * 4 < clamped_chroma_sse,
            "4:4:4 Tier-2 refine must beat 4:2:0-clamped refine on 1px chroma (444={refined_chroma_sse}, 420={clamped_chroma_sse})"
        );
    }

    #[test]
    fn metal_encoder_full_frame_dense_palette_ui_panel_never_overflows_pal_pool() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Regression test for M1 `ui_panel.scap`: a high-block-count (`> 16,384` `8x8` blocks)
        // 2-color dense UI text/glyph panel where > 90% of `8x8` blocks select `B8_PALETTE`
        // across all effort tiers (`0..=2`) and `q = 1` lossless settle must never overflow
        // `pal_pool` and must decode bit-exact against both CPU and Metal decoders.
        let (w, h) = (1600usize, 1024usize); // 200 * 128 = 25,600 8x8 blocks (> 16,384 min cap)
        let nblocks = w.div_ceil(8) * h.div_ceil(8);
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            let by = y / 8;
            let iy = y % 8;
            for x in 0..w {
                let bx = x / 8;
                let ix = x % 8;
                // Unique per-block 2-color glyph mask so blocks do not collapse into solid SB32/MB16
                // or duplicate IBC matches, forcing almost every 8x8 block onto `B8_PALETTE`.
                let seed = (bx * 131 + by * 977) as u32;
                let bit = ((ix ^ iy) as u32 + (seed & 7)) & 3 == 0 || (ix == (seed as usize & 7));
                let fg_r = (40 + (seed & 0x7F)) as u8;
                let fg_g = (30 + ((seed >> 7) & 0x7F)) as u8;
                let fg_b = (50 + ((seed >> 14) & 0x7F)) as u8;
                let (b, g, r) = if bit {
                    (fg_b, fg_g, fg_r)
                } else {
                    (248, 250, 252)
                };
                let off = (y * w + x) * 4;
                bgra[off] = b;
                bgra[off + 1] = g;
                bgra[off + 2] = r;
                bgra[off + 3] = 255;
            }
        }

        let mut metal_dec =
            crate::metal_decoder::MetalDecoderSession::new(true).expect("MetalDecoderSession::new");
        for (effort, q) in [(0u8, 24u8), (1, 24), (2, 24), (2, 1)] {
            let mut enc = MetalEncoderSession::new_sized(
                EncoderConfig {
                    q,
                    effort,
                    ..Default::default()
                },
                w,
                h,
            )
            .expect("MetalEncoderSession::new_sized");
            let res = enc
                .encode_bgra(&bgra, w, h, true)
                .expect("dense palette UI panel keyframe encode");
            assert!(
                res.breakdown.b8_palette > nblocks / 2,
                "expected > 50% B8_PALETTE blocks ({} / {nblocks}) at effort={effort} q={q}",
                res.breakdown.b8_palette
            );
            let mut cpu_dec = DecoderSession::new(true);
            let cpu_ycc = cpu_dec.decode_frame(&res.bytes).expect("cpu decode");
            assert_eq!(enc.recon_ycc(), cpu_ycc);
            let (gpu_bgra, _) = metal_dec
                .decode_frame_bgra(&res.bytes)
                .expect("metal decode");
            let cpu_bgra = cpu_ycc.to_bgra();
            assert_eq!(gpu_bgra, cpu_bgra.as_slice());
            if q == 1 {
                assert_eq!(
                    gpu_bgra,
                    bgra.as_slice(),
                    "q=1 reversible YCoCg-R palette panel must reconstruct bit-exact BGRA"
                );
            }
        }
    }

    #[test]
    fn metal_encoder_q1_lossless_bit_exact_across_efforts_odd_dims_and_rate_flags() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Odd dimensions + >8-color antialiased UI ramps + 1-px +/-1 Co/Cg chroma perturbations +
        // high-frequency RGB noise verify all 7 lossless traps remain closed across efforts 0..=2.
        let (w, h) = (195usize, 131usize);
        let make_frame = |shift: usize| -> Vec<u8> {
            let mut bgra = vec![0u8; w * h * 4];
            let mut rng = 0x243f_6a88_85a3_08d3u64 ^ (shift as u64 * 0x1319_8a2e);
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    let (r, g, b) = if y < 32 && x < 64 {
                        if x == 17 && y == 13 {
                            (65, 90, 120)
                        } else {
                            (64, 90, 120)
                        }
                    } else if (32..72).contains(&y) && x < 140 {
                        let edge = ((x + shift) % 16) as i32;
                        if edge < 11 {
                            (246, 248, 251)
                        } else {
                            let t = (edge - 10) * 43;
                            (
                                (246 - t).clamp(12, 250) as u8,
                                (248 - t / 2).clamp(18, 250) as u8,
                                (251 - t / 3).clamp(24, 252) as u8,
                            )
                        }
                    } else {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let n0 = ((rng >> 40) & 0x3F) as u8;
                        let n1 = ((rng >> 48) & 0x3F) as u8;
                        let n2 = ((rng >> 56) & 0x3F) as u8;
                        (
                            (((x * 9 + shift * 11) & 0xFF) as u8).wrapping_add(n0),
                            (((y * 13 + shift * 7) & 0xFF) as u8).wrapping_add(n1),
                            ((((x ^ y) * 19 + shift * 3) & 0xFF) as u8).wrapping_add(n2),
                        )
                    };
                    bgra[off] = b;
                    bgra[off + 1] = g;
                    bgra[off + 2] = r;
                    bgra[off + 3] = 255;
                }
            }
            bgra
        };
        let f0 = make_frame(0);
        let f1 = make_frame(5);
        let mut metal_dec =
            crate::metal_decoder::MetalDecoderSession::new(true).expect("MetalDecoderSession::new");

        for rate_flags in [
            0u32,
            RATE_FLAG_EFFORT_FAST,
            RATE_FLAG_EFFORT_FASTEST,
            RATE_FLAG_DISABLE_KEY_BOOST
                | RATE_FLAG_CLAMP_CHROMA_420
                | RATE_FLAG_CLAMP_CHROMA_LF
                | RATE_FLAG_COMPACT_SYNC
                | RATE_FLAG_HIGH_CHURN_FAST
                | RATE_FLAG_EFFORT_FASTEST,
        ] {
            let mut enc = MetalEncoderSession::new_sized(
                EncoderConfig {
                    q: 1,
                    ..Default::default()
                },
                w,
                h,
            )
            .expect("MetalEncoderSession::new_sized");
            enc.set_rate_flags(rate_flags);
            let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();

            let (k_bytes, k_info) = enc
                .encode_bgra_strided_borrow(&f0, w * 4, w, h, true)
                .expect("q=1 key encode");
            assert_eq!(k_info.sb_non_exact, 0);
            let k_vec = k_bytes.to_vec();
            let cpu_k = cpu_dec
                .decode_frame(&k_vec)
                .expect("cpu key decode")
                .to_bgra();
            let (gpu_k, _) = metal_dec.decode_frame_bgra(&k_vec).expect("gpu key decode");
            assert_eq!(
                cpu_k, f0,
                "CPU decode of Metal q=1 keyframe must be bit-exact (flags={rate_flags:#x})"
            );
            assert_eq!(
                gpu_k,
                f0.as_slice(),
                "Metal decode of Metal q=1 keyframe must be bit-exact"
            );

            let (i_bytes, i_info) = enc
                .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
                .expect("q=1 inter encode");
            assert_eq!(i_info.sb_non_exact, 0);
            let i_vec = i_bytes.to_vec();
            let cpu_i = cpu_dec
                .decode_frame(&i_vec)
                .expect("cpu inter decode")
                .to_bgra();
            let (gpu_i, _) = metal_dec
                .decode_frame_bgra(&i_vec)
                .expect("gpu inter decode");
            assert_eq!(
                cpu_i, f1,
                "CPU decode of Metal q=1 inter frame must be bit-exact"
            );
            assert_eq!(
                gpu_i,
                f1.as_slice(),
                "Metal decode of Metal q=1 inter frame must be bit-exact"
            );
        }
    }

    /// A frame with a block the GPU left undecided, or holding a decision this frame can't have,
    /// fails instead of aborting the Host or reaching the Viewer, one thread or many, on both encode
    /// paths. The key frame after it decodes to the encoder's own picture.
    #[test]
    fn a_frame_with_a_bad_decision_fails_and_the_next_key_frame_recovers() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let stale = |kind: u8, param: u8, off_y: i32| GpuSb32Dec {
            kind,
            param,
            off_y,
            has_resid: 1,
            ..Default::default()
        };
        // (kind, param, coefficients) and whether a key frame carries it.
        let faults = [
            (stale(SB32_UNDECIDED, 0, 0), false),
            (stale(SB32_GLOBAL_SKIP, 14, 0), false),
            (stale(SB32_INTER, 15, i32::MAX - 2048), false),
            (stale(SB32_INTRA, 200, 0), false),
            (stale(SB32_INTER, 15, 0), true),
        ];
        for (w, h) in [(128usize, 96usize), (1280, 768)] {
            let picture = |k: usize| -> Vec<u8> {
                (0..w * h)
                    .flat_map(|i| {
                        let (x, y) = (i % w, i / w);
                        [(x * k) as u8, (y * 3 + k) as u8, (x ^ y) as u8, 255]
                    })
                    .collect()
            };
            let mut enc = MetalEncoderSession::new_sized(EncoderConfig::default(), w, h).unwrap();
            let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
            let slot = Mutex::new(MetalRansSlot::new());
            let mut rans = MetalRansBackend::new();
            for (n, &(fault, on_key)) in faults.iter().enumerate() {
                for pipelined in [false, true] {
                    let mut encode = |enc: &mut MetalEncoderSession, k: usize, key: bool| {
                        let src = picture(k);
                        if pipelined {
                            enc.prepare_bgra_strided_into_slot(&src, w * 4, w, h, key, &slot)?;
                            let mut s = slot.lock().unwrap();
                            rans.finish_slot(&mut s);
                            Ok(s.bytes().to_vec())
                        } else {
                            enc.encode_bgra_strided_borrow(&src, w * 4, w, h, key)
                                .map(|(b, _)| b.to_vec())
                        }
                    };
                    for (k, key) in [(1, true), (2, false)] {
                        let bytes: Result<Vec<u8>, String> = encode(&mut enc, k, key);
                        assert_eq!(dec.decode_frame(&bytes.unwrap()).unwrap(), enc.recon_ycc());
                    }
                    enc.next_stale_decision = Some(fault);
                    let sent = encode(&mut enc, 3, on_key);
                    assert!(sent.is_err(), "{w}x{h} fault {n} pipelined {pipelined}");
                }
            }
        }
    }

    #[test]
    fn metal_encoder_progressive_q1_settle_drains_non_exact_sbs_to_bit_exact_zero() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // 4x3 = 12 `32x32` superblocks (`128 x 96`): encode keyframe `f0` + motion frame `f1` at
        // lossy `q = 44`, then progressively settle static `f1` at `q = 1` with `max_wake_sbs = 3`.
        let (w, h) = (128usize, 96usize);
        let make_noisy = |seed_bias: u64| -> Vec<u8> {
            let mut bgra = vec![0u8; w * h * 4];
            let mut rng = 0x6a09_e667_f3bc_c908u64 ^ seed_bias;
            for y in 0..h {
                for x in 0..w {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let off = (y * w + x) * 4;
                    bgra[off] = ((rng >> 24) & 0xFF) as u8;
                    bgra[off + 1] = ((rng >> 32) & 0xFF) as u8;
                    bgra[off + 2] = ((rng >> 40) & 0xFF) as u8;
                    bgra[off + 3] = 255;
                }
            }
            bgra
        };
        let f0 = make_noisy(0x1111);
        let f1 = make_noisy(0x2222);

        let mut enc = MetalEncoderSession::new_sized(
            EncoderConfig {
                q: 44,
                ..Default::default()
            },
            w,
            h,
        )
        .expect("MetalEncoderSession::new_sized");
        let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
        let mut metal_dec =
            crate::metal_decoder::MetalDecoderSession::new(true).expect("MetalDecoderSession::new");

        let (k_bytes, k_info) = enc
            .encode_bgra_strided_borrow(&f0, w * 4, w, h, true)
            .expect("lossy key");
        assert!(k_info.sb_non_exact > 0);
        let k_vec = k_bytes.to_vec();
        let _ = cpu_dec.decode_frame(&k_vec).unwrap();
        let _ = metal_dec.decode_frame_bgra(&k_vec).unwrap();

        let (m_bytes, m_info) = enc
            .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
            .expect("lossy motion");
        assert_eq!(m_info.sb_total, 12);
        assert!(m_info.sb_non_exact > 0);
        let m_vec = m_bytes.to_vec();
        let _ = cpu_dec.decode_frame(&m_vec).unwrap();
        let (lossy_gpu, _) = metal_dec.decode_frame_bgra(&m_vec).unwrap();
        assert_ne!(lossy_gpu, f1.as_slice());

        // Progressive lossless settle: 12 SBs / 3 SBs per slice = 4 slices -> 0 non-exact SBs.
        enc.set_q(1);
        enc.set_lossless_wake_budget(3);
        let mut prev_rem = u32::MAX;
        let mut slices = 0usize;
        loop {
            let (s_bytes, s_info) = enc
                .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
                .expect("progressive q=1 slice");
            slices += 1;
            assert!(
                s_info.sb_changed <= 3 && s_info.sb_changed > 0,
                "expected 1..=3 woken SBs on slice {slices}, got {}",
                s_info.sb_changed
            );
            assert!(
                s_info.sb_non_exact < prev_rem,
                "sb_non_exact must drain strictly monotonically ({prev_rem} -> {})",
                s_info.sb_non_exact
            );
            prev_rem = s_info.sb_non_exact;
            let s_vec = s_bytes.to_vec();
            let cpu_frame = cpu_dec.decode_frame(&s_vec).unwrap();
            assert_eq!(enc.recon_ycc(), cpu_frame);
            let (gpu_frame, _) = metal_dec.decode_frame_bgra(&s_vec).unwrap();
            assert_eq!(gpu_frame, cpu_frame.to_bgra().as_slice());
            if s_info.sb_non_exact == 0 {
                assert_eq!(
                    gpu_frame,
                    f1.as_slice(),
                    "settled frame must be 100% bit-exact BGRA8"
                );
                break;
            }
            assert!(
                slices < 8,
                "progressive settle exceeded expected slice count"
            );
        }
        assert_eq!(
            slices, 4,
            "12 non-exact SBs at budget 3 must settle in 4 slices"
        );

        // Subsequent static frame at q = 1 must wake 0 SBs (`INV-10` static fast path).
        let (_, idle_info) = enc
            .encode_bgra_strided_borrow(&f1, w * 4, w, h, false)
            .expect("post-settle static frame");
        assert_eq!(idle_info.sb_changed, 0);
        assert_eq!(idle_info.sb_non_exact, 0);

        // Returning back to `f0` after lossless settle must also settle `f0` bit-exact (never
        // tricked by stale lossy GOLDEN_REF from the initial q=44 keyframe!).
        enc.set_lossless_wake_budget(0);
        let (back_bytes, back_info) = enc
            .encode_bgra_strided_borrow(&f0, w * 4, w, h, false)
            .expect("return to f0 at q=1");
        assert_eq!(back_info.sb_non_exact, 0);
        let back_vec = back_bytes.to_vec();
        let cpu_back = cpu_dec.decode_frame(&back_vec).unwrap().to_bgra();
        let (gpu_back, _) = metal_dec.decode_frame_bgra(&back_vec).unwrap();
        assert_eq!(cpu_back, f0);
        assert_eq!(gpu_back, f0.as_slice());
    }

    #[test]
    fn metal_encoder_effort2_non_coarse_inter_palette_checker_and_settle_bit_exact() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Regression test for two Effort-2 (`EF_EFFORT_FASTEST`) high-Q (`q = 42..52`) DPB parity bugs:
        // 1. `!has_coarse` inter frames where an odd `8x8` 2-color block defers out of Pass 2B
        //    (`cost0 <= 18 * lambda`, `cost0 > intra_proxy * 1.02`, `ready[odd] = 0`) adjacent to
        //    an even `8x8` diagonal gradient (`IntraChecker` in Pass 3A) + post-filter (`q >= 42`),
        //    which previously emitted Pass-2 `B8_PALETTE` inside Pass 3B (`k_enc_pass3b_odd8`).
        // 2. `SB32_INTER` at `q >= 46` where `inter32_qpx2 = min(q_px^2, 196)` lowers `max_resid_sse`
        //    (`742,464`) below `split_ceiling`, rejecting before writing `pred_y/co/cg` to `recon_dpb`.
        let (w, h) = (256usize, 192usize); // 8x6 = 48 `32x32` superblocks (`!has_coarse` when <= 8 SBs change)
        let build_frame = |phase: usize| -> Vec<u8> {
            let mut bgra = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let sbx = x / 32;
                    let sby = y / 32;
                    let bx = x / 8;
                    let by = y / 8;
                    let is_odd = ((bx + by) & 1) != 0;
                    let (b, g, r) = if sby == 1 && (1..=4).contains(&sbx) {
                        // Sparse changed SBs (`!has_coarse`): mix unchanged even/odd left column
                        // with 2-color horizontal-step odd blocks (delta = 2..4 px per phase so
                        // `sse0` lands inside `11..17 * lambda` at `q = 42`) right above/below
                        // diagonal-gradient even `IntraChecker` blocks.
                        let local_mx = bx & 1;
                        if local_mx == 0 && phase > 0 {
                            // Unchanged left half of MB16 (`SkipZero` in Pass 2B, `ready = 1`)
                            (40u8, 64u8, 96u8)
                        } else if local_mx == 0 {
                            (40u8, 64u8, 96u8)
                        } else if is_odd {
                            let shift = (phase as u8).saturating_mul((sbx as u8) + 1);
                            if (y & 7) < 4 {
                                (
                                    30u8.wrapping_add(shift),
                                    85u8.wrapping_add(shift),
                                    110u8.wrapping_sub(shift),
                                )
                            } else {
                                (
                                    220u8.wrapping_sub(shift),
                                    185u8.wrapping_sub(shift),
                                    150u8.wrapping_add(shift),
                                )
                            }
                        } else {
                            // Diagonal smooth + textured gradient -> `B8_DEFERRED` -> Pass 3A `IntraChecker`
                            let lx = (x & 7) as u8;
                            let ly = (y & 7) as u8;
                            let p = (phase as u8).wrapping_mul(29);
                            let v = lx
                                .wrapping_mul(19)
                                .wrapping_add(ly.wrapping_mul(17))
                                .wrapping_add(p);
                            (
                                v,
                                v.wrapping_add(45 ^ (lx << 2)),
                                240u8.wrapping_sub(v >> 1),
                            )
                        }
                    } else if sby == 3 && (2..=3).contains(&sbx) && phase > 0 {
                        // High-SSE (`~7.5e5` luma SSE across 1024 px) SB32 inter change at `q = 46..52`
                        let v = (((x * 37 + y * 53 + phase * 97) & 0xFF) as u8) ^ 0x5A;
                        (v, v.wrapping_add(33), v.wrapping_sub(41))
                    } else {
                        // Static background across 40/48 SBs so inter frames stay `!has_coarse`
                        let bg = (((x * 5 + y * 3) & 0x3F) as u8) + 64;
                        (bg, bg + 12, bg - 8)
                    };
                    let off = (y * w + x) * 4;
                    bgra[off] = b;
                    bgra[off + 1] = g;
                    bgra[off + 2] = r;
                    bgra[off + 3] = 255;
                }
            }
            bgra
        };

        let f0 = build_frame(0);
        let f1 = build_frame(1);
        let f2 = build_frame(2);

        let mut enc = MetalEncoderSession::new_sized(
            EncoderConfig {
                q: 42,
                effort: 2,
                clamp_chroma_420: true,
                ..Default::default()
            },
            w,
            h,
        )
        .expect("MetalEncoderSession::new_sized");
        let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
        let mut metal_dec =
            crate::metal_decoder::MetalDecoderSession::new(true).expect("MetalDecoderSession::new");

        for (idx, (frame, q, is_key)) in [(&f0, 42u8, true), (&f1, 42, false), (&f2, 48, false)]
            .into_iter()
            .enumerate()
        {
            enc.set_q(q);
            let (bytes, _info) = enc
                .encode_bgra_strided_borrow(frame, w * 4, w, h, is_key)
                .expect("effort-2 encode");
            let bit_vec = bytes.to_vec();
            let cpu_ycc = cpu_dec.decode_frame(&bit_vec).expect("cpu decode");
            assert_eq!(
                enc.recon_ycc(),
                cpu_ycc,
                "Effort-2 Metal encoder DPB diverged from CPU decoder at step {idx} (q={q})"
            );
            let (gpu_bgra, _) = metal_dec.decode_frame_bgra(&bit_vec).expect("metal decode");
            assert_eq!(
                gpu_bgra,
                cpu_ycc.to_bgra().as_slice(),
                "Metal decoder diverged from CPU decoder at step {idx} (q={q})"
            );
        }

        // Settle `f2` to 100% bit-exact lossless via progressive `q = 1` in-stream wakeup.
        enc.set_q(1);
        enc.set_lossless_wake_budget(8);
        let mut iters = 0usize;
        loop {
            let (s_bytes, s_info) = enc
                .encode_bgra_strided_borrow(&f2, w * 4, w, h, false)
                .expect("progressive q=1 settle after Effort-2 motion");
            iters += 1;
            let s_vec = s_bytes.to_vec();
            let cpu_ycc = cpu_dec.decode_frame(&s_vec).expect("cpu settle decode");
            assert_eq!(enc.recon_ycc(), cpu_ycc);
            let (gpu_bgra, _) = metal_dec
                .decode_frame_bgra(&s_vec)
                .expect("metal settle decode");
            assert_eq!(gpu_bgra, cpu_ycc.to_bgra().as_slice());
            if s_info.sb_non_exact == 0 {
                assert_eq!(
                    gpu_bgra,
                    f2.as_slice(),
                    "Effort-2 -> q=1 progressive settle must reach 100% bit-exact BGRA8"
                );
                break;
            }
            assert!(iters <= 12, "progressive settle did not converge");
        }
    }

    #[test]
    fn a_coarse_frame_leaves_no_window_text_on_the_background_it_uncovers() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Two windows of text slide apart over a smooth background, most of the picture changing each frame, at the
        // coarse steps heavy motion uses. A shortcut in `k_enc_sb32_inter` used to code uncovered background as a
        // motion match with the old text still in it.
        let (w, h) = (2560usize, 1472usize);
        let background = |x: usize, y: usize| -> i32 { 60 + (x * 70 / w + y * 90 / h) as i32 };
        let text = |x: usize, y: usize| -> i32 {
            let (cell_x, cell_y) = (x / 12, y / 24);
            let hash = (cell_x * 7919 + cell_y * 104_729) % 97;
            let (lx, ly) = (x % 12, y % 24);
            let ink =
                (4..18).contains(&ly) && (lx % 5 == (hash % 5)) || (ly == 4 + hash % 13 && lx < 9);
            if ink && !hash.is_multiple_of(6) {
                20
            } else {
                250
            }
        };
        // Which background pixels a frame shows, and the frame itself.
        let frame = |shift: usize| -> (Vec<u8>, Vec<bool>) {
            let (mut bgra, mut open) = (vec![255u8; w * h * 4], vec![false; w * h]);
            for y in 0..h {
                for x in 0..w {
                    let left = x + shift < w / 2;
                    let right = x >= w / 2 + shift;
                    let v = if left {
                        text(x + shift, y)
                    } else if right {
                        text(x - shift, y + shift / 3)
                    } else {
                        open[y * w + x] = true;
                        background(x, y)
                    };
                    let at = (y * w + x) * 4;
                    bgra[at..at + 3].fill(v as u8);
                }
            }
            (bgra, open)
        };
        for (effort, high_churn_fast) in [(0u8, false), (0, true), (1, false), (2, false)] {
            for q in [40u8, 42, 46, 48] {
                let config = EncoderConfig {
                    q,
                    effort,
                    high_churn_fast,
                    clamp_chroma_420: true,
                    ..Default::default()
                };
                let mut enc = MetalEncoderSession::new_sized(config, w, h).expect("encoder");
                let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
                let mut ghosts = 0;
                for (i, shift) in [0usize, 90, 260, 520, 860].into_iter().enumerate() {
                    let (bgra, open) = frame(shift);
                    let (bytes, _) = enc
                        .encode_bgra_strided_borrow(&bgra, w * 4, w, h, i == 0)
                        .expect("encode");
                    let out = dec.decode_frame(bytes).expect("decode");
                    assert_eq!(enc.recon_ycc(), out, "q {q} effort {effort} frame {i}");
                    let out = out.to_bgra();
                    // A ghost: a 16x16 block of plain background decoded with hard edges in it.
                    for y0 in (0..h).step_by(16) {
                        for x0 in (0..w).step_by(16) {
                            if !(0..16)
                                .all(|y| open[(y0 + y) * w + x0] && open[(y0 + y) * w + x0 + 15])
                            {
                                continue;
                            }
                            let green = |x: usize, y: usize| out[((y0 + y) * w + x0 + x) * 4 + 1];
                            let edges = (0..15 * 15)
                                .map(|i| (i % 15, i / 15))
                                .filter(|&(x, y)| {
                                    let v = green(x, y);
                                    v.abs_diff(green(x + 1, y)) > 48
                                        || v.abs_diff(green(x, y + 1)) > 48
                                })
                                .count();
                            ghosts += usize::from(edges > 8);
                        }
                    }
                }
                assert_eq!(
                    ghosts, 0,
                    "blocks with old text at q {q}, effort {effort}, high churn {high_churn_fast}"
                );
            }
        }
    }

    /// Faint sharp lines a moving window leaves on the background beside it: the background no longer changes once
    /// the window has passed, so unless the encoder looks for them they stay until a refine pass.
    #[test]
    fn lines_left_on_uncovered_background_are_repainted_in_the_next_frames() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let (w, h) = (2560usize, 1472usize);
        // A soft wallpaper, and a window of text with an outline that moves left over it.
        let wallpaper = |x: usize, y: usize| -> i32 {
            let (fx, fy) = (x as f32 / 97.0, y as f32 / 61.0);
            (70.0 + 24.0 * (fx + (fy * 0.7).sin()).sin() + 18.0 * (fy + fx * 0.3).cos()) as i32
                + ((x * 7919 + y * 104_729) % 13 / 6) as i32
        };
        let window = |x: usize, y: usize| -> i32 {
            let (cx, cy) = (x / 11, y / 22);
            let hash = (cx * 7919 + cy * 104_729) % 97;
            let (lx, ly) = (x % 11, y % 22);
            if x < 2 || y < 2 {
                120
            } else if (4..17).contains(&ly) && (lx == hash % 7 || (ly == 4 + hash % 12 && lx < 8)) {
                40
            } else {
                244
            }
        };
        let frame = |n: usize| -> Vec<u8> {
            let (left, top) = (1500 - n * n * 9 - n * 11, 90 + n * n * 3);
            let mut bgra = vec![255u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let v = if (left..left + 900).contains(&x) && (top..top + 1000).contains(&y) {
                        window(x - left, y - top)
                    } else {
                        wallpaper(x, y)
                    };
                    bgra[(y * w + x) * 4..][..3].fill(v as u8);
                }
            }
            bgra
        };
        let step =
            |b: &[u8], i: usize, d: usize| i32::from(b[(i + d) * 4 + 1]) - i32::from(b[i * 4 + 1]);
        let (mut counts, mut blocks) = (Vec::new(), 0usize);
        for effort in [0u8, 1, 2] {
            for q in [42u8, 46] {
                let config = EncoderConfig {
                    q,
                    effort,
                    clamp_chroma_420: true,
                    ..Default::default()
                };
                let mut enc = MetalEncoderSession::new_sized(config, w, h).expect("encoder");
                let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
                let mut last: Option<(Vec<u8>, Vec<u8>)> = None;
                let (mut stayed, mut still) = (0usize, 0usize);
                for n in 0..12usize {
                    let src = frame(n);
                    let (bytes, _) = enc
                        .encode_bgra_strided_borrow(&src, w * 4, w, h, n == 0)
                        .expect("encode");
                    let out = dec.decode_frame(bytes).expect("decode");
                    assert_eq!(enc.recon_ycc(), out, "q {q} effort {effort} frame {n}");
                    let out = out.to_bgra();
                    if let Some((last_src, last_out)) = &last {
                        // 8x8 blocks of wallpaper with several false steps that were there a frame ago too.
                        for block in 0..(w / 8 - 1) * (h / 8 - 1) {
                            let (x0, y0) = (block % (w / 8 - 1) * 8, block / (w / 8 - 1) * 8);
                            let (mut smooth, mut lines) = (true, 0);
                            for k in 0..64 {
                                let i = (y0 + k / 8) * w + x0 + k % 8;
                                smooth &= src[i * 4 + 1] == last_src[i * 4 + 1];
                                for d in [1, w] {
                                    let truth = step(&src, i, d);
                                    smooth &= truth.abs() <= 3;
                                    lines += usize::from(
                                        (step(&out, i, d) - truth).abs() >= 8
                                            && (step(last_out, i, d) - truth).abs() >= 8,
                                    );
                                }
                            }
                            still += usize::from(smooth);
                            stayed += usize::from(smooth && lines >= 4);
                        }
                    }
                    last = Some((src, out));
                }
                counts.push((q, effort, stayed));
                blocks += still;
            }
        }
        // The encoder's choices vary a little from run to run. Without the repaint about 1,400 blocks keep lines.
        let total: usize = counts.iter().map(|c| c.2).sum();
        assert!(
            total < 450,
            "{total} of {blocks} blocks kept false lines: (q, effort, blocks) {counts:?}"
        );
    }

    #[test]
    fn refused_smooth_quadrants_skip_b8_without_stale_decisions_or_ghosts() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        // Partial-edge odd dimensions (`1292 x 740`: not a multiple of 32, 16, or 8).
        // Frame 1 primes `b8_dec` across the canvas with `MB16_SPLIT8` (`B8_INTER` / `B8_PALETTE` /
        // `B8_INTRA`) decisions; Frames 2..=4 slide a single text card across a smooth gradient so
        // `CNT_HAS_COARSE` stays `0`, exercising `MB16_DEFERRED` -> `k_enc_route_deferred` ->
        // `k_enc_pass3a_mb16` (both 16x16 intra accepts and 8x8 splits over previously-used `b8_dec`
        // slots), followed by a post-motion refine pass.
        let (w, h) = (1292usize, 740usize);
        let background = |x: usize, y: usize| -> (u8, u8, u8) {
            let b = (52 + x * 64 / w + y * 80 / h) as u8;
            let g = (60 + x * 72 / w + y * 84 / h) as u8;
            let r = (68 + x * 56 / w + y * 76 / h) as u8;
            (b, g, r)
        };
        let text = |x: usize, y: usize| -> u8 {
            let (cx, cy) = (x / 10, y / 20);
            let hash = (cx * 7919 + cy * 104_729) % 97;
            let (lx, ly) = (x % 10, y % 20);
            let ink =
                (3..16).contains(&ly) && (lx % 4 == (hash % 4)) || (ly == 3 + hash % 12 && lx < 8);
            if ink && !hash.is_multiple_of(5) {
                18
            } else {
                246
            }
        };
        let prime_frame = |phase: usize| -> Vec<u8> {
            let mut bgra = vec![255u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let v = text(x + phase * 7, y + phase * 5);
                    let at = (y * w + x) * 4;
                    bgra[at] = v;
                    bgra[at + 1] = v.wrapping_sub(((x ^ y) & 15) as u8);
                    bgra[at + 2] = v;
                }
            }
            bgra
        };
        let card_frame = |cx0: usize, cy0: usize| -> (Vec<u8>, Vec<bool>) {
            let (cw, ch) = (360usize, 260usize);
            let (mut bgra, mut open) = (vec![255u8; w * h * 4], vec![false; w * h]);
            for y in 0..h {
                for x in 0..w {
                    let at = (y * w + x) * 4;
                    if x >= cx0 && x < cx0 + cw && y >= cy0 && y < cy0 + ch {
                        let v = text(x - cx0, y - cy0);
                        bgra[at..at + 3].fill(v);
                    } else {
                        open[y * w + x] = true;
                        let (b, g, r) = background(x, y);
                        bgra[at] = b;
                        bgra[at + 1] = g;
                        bgra[at + 2] = r;
                    }
                }
            }
            (bgra, open)
        };

        for (effort, high_churn_fast) in [
            (0u8, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            for q in [40u8, 46] {
                let config = EncoderConfig {
                    q,
                    effort,
                    high_churn_fast,
                    clamp_chroma_420: true,
                    ..Default::default()
                };
                let mut enc = MetalEncoderSession::new_sized(config, w, h).expect("encoder");
                let mut cpu_dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
                let mut metal_dec = crate::metal_decoder::MetalDecoderSession::new(true)
                    .expect("MetalDecoderSession");

                // Key frame + full-canvas split-heavy inter frame to populate `b8_dec`.
                for (i, phase) in [0usize, 1].into_iter().enumerate() {
                    let f = prime_frame(phase);
                    let (bytes, _) = enc
                        .encode_bgra_strided_borrow(&f, w * 4, w, h, i == 0)
                        .expect("prime encode");
                    let packet = bytes.to_vec();
                    let out = cpu_dec.decode_frame(&packet).expect("prime cpu decode");
                    assert_eq!(enc.recon_ycc(), out);
                    let (gpu_bgra, _) = metal_dec
                        .decode_frame_bgra(&packet)
                        .expect("prime metal decode");
                    assert_eq!(gpu_bgra, out.to_bgra().as_slice());
                }

                // Move a single card over smooth background (`!has_coarse`) + post-motion refine.
                let mut ghosts = 0usize;
                let steps = [
                    (120usize, 96usize, false),
                    (340, 152, false),
                    (620, 228, false),
                    (620, 228, true),
                ];
                for (step_idx, (cx0, cy0, refine)) in steps.into_iter().enumerate() {
                    if refine {
                        enc.set_refine_next_inter(true);
                    }
                    let (bgra, open) = card_frame(cx0, cy0);
                    let (bytes, _) = enc
                        .encode_bgra_strided_borrow(&bgra, w * 4, w, h, false)
                        .expect("card encode");
                    let packet = bytes.to_vec();
                    let out = cpu_dec.decode_frame(&packet).expect("card cpu decode");
                    assert_eq!(
                        enc.recon_ycc(),
                        out,
                        "q {q} effort {effort} hc {high_churn_fast} step {step_idx}"
                    );
                    let out_bgra = out.to_bgra();
                    let (gpu_bgra, _) = metal_dec
                        .decode_frame_bgra(&packet)
                        .expect("card metal decode");
                    assert_eq!(gpu_bgra, out_bgra.as_slice());

                    for y0 in (0..h - 16).step_by(16) {
                        for x0 in (0..w - 16).step_by(16) {
                            if !(0..16)
                                .all(|y| open[(y0 + y) * w + x0] && open[(y0 + y) * w + x0 + 15])
                            {
                                continue;
                            }
                            let green =
                                |x: usize, y: usize| out_bgra[((y0 + y) * w + x0 + x) * 4 + 1];
                            let edges = (0..15 * 15)
                                .map(|i| (i % 15, i / 15))
                                .filter(|&(x, y)| {
                                    let v = green(x, y);
                                    v.abs_diff(green(x + 1, y)) > 48
                                        || v.abs_diff(green(x, y + 1)) > 48
                                })
                                .count();
                            ghosts += usize::from(edges > 8);
                        }
                    }
                }
                assert_eq!(
                    ghosts, 0,
                    "ghosts on !has_coarse path at q {q}, effort {effort}, hc {high_churn_fast}"
                );
            }
        }
    }
}
