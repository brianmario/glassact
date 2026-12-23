//! Core GPU-native screen codec encoder & decoder (`GSC4` bitstream).
//!
//! All passes have strict O(1) intra-frame dependency depth (zero block-to-block serial
//! prediction chain, zero symbol-by-symbol adaptive entropy chain):
//! - Pass 1: Parallel 1/8-scale Coarse Layer (per-64x64 8x8 DCT, key frames only; zero KB on inter)
//! - Pass 2: Parallel Temporal (`SKIP_PREV`, `SKIP_GOLDEN`, 6-slot multi-ref `INTER_GLOBAL_SKIP` qpel,
//!   `INTER_32/16/8` qpel MC, `CACHE_8`, `FLAT_SOLID`)
//! - Pass 3A: Parallel Even / 16x16 Coarse-to-Fine or 4-Sided Border Intra + In-Block Palette
//! - Pass 3B: Parallel Odd 8x8 Checkerboard 4-Sided Boundary Intra (depth 2)
//! - Pass 4: Parallel 2-Phase Intra Block Copy (`IBC_8`) reading Pass 2/3A/3B anchors (depth 3)
//! - Pass 5: Parallel 2-Pass Deblocking + Edge-Preserving Deringing
//! - Entropy: 32-lane interleaved static-table rANS with 4x4 CG reverse-scan contexts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::color::{YCoCgFrame, ycocg_rd_weight_chroma};
use crate::filter::{FilterMode, apply_postfilter};
use crate::predict::{
    CheckerBorders, CoarseLayer, IntraPred, mc_block_qpel, predict_checker_8x8,
    predict_checker_nxn, predict_coarse_block,
};
use crate::rans::{RansDecoder, RansModel, SymbolTable, Token, encode_tokens};
use crate::screen::{
    MAX_GLOBAL_MVS, MAX_PALETTE_COLORS, PaletteBlock, PatchCache, find_global_mvs_multi_ref,
    find_inter_ibc_matches, fit_palette_8x8, is_flat_8x8, plan_parallel_ibc,
};
use crate::transform::{
    TX_SCALE, TxType, dequantize_and_inv_tx_2d, nb_mag_rev, quantize_block_rdoq_cg_ext, scan_order,
};

pub(crate) const MAGIC: &[u8; 4] = b"GSC4";

/// Fixed 8-byte `VIDEO_START` configuration record (`gscC`):
/// `magic: "GSC4" (4 B) | version: 1 (u8) | bit_depth: 8 (u8) | flags: u8 (bit 0 = patch_cache) | reserved: 0 (u8)`.
pub const GSCC_LEN: usize = 8;
pub const GSCC_VERSION: u8 = 1;
pub const GSCC_BIT_DEPTH_8: u8 = 8;
pub const GSCC_FLAG_PATCH_CACHE: u8 = 1 << 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GscConfigRecord {
    pub enable_patch_cache: bool,
}

#[inline]
pub fn encode_gscc(enable_patch_cache: bool) -> [u8; GSCC_LEN] {
    let flags = if enable_patch_cache {
        GSCC_FLAG_PATCH_CACHE
    } else {
        0
    };
    [
        b'G',
        b'S',
        b'C',
        b'4',
        GSCC_VERSION,
        GSCC_BIT_DEPTH_8,
        flags,
        0,
    ]
}

#[inline]
pub fn parse_gscc(config: &[u8]) -> Result<GscConfigRecord, &'static str> {
    if config.len() != GSCC_LEN {
        return Err("invalid gscC length");
    }
    if &config[0..4] != MAGIC {
        return Err("bad gscC magic");
    }
    if config[4] != GSCC_VERSION {
        return Err("unsupported gscC version");
    }
    if config[5] != GSCC_BIT_DEPTH_8 {
        return Err("unsupported gscC bit depth");
    }
    if (config[6] & !GSCC_FLAG_PATCH_CACHE) != 0 || config[7] != 0 {
        return Err("unsupported gscC flags");
    }
    Ok(GscConfigRecord {
        enable_patch_cache: (config[6] & GSCC_FLAG_PATCH_CACHE) != 0,
    })
}
pub(crate) const MAX_IBC_PALETTE: usize = 32;
pub(crate) const IBC_CUSTOM_IDX: u8 = MAX_IBC_PALETTE as u8;
pub(crate) const NUM_REFS: usize = 6;
pub(crate) const GOLDEN_REF: usize = 5;

// --- Context IDs (all parallel-safe, zero cross-block serial adaptation) ---
pub(crate) const CTX_SB32_MODE: usize = 0; // alpha 7 (SkipPrev, InterGlobalSkip, Solid, Split16, SkipGolden, Inter32, Intra32)
pub(crate) const CTX_MB16_MODE: usize = 1; // alpha 6 (SkipPrev, Inter16, Intra16, Solid, Split8, SkipGolden)
pub(crate) const CTX_B8_MODE: usize = 2; // alpha 7 (SkipPrev, Inter8, Intra8, Ibc8, Cache8, Palette8, SkipGolden)
pub(crate) const CTX_GLOBAL_MV_IDX: usize = 3; // alpha 16 (0..14 global, 15 zero/LAST)
pub(crate) const CTX_MV_HAS_DELTA: usize = 4; // alpha 2
pub(crate) const CTX_MV_SIGN: usize = 5; // alpha 2
pub(crate) const CTX_MV_CLASS: usize = 6; // alpha 15 (0..=14, covers |v| <= 16383 for 5K/8K/16K IBC & MVs)
pub(crate) const CTX_MV_BIT: usize = 7; // alpha 2
pub(crate) const CTX_IBC_PAL_IDX: usize = 8; // alpha 33 (0..31 palette, 32 custom)
pub(crate) const CTX_CACHE_HI: usize = 9; // alpha 32
pub(crate) const CTX_CACHE_LO: usize = 10; // alpha 32
pub(crate) const CTX_INTRA_EVEN: usize = 11; // alpha 6
pub(crate) const CTX_INTRA_ODD: usize = 12; // alpha 12
pub(crate) const CTX_CHROMA_MODE: usize = 13; // alpha 3 (0=zero, 1=420, 2=444)
pub(crate) const CTX_TX_INTRA: usize = 14; // alpha 6
pub(crate) const CTX_TX_INTER: usize = 15; // alpha 4
pub(crate) const CTX_SPLIT_4X4: usize = 16; // alpha 2
pub(crate) const CTX_HAS_RESID: usize = 17; // alpha 2
pub(crate) const CTX_PAL_COUNT: usize = 18; // alpha 7 (K-2 in 0..6)
pub(crate) const CTX_PAL_MATCH_L: usize = 19; // alpha 2
pub(crate) const CTX_PAL_MATCH_U: usize = 20; // alpha 2
pub(crate) const CTX_PAL_LIT: usize = 21; // alpha 8
pub(crate) const CTX_COARSE_ACTIVE: usize = 22; // alpha 2
pub(crate) const CTX_CBP_Y: usize = 23; // alpha 2
pub(crate) const CTX_CBP_C: usize = 24; // alpha 2
pub(crate) const CTX_LAST_CG_8: usize = 25; // alpha 4 (4x4 CG index 0..3 for 8x8)
pub(crate) const CTX_LAST_CG_16: usize = 26; // alpha 16 (4x4 CG index 0..15 for 16x16)
pub(crate) const CTX_LAST_CG_32: usize = 27; // alpha 12 (compact class for 0..63 CGs on 32x32)
pub(crate) const CTX_SUB_EOB: usize = 28; // alpha 16 (last nonzero pos 0..15 in last 4x4 CG; also 4x4 EOB)
pub(crate) const CTX_EOB_BIT: usize = 29; // alpha 2
pub(crate) const CTX_COEFF_SIGN: usize = 30; // alpha 2
pub(crate) const CTX_COEFF_TAIL: usize = 31; // alpha 2
pub(crate) const CTX_SOLID_VAL: usize = 32; // alpha 16 (for solid/palette color deltas)
// 6 binary 4x4 CG coded flags: [is_chroma: 0..2][cg_nb: 0..3], alpha 2
pub(crate) const CTX_CG_CODED_BASE: usize = 33;
// 25 binary reverse-scan significance contexts:
// luma: 3 bands (DC, low-mid, high) x 5 nb_mag_rev (0..=4) = 15
// chroma: 2 bands (DC, AC) x 5 nb_mag_rev (0..=4) = 10
pub(crate) const CTX_SIG_BASE: usize = CTX_CG_CODED_BASE + 6; // 39
// 6 nonzero level-minus-1 contexts: [is_chroma: 0..2][0=DC, 1=nb<=1, 2=nb>=2], alpha 15
pub(crate) const CTX_LVL_BASE: usize = CTX_SIG_BASE + 25; // 64
pub(crate) const CTX_SB64_MODE: usize = CTX_LVL_BASE + 6; // 70: alpha 5 (SkipZero, InterGlobalSkip, Solid, Split32, SkipGolden)
pub(crate) const NUM_CTX: usize = CTX_SB64_MODE + 1; // 71 contexts total

pub(crate) const ALPHABET_SIZES: [usize; NUM_CTX] = [
    7,  // SB32_MODE
    6,  // MB16_MODE
    7,  // B8_MODE
    16, // GLOBAL_MV_IDX
    2,  // MV_HAS_DELTA
    2,  // MV_SIGN
    15, // MV_CLASS
    2,  // MV_BIT
    33, // IBC_PAL_IDX
    32, // CACHE_HI
    32, // CACHE_LO
    6,  // INTRA_EVEN
    12, // INTRA_ODD
    3,  // CHROMA_MODE
    6,  // TX_INTRA
    4,  // TX_INTER
    2,  // SPLIT_4X4
    2,  // HAS_RESID
    7,  // PAL_COUNT
    2,  // PAL_MATCH_L
    2,  // PAL_MATCH_U
    8,  // PAL_LIT
    2,  // COARSE_ACTIVE
    2,  // CBP_Y
    2,  // CBP_C
    4,  // LAST_CG_8
    16, // LAST_CG_16
    12, // LAST_CG_32
    16, // SUB_EOB
    2,  // EOB_BIT
    2,  // COEFF_SIGN
    2,  // COEFF_TAIL
    16, // SOLID_VAL
    // 6 binary CG coded flags
    2, 2, 2, 2, 2, 2, // 25 binary reverse-scan significance contexts
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    // 6 level-minus-1 contexts
    15, 15, 15, 15, 15, 15, // SB64_MODE
    5,
];

pub(crate) fn default_rans_model() -> RansModel {
    let mut tables = Vec::with_capacity(NUM_CTX);
    for (c, &alpha) in ALPHABET_SIZES.iter().enumerate() {
        let mut counts = vec![10u64; alpha];
        if (CTX_CG_CODED_BASE..CTX_SIG_BASE).contains(&c) {
            let nb = (c - CTX_CG_CODED_BASE) % 3;
            let coded_p = match nb {
                0 => 1000,
                1 => 2200,
                _ => 3100,
            };
            counts = vec![4096 - coded_p, coded_p];
        } else if (CTX_SIG_BASE..CTX_LVL_BASE).contains(&c) {
            let nb = (c - CTX_SIG_BASE) % 5;
            let nz_p = match nb {
                0 => 320,
                1 => 950,
                2 => 1600,
                3 => 2200,
                _ => 2700,
            };
            counts = vec![4096 - nz_p, nz_p];
        } else if (CTX_LVL_BASE..CTX_SB64_MODE).contains(&c) {
            counts = vec![2400, 700, 320, 180, 110, 70, 50, 40, 25, 15, 10, 6, 4, 2, 1];
        } else if c == CTX_SB64_MODE {
            counts = vec![1800, 600, 300, 1200, 196];
        } else if c == CTX_SB32_MODE {
            counts = vec![1600, 550, 200, 850, 150, 400, 346];
        } else if c == CTX_MB16_MODE {
            counts = vec![1200, 1100, 600, 300, 750, 146];
        } else if c == CTX_B8_MODE {
            counts = vec![900, 900, 1100, 450, 300, 300, 146];
        } else if c == CTX_SOLID_VAL {
            counts = vec![
                800, 500, 400, 300, 250, 200, 160, 130, 120, 100, 80, 60, 40, 25, 15, 10,
            ];
        } else if c == CTX_MV_CLASS {
            counts[0] = 1600;
            counts[1] = 800;
            counts[2] = 400;
            counts[3] = 200;
            counts[4] = 100;
            for v in counts.iter_mut().skip(5).take(8) {
                *v = 20;
            }
            counts[13] = 4;
            counts[14] = 2;
        } else if c == CTX_CHROMA_MODE {
            counts = vec![2000, 1400, 696];
        } else if c == CTX_TX_INTRA {
            counts = vec![2600, 350, 350, 350, 220, 220];
        } else if c == CTX_TX_INTER {
            counts = vec![3000, 350, 350, 350];
        } else if c == CTX_SPLIT_4X4 {
            counts = vec![3400, 600];
        } else if c == CTX_HAS_RESID {
            counts = vec![2400, 1696];
        } else if c == CTX_PAL_MATCH_L || c == CTX_PAL_MATCH_U {
            counts = vec![1200, 2800];
        } else if c == CTX_LAST_CG_8
            || c == CTX_LAST_CG_16
            || c == CTX_LAST_CG_32
            || c == CTX_SUB_EOB
        {
            for (k, slot) in counts.iter_mut().enumerate() {
                let weight = (1200.0 * (-(k as f64) / (alpha as f64 * 0.35)).exp()).round() as u64;
                *slot = weight.max(12);
            }
        }
        tables.push(SymbolTable::from_counts(&counts));
    }
    RansModel { tables }
}

/// Encoder configuration knobs (including ablation flags for Phase 2/3 experiments).
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    /// Quality parameter `q` (`1..=63`, higher = coarser, roughly matching AV1's q scale).
    pub q: u8,
    /// Enable 2-phase parallel Intra Block Copy (`IBC_8`).
    pub enable_ibc: bool,
    /// Enable persistent cross-frame glyph/patch cache (`CACHE_8`).
    pub enable_patch_cache: bool,
    /// Enable parallel in-block palette mode (`PALETTE_8`).
    pub enable_palette: bool,
    /// Enable Checkerboard 4-sided parallel boundary prediction for Odd 8x8 blocks.
    pub enable_checkerboard: bool,
    /// Enable transform skip + H/V DPCM (`Idtx`, `DpcmH`, `DpcmV`).
    pub enable_tx_skip: bool,
    /// Enable adaptive per-block 4:2:0 chroma option (when false, forces 4:4:4 or zero).
    pub enable_adaptive_chroma: bool,
    /// Enable parallel post-filtering (deblocking + deringing).
    pub enable_postfilter: bool,
    /// Enable quarter-pel motion search & qpel global MVs.
    pub enable_qpel: bool,
    /// Enable long-term golden reference frame (`SKIP_GOLDEN`).
    pub enable_golden: bool,
    /// Code key frames slightly finer (`0.80x` qstep) as a cleaner reference for inter frames.
    pub enable_key_boost: bool,
    /// Clamp transform chroma to `{Zero, Sub420}` (`4:2:0`, skipping `Full444` while preserving
    /// `4:4:4` on `B8_PALETTE`, `B8_IBC`, `B8_CACHE`, and `Solid`) on constrained `< 6 Mbit/s` links.
    pub clamp_chroma_420: bool,
    /// Clamp `Sub420` chroma transforms to low frequencies (`4:1:0`-equivalent) on `< 1.5 Mbit/s` links.
    pub clamp_chroma_lf: bool,
    /// Compact thin-link / Rung 1 sync keyframe mode (`1/8`-scale Coarse + `SB32_INTRA`, skipping Key IBC).
    pub compact_sync: bool,
    /// Force high-churn non-translational 5K inter fast tier (auto-engaged on stationary full-frame grain).
    pub high_churn_fast: bool,
    /// Runtime encoder effort tier (`0` = standard defaults, `1` = fast `Sub420` + pruned splits/IBC,
    /// `2` = fastest `Sub420` + integer MVs + fast deadzone quant + pruned `8×8`/tx/checkerboard).
    pub effort: u8,
    /// Number of encoder worker threads (`0` = auto `performance_parallelism()`, `1` = single-threaded).
    /// Encoding is 100% bit-identical across all thread counts.
    pub threads: usize,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            q: 20,
            enable_ibc: true,
            enable_patch_cache: true,
            enable_palette: true,
            enable_checkerboard: true,
            enable_tx_skip: true,
            enable_adaptive_chroma: true,
            enable_postfilter: true,
            enable_qpel: true,
            enable_golden: true,
            enable_key_boost: true,
            clamp_chroma_420: false,
            clamp_chroma_lf: false,
            compact_sync: false,
            high_churn_fast: false,
            effort: 0,
            threads: 0,
        }
    }
}

/// Performance CPU cores on heterogeneous Apple silicon (`hw.perflevel0.physicalcpu`), or the
/// system's available parallelism elsewhere so slow Efficiency cores do not straggle frame barriers.
pub(crate) fn performance_parallelism() -> usize {
    use std::sync::OnceLock;
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        let total = std::thread::available_parallelism().map_or(1, |n| n.get());
        #[cfg(target_vendor = "apple")]
        {
            use core::ffi::{c_char, c_int, c_void};
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const c_char,
                    oldp: *mut c_void,
                    oldlenp: *mut usize,
                    newp: *mut c_void,
                    newlen: usize,
                ) -> c_int;
            }
            let mut count: i32 = 0;
            let mut len = core::mem::size_of::<i32>();
            let rc = unsafe {
                sysctlbyname(
                    c"hw.perflevel0.physicalcpu".as_ptr(),
                    (&mut count as *mut i32).cast::<c_void>(),
                    &mut len,
                    core::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && count > 0 {
                return (count as usize).min(total).max(1);
            }
        }
        total.max(1)
    })
}

fn effective_threads(cfg_threads: usize, work_units: usize) -> usize {
    if work_units <= 1 {
        return 1;
    }
    let t = if cfg_threads == 0 {
        performance_parallelism()
    } else {
        cfg_threads
    };
    t.clamp(1, work_units)
}

/// Deterministic parallel map using `std::thread::scope` and chunked work-stealing.
/// Output order is guaranteed identical to `items.iter().map(f).collect()`.
fn par_map_deterministic<T, R, F>(
    items: &[T],
    cfg_threads: usize,
    chunk_size: usize,
    f: F,
) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let chunk = chunk_size.max(1);
    let n_threads = effective_threads(cfg_threads, n.div_ceil(chunk));
    if n_threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let per_thread: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(s.spawn(|| {
                let mut local: Vec<(usize, R)> = Vec::new();
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    for (offset, item) in items[start..end].iter().enumerate() {
                        local.push((start + offset, f(item)));
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for local in per_thread {
        for (idx, val) in local {
            slots[idx] = Some(val);
        }
    }
    slots
        .into_iter()
        .map(|o| o.expect("all items computed"))
        .collect()
}

impl EncoderConfig {
    pub fn qstep(&self) -> i32 {
        let q = (self.q as f64).clamp(1.0, 63.0);
        let step = 4.0 * (2.0_f64).powf((q - 1.0) / 8.0);
        (step.round() as i32).clamp(4, 1024)
    }

    /// YCoCg-R chroma (`Co = R-B`, `Cg = G-(R+B)/2`) has ~2x the numerical dynamic range of
    /// BT.709 `Cb/Cr` (`-255..255` vs `-128..127`), and human vision has lower high-frequency
    /// chroma acuity: use `2.25x` for `Q <= 33` (`qstep <= 64`) and `2.50x` for `Q = 34..39`
    /// (`qstep <= 112`) to prevent tint banding on smooth ramps, tapering to `3.50x` at `Q = 40..48`
    /// (`qstep <= 240`) and `4.50x` at `Q >= 49` so `< 1.5 Mbit/s` thin links never overspend on chroma.
    pub fn chroma_qstep_for(qstep: i32) -> i32 {
        if qstep <= 4 {
            return 4;
        }
        let raw = if qstep <= 64 {
            (qstep * 9 + 2) / 4
        } else if qstep <= 112 {
            (qstep * 5 + 1) / 2
        } else if qstep <= 240 {
            (qstep * 7 + 1) / 2
        } else {
            (qstep * 9 + 1) / 2
        };
        raw.clamp(4, 4096)
    }

    /// Optimal 4:2:0 subsampled chroma step is `Q_444 / 2`, because each 2x2-downsampled
    /// transform error spreads across 4 full-res pixels (4x SSE -> optimal Q scales by `1/sqrt(4) = 0.5`).
    #[inline]
    pub fn chroma_qstep_420_for(chroma_qstep: i32) -> i32 {
        ((chroma_qstep + 1) / 2).max(4)
    }

    pub fn lambda_for(qstep: i32) -> f64 {
        let q_px = qstep as f64 / TX_SCALE as f64;
        0.13 * q_px * q_px
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameModeBreakdown {
    pub sb32_skip: usize,
    pub sb32_golden: usize,
    pub sb32_global: usize,
    pub sb32_inter: usize,
    pub sb32_intra: usize,
    pub sb32_solid: usize,
    pub mb16_skip: usize,
    pub mb16_inter: usize,
    pub mb16_intra: usize,
    pub mb16_solid: usize,
    pub b8_skip: usize,
    pub b8_inter: usize,
    pub b8_intra_coarse: usize,
    pub b8_intra_checker: usize,
    pub b8_ibc: usize,
    pub b8_cache: usize,
    pub b8_palette: usize,
    pub chroma_zero: usize,
    pub chroma_420: usize,
    pub chroma_444: usize,
    pub filter_mode: u8,
    pub global_mvs: Vec<(u8, i16, i16)>,
    // Exact byte-budget accounting (estimated entropy bytes per category + header/tables)
    pub bits_coarse: f64,
    pub bits_modes: f64,
    pub bits_mvs: f64,
    pub bits_luma: f64,
    pub bits_chroma: f64,
    pub bits_pal: f64,
    pub bytes_overhead: usize,
}

#[derive(Clone, Debug)]
pub struct FrameResult {
    pub bytes: Vec<u8>,
    pub recon: YCoCgFrame,
    pub breakdown: FrameModeBreakdown,
}

// --- Structured FramePlan ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ChromaMode {
    Zero = 0,
    Sub420 = 1,
    Full444 = 2,
}

impl ChromaMode {
    pub(crate) fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::Zero),
            1 => Ok(Self::Sub420),
            2 => Ok(Self::Full444),
            _ => Err("invalid chroma mode"),
        }
    }
}

#[derive(Clone, Debug)]
struct CoeffBlock {
    n: usize,
    levels: Option<Vec<i16>>,
}

impl CoeffBlock {
    fn empty(n: usize) -> Self {
        Self { n, levels: None }
    }

    fn from_2d(n: usize, q2d: &[i16], has_nz: bool) -> Self {
        if !has_nz {
            Self { n, levels: None }
        } else {
            Self {
                n,
                levels: Some(q2d[..n * n].to_vec()),
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ResidPayload {
    tx_y: TxType,
    split_4x4: bool,
    y_blocks: Vec<CoeffBlock>,
    chroma_mode: ChromaMode,
    co_block: CoeffBlock,
    cg_block: CoeffBlock,
}

#[derive(Clone, Debug)]
pub(crate) struct MvSpec {
    /// `0..num_global_mvs` selects `global_mvs[idx]` (`(ref_idx, dx_q, dy_q)`); `15` = `(0, 0, 0)` on `LAST`.
    pub(crate) base_idx: u8,
    pub(crate) dx_q: i16,
    pub(crate) dy_q: i16,
}

impl MvSpec {
    pub(crate) fn resolve(
        &self,
        global_mvs: &[(u8, i16, i16)],
    ) -> Result<(u8, i16, i16), &'static str> {
        let (ridx, bx, by) = if self.base_idx == 15 {
            (0u8, 0i32, 0i32)
        } else if (self.base_idx as usize) < global_mvs.len() {
            let (r, gx_q, gy_q) = global_mvs[self.base_idx as usize];
            (r, gx_q as i32, gy_q as i32)
        } else {
            return Err("global_mv index out of bounds");
        };
        if (ridx as usize) >= NUM_REFS {
            return Err("ref_idx out of bounds");
        }
        let vx = bx + self.dx_q as i32;
        let vy = by + self.dy_q as i32;
        if vx.abs() > 16384 || vy.abs() > 16384 {
            return Err("mv magnitude out of bounds");
        }
        Ok((ridx, vx as i16, vy as i16))
    }
}

#[derive(Clone, Debug)]
enum B8Decision {
    SkipZero,
    SkipGolden,
    Inter {
        mv: MvSpec,
        resid: Option<ResidPayload>,
    },
    Intra {
        mode: IntraPred,
        resid: ResidPayload,
    },
    Ibc {
        pal_idx: u8,
        dx: i16,
        dy: i16,
        resid: Option<ResidPayload>,
    },
    Cache {
        slot: u16,
        resid: Option<ResidPayload>,
    },
    Palette(PaletteBlock),
}

#[derive(Clone, Debug)]
enum Mb16Decision {
    SkipZero,
    SkipGolden,
    Inter {
        mv: MvSpec,
        resid: Option<ResidPayload>,
    },
    Intra {
        mode: IntraPred,
        resid: ResidPayload,
    },
    Solid((i16, i16, i16)),
    Split8(Vec<B8Decision>),
}

#[derive(Clone, Debug)]
enum Sb32Decision {
    SkipZero,
    SkipGolden,
    InterGlobalSkip(u8),
    Inter {
        mv: MvSpec,
        resid: Option<ResidPayload>,
    },
    Intra {
        mode: IntraPred,
        resid: ResidPayload,
    },
    Solid((i16, i16, i16)),
    Split16(Vec<Mb16Decision>),
}

#[derive(Clone, Debug)]
enum Sb64Decision {
    SkipZero,
    SkipGolden,
    InterGlobalSkip(u8),
    Solid((i16, i16, i16)),
    Split32(Vec<Sb32Decision>),
}

struct CoarseTile {
    active: bool,
    y: CoeffBlock,
    co: CoeffBlock,
    cg: CoeffBlock,
}

struct FramePlan {
    width: usize,
    height: usize,
    has_coarse: bool,
    filter_mode: FilterMode,
    qstep: i32,
    chroma_qstep: i32,
    /// Dominant frame shifts across active DPB references: `(ref_idx, dx_q, dy_q)`.
    global_mvs: Vec<(u8, i16, i16)>,
    ibc_palette: Vec<(i16, i16)>,
    coarse_tiles: Vec<CoarseTile>,
    sb64s: Vec<Sb64Decision>,
}

// --- 4x4 Coefficient Group (CG) Reverse-Scan Significance & Level Token Coding ---

#[inline]
pub(crate) fn cg_coded_ctx(is_chroma: bool, cg_nb: u8) -> usize {
    CTX_CG_CODED_BASE + usize::from(is_chroma) * 3 + (cg_nb as usize).min(2)
}

#[inline]
pub(crate) fn sig_ctx_cg(is_chroma: bool, n: usize, gx: usize, gy: usize, nb: u8) -> usize {
    let nb_i = (nb as usize).min(4);
    if is_chroma {
        let band = usize::from(gx != 0 || gy != 0);
        CTX_SIG_BASE + 15 + band * 5 + nb_i
    } else {
        let band = if gx == 0 && gy == 0 {
            0
        } else if gx + gy <= (n / 2).max(2) {
            1
        } else {
            2
        };
        CTX_SIG_BASE + band * 5 + nb_i
    }
}

#[inline]
pub(crate) fn lvl_ctx_cg(is_chroma: bool, gx: usize, gy: usize, nb: u8) -> usize {
    let sub = if gx == 0 && gy == 0 {
        0
    } else if nb <= 1 {
        1
    } else {
        2
    };
    CTX_LVL_BASE + usize::from(is_chroma) * 3 + sub
}

#[inline]
fn eob_class_and_bits(v: usize) -> (u8, u16, u8) {
    if v < 4 {
        (v as u8, 0, 0)
    } else {
        let b = 31 - (v as u32).leading_zeros();
        let ebits = b - 1;
        let half = (v >> ebits) & 1;
        let cls = (b as usize * 2 + half) as u8;
        let base = (2 + half) << ebits;
        (cls, (v - base) as u16, ebits as u8)
    }
}

#[inline]
pub(crate) fn emit_last_cg(tokens: &mut Vec<Token>, n: usize, last_cg: usize) {
    match n {
        4 => {} // single 4x4 CG; last_cg is always 0
        8 => tokens.push(Token {
            ctx: CTX_LAST_CG_8 as u16,
            sym: last_cg as u8,
        }),
        16 => tokens.push(Token {
            ctx: CTX_LAST_CG_16 as u16,
            sym: last_cg as u8,
        }),
        32 => {
            let (cls, rem, nbits) = eob_class_and_bits(last_cg);
            tokens.push(Token {
                ctx: CTX_LAST_CG_32 as u16,
                sym: cls,
            });
            for b in 0..nbits {
                tokens.push(Token {
                    ctx: CTX_EOB_BIT as u16,
                    sym: ((rem >> b) & 1) as u8,
                });
            }
        }
        _ => unreachable!(),
    }
}

fn parse_last_cg(dec: &mut RansDecoder<'_>, n: usize) -> Result<usize, &'static str> {
    let num_cgs = (n / 4) * (n / 4);
    let last_cg = match n {
        4 => 0,
        8 => dec.decode(CTX_LAST_CG_8)? as usize,
        16 => dec.decode(CTX_LAST_CG_16)? as usize,
        32 => {
            let cls = dec.decode(CTX_LAST_CG_32)? as usize;
            if cls < 4 {
                cls
            } else {
                let ebits = (cls / 2) - 1;
                let half = cls & 1;
                let base = (2 + half) << ebits;
                let mut rem = 0usize;
                for b in 0..ebits {
                    let bit = dec.decode(CTX_EOB_BIT)? as usize;
                    rem |= bit << b;
                }
                base + rem
            }
        }
        _ => return Err("unsupported tx size"),
    };
    if last_cg >= num_cgs {
        return Err("last_cg out of bounds");
    }
    Ok(last_cg)
}

#[inline]
fn cost_last_cg(model: &RansModel, n: usize, last_cg: usize) -> f64 {
    match n {
        4 => 0.0,
        8 => model.symbol_bits(CTX_LAST_CG_8, last_cg as u8),
        16 => model.symbol_bits(CTX_LAST_CG_16, last_cg as u8),
        32 => {
            let (cls, _, nbits) = eob_class_and_bits(last_cg);
            model.symbol_bits(CTX_LAST_CG_32, cls) + nbits as f64
        }
        _ => unreachable!(),
    }
}

#[inline]
fn lvl_class_and_bits(abs_minus_1: u16) -> (u8, u16, u8) {
    if abs_minus_1 < 7 {
        (abs_minus_1 as u8, 0, 0)
    } else if abs_minus_1 < 11 {
        (7, abs_minus_1 - 7, 2)
    } else if abs_minus_1 < 19 {
        (8, abs_minus_1 - 11, 3)
    } else if abs_minus_1 < 35 {
        (9, abs_minus_1 - 19, 4)
    } else if abs_minus_1 < 67 {
        (10, abs_minus_1 - 35, 5)
    } else if abs_minus_1 < 131 {
        (11, abs_minus_1 - 67, 6)
    } else if abs_minus_1 < 259 {
        (12, abs_minus_1 - 131, 7)
    } else if abs_minus_1 < 515 {
        (13, abs_minus_1 - 259, 8)
    } else {
        (14, (abs_minus_1 - 515).min(4095), 12)
    }
}

#[inline]
fn solid_class_and_bits(abs_v: u16) -> (u8, u16, u8) {
    if abs_v < 8 {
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
    }
}

#[inline]
pub(crate) fn emit_nonzero_level(tokens: &mut Vec<Token>, ctx: usize, v: i16) {
    let abs = v.unsigned_abs();
    debug_assert!(abs >= 1);
    let (cls, rem, nbits) = lvl_class_and_bits(abs - 1);
    tokens.push(Token {
        ctx: ctx as u16,
        sym: cls,
    });
    for b in 0..nbits {
        tokens.push(Token {
            ctx: CTX_COEFF_TAIL as u16,
            sym: ((rem >> b) & 1) as u8,
        });
    }
    tokens.push(Token {
        ctx: CTX_COEFF_SIGN as u16,
        sym: u8::from(v < 0),
    });
}

fn parse_nonzero_level(dec: &mut RansDecoder<'_>, ctx: usize) -> Result<i16, &'static str> {
    let cls = dec.decode(ctx)?;
    let (base, nbits): (u16, u8) = match cls {
        0..=6 => (cls as u16, 0),
        7 => (7, 2),
        8 => (11, 3),
        9 => (19, 4),
        10 => (35, 5),
        11 => (67, 6),
        12 => (131, 7),
        13 => (259, 8),
        14 => (515, 12),
        _ => return Err("invalid lvl class"),
    };
    let mut rem = 0u16;
    for b in 0..nbits {
        let bit = dec.decode(CTX_COEFF_TAIL)? as u16;
        rem |= bit << b;
    }
    let abs = (base + rem + 1).min(4095) as i16;
    let sign = dec.decode(CTX_COEFF_SIGN)?;
    Ok(if sign != 0 { -abs } else { abs })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cost_coeff_cg(
    model: &RansModel,
    is_chroma: bool,
    n: usize,
    gx: usize,
    gy: usize,
    abs_q: u16,
    nb: u8,
    is_imp: bool,
) -> f64 {
    let mut bits = if is_imp {
        0.0
    } else {
        model.symbol_bits(sig_ctx_cg(is_chroma, n, gx, gy, nb), u8::from(abs_q > 0))
    };
    if abs_q > 0 {
        let (cls, _, nbits) = lvl_class_and_bits(abs_q - 1);
        bits += model.symbol_bits(lvl_ctx_cg(is_chroma, gx, gy, nb), cls) + nbits as f64 + 1.0;
    }
    bits
}

#[inline]
pub(crate) fn emit_solid_val(tokens: &mut Vec<Token>, v: i16) {
    let abs = v.unsigned_abs();
    let (cls, rem, nbits) = solid_class_and_bits(abs);
    tokens.push(Token {
        ctx: CTX_SOLID_VAL as u16,
        sym: cls,
    });
    for b in 0..nbits {
        tokens.push(Token {
            ctx: CTX_COEFF_TAIL as u16,
            sym: ((rem >> b) & 1) as u8,
        });
    }
    if abs > 0 {
        tokens.push(Token {
            ctx: CTX_COEFF_SIGN as u16,
            sym: u8::from(v < 0),
        });
    }
}

fn parse_solid_val(dec: &mut RansDecoder<'_>) -> Result<i16, &'static str> {
    let cls = dec.decode(CTX_SOLID_VAL)?;
    let (base, nbits): (u16, u8) = match cls {
        0..=7 => (cls as u16, 0),
        8 => (8, 2),
        9 => (12, 3),
        10 => (20, 4),
        11 => (36, 5),
        12 => (68, 6),
        13 => (132, 7),
        14 => (260, 8),
        15 => (516, 12),
        _ => return Err("invalid solid class"),
    };
    let mut rem = 0u16;
    for b in 0..nbits {
        let bit = dec.decode(CTX_COEFF_TAIL)? as u16;
        rem |= bit << b;
    }
    let abs = base + rem;
    if abs == 0 {
        Ok(0)
    } else {
        let sign = dec.decode(CTX_COEFF_SIGN)?;
        let val = abs.min(4095) as i16;
        Ok(if sign != 0 { -val } else { val })
    }
}

fn cost_solid_val(model: &RansModel, v: i16) -> f64 {
    let abs = v.unsigned_abs();
    let (cls, _, nbits) = solid_class_and_bits(abs);
    model.symbol_bits(CTX_SOLID_VAL, cls) + nbits as f64 + if abs > 0 { 1.0 } else { 0.0 }
}

#[inline]
pub(crate) fn emit_mv_comp(tokens: &mut Vec<Token>, v: i16) {
    let abs = v.unsigned_abs();
    if abs == 0 {
        tokens.push(Token {
            ctx: CTX_MV_CLASS as u16,
            sym: 0,
        });
        return;
    }
    debug_assert!(
        abs <= 16383,
        "mv component {v} exceeds max codable magnitude 16383"
    );
    let cls = ((16 - abs.leading_zeros()) as u8).min(14);
    tokens.push(Token {
        ctx: CTX_MV_CLASS as u16,
        sym: cls,
    });
    let extra_bits = cls - 1;
    let rem = abs - (1u16 << extra_bits);
    for b in 0..extra_bits {
        tokens.push(Token {
            ctx: CTX_MV_BIT as u16,
            sym: ((rem >> b) & 1) as u8,
        });
    }
    tokens.push(Token {
        ctx: CTX_MV_SIGN as u16,
        sym: u8::from(v < 0),
    });
}

fn parse_mv_comp(dec: &mut RansDecoder<'_>) -> Result<i16, &'static str> {
    let cls = dec.decode(CTX_MV_CLASS)?;
    if cls == 0 {
        return Ok(0);
    }
    if cls > 14 {
        return Err("mv class out of range");
    }
    let extra_bits = cls - 1;
    let mut rem = 0u16;
    for b in 0..extra_bits {
        let bit = dec.decode(CTX_MV_BIT)? as u16;
        rem |= bit << b;
    }
    let abs = (1u16 << extra_bits) + rem;
    let sign = dec.decode(CTX_MV_SIGN)?;
    Ok(if sign != 0 { -(abs as i16) } else { abs as i16 })
}

fn cost_mv_comp(model: &RansModel, v: i16) -> f64 {
    let abs = v.unsigned_abs();
    if abs == 0 {
        return model.symbol_bits(CTX_MV_CLASS, 0);
    }
    let cls = ((16 - abs.leading_zeros()) as u8).min(14);
    model.symbol_bits(CTX_MV_CLASS, cls) + (cls - 1) as f64 + 1.0
}

#[inline]
pub(crate) fn emit_mv_spec(tokens: &mut Vec<Token>, mv: &MvSpec, has_globals: bool) {
    if has_globals {
        tokens.push(Token {
            ctx: CTX_GLOBAL_MV_IDX as u16,
            sym: mv.base_idx,
        });
    }
    let has_delta = mv.dx_q != 0 || mv.dy_q != 0;
    tokens.push(Token {
        ctx: CTX_MV_HAS_DELTA as u16,
        sym: u8::from(has_delta),
    });
    if has_delta {
        emit_mv_comp(tokens, mv.dx_q);
        emit_mv_comp(tokens, mv.dy_q);
    }
}

fn parse_mv_spec(dec: &mut RansDecoder<'_>, has_globals: bool) -> Result<MvSpec, &'static str> {
    let base_idx = if has_globals {
        dec.decode(CTX_GLOBAL_MV_IDX)?
    } else {
        15
    };
    let has_delta = dec.decode(CTX_MV_HAS_DELTA)? != 0;
    let (dx_q, dy_q) = if has_delta {
        (parse_mv_comp(dec)?, parse_mv_comp(dec)?)
    } else {
        (0, 0)
    };
    Ok(MvSpec {
        base_idx,
        dx_q,
        dy_q,
    })
}

fn cost_mv_spec(model: &RansModel, mv: &MvSpec, has_globals: bool) -> f64 {
    let mut bits = if has_globals {
        model.symbol_bits(CTX_GLOBAL_MV_IDX, mv.base_idx)
    } else {
        0.0
    };
    let has_delta = mv.dx_q != 0 || mv.dy_q != 0;
    bits += model.symbol_bits(CTX_MV_HAS_DELTA, u8::from(has_delta));
    if has_delta {
        bits += cost_mv_comp(model, mv.dx_q) + cost_mv_comp(model, mv.dy_q);
    }
    bits
}

fn emit_coeff_block(tokens: &mut Vec<Token>, blk: &CoeffBlock, is_chroma: bool) {
    let cbp_ctx = if is_chroma { CTX_CBP_C } else { CTX_CBP_Y };
    let Some(q2d) = &blk.levels else {
        tokens.push(Token {
            ctx: cbp_ctx as u16,
            sym: 0,
        });
        return;
    };
    let n = blk.n;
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
    debug_assert!(found_any);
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

fn parse_coeff_block(
    dec: &mut RansDecoder<'_>,
    n: usize,
    is_chroma: bool,
) -> Result<CoeffBlock, &'static str> {
    let cbp_ctx = if is_chroma { CTX_CBP_C } else { CTX_CBP_Y };
    if dec.decode(cbp_ctx)? == 0 {
        return Ok(CoeffBlock::empty(n));
    }
    let m = n / 4;
    let cg_scan: &[usize] = if m == 1 { &[0] } else { scan_order(m) };
    let sub_scan = scan_order(4);
    let last_cg = parse_last_cg(dec, n)?;
    let sub_eob = dec.decode(CTX_SUB_EOB)? as usize;
    if sub_eob >= 16 {
        return Err("sub_eob out of bounds");
    }
    let mut q2d = vec![0i16; n * n];
    let mut mag_grid = [0u8; 1024];
    let mut cg_coded = [0u8; 64];
    for cg_idx in (0..=last_cg).rev() {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        let is_coded = if cg_idx == last_cg {
            true
        } else {
            let cg_nb = u8::from(cgx + 1 < m && cg_coded[cgy * m + (cgx + 1)] != 0)
                + u8::from(cgy + 1 < m && cg_coded[(cgy + 1) * m + cgx] != 0);
            dec.decode(cg_coded_ctx(is_chroma, cg_nb))? != 0
        };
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
            let nb = nb_mag_rev(&mag_grid, n, gx, gy);
            let is_imp = (cg_idx == last_cg && sk == sub_eob)
                || (cg_idx < last_cg && sk == 0 && !any_nz_seen);
            let is_nz = if is_imp {
                true
            } else {
                dec.decode(sig_ctx_cg(is_chroma, n, gx, gy, nb))? != 0
            };
            if is_nz {
                let v = parse_nonzero_level(dec, lvl_ctx_cg(is_chroma, gx, gy, nb))?;
                q2d[pos] = v;
                mag_grid[pos] = v.unsigned_abs().min(4) as u8;
                any_nz_seen = true;
            }
        }
    }
    Ok(CoeffBlock {
        n,
        levels: Some(q2d),
    })
}

fn cost_coeff_block(
    model: &RansModel,
    n: usize,
    q2d: &[i16],
    has_nz: bool,
    is_chroma: bool,
) -> f64 {
    let cbp_ctx = if is_chroma { CTX_CBP_C } else { CTX_CBP_Y };
    if !has_nz {
        return model.symbol_bits(cbp_ctx, 0);
    }
    let m = n / 4;
    let num_cgs = m * m;
    let cg_scan: &[usize] = if m == 1 { &[0] } else { scan_order(m) };
    let sub_scan = scan_order(4);

    let mut cg_has_nz = [false; 64];
    let mut last_cg = 0usize;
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
                break;
            }
        }
    }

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

    let mut bits = model.symbol_bits(cbp_ctx, 1)
        + cost_last_cg(model, n, last_cg)
        + model.symbol_bits(CTX_SUB_EOB, sub_eob as u8);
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
            bits += model.symbol_bits(cg_coded_ctx(is_chroma, cg_nb), u8::from(is_coded));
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
            bits += cost_coeff_cg(model, is_chroma, n, gx, gy, v.unsigned_abs(), nb, is_imp);
            if v != 0 {
                mag_grid[pos] = v.unsigned_abs().min(4) as u8;
                any_nz_seen = true;
            }
        }
    }
    bits
}

pub(crate) fn emit_solid_color(tokens: &mut Vec<Token>, color: (i16, i16, i16)) {
    emit_solid_val(tokens, color.0 - 128);
    emit_solid_val(tokens, color.1);
    emit_solid_val(tokens, color.2);
}

fn parse_solid_color(dec: &mut RansDecoder<'_>) -> Result<(i16, i16, i16), &'static str> {
    let y = (parse_solid_val(dec)? + 128).clamp(0, 255);
    let co = parse_solid_val(dec)?.clamp(-255, 255);
    let cg = parse_solid_val(dec)?.clamp(-255, 255);
    Ok((y, co, cg))
}

fn cost_solid_color(model: &RansModel, color: (i16, i16, i16)) -> f64 {
    cost_solid_val(model, color.0 - 128)
        + cost_solid_val(model, color.1)
        + cost_solid_val(model, color.2)
}

fn parse_resid(
    dec: &mut RansDecoder<'_>,
    n: usize,
    is_intra: bool,
) -> Result<ResidPayload, &'static str> {
    let split_4x4 = if n == 8 {
        dec.decode(CTX_SPLIT_4X4)? != 0
    } else {
        false
    };
    let tx_ctx = if is_intra { CTX_TX_INTRA } else { CTX_TX_INTER };
    let tx_y = TxType::from_u8(dec.decode(tx_ctx)?)?;
    if !is_intra && (tx_y == TxType::DpcmH || tx_y == TxType::DpcmV) {
        return Err("dpcm not allowed in inter tx");
    }
    let y_blocks = if split_4x4 {
        let mut v = Vec::with_capacity(4);
        for _ in 0..4 {
            v.push(parse_coeff_block(dec, 4, false)?);
        }
        v
    } else {
        vec![parse_coeff_block(dec, n, false)?]
    };
    let chroma_mode = ChromaMode::from_u8(dec.decode(CTX_CHROMA_MODE)?)?;
    let c_n = match chroma_mode {
        ChromaMode::Zero => n,
        ChromaMode::Sub420 => n / 2,
        ChromaMode::Full444 => n,
    };
    let (co_block, cg_block) = if chroma_mode == ChromaMode::Zero {
        (CoeffBlock::empty(c_n), CoeffBlock::empty(c_n))
    } else {
        (
            parse_coeff_block(dec, c_n, true)?,
            parse_coeff_block(dec, c_n, true)?,
        )
    };
    Ok(ResidPayload {
        tx_y,
        split_4x4,
        y_blocks,
        chroma_mode,
        co_block,
        cg_block,
    })
}

fn emit_palette(tokens: &mut Vec<Token>, pb: &PaletteBlock) {
    let k = pb.colors.len();
    debug_assert!((2..=MAX_PALETTE_COLORS).contains(&k));
    tokens.push(Token {
        ctx: CTX_PAL_COUNT as u16,
        sym: (k - 2) as u8,
    });
    let mut prev = (128i16, 0i16, 0i16);
    for &(y, co, cg) in &pb.colors {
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

fn parse_palette(dec: &mut RansDecoder<'_>) -> Result<PaletteBlock, &'static str> {
    let k = dec.decode(CTX_PAL_COUNT)? as usize + 2;
    if k > MAX_PALETTE_COLORS {
        return Err("palette size out of range");
    }
    let mut colors = Vec::with_capacity(k);
    let mut prev = (128i16, 0i16, 0i16);
    for _ in 0..k {
        let dy = parse_solid_val(dec)?;
        let dco = parse_solid_val(dec)?;
        let dcg = parse_solid_val(dec)?;
        let cur = (
            (prev.0 + dy).clamp(0, 255),
            (prev.1 + dco).clamp(-255, 255),
            (prev.2 + dcg).clamp(-255, 255),
        );
        colors.push(cur);
        prev = cur;
    }
    let mut indices = [0u8; 64];
    for r in 0..8 {
        for c in 0..8 {
            let idx = if r == 0 && c == 0 {
                dec.decode(CTX_PAL_LIT)?
            } else if c > 0 && r > 0 {
                let left = indices[r * 8 + (c - 1)];
                let up = indices[(r - 1) * 8 + c];
                if dec.decode(CTX_PAL_MATCH_L)? != 0 {
                    left
                } else if left != up {
                    if dec.decode(CTX_PAL_MATCH_U)? != 0 {
                        up
                    } else {
                        dec.decode(CTX_PAL_LIT)?
                    }
                } else {
                    dec.decode(CTX_PAL_LIT)?
                }
            } else if c > 0 {
                let left = indices[r * 8 + (c - 1)];
                if dec.decode(CTX_PAL_MATCH_L)? != 0 {
                    left
                } else {
                    dec.decode(CTX_PAL_LIT)?
                }
            } else {
                let up = indices[(r - 1) * 8 + c];
                if dec.decode(CTX_PAL_MATCH_U)? != 0 {
                    up
                } else {
                    dec.decode(CTX_PAL_LIT)?
                }
            };
            if (idx as usize) >= k {
                return Err("palette index out of range");
            }
            indices[r * 8 + c] = idx;
        }
    }
    Ok(PaletteBlock { colors, indices })
}

fn cost_palette(model: &RansModel, pb: &PaletteBlock) -> f64 {
    let mut toks = Vec::with_capacity(96);
    emit_palette(&mut toks, pb);
    toks.iter()
        .map(|t| model.symbol_bits(t.ctx as usize, t.sym))
        .sum()
}

// --- FramePlan <-> Tokens Serialization (with category bit spans for profiling) ---

struct TokenSpans {
    coarse_end: usize,
    // Category ranges recorded per emission for accurate byte breakdown
    modes_idx: Vec<usize>,
    mvs_idx: Vec<usize>,
    luma_idx: Vec<usize>,
    chroma_idx: Vec<usize>,
    pal_idx: Vec<usize>,
}

fn emit_plan_tokens(plan: &FramePlan, track_spans: bool) -> (Vec<Token>, Option<TokenSpans>) {
    let mut tokens = Vec::with_capacity(plan.width * plan.height / 8);
    let has_globals = !plan.global_mvs.is_empty();
    let mut spans = track_spans.then(|| TokenSpans {
        coarse_end: 0,
        modes_idx: Vec::new(),
        mvs_idx: Vec::new(),
        luma_idx: Vec::new(),
        chroma_idx: Vec::new(),
        pal_idx: Vec::new(),
    });

    // 1. Coarse layer tiles (per 64x64 superblock — ONLY emitted when `plan.has_coarse`!)
    if plan.has_coarse {
        for ct in &plan.coarse_tiles {
            tokens.push(Token {
                ctx: CTX_COARSE_ACTIVE as u16,
                sym: u8::from(ct.active),
            });
            if ct.active {
                emit_coeff_block(&mut tokens, &ct.y, false);
                emit_coeff_block(&mut tokens, &ct.co, true);
                emit_coeff_block(&mut tokens, &ct.cg, true);
            }
        }
    }
    if let Some(sp) = spans.as_mut() {
        sp.coarse_end = tokens.len();
    }

    let push_range = |v: &mut Vec<usize>, a: usize, b: usize| {
        for idx in a..b {
            v.push(idx);
        }
    };

    let emit_resid_tracked = |tokens: &mut Vec<Token>,
                              spans: &mut Option<TokenSpans>,
                              resid: &ResidPayload,
                              n: usize,
                              is_intra: bool| {
        let m0 = tokens.len();
        if n == 8 {
            tokens.push(Token {
                ctx: CTX_SPLIT_4X4 as u16,
                sym: u8::from(resid.split_4x4),
            });
        }
        let tx_ctx = if is_intra { CTX_TX_INTRA } else { CTX_TX_INTER };
        tokens.push(Token {
            ctx: tx_ctx as u16,
            sym: resid.tx_y as u8,
        });
        let y0 = tokens.len();
        for yb in &resid.y_blocks {
            emit_coeff_block(tokens, yb, false);
        }
        let c0 = tokens.len();
        tokens.push(Token {
            ctx: CTX_CHROMA_MODE as u16,
            sym: resid.chroma_mode as u8,
        });
        if resid.chroma_mode != ChromaMode::Zero {
            emit_coeff_block(tokens, &resid.co_block, true);
            emit_coeff_block(tokens, &resid.cg_block, true);
        }
        let c1 = tokens.len();
        if let Some(sp) = spans.as_mut() {
            push_range(&mut sp.modes_idx, m0, y0);
            push_range(&mut sp.luma_idx, y0, c0);
            push_range(&mut sp.chroma_idx, c0, c1);
        }
    };

    let bw = plan.width.div_ceil(8);
    let bh = plan.height.div_ceil(8);
    let sb_cols = bw.div_ceil(4);
    let sb_rows = bh.div_ceil(4);
    let sb64_cols = sb_cols.div_ceil(2);
    let sb64_rows = sb_rows.div_ceil(2);
    let mut sb64_i = 0usize;
    for sb64y in 0..sb64_rows {
        for sb64x in 0..sb64_cols {
            let sb64 = &plan.sb64s[sb64_i];
            sb64_i += 1;
            let q0 = tokens.len();
            let sbs = match sb64 {
                Sb64Decision::SkipZero => {
                    tokens.push(Token {
                        ctx: CTX_SB64_MODE as u16,
                        sym: 0,
                    });
                    if let Some(sp) = spans.as_mut() {
                        push_range(&mut sp.modes_idx, q0, tokens.len());
                    }
                    continue;
                }
                Sb64Decision::InterGlobalSkip(gi) => {
                    tokens.push(Token {
                        ctx: CTX_SB64_MODE as u16,
                        sym: 1,
                    });
                    let m0 = tokens.len();
                    tokens.push(Token {
                        ctx: CTX_GLOBAL_MV_IDX as u16,
                        sym: *gi,
                    });
                    if let Some(sp) = spans.as_mut() {
                        push_range(&mut sp.modes_idx, q0, m0);
                        push_range(&mut sp.mvs_idx, m0, tokens.len());
                    }
                    continue;
                }
                Sb64Decision::Solid(col) => {
                    tokens.push(Token {
                        ctx: CTX_SB64_MODE as u16,
                        sym: 2,
                    });
                    emit_solid_color(&mut tokens, *col);
                    if let Some(sp) = spans.as_mut() {
                        push_range(&mut sp.modes_idx, q0, tokens.len());
                    }
                    continue;
                }
                Sb64Decision::SkipGolden => {
                    tokens.push(Token {
                        ctx: CTX_SB64_MODE as u16,
                        sym: 4,
                    });
                    if let Some(sp) = spans.as_mut() {
                        push_range(&mut sp.modes_idx, q0, tokens.len());
                    }
                    continue;
                }
                Sb64Decision::Split32(sbs) => {
                    tokens.push(Token {
                        ctx: CTX_SB64_MODE as u16,
                        sym: 3,
                    });
                    if let Some(sp) = spans.as_mut() {
                        push_range(&mut sp.modes_idx, q0, tokens.len());
                    }
                    sbs
                }
            };
            let mut sb_i = 0usize;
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
                    let sb = &sbs[sb_i];
                    sb_i += 1;
                    let s0 = tokens.len();
                    match sb {
                        Sb32Decision::SkipZero => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 0,
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, tokens.len());
                            }
                        }
                        Sb32Decision::InterGlobalSkip(gi) => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 1,
                            });
                            let m0 = tokens.len();
                            tokens.push(Token {
                                ctx: CTX_GLOBAL_MV_IDX as u16,
                                sym: *gi,
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, m0);
                                push_range(&mut sp.mvs_idx, m0, tokens.len());
                            }
                        }
                        Sb32Decision::Solid(col) => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 2,
                            });
                            emit_solid_color(&mut tokens, *col);
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, tokens.len());
                            }
                        }
                        Sb32Decision::SkipGolden => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 4,
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, tokens.len());
                            }
                        }
                        Sb32Decision::Inter { mv, resid } => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 5,
                            });
                            let mv0 = tokens.len();
                            emit_mv_spec(&mut tokens, mv, has_globals);
                            let mv1 = tokens.len();
                            tokens.push(Token {
                                ctx: CTX_HAS_RESID as u16,
                                sym: u8::from(resid.is_some()),
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, mv0);
                                push_range(&mut sp.mvs_idx, mv0, mv1);
                                push_range(&mut sp.modes_idx, mv1, tokens.len());
                            }
                            if let Some(r) = resid {
                                emit_resid_tracked(&mut tokens, &mut spans, r, 32, false);
                            }
                        }
                        Sb32Decision::Intra { mode, resid } => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 6,
                            });
                            let mode_sym = if plan.has_coarse {
                                *mode as u8
                            } else {
                                (*mode as u8) - 6
                            };
                            tokens.push(Token {
                                ctx: CTX_INTRA_EVEN as u16,
                                sym: mode_sym,
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, tokens.len());
                            }
                            emit_resid_tracked(&mut tokens, &mut spans, resid, 32, true);
                        }
                        Sb32Decision::Split16(mbs) => {
                            tokens.push(Token {
                                ctx: CTX_SB32_MODE as u16,
                                sym: 3,
                            });
                            if let Some(sp) = spans.as_mut() {
                                push_range(&mut sp.modes_idx, s0, tokens.len());
                            }
                            let mut mb_i = 0usize;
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
                                    let mb = &mbs[mb_i];
                                    mb_i += 1;
                                    let ms0 = tokens.len();
                                    match mb {
                                        Mb16Decision::SkipZero => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 0,
                                            });
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, tokens.len());
                                            }
                                        }
                                        Mb16Decision::SkipGolden => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 5,
                                            });
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, tokens.len());
                                            }
                                        }
                                        Mb16Decision::Inter { mv, resid } => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 1,
                                            });
                                            let mv0 = tokens.len();
                                            emit_mv_spec(&mut tokens, mv, has_globals);
                                            let mv1 = tokens.len();
                                            tokens.push(Token {
                                                ctx: CTX_HAS_RESID as u16,
                                                sym: u8::from(resid.is_some()),
                                            });
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, mv0);
                                                push_range(&mut sp.mvs_idx, mv0, mv1);
                                                push_range(&mut sp.modes_idx, mv1, tokens.len());
                                            }
                                            if let Some(r) = resid {
                                                emit_resid_tracked(
                                                    &mut tokens,
                                                    &mut spans,
                                                    r,
                                                    16,
                                                    false,
                                                );
                                            }
                                        }
                                        Mb16Decision::Intra { mode, resid } => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 2,
                                            });
                                            let mode_sym = if plan.has_coarse {
                                                *mode as u8
                                            } else {
                                                (*mode as u8) - 6
                                            };
                                            tokens.push(Token {
                                                ctx: CTX_INTRA_EVEN as u16,
                                                sym: mode_sym,
                                            });
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, tokens.len());
                                            }
                                            emit_resid_tracked(
                                                &mut tokens,
                                                &mut spans,
                                                resid,
                                                16,
                                                true,
                                            );
                                        }
                                        Mb16Decision::Solid(col) => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 3,
                                            });
                                            emit_solid_color(&mut tokens, *col);
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, tokens.len());
                                            }
                                        }
                                        Mb16Decision::Split8(b8s) => {
                                            tokens.push(Token {
                                                ctx: CTX_MB16_MODE as u16,
                                                sym: 4,
                                            });
                                            if let Some(sp) = spans.as_mut() {
                                                push_range(&mut sp.modes_idx, ms0, tokens.len());
                                            }
                                            let mut b_i = 0usize;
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
                                                    let b8 = &b8s[b_i];
                                                    b_i += 1;
                                                    let is_odd = ((bx + by) & 1) == 1;
                                                    let bs0 = tokens.len();
                                                    match b8 {
                                                        B8Decision::SkipZero => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 0,
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                        }
                                                        B8Decision::SkipGolden => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 6,
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                        }
                                                        B8Decision::Inter { mv, resid } => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 1,
                                                            });
                                                            let mv0 = tokens.len();
                                                            emit_mv_spec(
                                                                &mut tokens,
                                                                mv,
                                                                has_globals,
                                                            );
                                                            let mv1 = tokens.len();
                                                            tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: u8::from(resid.is_some()),
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    mv0,
                                                                );
                                                                push_range(
                                                                    &mut sp.mvs_idx,
                                                                    mv0,
                                                                    mv1,
                                                                );
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    mv1,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                            if let Some(r) = resid {
                                                                emit_resid_tracked(
                                                                    &mut tokens,
                                                                    &mut spans,
                                                                    r,
                                                                    8,
                                                                    false,
                                                                );
                                                            }
                                                        }
                                                        B8Decision::Intra { mode, resid } => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 2,
                                                            });
                                                            let (mctx, mode_sym) = if plan
                                                                .has_coarse
                                                            {
                                                                if is_odd {
                                                                    (CTX_INTRA_ODD, *mode as u8)
                                                                } else {
                                                                    (CTX_INTRA_EVEN, *mode as u8)
                                                                }
                                                            } else {
                                                                (CTX_INTRA_EVEN, (*mode as u8) - 6)
                                                            };
                                                            tokens.push(Token {
                                                                ctx: mctx as u16,
                                                                sym: mode_sym,
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                            emit_resid_tracked(
                                                                &mut tokens,
                                                                &mut spans,
                                                                resid,
                                                                8,
                                                                true,
                                                            );
                                                        }
                                                        B8Decision::Ibc {
                                                            pal_idx,
                                                            dx,
                                                            dy,
                                                            resid,
                                                        } => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 3,
                                                            });
                                                            let mv0 = tokens.len();
                                                            tokens.push(Token {
                                                                ctx: CTX_IBC_PAL_IDX as u16,
                                                                sym: *pal_idx,
                                                            });
                                                            if *pal_idx == IBC_CUSTOM_IDX {
                                                                emit_mv_comp(&mut tokens, *dx);
                                                                emit_mv_comp(&mut tokens, *dy);
                                                            }
                                                            let mv1 = tokens.len();
                                                            tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: u8::from(resid.is_some()),
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    mv0,
                                                                );
                                                                push_range(
                                                                    &mut sp.mvs_idx,
                                                                    mv0,
                                                                    mv1,
                                                                );
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    mv1,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                            if let Some(r) = resid {
                                                                emit_resid_tracked(
                                                                    &mut tokens,
                                                                    &mut spans,
                                                                    r,
                                                                    8,
                                                                    false,
                                                                );
                                                            }
                                                        }
                                                        B8Decision::Cache { slot, resid } => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 4,
                                                            });
                                                            let mv0 = tokens.len();
                                                            tokens.push(Token {
                                                                ctx: CTX_CACHE_HI as u16,
                                                                sym: (*slot >> 5) as u8,
                                                            });
                                                            tokens.push(Token {
                                                                ctx: CTX_CACHE_LO as u16,
                                                                sym: (*slot & 31) as u8,
                                                            });
                                                            let mv1 = tokens.len();
                                                            tokens.push(Token {
                                                                ctx: CTX_HAS_RESID as u16,
                                                                sym: u8::from(resid.is_some()),
                                                            });
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    mv0,
                                                                );
                                                                push_range(
                                                                    &mut sp.mvs_idx,
                                                                    mv0,
                                                                    mv1,
                                                                );
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    mv1,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                            if let Some(r) = resid {
                                                                emit_resid_tracked(
                                                                    &mut tokens,
                                                                    &mut spans,
                                                                    r,
                                                                    8,
                                                                    false,
                                                                );
                                                            }
                                                        }
                                                        B8Decision::Palette(pb) => {
                                                            tokens.push(Token {
                                                                ctx: CTX_B8_MODE as u16,
                                                                sym: 5,
                                                            });
                                                            let p0 = tokens.len();
                                                            emit_palette(&mut tokens, pb);
                                                            if let Some(sp) = spans.as_mut() {
                                                                push_range(
                                                                    &mut sp.modes_idx,
                                                                    bs0,
                                                                    p0,
                                                                );
                                                                push_range(
                                                                    &mut sp.pal_idx,
                                                                    p0,
                                                                    tokens.len(),
                                                                );
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (tokens, spans)
}

#[allow(clippy::too_many_arguments)]
fn parse_plan_tokens(
    dec: &mut RansDecoder<'_>,
    width: usize,
    height: usize,
    is_key: bool,
    has_coarse: bool,
    filter_mode: FilterMode,
    qstep: i32,
    chroma_qstep: i32,
    global_mvs: Vec<(u8, i16, i16)>,
    ibc_palette: Vec<(i16, i16)>,
) -> Result<FramePlan, &'static str> {
    let bw = width.div_ceil(8);
    let bh = height.div_ceil(8);
    let c_cols = bw.div_ceil(8);
    let c_rows = bh.div_ceil(8);
    let has_globals = !global_mvs.is_empty();

    let mut coarse_tiles = Vec::with_capacity(if has_coarse { c_cols * c_rows } else { 0 });
    if has_coarse {
        for _ in 0..(c_cols * c_rows) {
            let active = dec.decode(CTX_COARSE_ACTIVE)? != 0;
            if active {
                let y = parse_coeff_block(dec, 8, false)?;
                let co = parse_coeff_block(dec, 8, true)?;
                let cg = parse_coeff_block(dec, 8, true)?;
                coarse_tiles.push(CoarseTile {
                    active: true,
                    y,
                    co,
                    cg,
                });
            } else {
                coarse_tiles.push(CoarseTile {
                    active: false,
                    y: CoeffBlock::empty(8),
                    co: CoeffBlock::empty(8),
                    cg: CoeffBlock::empty(8),
                });
            }
        }
    }

    let sb_cols = bw.div_ceil(4);
    let sb_rows = bh.div_ceil(4);
    let sb64_cols = sb_cols.div_ceil(2);
    let sb64_rows = sb_rows.div_ceil(2);
    let mut sb64s = Vec::with_capacity(sb64_cols * sb64_rows);
    for sb64y in 0..sb64_rows {
        for sb64x in 0..sb64_cols {
            let m64 = dec.decode(CTX_SB64_MODE)?;
            let sb64 = match m64 {
                0 => {
                    if is_key {
                        return Err("sb64 skip in key frame");
                    }
                    Sb64Decision::SkipZero
                }
                1 => {
                    if is_key {
                        return Err("sb64 inter global skip in key frame");
                    }
                    let gi = dec.decode(CTX_GLOBAL_MV_IDX)?;
                    if (gi as usize) >= global_mvs.len() {
                        return Err("sb64 global mv idx out of bounds");
                    }
                    Sb64Decision::InterGlobalSkip(gi)
                }
                2 => Sb64Decision::Solid(parse_solid_color(dec)?),
                4 => {
                    if is_key {
                        return Err("sb64 skip golden in key frame");
                    }
                    Sb64Decision::SkipGolden
                }
                3 => {
                    let mut sbs = Vec::with_capacity(4);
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
                            let full_32 = sbx * 4 + 4 <= bw && sby * 4 + 4 <= bh;
                            let mode = dec.decode(CTX_SB32_MODE)?;
                            let sb = match mode {
                                0 => {
                                    if is_key {
                                        return Err("skip in key frame");
                                    }
                                    Sb32Decision::SkipZero
                                }
                                1 => {
                                    if is_key {
                                        return Err("inter global skip in key frame");
                                    }
                                    let gi = dec.decode(CTX_GLOBAL_MV_IDX)?;
                                    if (gi as usize) >= global_mvs.len() {
                                        return Err("global mv idx out of bounds");
                                    }
                                    Sb32Decision::InterGlobalSkip(gi)
                                }
                                2 => Sb32Decision::Solid(parse_solid_color(dec)?),
                                4 => {
                                    if is_key {
                                        return Err("skip golden in key frame");
                                    }
                                    Sb32Decision::SkipGolden
                                }
                                5 => {
                                    if is_key || !full_32 {
                                        return Err("invalid sb32 inter");
                                    }
                                    let mv = parse_mv_spec(dec, has_globals)?;
                                    let has_r = dec.decode(CTX_HAS_RESID)? != 0;
                                    let resid = if has_r {
                                        Some(parse_resid(dec, 32, false)?)
                                    } else {
                                        None
                                    };
                                    Sb32Decision::Inter { mv, resid }
                                }
                                6 => {
                                    if !full_32 {
                                        return Err("sb32 intra on partial edge");
                                    }
                                    let sym = dec.decode(CTX_INTRA_EVEN)?;
                                    let im = if has_coarse {
                                        let m = IntraPred::from_u8(sym)?;
                                        if m.is_checker() {
                                            return Err("checker mode on 32x32 coarse");
                                        }
                                        m
                                    } else {
                                        IntraPred::from_u8(sym + 6)?
                                    };
                                    let resid = parse_resid(dec, 32, true)?;
                                    Sb32Decision::Intra { mode: im, resid }
                                }
                                3 => {
                                    let mut mbs = Vec::with_capacity(4);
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
                                            let full_16 = bx0 + 2 <= bw && by0 + 2 <= bh;
                                            let mm = dec.decode(CTX_MB16_MODE)?;
                                            let mb = match mm {
                                                0 => {
                                                    if is_key {
                                                        return Err("mb16 skip in key frame");
                                                    }
                                                    Mb16Decision::SkipZero
                                                }
                                                5 => {
                                                    if is_key {
                                                        return Err(
                                                            "mb16 skip golden in key frame",
                                                        );
                                                    }
                                                    Mb16Decision::SkipGolden
                                                }
                                                1 => {
                                                    if is_key || !full_16 {
                                                        return Err("invalid mb16 inter");
                                                    }
                                                    let mv = parse_mv_spec(dec, has_globals)?;
                                                    let has_r = dec.decode(CTX_HAS_RESID)? != 0;
                                                    let resid = if has_r {
                                                        Some(parse_resid(dec, 16, false)?)
                                                    } else {
                                                        None
                                                    };
                                                    Mb16Decision::Inter { mv, resid }
                                                }
                                                2 => {
                                                    if !full_16 {
                                                        return Err("mb16 intra on partial edge");
                                                    }
                                                    let sym = dec.decode(CTX_INTRA_EVEN)?;
                                                    let im = if has_coarse {
                                                        let m = IntraPred::from_u8(sym)?;
                                                        if m.is_checker() {
                                                            return Err(
                                                                "checker mode on 16x16 coarse",
                                                            );
                                                        }
                                                        m
                                                    } else {
                                                        IntraPred::from_u8(sym + 6)?
                                                    };
                                                    let resid = parse_resid(dec, 16, true)?;
                                                    Mb16Decision::Intra { mode: im, resid }
                                                }
                                                3 => Mb16Decision::Solid(parse_solid_color(dec)?),
                                                4 => {
                                                    let mut b8s = Vec::with_capacity(4);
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
                                                            let is_odd = ((bx + by) & 1) == 1;
                                                            let bm = dec.decode(CTX_B8_MODE)?;
                                                            let b8 = match bm {
                                                                0 => {
                                                                    if is_key {
                                                                        return Err(
                                                                            "b8 skip in key frame",
                                                                        );
                                                                    }
                                                                    B8Decision::SkipZero
                                                                }
                                                                6 => {
                                                                    if is_key {
                                                                        return Err(
                                                                            "b8 skip golden in key frame",
                                                                        );
                                                                    }
                                                                    B8Decision::SkipGolden
                                                                }
                                                                1 => {
                                                                    if is_key {
                                                                        return Err(
                                                                            "b8 inter in key frame",
                                                                        );
                                                                    }
                                                                    let mv = parse_mv_spec(
                                                                        dec,
                                                                        has_globals,
                                                                    )?;
                                                                    let has_r = dec
                                                                        .decode(CTX_HAS_RESID)?
                                                                        != 0;
                                                                    let resid = if has_r {
                                                                        Some(parse_resid(
                                                                            dec, 8, false,
                                                                        )?)
                                                                    } else {
                                                                        None
                                                                    };
                                                                    B8Decision::Inter { mv, resid }
                                                                }
                                                                2 => {
                                                                    let im = if has_coarse {
                                                                        let mctx = if is_odd {
                                                                            CTX_INTRA_ODD
                                                                        } else {
                                                                            CTX_INTRA_EVEN
                                                                        };
                                                                        let m = IntraPred::from_u8(
                                                                            dec.decode(mctx)?,
                                                                        )?;
                                                                        if !is_odd && m.is_checker()
                                                                        {
                                                                            return Err(
                                                                                "checker mode on even coarse block",
                                                                            );
                                                                        }
                                                                        m
                                                                    } else {
                                                                        let sym = dec.decode(
                                                                            CTX_INTRA_EVEN,
                                                                        )?;
                                                                        IntraPred::from_u8(sym + 6)?
                                                                    };
                                                                    let resid =
                                                                        parse_resid(dec, 8, true)?;
                                                                    B8Decision::Intra {
                                                                        mode: im,
                                                                        resid,
                                                                    }
                                                                }
                                                                3 => {
                                                                    let pal_idx = dec
                                                                        .decode(CTX_IBC_PAL_IDX)?;
                                                                    let (idx_x, idx_y) = if pal_idx
                                                                        == IBC_CUSTOM_IDX
                                                                    {
                                                                        (
                                                                            parse_mv_comp(dec)?,
                                                                            parse_mv_comp(dec)?,
                                                                        )
                                                                    } else if (pal_idx as usize)
                                                                        < ibc_palette.len()
                                                                    {
                                                                        ibc_palette
                                                                            [pal_idx as usize]
                                                                    } else {
                                                                        return Err(
                                                                            "ibc palette idx out of range",
                                                                        );
                                                                    };
                                                                    let has_r = dec
                                                                        .decode(CTX_HAS_RESID)?
                                                                        != 0;
                                                                    let resid = if has_r {
                                                                        Some(parse_resid(
                                                                            dec, 8, false,
                                                                        )?)
                                                                    } else {
                                                                        None
                                                                    };
                                                                    B8Decision::Ibc {
                                                                        pal_idx,
                                                                        dx: idx_x,
                                                                        dy: idx_y,
                                                                        resid,
                                                                    }
                                                                }
                                                                4 => {
                                                                    let hi = dec
                                                                        .decode(CTX_CACHE_HI)?
                                                                        as u16;
                                                                    let lo = dec
                                                                        .decode(CTX_CACHE_LO)?
                                                                        as u16;
                                                                    let slot = (hi << 5) | lo;
                                                                    let has_r = dec
                                                                        .decode(CTX_HAS_RESID)?
                                                                        != 0;
                                                                    let resid = if has_r {
                                                                        Some(parse_resid(
                                                                            dec, 8, false,
                                                                        )?)
                                                                    } else {
                                                                        None
                                                                    };
                                                                    B8Decision::Cache {
                                                                        slot,
                                                                        resid,
                                                                    }
                                                                }
                                                                5 => B8Decision::Palette(
                                                                    parse_palette(dec)?,
                                                                ),
                                                                _ => return Err("invalid b8 mode"),
                                                            };
                                                            b8s.push(b8);
                                                        }
                                                    }
                                                    Mb16Decision::Split8(b8s)
                                                }
                                                _ => return Err("invalid mb16 mode"),
                                            };
                                            mbs.push(mb);
                                        }
                                    }
                                    Sb32Decision::Split16(mbs)
                                }
                                _ => return Err("invalid sb32 mode"),
                            };
                            sbs.push(sb);
                        }
                    }
                    Sb64Decision::Split32(sbs)
                }
                _ => return Err("invalid sb64 mode"),
            };
            sb64s.push(sb64);
        }
    }

    Ok(FramePlan {
        width,
        height,
        has_coarse,
        filter_mode,
        qstep,
        chroma_qstep,
        global_mvs,
        ibc_palette,
        coarse_tiles,
        sb64s,
    })
}

// --- Parallel-Pass Reconstruction (shared bit-for-bit by Encoder & Decoder!) ---

fn decode_coeff_into(blk: &CoeffBlock, tx: TxType, qstep: i32, out: &mut [i16]) {
    let count = blk.n * blk.n;
    match &blk.levels {
        None => out[..count].fill(0),
        Some(q2d) => {
            dequantize_and_inv_tx_2d(q2d, blk.n, tx, qstep, &mut out[..count]);
        }
    }
}

/// True separable bilinear 2x upsampling (`[3, 1] / 4` and `[1, 3] / 4`) inside an `n x n` block!
/// Supports `sn <= 16` (`n <= 32`).
fn upsample_2x_bilinear(small: &[i16], sn: usize, dst: &mut [i16]) {
    let n = sn * 2;
    let mut tmp = [0i32; 512]; // sn rows x n cols (max 16 * 32 = 512)
    for sy in 0..sn {
        let srow = sy * sn;
        let trow = sy * n;
        for sx in 0..sn {
            let c = small[srow + sx] as i32;
            let l = small[srow + sx.saturating_sub(1)] as i32;
            let r = small[srow + (sx + 1).min(sn - 1)] as i32;
            tmp[trow + sx * 2] = 3 * c + l;
            tmp[trow + sx * 2 + 1] = 3 * c + r;
        }
    }
    for sy in 0..sn {
        let r0 = sy.saturating_sub(1) * n;
        let rc = sy * n;
        let r1 = (sy + 1).min(sn - 1) * n;
        let d0 = (sy * 2) * n;
        let d1 = (sy * 2 + 1) * n;
        for x in 0..n {
            let c = tmp[rc + x];
            let v0 = 3 * c + tmp[r0 + x];
            let v1 = 3 * c + tmp[r1 + x];
            dst[d0 + x] = div_round_i32(v0, 16) as i16;
            dst[d1 + x] = div_round_i32(v1, 16) as i16;
        }
    }
}

#[inline]
fn div_round_i32(num: i32, den: i32) -> i32 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

fn downsample_2x(src: &[i16], n: usize, dst: &mut [i16]) {
    let sn = n / 2;
    for sy in 0..sn {
        for sx in 0..sn {
            let a = src[(sy * 2) * n + sx * 2] as i32;
            let b = src[(sy * 2) * n + sx * 2 + 1] as i32;
            let c = src[(sy * 2 + 1) * n + sx * 2] as i32;
            let d = src[(sy * 2 + 1) * n + sx * 2 + 1] as i32;
            dst[sy * sn + sx] = div_round_i32(a + b + c + d, 4) as i16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_resid_to_pred(
    pred_y: &[i16],
    pred_co: &[i16],
    pred_cg: &[i16],
    resid: &ResidPayload,
    n: usize,
    qstep: i32,
    chroma_qstep: i32,
    out_y: &mut [i16],
    out_co: &mut [i16],
    out_cg: &mut [i16],
) {
    let count = n * n;
    let mut ry = [0i16; 1024];
    if resid.split_4x4 && n == 8 {
        let mut sub = [0i16; 16];
        for sy in 0..2 {
            for sx in 0..2 {
                decode_coeff_into(&resid.y_blocks[sy * 2 + sx], resid.tx_y, qstep, &mut sub);
                for r in 0..4 {
                    let row = (sy * 4 + r) * 8 + sx * 4;
                    ry[row..row + 4].copy_from_slice(&sub[r * 4..r * 4 + 4]);
                }
            }
        }
    } else {
        decode_coeff_into(&resid.y_blocks[0], resid.tx_y, qstep, &mut ry[..count]);
    }
    for i in 0..count {
        out_y[i] = (pred_y[i] + ry[i]).clamp(0, 255);
    }

    match resid.chroma_mode {
        ChromaMode::Zero => {
            out_co[..count].copy_from_slice(&pred_co[..count]);
            out_cg[..count].copy_from_slice(&pred_cg[..count]);
        }
        ChromaMode::Sub420 => {
            let sn = n / 2;
            let q420 = EncoderConfig::chroma_qstep_420_for(chroma_qstep);
            let mut sco = [0i16; 256];
            let mut scg = [0i16; 256];
            let mut rco = [0i16; 1024];
            let mut rcg = [0i16; 1024];
            decode_coeff_into(&resid.co_block, TxType::DctDct, q420, &mut sco[..sn * sn]);
            decode_coeff_into(&resid.cg_block, TxType::DctDct, q420, &mut scg[..sn * sn]);
            upsample_2x_bilinear(&sco[..sn * sn], sn, &mut rco[..count]);
            upsample_2x_bilinear(&scg[..sn * sn], sn, &mut rcg[..count]);
            for i in 0..count {
                out_co[i] = (pred_co[i] + rco[i]).clamp(-255, 255);
                out_cg[i] = (pred_cg[i] + rcg[i]).clamp(-255, 255);
            }
        }
        ChromaMode::Full444 => {
            let mut rco = [0i16; 1024];
            let mut rcg = [0i16; 1024];
            let ctx_c = if resid.tx_y == TxType::Idtx {
                TxType::Idtx
            } else {
                TxType::DctDct
            };
            decode_coeff_into(&resid.co_block, ctx_c, chroma_qstep, &mut rco[..count]);
            decode_coeff_into(&resid.cg_block, ctx_c, chroma_qstep, &mut rcg[..count]);
            for i in 0..count {
                out_co[i] = (pred_co[i] + rco[i]).clamp(-255, 255);
                out_cg[i] = (pred_cg[i] + rcg[i]).clamp(-255, 255);
            }
        }
    }
}

fn write_block(
    frame: &mut YCoCgFrame,
    x0: usize,
    y0: usize,
    n: usize,
    by: &[i16],
    bco: &[i16],
    bcg: &[i16],
) {
    let w = frame.width;
    let h = frame.height;
    for r in 0..n {
        let yy = y0 + r;
        if yy >= h {
            break;
        }
        let row = yy * w + x0;
        let max_c = n.min(w - x0);
        frame.y[row..row + max_c].copy_from_slice(&by[r * n..r * n + max_c]);
        frame.co[row..row + max_c].copy_from_slice(&bco[r * n..r * n + max_c]);
        frame.cg[row..row + max_c].copy_from_slice(&bcg[r * n..r * n + max_c]);
    }
}

fn read_block(
    frame: &YCoCgFrame,
    x0: usize,
    y0: usize,
    n: usize,
    by: &mut [i16],
    bco: &mut [i16],
    bcg: &mut [i16],
) {
    let w = frame.width;
    let h = frame.height;
    for r in 0..n {
        let yy = (y0 + r).min(h - 1);
        let row = yy * w;
        for c in 0..n {
            let xx = (x0 + c).min(w - 1);
            let i = row + xx;
            by[r * n + c] = frame.y[i];
            bco[r * n + c] = frame.co[i];
            bcg[r * n + c] = frame.cg[i];
        }
    }
}

fn copy_rect(dst: &mut YCoCgFrame, src: &YCoCgFrame, x0: usize, y0: usize, rw: usize, rh: usize) {
    let w = dst.width;
    let h = dst.height;
    let y1 = (y0 + rh).min(h);
    let x1 = (x0 + rw).min(w);
    for yy in y0..y1 {
        let row = yy * w;
        dst.y[row + x0..row + x1].copy_from_slice(&src.y[row + x0..row + x1]);
        dst.co[row + x0..row + x1].copy_from_slice(&src.co[row + x0..row + x1]);
        dst.cg[row + x0..row + x1].copy_from_slice(&src.cg[row + x0..row + x1]);
    }
}

fn fill_rect_solid(
    frame: &mut YCoCgFrame,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    col: (i16, i16, i16),
) {
    let w = frame.width;
    let h = frame.height;
    let y1 = (y0 + rh).min(h);
    let x1 = (x0 + rw).min(w);
    for yy in y0..y1 {
        let row = yy * w;
        frame.y[row + x0..row + x1].fill(col.0);
        frame.co[row + x0..row + x1].fill(col.1);
        frame.cg[row + x0..row + x1].fill(col.2);
    }
}

fn reconstruct_coarse(plan: &FramePlan) -> CoarseLayer {
    let mut coarse = CoarseLayer::new(plan.width, plan.height);
    if !plan.has_coarse {
        return coarse;
    }
    let q_coarse = plan.qstep.max(4);
    let q_coarse_c = plan.chroma_qstep.max(4);
    let c_cols = coarse.cw.div_ceil(8);
    let c_rows = coarse.ch.div_ceil(8);
    let mut ry = [0i16; 64];
    let mut rco = [0i16; 64];
    let mut rcg = [0i16; 64];

    for ty in 0..c_rows {
        for tx in 0..c_cols {
            let ct = &plan.coarse_tiles[ty * c_cols + tx];
            if !ct.active {
                continue;
            }
            decode_coeff_into(&ct.y, TxType::DctDct, q_coarse, &mut ry);
            decode_coeff_into(&ct.co, TxType::DctDct, q_coarse_c, &mut rco);
            decode_coeff_into(&ct.cg, TxType::DctDct, q_coarse_c, &mut rcg);
            for r in 0..8 {
                let cy = ty * 8 + r;
                if cy >= coarse.ch {
                    break;
                }
                for c in 0..8 {
                    let cx = tx * 8 + c;
                    if cx >= coarse.cw {
                        break;
                    }
                    let idx = cy * coarse.cw + cx;
                    coarse.y[idx] = (128 + ry[r * 8 + c]).clamp(0, 255);
                    coarse.co[idx] = rco[r * 8 + c].clamp(-255, 255);
                    coarse.cg[idx] = rcg[r * 8 + c].clamp(-255, 255);
                }
            }
        }
    }
    coarse
}

type CacheInserts = Vec<(usize, usize)>;
type ReconPlanOut = (YCoCgFrame, CacheInserts);
type ReconPlanUnfilteredOut = (YCoCgFrame, CacheInserts, Vec<bool>);
type Pass3AOutput = (usize, usize, usize, Vec<i16>, Vec<i16>, Vec<i16>, bool);
type OddOutput = (usize, usize, [i16; 64], [i16; 64], [i16; 64], bool);
type IbcOutput = (usize, usize, [i16; 64], [i16; 64], [i16; 64]);
type Intra32Cand = (
    IntraPred,
    ResidPayload,
    [i16; 1024],
    [i16; 1024],
    [i16; 1024],
    f64,
);
type Mb16Cand = (Mb16Decision, [i16; 256], [i16; 256], [i16; 256], f64);
type Intra16Cand = (
    IntraPred,
    ResidPayload,
    [i16; 256],
    [i16; 256],
    [i16; 256],
    f64,
);
type Pass3AMb16Item = (
    usize,
    usize,
    Mb16Decision,
    Box<([i16; 256], [i16; 256], [i16; 256])>,
);
type B8Cand = (B8Decision, [i16; 64], [i16; 64], [i16; 64], f64);

fn reconstruct_plan(
    plan: &FramePlan,
    refs: &[Option<&YCoCgFrame>; NUM_REFS],
    cache: &PatchCache,
) -> Result<ReconPlanOut, &'static str> {
    let (mut recon, cache_inserts, allow_filter) = reconstruct_plan_unfiltered(plan, refs, cache)?;
    // Pass 5: Parallel Post-Filtering
    apply_postfilter(&mut recon, &allow_filter, plan.qstep, plan.filter_mode);
    Ok((recon, cache_inserts))
}

fn reconstruct_plan_unfiltered(
    plan: &FramePlan,
    refs: &[Option<&YCoCgFrame>; NUM_REFS],
    cache: &PatchCache,
) -> Result<ReconPlanUnfilteredOut, &'static str> {
    let w = plan.width;
    let h = plan.height;
    let bw = w.div_ceil(8);
    let bh = h.div_ceil(8);
    let nblocks = bw * bh;

    let mut recon = YCoCgFrame::new(w, h);
    let mut ready = vec![false; nblocks];
    let mut is_ibc = vec![false; nblocks];
    let mut allow_filter = vec![false; nblocks];
    let mut cache_inserts: Vec<(usize, usize)> = Vec::new();

    // Pass 1: Parallel Coarse Layer (empty when `!plan.has_coarse`!)
    let coarse = reconstruct_coarse(plan);

    struct Pass3ARef<'a> {
        bx: usize,
        by: usize,
        n: usize, // 8 or 16
        mode: IntraPred,
        resid: &'a ResidPayload,
    }
    struct OddIntraRef<'a> {
        bx: usize,
        by: usize,
        mode: IntraPred,
        resid: &'a ResidPayload,
    }
    struct IbcRef<'a> {
        bx: usize,
        by: usize,
        dx: i16,
        dy: i16,
        resid: Option<&'a ResidPayload>,
    }
    let mut pass3a_intras: Vec<Pass3ARef<'_>> = Vec::new();
    let mut odd_intras: Vec<OddIntraRef<'_>> = Vec::new();
    let mut ibcs: Vec<IbcRef<'_>> = Vec::new();

    let sb_cols = bw.div_ceil(4);
    let sb_rows = bh.div_ceil(4);
    let mut py = [0i16; 1024];
    let mut pco = [0i16; 1024];
    let mut pcg = [0i16; 1024];
    let mut oy = [0i16; 1024];
    let mut oco = [0i16; 1024];
    let mut ocg = [0i16; 1024];

    let mark_rect_ready = |ready: &mut [bool], bx0: usize, by0: usize, bw_r: usize, bh_r: usize| {
        for dy in 0..bh_r {
            if by0 + dy >= bh {
                break;
            }
            for dx in 0..bw_r {
                if bx0 + dx >= bw {
                    break;
                }
                ready[(by0 + dy) * bw + (bx0 + dx)] = true;
            }
        }
    };

    let get_ref = |ridx: u8| -> Result<&YCoCgFrame, &'static str> {
        refs.get(ridx as usize)
            .and_then(|&x| x)
            .ok_or("missing reference frame slot")
    };

    // Pass 2: ALL depth-0 non-Intra, non-IBC blocks (Skip, Inter32/16/8, Solid, Cache, Palette)
    let sb64_cols = sb_cols.div_ceil(2);
    let sb64_rows = sb_rows.div_ceil(2);
    let mut sb64_i = 0usize;
    for sb64y in 0..sb64_rows {
        for sb64x in 0..sb64_cols {
            let sb64 = &plan.sb64s[sb64_i];
            sb64_i += 1;
            let bx64 = sb64x * 8;
            let by64 = sb64y * 8;
            let sbs = match sb64 {
                Sb64Decision::SkipZero => {
                    let p = get_ref(0)?;
                    copy_rect(&mut recon, p, bx64 * 8, by64 * 8, 64, 64);
                    mark_rect_ready(&mut ready, bx64, by64, 8, 8);
                    continue;
                }
                Sb64Decision::SkipGolden => {
                    let g = get_ref(GOLDEN_REF as u8)?;
                    copy_rect(&mut recon, g, bx64 * 8, by64 * 8, 64, 64);
                    mark_rect_ready(&mut ready, bx64, by64, 8, 8);
                    continue;
                }
                Sb64Decision::InterGlobalSkip(gi) => {
                    let &(ridx, gx_q, gy_q) = plan
                        .global_mvs
                        .get(*gi as usize)
                        .ok_or("bad global mv idx")?;
                    let p = get_ref(ridx)?;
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
                            let bx_sb = sbx * 4;
                            let by_sb = sby * 4;
                            let x0 = bx_sb * 8;
                            let y0 = by_sb * 8;
                            mc_block_qpel(&p.y, w, h, x0, y0, 32, gx_q, gy_q, 0, &mut py);
                            mc_block_qpel(&p.co, w, h, x0, y0, 32, gx_q, gy_q, 1, &mut pco);
                            mc_block_qpel(&p.cg, w, h, x0, y0, 32, gx_q, gy_q, 2, &mut pcg);
                            write_block(&mut recon, x0, y0, 32, &py, &pco, &pcg);
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                    }
                    continue;
                }
                Sb64Decision::Solid(col) => {
                    fill_rect_solid(&mut recon, bx64 * 8, by64 * 8, 64, 64, *col);
                    mark_rect_ready(&mut ready, bx64, by64, 8, 8);
                    continue;
                }
                Sb64Decision::Split32(sbs) => sbs,
            };
            let mut sb_i = 0usize;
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
                    let sb = &sbs[sb_i];
                    sb_i += 1;
                    let bx_sb = sbx * 4;
                    let by_sb = sby * 4;
                    match sb {
                        Sb32Decision::SkipZero => {
                            let p = get_ref(0)?;
                            copy_rect(&mut recon, p, bx_sb * 8, by_sb * 8, 32, 32);
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                        Sb32Decision::SkipGolden => {
                            let g = get_ref(GOLDEN_REF as u8)?;
                            copy_rect(&mut recon, g, bx_sb * 8, by_sb * 8, 32, 32);
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                        Sb32Decision::InterGlobalSkip(gi) => {
                            let &(ridx, gx_q, gy_q) = plan
                                .global_mvs
                                .get(*gi as usize)
                                .ok_or("bad global mv idx")?;
                            let p = get_ref(ridx)?;
                            let x0 = bx_sb * 8;
                            let y0 = by_sb * 8;
                            mc_block_qpel(&p.y, w, h, x0, y0, 32, gx_q, gy_q, 0, &mut py);
                            mc_block_qpel(&p.co, w, h, x0, y0, 32, gx_q, gy_q, 1, &mut pco);
                            mc_block_qpel(&p.cg, w, h, x0, y0, 32, gx_q, gy_q, 2, &mut pcg);
                            write_block(&mut recon, x0, y0, 32, &py, &pco, &pcg);
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                        Sb32Decision::Inter { mv, resid } => {
                            let (ridx, vx, vy) = mv.resolve(&plan.global_mvs)?;
                            let p = get_ref(ridx)?;
                            let x0 = bx_sb * 8;
                            let y0 = by_sb * 8;
                            mc_block_qpel(&p.y, w, h, x0, y0, 32, vx, vy, 0, &mut py);
                            mc_block_qpel(&p.co, w, h, x0, y0, 32, vx, vy, 1, &mut pco);
                            mc_block_qpel(&p.cg, w, h, x0, y0, 32, vx, vy, 2, &mut pcg);
                            if let Some(r) = resid {
                                apply_resid_to_pred(
                                    &py,
                                    &pco,
                                    &pcg,
                                    r,
                                    32,
                                    plan.qstep,
                                    plan.chroma_qstep,
                                    &mut oy,
                                    &mut oco,
                                    &mut ocg,
                                );
                                write_block(&mut recon, x0, y0, 32, &oy, &oco, &ocg);
                                if r.tx_y != TxType::Idtx {
                                    for dy in 0..4 {
                                        for dx in 0..4 {
                                            allow_filter[(by_sb + dy) * bw + (bx_sb + dx)] = true;
                                        }
                                    }
                                }
                            } else {
                                write_block(&mut recon, x0, y0, 32, &py, &pco, &pcg);
                            }
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                        Sb32Decision::Intra { mode, resid } => {
                            pass3a_intras.push(Pass3ARef {
                                bx: bx_sb,
                                by: by_sb,
                                n: 32,
                                mode: *mode,
                                resid,
                            });
                        }
                        Sb32Decision::Solid(col) => {
                            fill_rect_solid(&mut recon, bx_sb * 8, by_sb * 8, 32, 32, *col);
                            mark_rect_ready(&mut ready, bx_sb, by_sb, 4, 4);
                        }
                        Sb32Decision::Split16(mbs) => {
                            let mut mb_i = 0usize;
                            for my in 0..2 {
                                let by0 = by_sb + my * 2;
                                if by0 >= bh {
                                    continue;
                                }
                                for mx in 0..2 {
                                    let bx0 = bx_sb + mx * 2;
                                    if bx0 >= bw {
                                        continue;
                                    }
                                    let mb = &mbs[mb_i];
                                    mb_i += 1;
                                    let x0 = bx0 * 8;
                                    let y0 = by0 * 8;
                                    match mb {
                                        Mb16Decision::SkipZero => {
                                            let p = get_ref(0)?;
                                            copy_rect(&mut recon, p, x0, y0, 16, 16);
                                            mark_rect_ready(&mut ready, bx0, by0, 2, 2);
                                        }
                                        Mb16Decision::SkipGolden => {
                                            let g = get_ref(GOLDEN_REF as u8)?;
                                            copy_rect(&mut recon, g, x0, y0, 16, 16);
                                            mark_rect_ready(&mut ready, bx0, by0, 2, 2);
                                        }
                                        Mb16Decision::Inter { mv, resid } => {
                                            let (ridx, vx, vy) = mv.resolve(&plan.global_mvs)?;
                                            let p = get_ref(ridx)?;
                                            mc_block_qpel(
                                                &p.y,
                                                w,
                                                h,
                                                x0,
                                                y0,
                                                16,
                                                vx,
                                                vy,
                                                0,
                                                &mut py[..256],
                                            );
                                            mc_block_qpel(
                                                &p.co,
                                                w,
                                                h,
                                                x0,
                                                y0,
                                                16,
                                                vx,
                                                vy,
                                                1,
                                                &mut pco[..256],
                                            );
                                            mc_block_qpel(
                                                &p.cg,
                                                w,
                                                h,
                                                x0,
                                                y0,
                                                16,
                                                vx,
                                                vy,
                                                2,
                                                &mut pcg[..256],
                                            );
                                            if let Some(r) = resid {
                                                apply_resid_to_pred(
                                                    &py[..256],
                                                    &pco[..256],
                                                    &pcg[..256],
                                                    r,
                                                    16,
                                                    plan.qstep,
                                                    plan.chroma_qstep,
                                                    &mut oy[..256],
                                                    &mut oco[..256],
                                                    &mut ocg[..256],
                                                );
                                                write_block(
                                                    &mut recon,
                                                    x0,
                                                    y0,
                                                    16,
                                                    &oy[..256],
                                                    &oco[..256],
                                                    &ocg[..256],
                                                );
                                                if r.tx_y != TxType::Idtx {
                                                    for dy in 0..2 {
                                                        for dx in 0..2 {
                                                            allow_filter
                                                                [(by0 + dy) * bw + (bx0 + dx)] =
                                                                true;
                                                        }
                                                    }
                                                }
                                            } else {
                                                write_block(
                                                    &mut recon,
                                                    x0,
                                                    y0,
                                                    16,
                                                    &py[..256],
                                                    &pco[..256],
                                                    &pcg[..256],
                                                );
                                            }
                                            mark_rect_ready(&mut ready, bx0, by0, 2, 2);
                                        }
                                        Mb16Decision::Intra { mode, resid } => {
                                            pass3a_intras.push(Pass3ARef {
                                                bx: bx0,
                                                by: by0,
                                                n: 16,
                                                mode: *mode,
                                                resid,
                                            });
                                        }
                                        Mb16Decision::Solid(col) => {
                                            fill_rect_solid(&mut recon, x0, y0, 16, 16, *col);
                                            mark_rect_ready(&mut ready, bx0, by0, 2, 2);
                                        }
                                        Mb16Decision::Split8(b8s) => {
                                            let mut b_i = 0usize;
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
                                                    let b8 = &b8s[b_i];
                                                    b_i += 1;
                                                    let bx_px = bx * 8;
                                                    let by_px = by * 8;
                                                    let bi = by * bw + bx;
                                                    let is_odd = ((bx + by) & 1) == 1;
                                                    match b8 {
                                                        B8Decision::SkipZero => {
                                                            let p = get_ref(0)?;
                                                            copy_rect(
                                                                &mut recon, p, bx_px, by_px, 8, 8,
                                                            );
                                                            ready[bi] = true;
                                                        }
                                                        B8Decision::SkipGolden => {
                                                            let g = get_ref(GOLDEN_REF as u8)?;
                                                            copy_rect(
                                                                &mut recon, g, bx_px, by_px, 8, 8,
                                                            );
                                                            ready[bi] = true;
                                                        }
                                                        B8Decision::Inter { mv, resid } => {
                                                            let (ridx, vx, vy) =
                                                                mv.resolve(&plan.global_mvs)?;
                                                            let p = get_ref(ridx)?;
                                                            mc_block_qpel(
                                                                &p.y,
                                                                w,
                                                                h,
                                                                bx_px,
                                                                by_px,
                                                                8,
                                                                vx,
                                                                vy,
                                                                0,
                                                                &mut py[..64],
                                                            );
                                                            mc_block_qpel(
                                                                &p.co,
                                                                w,
                                                                h,
                                                                bx_px,
                                                                by_px,
                                                                8,
                                                                vx,
                                                                vy,
                                                                1,
                                                                &mut pco[..64],
                                                            );
                                                            mc_block_qpel(
                                                                &p.cg,
                                                                w,
                                                                h,
                                                                bx_px,
                                                                by_px,
                                                                8,
                                                                vx,
                                                                vy,
                                                                2,
                                                                &mut pcg[..64],
                                                            );
                                                            if let Some(r) = resid {
                                                                apply_resid_to_pred(
                                                                    &py[..64],
                                                                    &pco[..64],
                                                                    &pcg[..64],
                                                                    r,
                                                                    8,
                                                                    plan.qstep,
                                                                    plan.chroma_qstep,
                                                                    &mut oy[..64],
                                                                    &mut oco[..64],
                                                                    &mut ocg[..64],
                                                                );
                                                                write_block(
                                                                    &mut recon,
                                                                    bx_px,
                                                                    by_px,
                                                                    8,
                                                                    &oy[..64],
                                                                    &oco[..64],
                                                                    &ocg[..64],
                                                                );
                                                                if r.tx_y != TxType::Idtx {
                                                                    allow_filter[bi] = true;
                                                                }
                                                            } else {
                                                                write_block(
                                                                    &mut recon,
                                                                    bx_px,
                                                                    by_px,
                                                                    8,
                                                                    &py[..64],
                                                                    &pco[..64],
                                                                    &pcg[..64],
                                                                );
                                                            }
                                                            ready[bi] = true;
                                                        }
                                                        B8Decision::Cache { slot, resid } => {
                                                            let s = *slot as usize;
                                                            if s >= cache.count {
                                                                return Err(
                                                                    "cache slot out of bounds",
                                                                );
                                                            }
                                                            py[..64].copy_from_slice(&cache.y[s]);
                                                            pco[..64].copy_from_slice(&cache.co[s]);
                                                            pcg[..64].copy_from_slice(&cache.cg[s]);
                                                            if let Some(r) = resid {
                                                                apply_resid_to_pred(
                                                                    &py[..64],
                                                                    &pco[..64],
                                                                    &pcg[..64],
                                                                    r,
                                                                    8,
                                                                    plan.qstep,
                                                                    plan.chroma_qstep,
                                                                    &mut oy[..64],
                                                                    &mut oco[..64],
                                                                    &mut ocg[..64],
                                                                );
                                                                write_block(
                                                                    &mut recon,
                                                                    bx_px,
                                                                    by_px,
                                                                    8,
                                                                    &oy[..64],
                                                                    &oco[..64],
                                                                    &ocg[..64],
                                                                );
                                                            } else {
                                                                write_block(
                                                                    &mut recon,
                                                                    bx_px,
                                                                    by_px,
                                                                    8,
                                                                    &py[..64],
                                                                    &pco[..64],
                                                                    &pcg[..64],
                                                                );
                                                            }
                                                            ready[bi] = true;
                                                        }
                                                        B8Decision::Palette(pb) => {
                                                            for i in 0..64 {
                                                                let (cy, cco, ccg) = pb.colors
                                                                    [pb.indices[i] as usize];
                                                                oy[i] = cy;
                                                                oco[i] = cco;
                                                                ocg[i] = ccg;
                                                            }
                                                            write_block(
                                                                &mut recon,
                                                                bx_px,
                                                                by_px,
                                                                8,
                                                                &oy[..64],
                                                                &oco[..64],
                                                                &ocg[..64],
                                                            );
                                                            ready[bi] = true;
                                                            cache_inserts.push((bx_px, by_px));
                                                        }
                                                        B8Decision::Intra { mode, resid } => {
                                                            if is_odd {
                                                                odd_intras.push(OddIntraRef {
                                                                    bx,
                                                                    by,
                                                                    mode: *mode,
                                                                    resid,
                                                                });
                                                            } else {
                                                                pass3a_intras.push(Pass3ARef {
                                                                    bx,
                                                                    by,
                                                                    n: 8,
                                                                    mode: *mode,
                                                                    resid,
                                                                });
                                                            }
                                                        }
                                                        B8Decision::Ibc {
                                                            dx, dy, resid, ..
                                                        } => {
                                                            is_ibc[bi] = true;
                                                            ibcs.push(IbcRef {
                                                                bx,
                                                                by,
                                                                dx: *dx,
                                                                dy: *dy,
                                                                resid: resid.as_ref(),
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pass 3A: Parallel Sb32 Intra + Mb16 Intra + Even 8x8 Intra (depth 1 — reads ONLY coarse or Pass-2 ready borders!)
    let mut pass3a_outputs: Vec<Pass3AOutput> = Vec::with_capacity(pass3a_intras.len());
    for a in &pass3a_intras {
        let x0 = a.bx * 8;
        let y0 = a.by * 8;
        let cnt = a.n * a.n;
        let mut p_y = [0i16; 1024];
        let mut p_co = [0i16; 1024];
        let mut p_cg = [0i16; 1024];
        if a.mode.is_checker() {
            let cy = if plan.has_coarse {
                coarse.sample_plane(0, a.bx as isize, a.by as isize)
            } else {
                128
            };
            let cco = if plan.has_coarse {
                coarse.sample_plane(1, a.bx as isize, a.by as isize)
            } else {
                0
            };
            let ccg = if plan.has_coarse {
                coarse.sample_plane(2, a.bx as isize, a.by as isize)
            } else {
                0
            };
            let by_b =
                CheckerBorders::gather_nxn(&recon.y, w, h, &ready, bw, bh, a.bx, a.by, a.n, cy);
            let bco_b =
                CheckerBorders::gather_nxn(&recon.co, w, h, &ready, bw, bh, a.bx, a.by, a.n, cco);
            let bcg_b =
                CheckerBorders::gather_nxn(&recon.cg, w, h, &ready, bw, bh, a.bx, a.by, a.n, ccg);
            predict_checker_nxn(&by_b, 0, a.mode, &mut p_y[..cnt]);
            predict_checker_nxn(&bco_b, 1, a.mode, &mut p_co[..cnt]);
            predict_checker_nxn(&bcg_b, 2, a.mode, &mut p_cg[..cnt]);
        } else {
            predict_coarse_block(&coarse, 0, x0, y0, a.n, a.mode, &mut p_y[..cnt]);
            predict_coarse_block(&coarse, 1, x0, y0, a.n, a.mode, &mut p_co[..cnt]);
            predict_coarse_block(&coarse, 2, x0, y0, a.n, a.mode, &mut p_cg[..cnt]);
        }
        let mut out_y = vec![0i16; cnt];
        let mut out_co = vec![0i16; cnt];
        let mut out_cg = vec![0i16; cnt];
        apply_resid_to_pred(
            &p_y[..cnt],
            &p_co[..cnt],
            &p_cg[..cnt],
            a.resid,
            a.n,
            plan.qstep,
            plan.chroma_qstep,
            &mut out_y,
            &mut out_co,
            &mut out_cg,
        );
        let filt = a.resid.tx_y != TxType::Idtx
            && a.resid.tx_y != TxType::DpcmH
            && a.resid.tx_y != TxType::DpcmV;
        pass3a_outputs.push((a.bx, a.by, a.n, out_y, out_co, out_cg, filt));
    }
    for (bx, by, n, out_y, out_co, out_cg, filt) in pass3a_outputs {
        write_block(&mut recon, bx * 8, by * 8, n, &out_y, &out_co, &out_cg);
        let nb = n / 8;
        mark_rect_ready(&mut ready, bx, by, nb, nb);
        for dy in 0..nb {
            for dx in 0..nb {
                allow_filter[(by + dy) * bw + (bx + dx)] = filt;
            }
        }
        if n == 8 {
            cache_inserts.push((bx * 8, by * 8));
        }
    }

    // Pass 3B: Parallel Odd 8x8 Intra Blocks (depth 2 — reads Pass 2 + Pass 3A ready borders!)
    let mut odd_outputs: Vec<OddOutput> = Vec::with_capacity(odd_intras.len());
    for o in &odd_intras {
        let bx_px = o.bx * 8;
        let by_px = o.by * 8;
        let mut p_y = [0i16; 64];
        let mut p_co = [0i16; 64];
        let mut p_cg = [0i16; 64];
        if o.mode.is_checker() {
            let cy = if plan.has_coarse {
                coarse.sample_plane(0, o.bx as isize, o.by as isize)
            } else {
                128
            };
            let cco = if plan.has_coarse {
                coarse.sample_plane(1, o.bx as isize, o.by as isize)
            } else {
                0
            };
            let ccg = if plan.has_coarse {
                coarse.sample_plane(2, o.bx as isize, o.by as isize)
            } else {
                0
            };
            let by_b = CheckerBorders::gather(&recon.y, w, h, &ready, bw, bh, o.bx, o.by, cy);
            let bco_b = CheckerBorders::gather(&recon.co, w, h, &ready, bw, bh, o.bx, o.by, cco);
            let bcg_b = CheckerBorders::gather(&recon.cg, w, h, &ready, bw, bh, o.bx, o.by, ccg);
            predict_checker_8x8(&by_b, 0, o.mode, &mut p_y);
            predict_checker_8x8(&bco_b, 1, o.mode, &mut p_co);
            predict_checker_8x8(&bcg_b, 2, o.mode, &mut p_cg);
        } else {
            predict_coarse_block(&coarse, 0, bx_px, by_px, 8, o.mode, &mut p_y);
            predict_coarse_block(&coarse, 1, bx_px, by_px, 8, o.mode, &mut p_co);
            predict_coarse_block(&coarse, 2, bx_px, by_px, 8, o.mode, &mut p_cg);
        }
        let mut out_y = [0i16; 64];
        let mut out_co = [0i16; 64];
        let mut out_cg = [0i16; 64];
        apply_resid_to_pred(
            &p_y,
            &p_co,
            &p_cg,
            o.resid,
            8,
            plan.qstep,
            plan.chroma_qstep,
            &mut out_y,
            &mut out_co,
            &mut out_cg,
        );
        let filt = o.resid.tx_y != TxType::Idtx
            && o.resid.tx_y != TxType::DpcmH
            && o.resid.tx_y != TxType::DpcmV;
        odd_outputs.push((o.bx, o.by, out_y, out_co, out_cg, filt));
    }
    for (bx, by, out_y, out_co, out_cg, filt) in odd_outputs {
        write_block(&mut recon, bx * 8, by * 8, 8, &out_y, &out_co, &out_cg);
        let bi = by * bw + bx;
        ready[bi] = true;
        allow_filter[bi] = filt;
        cache_inserts.push((bx * 8, by * 8));
    }

    // Pass 4: Parallel 2-Phase IBC Pass 2B (INV-6 cycle-free check!)
    let mut ibc_outputs: Vec<IbcOutput> = Vec::with_capacity(ibcs.len());
    for ibc in &ibcs {
        let bx_px = ibc.bx * 8;
        let by_px = ibc.by * 8;
        let sx = bx_px as isize + ibc.dx as isize;
        let sy = by_px as isize + ibc.dy as isize;
        if sx < 0 || sy < 0 || (sx as usize) + 8 > w || (sy as usize) + 8 > h {
            return Err("ibc source out of frame bounds");
        }
        let (usx, usy) = (sx as usize, sy as usize);
        let sbx0 = usx / 8;
        let sby0 = usy / 8;
        let sbx1 = usx.div_ceil(8);
        let sby1 = usy.div_ceil(8);
        for &(sbx, sby) in &[(sbx0, sby0), (sbx1, sby0), (sbx0, sby1), (sbx1, sby1)] {
            if is_ibc[sby * bw + sbx] {
                return Err("ibc cycle: source overlaps an ibc block");
            }
        }
        let mut p_y = [0i16; 64];
        let mut p_co = [0i16; 64];
        let mut p_cg = [0i16; 64];
        read_block(&recon, usx, usy, 8, &mut p_y, &mut p_co, &mut p_cg);
        if let Some(r) = ibc.resid {
            let mut out_y = [0i16; 64];
            let mut out_co = [0i16; 64];
            let mut out_cg = [0i16; 64];
            apply_resid_to_pred(
                &p_y,
                &p_co,
                &p_cg,
                r,
                8,
                plan.qstep,
                plan.chroma_qstep,
                &mut out_y,
                &mut out_co,
                &mut out_cg,
            );
            ibc_outputs.push((bx_px, by_px, out_y, out_co, out_cg));
        } else {
            ibc_outputs.push((bx_px, by_px, p_y, p_co, p_cg));
        }
    }
    for (bx_px, by_px, out_y, out_co, out_cg) in ibc_outputs {
        write_block(&mut recon, bx_px, by_px, 8, &out_y, &out_co, &out_cg);
    }

    cache_inserts.sort_by_key(|&(x, y)| (y, x));
    Ok((recon, cache_inserts, allow_filter))
}

// --- Encoder R-D Helpers ---

fn block_sse_weighted(
    src_y: &[i16],
    src_co: &[i16],
    src_cg: &[i16],
    rec_y: &[i16],
    rec_co: &[i16],
    rec_cg: &[i16],
    count: usize,
) -> f64 {
    let (wco, wcg) = ycocg_rd_weight_chroma();
    let mut sy = 0i64;
    let mut sco = 0i64;
    let mut scg = 0i64;
    for i in 0..count {
        let dy = (src_y[i] - rec_y[i]) as i64;
        let dco = (src_co[i] - rec_co[i]) as i64;
        let dcg = (src_cg[i] - rec_cg[i]) as i64;
        sy += dy * dy;
        sco += dco * dco;
        scg += dcg * dcg;
    }
    sy as f64 + sco as f64 * wco + scg as f64 * wcg
}

fn plane_sse(src: &[i16], rec: &[i16], count: usize) -> f64 {
    let mut s = 0i64;
    for i in 0..count {
        let d = (src[i] - rec[i]) as i64;
        s += d * d;
    }
    s as f64
}

fn frame_sse_weighted(src: &YCoCgFrame, rec: &YCoCgFrame) -> f64 {
    block_sse_weighted(
        &src.y,
        &src.co,
        &src.cg,
        &rec.y,
        &rec.co,
        &rec.cg,
        src.y.len(),
    )
}

#[allow(clippy::too_many_arguments)]
fn quantize_rdoq_model(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    is_chroma: bool,
    lambda_eff: f64,
    model: &RansModel,
    q2d: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> bool {
    quantize_rdoq_model_lf(
        residual, n, tx, qstep, is_chroma, false, lambda_eff, model, q2d, dequant, recon_res,
    )
}

#[allow(clippy::too_many_arguments)]
fn quantize_rdoq_model_lf(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    is_chroma: bool,
    lf_only: bool,
    lambda_eff: f64,
    model: &RansModel,
    q2d: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> bool {
    let cbp_ctx = if is_chroma { CTX_CBP_C } else { CTX_CBP_Y };
    quantize_block_rdoq_cg_ext(
        residual,
        n,
        tx,
        qstep,
        lambda_eff,
        lf_only,
        |gx, gy, abs_q, nb, is_imp| cost_coeff_cg(model, is_chroma, n, gx, gy, abs_q, nb, is_imp),
        |cg_nb, coded| model.symbol_bits(cg_coded_ctx(is_chroma, cg_nb), u8::from(coded)),
        |last_cg| {
            if last_cg < 0 {
                model.symbol_bits(cbp_ctx, 0)
            } else {
                model.symbol_bits(cbp_ctx, 1) + cost_last_cg(model, n, last_cg as usize)
            }
        },
        |sub_eob| model.symbol_bits(CTX_SUB_EOB, sub_eob as u8),
        q2d,
        dequant,
        recon_res,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_residual_rd(
    src_y: &[i16],
    src_co: &[i16],
    src_cg: &[i16],
    pred_y: &[i16],
    pred_co: &[i16],
    pred_cg: &[i16],
    n: usize,
    is_intra: bool,
    cfg: &EncoderConfig,
    model: &RansModel,
    qstep: i32,
    chroma_qstep: i32,
    lambda: f64,
    out_y: &mut [i16],
    out_co: &mut [i16],
    out_cg: &mut [i16],
) -> (ResidPayload, f64, f64) {
    let count = n * n;
    let (wco, wcg) = ycocg_rd_weight_chroma();

    let mut res_y = [0i16; 1024];
    let mut res_co = [0i16; 1024];
    let mut res_cg = [0i16; 1024];
    for i in 0..count {
        res_y[i] = src_y[i] - pred_y[i];
        res_co[i] = src_co[i] - pred_co[i];
        res_cg[i] = src_cg[i] - pred_cg[i];
    }

    let tx_ctx = if is_intra { CTX_TX_INTRA } else { CTX_TX_INTER };
    let split0_bits = if n == 8 {
        model.symbol_bits(CTX_SPLIT_4X4, 0)
    } else {
        0.0
    };

    if cfg.q <= 1 && n <= 16 {
        let nz_y = res_y[..count].iter().any(|&v| v != 0);
        let nz_co = res_co[..count].iter().any(|&v| v != 0);
        let nz_cg = res_cg[..count].iter().any(|&v| v != 0);
        out_y[..count].copy_from_slice(&src_y[..count]);
        out_co[..count].copy_from_slice(&src_co[..count]);
        out_cg[..count].copy_from_slice(&src_cg[..count]);
        let y_bits = split0_bits
            + model.symbol_bits(tx_ctx, TxType::Idtx as u8)
            + cost_coeff_block(model, n, &res_y[..count], nz_y, false);
        let (chroma_mode, co_block, cg_block, c_bits) = if !nz_co && !nz_cg {
            (
                ChromaMode::Zero,
                CoeffBlock::empty(n),
                CoeffBlock::empty(n),
                model.symbol_bits(CTX_CHROMA_MODE, ChromaMode::Zero as u8),
            )
        } else {
            let b_co = cost_coeff_block(model, n, &res_co[..count], nz_co, true);
            let b_cg = cost_coeff_block(model, n, &res_cg[..count], nz_cg, true);
            (
                ChromaMode::Full444,
                CoeffBlock::from_2d(n, &res_co[..count], nz_co),
                CoeffBlock::from_2d(n, &res_cg[..count], nz_cg),
                model.symbol_bits(CTX_CHROMA_MODE, ChromaMode::Full444 as u8) + b_co + b_cg,
            )
        };
        let payload = ResidPayload {
            tx_y: TxType::Idtx,
            split_4x4: false,
            y_blocks: vec![CoeffBlock::from_2d(n, &res_y[..count], nz_y)],
            chroma_mode,
            co_block,
            cg_block,
        };
        return (payload, 0.0, y_bits + c_bits);
    }

    let mut qbuf = [0i16; 1024];
    let mut dqbuf = [0i32; 1024];
    let mut rbuf = [0i16; 1024];
    let mut cand_y = [0i16; 1024];

    // 1. Evaluate DCT_DCT first (wins ~85% of blocks; fast-skip alternatives when all-zero or low residual!)
    let nz_dct = quantize_rdoq_model(
        &res_y[..count],
        n,
        TxType::DctDct,
        qstep,
        false,
        lambda,
        model,
        &mut qbuf[..count],
        &mut dqbuf[..count],
        &mut rbuf[..count],
    );
    for i in 0..count {
        cand_y[i] = (pred_y[i] + rbuf[i]).clamp(0, 255);
    }
    let mut best_tx = TxType::DctDct;
    let mut best_split_4x4 = false;
    let mut best_y_blocks = vec![CoeffBlock::from_2d(n, &qbuf[..count], nz_dct)];
    out_y[..count].copy_from_slice(&cand_y[..count]);
    let mut best_y_sse = plane_sse(src_y, &cand_y, count);
    let mut best_y_bits = split0_bits
        + model.symbol_bits(tx_ctx, TxType::DctDct as u8)
        + cost_coeff_block(model, n, &qbuf[..count], nz_dct, false);
    let mut best_y_cost = best_y_sse + lambda * best_y_bits;

    // Only search alternative tx types / 4x4 split for n <= 16 when DCT_DCT spent non-trivial rate!
    if n <= 16 && nz_dct && best_y_bits > 8.0 {
        let alt_txs: &[TxType] = if !cfg.enable_tx_skip {
            &[TxType::HDct, TxType::VDct]
        } else if is_intra {
            if n == 16 {
                &[TxType::HDct, TxType::VDct, TxType::Idtx]
            } else {
                &[
                    TxType::HDct,
                    TxType::VDct,
                    TxType::Idtx,
                    TxType::DpcmH,
                    TxType::DpcmV,
                ]
            }
        } else {
            &[TxType::HDct, TxType::VDct, TxType::Idtx]
        };

        for &tx in alt_txs {
            let has_nz = quantize_rdoq_model(
                &res_y[..count],
                n,
                tx,
                qstep,
                false,
                lambda,
                model,
                &mut qbuf[..count],
                &mut dqbuf[..count],
                &mut rbuf[..count],
            );
            for i in 0..count {
                cand_y[i] = (pred_y[i] + rbuf[i]).clamp(0, 255);
            }
            let sse = plane_sse(src_y, &cand_y, count);
            let bits = split0_bits
                + model.symbol_bits(tx_ctx, tx as u8)
                + cost_coeff_block(model, n, &qbuf[..count], has_nz, false);
            let cost = sse + lambda * bits;
            if cost < best_y_cost {
                best_y_cost = cost;
                best_y_sse = sse;
                best_y_bits = bits;
                best_tx = tx;
                best_split_4x4 = false;
                best_y_blocks = vec![CoeffBlock::from_2d(n, &qbuf[..count], has_nz)];
                out_y[..count].copy_from_slice(&cand_y[..count]);
            }
        }

        // 4x4 sub-transforms for 8x8 blocks with complex sharp residuals
        if n == 8 && best_y_bits > 16.0 {
            let split1_bits = model.symbol_bits(CTX_SPLIT_4X4, 1);
            let sub_txs: &[TxType] = if cfg.enable_tx_skip {
                &[TxType::DctDct, TxType::Idtx]
            } else {
                &[TxType::DctDct]
            };
            for &tx in sub_txs {
                let mut sub_blocks = Vec::with_capacity(4);
                let mut total_bits = split1_bits + model.symbol_bits(tx_ctx, tx as u8);
                let mut sub_res = [0i16; 16];
                let mut sub_q = [0i16; 16];
                let mut sub_dq = [0i32; 16];
                let mut sub_rec = [0i16; 16];
                for sy in 0..2 {
                    for sx in 0..2 {
                        for r in 0..4 {
                            let row = (sy * 4 + r) * 8 + sx * 4;
                            sub_res[r * 4..r * 4 + 4].copy_from_slice(&res_y[row..row + 4]);
                        }
                        let has_nz = quantize_rdoq_model(
                            &sub_res,
                            4,
                            tx,
                            qstep,
                            false,
                            lambda,
                            model,
                            &mut sub_q,
                            &mut sub_dq,
                            &mut sub_rec,
                        );
                        total_bits += cost_coeff_block(model, 4, &sub_q, has_nz, false);
                        sub_blocks.push(CoeffBlock::from_2d(4, &sub_q, has_nz));
                        for r in 0..4 {
                            let row = (sy * 4 + r) * 8 + sx * 4;
                            for c in 0..4 {
                                cand_y[row + c] =
                                    (pred_y[row + c] + sub_rec[r * 4 + c]).clamp(0, 255);
                            }
                        }
                    }
                }
                let sse = plane_sse(src_y, &cand_y, 64);
                let cost = sse + lambda * total_bits;
                if cost < best_y_cost {
                    best_y_cost = cost;
                    best_y_sse = sse;
                    best_y_bits = total_bits;
                    best_tx = tx;
                    best_split_4x4 = true;
                    best_y_blocks = sub_blocks;
                    out_y[..64].copy_from_slice(&cand_y[..64]);
                }
            }
        }
    }

    // 2. Adaptive Chroma R-D selection: Zero vs Sub420 (bilinear 2x, optimal Q_420 = Q_444 / 2!) vs Full444!
    let sse_c_zero =
        plane_sse(src_co, pred_co, count) * wco + plane_sse(src_cg, pred_cg, count) * wcg;
    let bits_c_zero = model.symbol_bits(CTX_CHROMA_MODE, ChromaMode::Zero as u8);
    let mut best_cm = ChromaMode::Zero;
    let mut best_co_blk = CoeffBlock::empty(n);
    let mut best_cg_blk = CoeffBlock::empty(n);
    out_co[..count].copy_from_slice(&pred_co[..count]);
    out_cg[..count].copy_from_slice(&pred_cg[..count]);
    let mut best_c_sse = sse_c_zero;
    let mut best_c_bits = bits_c_zero;
    let (y_bits_cap, y_sse_cap_mul) = match n {
        8 => (24.0, 6.0),
        16 => (36.0, 9.0),
        _ => (48.0, 12.0),
    };
    let smooth_dct = best_tx == TxType::DctDct
        && !best_split_4x4
        && best_y_bits <= y_bits_cap
        && best_y_sse <= lambda * y_sse_cap_mul;
    let c_lam = if smooth_dct { lambda * 0.45 } else { lambda };
    let c_gate = if smooth_dct {
        c_lam * 1.5
    } else {
        lambda * 2.5
    };
    let mut best_c_cost = sse_c_zero + c_lam * bits_c_zero;

    if sse_c_zero > c_gate {
        let sub420_only = cfg.enable_adaptive_chroma && (cfg.clamp_chroma_420 || qstep >= 83);
        let lf_c = cfg.enable_adaptive_chroma && (cfg.clamp_chroma_lf || qstep >= 330);
        if cfg.enable_adaptive_chroma {
            let sn = n / 2;
            let scount = sn * sn;
            let q420 = EncoderConfig::chroma_qstep_420_for(chroma_qstep);
            let mut s_co = [0i16; 256];
            let mut s_cg = [0i16; 256];
            downsample_2x(&res_co[..count], n, &mut s_co[..scount]);
            downsample_2x(&res_cg[..count], n, &mut s_cg[..scount]);
            let mut qco = [0i16; 256];
            let mut qcg = [0i16; 256];
            let mut dq = [0i32; 256];
            let mut r_sco = [0i16; 256];
            let mut r_scg = [0i16; 256];
            let nz_co = quantize_rdoq_model_lf(
                &s_co[..scount],
                sn,
                TxType::DctDct,
                q420,
                true,
                lf_c,
                c_lam / (wco * 4.0),
                model,
                &mut qco[..scount],
                &mut dq[..scount],
                &mut r_sco[..scount],
            );
            let nz_cg = quantize_rdoq_model_lf(
                &s_cg[..scount],
                sn,
                TxType::DctDct,
                q420,
                true,
                lf_c,
                c_lam / (wcg * 4.0),
                model,
                &mut qcg[..scount],
                &mut dq[..scount],
                &mut r_scg[..scount],
            );
            if nz_co || nz_cg {
                let mut uco = [0i16; 1024];
                let mut ucg = [0i16; 1024];
                upsample_2x_bilinear(&r_sco[..scount], sn, &mut uco[..count]);
                upsample_2x_bilinear(&r_scg[..scount], sn, &mut ucg[..count]);
                let mut c_co = [0i16; 1024];
                let mut c_cg = [0i16; 1024];
                for i in 0..count {
                    c_co[i] = (pred_co[i] + uco[i]).clamp(-255, 255);
                    c_cg[i] = (pred_cg[i] + ucg[i]).clamp(-255, 255);
                }
                let sse =
                    plane_sse(src_co, &c_co, count) * wco + plane_sse(src_cg, &c_cg, count) * wcg;
                let bits = model.symbol_bits(CTX_CHROMA_MODE, ChromaMode::Sub420 as u8)
                    + cost_coeff_block(model, sn, &qco[..scount], nz_co, true)
                    + cost_coeff_block(model, sn, &qcg[..scount], nz_cg, true);
                let cost = sse + c_lam * bits;
                if cost < best_c_cost {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = ChromaMode::Sub420;
                    best_co_blk = CoeffBlock::from_2d(sn, &qco[..scount], nz_co);
                    best_cg_blk = CoeffBlock::from_2d(sn, &qcg[..scount], nz_cg);
                    out_co[..count].copy_from_slice(&c_co[..count]);
                    out_cg[..count].copy_from_slice(&c_cg[..count]);
                }
            }
        }

        // Test Full444 on 8x8/16x16 blocks when Sub420 left meaningful sharp chroma residual (colored text!).
        // On constrained links (`< 6 Mbit/s` or `q >= 36`), skip Full444 while keeping Palette8/IBC8/Cache8/Solid in 4:4:4.
        let allow_444 = !sub420_only
            && (!cfg.enable_adaptive_chroma
                || (n <= 16 && best_c_sse > c_lam * (count as f64 / 14.0).max(4.5)));
        if allow_444 {
            let ctx_c = if best_tx == TxType::Idtx {
                TxType::Idtx
            } else {
                TxType::DctDct
            };
            let mut qco = [0i16; 1024];
            let mut qcg = [0i16; 1024];
            let mut dq = [0i32; 1024];
            let mut rco = [0i16; 1024];
            let mut rcg = [0i16; 1024];
            let nz_co = quantize_rdoq_model(
                &res_co[..count],
                n,
                ctx_c,
                chroma_qstep,
                true,
                c_lam / wco,
                model,
                &mut qco[..count],
                &mut dq[..count],
                &mut rco[..count],
            );
            let nz_cg = quantize_rdoq_model(
                &res_cg[..count],
                n,
                ctx_c,
                chroma_qstep,
                true,
                c_lam / wcg,
                model,
                &mut qcg[..count],
                &mut dq[..count],
                &mut rcg[..count],
            );
            if nz_co || nz_cg {
                let mut c_co = [0i16; 1024];
                let mut c_cg = [0i16; 1024];
                for i in 0..count {
                    c_co[i] = (pred_co[i] + rco[i]).clamp(-255, 255);
                    c_cg[i] = (pred_cg[i] + rcg[i]).clamp(-255, 255);
                }
                let sse =
                    plane_sse(src_co, &c_co, count) * wco + plane_sse(src_cg, &c_cg, count) * wcg;
                let bits = model.symbol_bits(CTX_CHROMA_MODE, ChromaMode::Full444 as u8)
                    + cost_coeff_block(model, n, &qco[..count], nz_co, true)
                    + cost_coeff_block(model, n, &qcg[..count], nz_cg, true);
                let cost = sse + c_lam * bits;
                if cost < best_c_cost {
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = ChromaMode::Full444;
                    best_co_blk = CoeffBlock::from_2d(n, &qco[..count], nz_co);
                    best_cg_blk = CoeffBlock::from_2d(n, &qcg[..count], nz_cg);
                    out_co[..count].copy_from_slice(&c_co[..count]);
                    out_cg[..count].copy_from_slice(&c_cg[..count]);
                }
            }
        }
    }

    let payload = ResidPayload {
        tx_y: best_tx,
        split_4x4: best_split_4x4,
        y_blocks: best_y_blocks,
        chroma_mode: best_cm,
        co_block: best_co_blk,
        cg_block: best_cg_blk,
    };
    (payload, best_y_sse + best_c_sse, best_y_bits + best_c_bits)
}

/// Fast local diamond + quarter-pel motion search seeded from `(0,0)` on `LAST` and multi-ref `global_mvs`.
#[allow(clippy::too_many_arguments)]
fn search_motion(
    src_y: &[i16],
    refs: &[Option<&YCoCgFrame>; NUM_REFS],
    x0: usize,
    y0: usize,
    n: usize,
    global_mvs: &[(u8, i16, i16)],
    enable_qpel: bool,
    model: &RansModel,
    lambda: f64,
) -> (MvSpec, (u8, i16, i16)) {
    let prev0 = refs[0].unwrap();
    let w = prev0.width;
    let h = prev0.height;
    let count = n * n;
    let has_globals = !global_mvs.is_empty();
    let mut pred = [0i16; 1024];

    let eval_cand = |mv: &MvSpec, pred: &mut [i16; 1024]| -> (f64, (u8, i16, i16), f64) {
        let (ridx, vx, vy) = mv.resolve(global_mvs).unwrap();
        let rf = refs[ridx as usize].unwrap();
        mc_block_qpel(&rf.y, w, h, x0, y0, n, vx, vy, 0, &mut pred[..count]);
        let sse = plane_sse(src_y, &pred[..count], count);
        let bits = cost_mv_spec(model, mv, has_globals);
        (sse + lambda * bits * 0.5, (ridx, vx, vy), sse)
    };

    let mut best_mv = MvSpec {
        base_idx: 15,
        dx_q: 0,
        dy_q: 0,
    };
    let (mut best_cost, mut best_vec, mut best_sse) = eval_cand(&best_mv, &mut pred);
    if best_sse <= (count as f64) * 1.5 {
        return (best_mv, best_vec);
    }

    for (gi, _) in global_mvs.iter().enumerate() {
        let cand = MvSpec {
            base_idx: gi as u8,
            dx_q: 0,
            dy_q: 0,
        };
        let (c, v, sse) = eval_cand(&cand, &mut pred);
        if c < best_cost {
            best_cost = c;
            best_mv = cand;
            best_vec = v;
            best_sse = sse;
            if best_sse <= (count as f64) * 2.0 {
                return (best_mv, best_vec);
            }
        }
    }

    let base_idx = best_mv.base_idx;
    let mut cx = best_mv.dx_q;
    let mut cy = best_mv.dy_q;
    for &step in &[64i16, 32, 16, 8, 4] {
        loop {
            let mut improved = false;
            for &(ox, oy) in &[(step, 0), (-step, 0), (0, step), (0, -step)] {
                let nx = cx + ox;
                let ny = cy + oy;
                if nx.abs() > 256 || ny.abs() > 256 {
                    continue;
                }
                let cand = MvSpec {
                    base_idx,
                    dx_q: nx,
                    dy_q: ny,
                };
                let (c, v, sse) = eval_cand(&cand, &mut pred);
                if c + 0.5 < best_cost {
                    best_cost = c;
                    best_mv = cand;
                    best_vec = v;
                    best_sse = sse;
                    cx = nx;
                    cy = ny;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }

    if enable_qpel && best_sse > (count as f64) * 2.0 {
        for &step in &[2i16, 1] {
            let (bcx, bcy) = (best_mv.dx_q, best_mv.dy_q);
            for oy in [-step, 0, step] {
                for ox in [-step, 0, step] {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let cand = MvSpec {
                        base_idx,
                        dx_q: bcx + ox,
                        dy_q: bcy + oy,
                    };
                    let (c, v, _sse) = eval_cand(&cand, &mut pred);
                    if c + 0.5 < best_cost {
                        best_cost = c;
                        best_mv = cand;
                        best_vec = v;
                    }
                }
            }
        }
    }

    (best_mv, best_vec)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solid_flatness_ok_cpu(
    ry: i32,
    rco: i32,
    rcg: i32,
    dx_y: i32,
    dy_y: i32,
    dx_co: i32,
    dy_co: i32,
    dx_cg: i32,
    dy_cg: i32,
    half_x_cnt: i32,
    half_y_cnt: i32,
    fast_mode: bool,
) -> bool {
    if ry == 0 && rco == 0 && rcg == 0 {
        return true;
    }
    if half_x_cnt <= 0 || half_y_cnt <= 0 {
        return false;
    }
    if fast_mode {
        ry <= 1
            && rco <= 1
            && rcg <= 1
            && dx_y.abs() * 12 <= half_x_cnt
            && dy_y.abs() * 12 <= half_y_cnt
            && dx_co.abs() * 6 <= half_x_cnt
            && dy_co.abs() * 6 <= half_y_cnt
            && dx_cg.abs() * 6 <= half_x_cnt
            && dy_cg.abs() * 6 <= half_y_cnt
    } else {
        ry <= 1
            && rco <= 2
            && rcg <= 2
            && dx_y.abs() * 8 <= half_x_cnt
            && dy_y.abs() * 8 <= half_y_cnt
            && dx_co.abs() * 4 <= half_x_cnt
            && dy_co.abs() * 4 <= half_y_cnt
            && dx_cg.abs() * 4 <= half_x_cnt
            && dy_cg.abs() * 4 <= half_y_cnt
    }
}

fn mean_color_rect_flat(
    src: &YCoCgFrame,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) -> ((i16, i16, i16), f64, bool, bool) {
    let w = src.width;
    let h = src.height;
    let y1 = (y0 + rh).min(h);
    let x1 = (x0 + rw).min(w);
    let len_x = x1 - x0;
    let len_y = y1 - y0;
    let hx = len_x / 2;
    let hy = len_y / 2;
    let rx_s = len_x - hx;
    let ry_s = len_y - hy;
    let mut sy = 0i64;
    let mut sco = 0i64;
    let mut scg = 0i64;
    let mut cnt = 0i64;
    let mut min_y = 1000i32;
    let mut max_y = -1000i32;
    let mut min_co = 1000i32;
    let mut max_co = -1000i32;
    let mut min_cg = 1000i32;
    let mut max_cg = -1000i32;
    let mut dx_y = 0i32;
    let mut dy_y = 0i32;
    let mut dx_co = 0i32;
    let mut dy_co = 0i32;
    let mut dx_cg = 0i32;
    let mut dy_cg = 0i32;
    for (r, yy) in (y0..y1).enumerate() {
        let row = yy * w;
        for (c, xx) in (x0..x1).enumerate() {
            let i = row + xx;
            let yv = src.y[i] as i32;
            let cov = src.co[i] as i32;
            let cgv = src.cg[i] as i32;
            sy += yv as i64;
            sco += cov as i64;
            scg += cgv as i64;
            cnt += 1;
            min_y = min_y.min(yv);
            max_y = max_y.max(yv);
            min_co = min_co.min(cov);
            max_co = max_co.max(cov);
            min_cg = min_cg.min(cgv);
            max_cg = max_cg.max(cgv);
            if c < hx {
                dx_y -= yv;
                dx_co -= cov;
                dx_cg -= cgv;
            } else if c >= rx_s {
                dx_y += yv;
                dx_co += cov;
                dx_cg += cgv;
            }
            if r < hy {
                dy_y -= yv;
                dy_co -= cov;
                dy_cg -= cgv;
            } else if r >= ry_s {
                dy_y += yv;
                dy_co += cov;
                dy_cg += cgv;
            }
        }
    }
    let cnt_nz = cnt.max(1);
    let my = ((sy + cnt_nz / 2) / cnt_nz).clamp(0, 255) as i16;
    let mco = div_round_i64(sco, cnt_nz).clamp(-255, 255) as i16;
    let mcg = div_round_i64(scg, cnt_nz).clamp(-255, 255) as i16;
    let (wco, wcg) = ycocg_rd_weight_chroma();
    let mut sse_y = 0i64;
    let mut sse_co = 0i64;
    let mut sse_cg = 0i64;
    for yy in y0..y1 {
        let row = yy * w;
        for xx in x0..x1 {
            let i = row + xx;
            let dy = (src.y[i] - my) as i64;
            let dco = (src.co[i] - mco) as i64;
            let dcg = (src.cg[i] - mcg) as i64;
            sse_y += dy * dy;
            sse_co += dco * dco;
            sse_cg += dcg * dcg;
        }
    }
    let sse = sse_y as f64 + sse_co as f64 * wco + sse_cg as f64 * wcg;
    let ry = (max_y - min_y).max(0);
    let rco = (max_co - min_co).max(0);
    let rcg = (max_cg - min_cg).max(0);
    let hxc = (hx * len_y) as i32;
    let hyc = (len_x * hy) as i32;
    let fast_ok = solid_flatness_ok_cpu(
        ry, rco, rcg, dx_y, dy_y, dx_co, dy_co, dx_cg, dy_cg, hxc, hyc, true,
    );
    let rd_ok = solid_flatness_ok_cpu(
        ry, rco, rcg, dx_y, dy_y, dx_co, dy_co, dx_cg, dy_cg, hxc, hyc, false,
    );
    ((my, mco, mcg), sse, fast_ok, rd_ok)
}

fn mean_color_rect(
    src: &YCoCgFrame,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) -> ((i16, i16, i16), f64) {
    let w = src.width;
    let h = src.height;
    let y1 = (y0 + rh).min(h);
    let x1 = (x0 + rw).min(w);
    let mut sy = 0i64;
    let mut sco = 0i64;
    let mut scg = 0i64;
    let mut cnt = 0i64;
    for yy in y0..y1 {
        let row = yy * w;
        for xx in x0..x1 {
            let i = row + xx;
            sy += src.y[i] as i64;
            sco += src.co[i] as i64;
            scg += src.cg[i] as i64;
            cnt += 1;
        }
    }
    let my = ((sy + cnt / 2) / cnt).clamp(0, 255) as i16;
    let mco = div_round_i64(sco, cnt).clamp(-255, 255) as i16;
    let mcg = div_round_i64(scg, cnt).clamp(-255, 255) as i16;
    let (wco, wcg) = ycocg_rd_weight_chroma();
    let mut sse_y = 0i64;
    let mut sse_co = 0i64;
    let mut sse_cg = 0i64;
    for yy in y0..y1 {
        let row = yy * w;
        for xx in x0..x1 {
            let i = row + xx;
            let dy = (src.y[i] - my) as i64;
            let dco = (src.co[i] - mco) as i64;
            let dcg = (src.cg[i] - mcg) as i64;
            sse_y += dy * dy;
            sse_co += dco * dco;
            sse_cg += dcg * dcg;
        }
    }
    let sse = sse_y as f64 + sse_co as f64 * wco + sse_cg as f64 * wcg;
    ((my, mco, mcg), sse)
}

#[inline]
fn div_round_i64(num: i64, den: i64) -> i64 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

fn is_bimodal_ui_32(sy32: &[i16; 1024]) -> bool {
    let mut flat_cnt = 0usize;
    let mut max_step = 0i32;
    for r in 0..32usize {
        let row = r * 32;
        for c in 0..31usize {
            let ad = (sy32[row + c] as i32 - sy32[row + c + 1] as i32).abs();
            if ad <= 1 {
                flat_cnt += 1;
            }
            max_step = max_step.max(ad);
        }
    }
    flat_cnt >= 440 && max_step >= 32
}

fn mb16_split8_ui_proxy(
    sy16: &[i16; 256],
    sco16: &[i16; 256],
    scg16: &[i16; 256],
    lambda: f64,
    split8_hdr_bits: f64,
) -> f64 {
    let mut sum_child = 0.0;
    let mut any_sharp = false;
    for sub8 in 0..4usize {
        let bx = (sub8 & 1) * 8;
        let by = (sub8 >> 1) * 8;
        let mut ymin = i32::MAX;
        let mut ymax = i32::MIN;
        let mut comin = i32::MAX;
        let mut comax = i32::MIN;
        let mut cgmin = i32::MAX;
        let mut cgmax = i32::MIN;
        let mut mstep = 0i32;
        for r in 0..8usize {
            let base = (by + r) * 16 + bx;
            let mut prev_y = sy16[base] as i32;
            for x in 0..8usize {
                let yv = sy16[base + x] as i32;
                let cov = sco16[base + x] as i32;
                let cgv = scg16[base + x] as i32;
                ymin = ymin.min(yv);
                ymax = ymax.max(yv);
                comin = comin.min(cov);
                comax = comax.max(cov);
                cgmin = cgmin.min(cgv);
                cgmax = cgmax.max(cgv);
                if x > 0 {
                    mstep = mstep.max((yv - prev_y).abs());
                }
                if r > 0 {
                    mstep = mstep.max((yv - sy16[base - 16 + x] as i32).abs());
                }
                prev_y = yv;
            }
        }
        let ry = ymax - ymin;
        let rc = (comax - comin).max(cgmax - cgmin);
        let is_flat = ry <= 4 && rc <= 6;
        let is_sharp = ry >= 36 && mstep * 2 >= ry;
        if !is_flat && !is_sharp {
            return 1e30;
        }
        if is_sharp {
            any_sharp = true;
        }
        sum_child += if is_flat {
            (ry * ry * 4) as f64 + lambda * 6.0
        } else {
            lambda * 28.0
        };
    }
    if !any_sharp {
        return 1e30;
    }
    lambda * split8_hdr_bits + sum_child
}

#[allow(clippy::too_many_arguments)]
fn rect_exact_match(
    a: &YCoCgFrame,
    b: &YCoCgFrame,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    gx: i16,
    gy: i16,
) -> bool {
    let w = a.width;
    let h = a.height;
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    let sx0 = x0 as isize + gx as isize;
    let sy0 = y0 as isize + gy as isize;
    if sx0 < 0 || sy0 < 0 || (sx0 as usize) + (x1 - x0) > w || (sy0 as usize) + (y1 - y0) > h {
        return false;
    }
    let ux0 = sx0 as usize;
    let len = x1 - x0;
    for yy in y0..y1 {
        let ra = yy * w + x0;
        let rb = (yy as isize + gy as isize) as usize * w + ux0;
        if a.y[ra..ra + len] != b.y[rb..rb + len]
            || a.co[ra..ra + len] != b.co[rb..rb + len]
            || a.cg[ra..ra + len] != b.cg[rb..rb + len]
        {
            return false;
        }
    }
    true
}

/// Stateful video sequence encoder.
pub struct EncoderSession {
    pub config: EncoderConfig,
    refs: [Option<YCoCgFrame>; NUM_REFS],
    ref_srcs: [Option<YCoCgFrame>; NUM_REFS],
    ref_ids: [u64; NUM_REFS],
    ref_last_used: [u64; NUM_REFS],
    last_stream_slot: usize,
    cache: PatchCache,
    rans_priors: RansModel,
    default_model: RansModel,
    frame_index: usize,
}

impl EncoderSession {
    pub fn new(config: EncoderConfig) -> Self {
        let def = default_rans_model();
        Self {
            config,
            refs: std::array::from_fn(|_| None),
            ref_srcs: std::array::from_fn(|_| None),
            ref_ids: [0; NUM_REFS],
            ref_last_used: [0; NUM_REFS],
            last_stream_slot: 1,
            cache: PatchCache::new(),
            rans_priors: def.clone(),
            default_model: def,
            frame_index: 0,
        }
    }

    pub fn encode_bgra(
        &mut self,
        bgra: &[u8],
        width: usize,
        height: usize,
        force_key: bool,
    ) -> FrameResult {
        let src = YCoCgFrame::from_bgra(bgra, width, height);
        self.encode_frame(&src, force_key)
    }

    pub fn encode_frame(&mut self, src: &YCoCgFrame, force_key: bool) -> FrameResult {
        let is_key = force_key || self.refs[0].is_none();
        if is_key {
            self.cache.reset();
            self.rans_priors = self.default_model.clone();
            for r in 0..NUM_REFS {
                self.refs[r] = None;
                self.ref_srcs[r] = None;
                self.ref_ids[r] = 0;
                self.ref_last_used[r] = 0;
            }
            self.last_stream_slot = 1;
        }
        let w = src.width;
        let h = src.height;
        let bw = w.div_ceil(8);
        let bh = h.div_ceil(8);
        let nblocks = bw * bh;
        let sb_cols = bw.div_ceil(4);
        let sb_rows = bh.div_ceil(4);
        let total_sbs = sb_cols * sb_rows;
        let lossless = self.config.q <= 1;
        let base_qstep = self.config.qstep();
        let qstep = if lossless {
            4
        } else if is_key && self.config.enable_key_boost {
            ((base_qstep * 4 + 2) / 5).max(4)
        } else {
            base_qstep
        };
        let chroma_qstep = if lossless {
            4
        } else {
            EncoderConfig::chroma_qstep_for(qstep)
        };
        let lambda = EncoderConfig::lambda_for(qstep);
        let q_px = qstep as f64 / TX_SCALE as f64;
        // Laplace-smoothed R-D model: never poisons unseen symbols (Inter/Skip/Cache/420) to 24 bits!
        let rd_model = self.rans_priors.smoothed_for_rd(&self.default_model);
        let model = &rd_model;

        let ref_views: [Option<&YCoCgFrame>; NUM_REFS] =
            std::array::from_fn(|r| self.refs[r].as_ref());
        let ref_src_views: [Option<(&YCoCgFrame, u64)>; NUM_REFS] = std::array::from_fn(|r| {
            if r == GOLDEN_REF && !self.config.enable_golden {
                None
            } else {
                self.ref_srcs[r].as_ref().map(|f| (f, self.ref_ids[r]))
            }
        });

        // 0. Discover dominant multi-ref quarter-pel shifts across all active DPB references!
        let cfg_threads = self.config.threads;
        let global_mvs = if !is_key {
            find_global_mvs_multi_ref(src, &ref_src_views, self.config.enable_qpel, cfg_threads)
        } else {
            Vec::new()
        };
        let has_globals = !global_mvs.is_empty();

        // 1. Pass 2A pre-screen: 32x32 superblocks (SkipZero, SkipGolden, multi-ref InterGlobalSkip, Solid32)
        let mut need_ibc_search = vec![is_key; nblocks];
        let mut sb_fast: Vec<Option<Sb32Decision>> = vec![None; total_sbs];
        let mut sb_changed_count = 0usize;
        let mut exact_ref_hits = [0usize; NUM_REFS];

        let sb_coords: Vec<(usize, usize)> = (0..sb_rows)
            .flat_map(|sby| (0..sb_cols).map(move |sbx| (sbx, sby)))
            .collect();
        let ref_srcs_opt: [Option<&YCoCgFrame>; NUM_REFS] = if lossless {
            ref_views
        } else {
            std::array::from_fn(|r| self.ref_srcs[r].as_ref())
        };
        let cfg_ref = &self.config;
        let cache_ref = &self.cache;

        let prescreen_out = par_map_deterministic(&sb_coords, cfg_threads, 32, |&(sbx, sby)| {
            let x0 = sbx * 32;
            let y0 = sby * 32;
            let mut changed = false;
            let mut exact_hit: Option<usize> = None;
            let mut dec: Option<Sb32Decision> = None;

            if !is_key {
                let psrc0 = ref_srcs_opt[0].unwrap();
                if rect_exact_match(src, psrc0, x0, y0, 32, 32, 0, 0) {
                    return (Some(Sb32Decision::SkipZero), false, None, false);
                }
                if cfg_ref.enable_golden
                    && let Some(gsrc) = ref_srcs_opt[GOLDEN_REF]
                    && rect_exact_match(src, gsrc, x0, y0, 32, 32, 0, 0)
                {
                    return (Some(Sb32Decision::SkipGolden), false, None, false);
                }
                let mut exact_g = None;
                for (gi, &(ridx, gx_q, gy_q)) in global_mvs.iter().enumerate() {
                    if (gx_q & 3) == 0
                        && (gy_q & 3) == 0
                        && let Some(rsrc) = ref_srcs_opt[ridx as usize]
                        && rect_exact_match(src, rsrc, x0, y0, 32, 32, gx_q >> 2, gy_q >> 2)
                    {
                        exact_g = Some((gi as u8, ridx as usize));
                        break;
                    }
                }
                if let Some((gi, ridx)) = exact_g {
                    return (
                        Some(Sb32Decision::InterGlobalSkip(gi)),
                        true,
                        Some(ridx),
                        false,
                    );
                }
                if !lossless && !global_mvs.is_empty() && x0 + 32 <= w && y0 + 32 <= h {
                    let mut sy32 = [0i16; 1024];
                    let mut sco32 = [0i16; 1024];
                    let mut scg32 = [0i16; 1024];
                    let mut ty32 = [0i16; 1024];
                    let mut tco32 = [0i16; 1024];
                    let mut tcg32 = [0i16; 1024];
                    read_block(src, x0, y0, 32, &mut sy32, &mut sco32, &mut scg32);
                    let mut best_g: Option<(u8, f64)> = None;
                    let qpel_skip_thresh = lambda * 8.0;
                    let mut zero_mv_sse_y: Option<f64> = None;
                    for (gi, &(ridx, gx_q, gy_q)) in global_mvs.iter().take(6).enumerate() {
                        let rf = ref_views[ridx as usize].unwrap();
                        mc_block_qpel(&rf.y, w, h, x0, y0, 32, gx_q, gy_q, 0, &mut ty32);
                        let sse_y = plane_sse(&sy32, &ty32, 1024);
                        if sse_y > qpel_skip_thresh {
                            continue;
                        }
                        let sum_dy: i32 = sy32
                            .iter()
                            .zip(ty32.iter())
                            .map(|(&a, &b)| a as i32 - b as i32)
                            .sum();
                        if sum_dy.abs() > 128 {
                            continue;
                        }
                        if ridx != 0 || gx_q != 0 || gy_q != 0 {
                            let z_sse = *zero_mv_sse_y.get_or_insert_with(|| {
                                let prev0 = ref_views[0].unwrap();
                                let mut py0 = [0i16; 1024];
                                mc_block_qpel(&prev0.y, w, h, x0, y0, 32, 0, 0, 0, &mut py0);
                                plane_sse(&sy32, &py0, 1024)
                            });
                            if z_sse + (lambda * 1.5).min(32.0) < sse_y {
                                continue;
                            }
                        }
                        mc_block_qpel(&rf.co, w, h, x0, y0, 32, gx_q, gy_q, 1, &mut tco32);
                        let sum_dco: i32 = sco32
                            .iter()
                            .zip(tco32.iter())
                            .map(|(&a, &b)| a as i32 - b as i32)
                            .sum();
                        if sum_dco.abs() > 192 {
                            continue;
                        }
                        mc_block_qpel(&rf.cg, w, h, x0, y0, 32, gx_q, gy_q, 2, &mut tcg32);
                        let sum_dcg: i32 = scg32
                            .iter()
                            .zip(tcg32.iter())
                            .map(|(&a, &b)| a as i32 - b as i32)
                            .sum();
                        if sum_dcg.abs() > 192 {
                            continue;
                        }
                        let sse =
                            block_sse_weighted(&sy32, &sco32, &scg32, &ty32, &tco32, &tcg32, 1024);
                        if sse <= qpel_skip_thresh && best_g.is_none_or(|b| sse < b.1) {
                            best_g = Some((gi as u8, sse));
                        }
                    }
                    if let Some((gi, _)) = best_g {
                        return (Some(Sb32Decision::InterGlobalSkip(gi)), true, None, false);
                    }
                }
                changed = true;
            }

            let mut is_solid = false;
            if dec.is_none() {
                let (col, sse, fast_ok, _) = mean_color_rect_flat(src, x0, y0, 32, 32);
                let solid_ok = if lossless {
                    sse == 0.0
                } else {
                    sse <= (lambda * 3.0).min(24.0)
                };
                if fast_ok && solid_ok {
                    dec = Some(Sb32Decision::Solid(col));
                    is_solid = true;
                }
            }
            exact_hit = exact_hit.or(None);
            (dec, changed, exact_hit, is_solid)
        });

        for (sb_idx, (dec, changed, exact_hit, is_solid)) in prescreen_out.into_iter().enumerate() {
            if changed {
                sb_changed_count += 1;
            }
            if let Some(ridx) = exact_hit {
                exact_ref_hits[ridx] += 1;
            }
            if is_solid {
                let sby = sb_idx / sb_cols;
                let sbx = sb_idx % sb_cols;
                for dy in 0..4 {
                    let by = sby * 4 + dy;
                    if by >= bh {
                        break;
                    }
                    for dx in 0..4 {
                        let bx = sbx * 4 + dx;
                        if bx >= bw {
                            break;
                        }
                        need_ibc_search[by * bw + bx] = false;
                    }
                }
            }
            sb_fast[sb_idx] = dec;
        }

        // 2. Pass 2 (Inter32 / Skip / Global / Solid) before deciding whether an inter frame needs Coarse!
        let mut recon = YCoCgFrame::new(w, h);
        let mut ready = vec![false; nblocks];

        // 2A. Parallel 32x32 Inter with residual on remaining full 32x32 inter SBs!
        let non_trans_gmvs = global_mvs
            .iter()
            .all(|&(r, gx, gy)| r == 0 && gx.abs() <= 2 && gy.abs() <= 2);
        let high_churn_fast = !is_key
            && !lossless
            && (cfg_ref.high_churn_fast
                || (total_sbs >= 3600 && sb_changed_count * 2 >= total_sbs && non_trans_gmvs));
        let compact_sync_key = is_key && cfg_ref.compact_sync && !lossless;
        let high_q_key = compact_sync_key || (is_key && qstep >= 550);
        let mut inter32_poor_cnt = 0usize;
        if !is_key && !lossless {
            struct Inter32Out {
                sbx: usize,
                sby: usize,
                dec: Sb32Decision,
                px: Box<([i16; 1024], [i16; 1024], [i16; 1024])>,
            }
            let inter32_cands: Vec<(usize, usize)> = sb_coords
                .iter()
                .copied()
                .filter(|&(sbx, sby)| {
                    sb_fast[sby * sb_cols + sbx].is_none()
                        && sbx * 32 + 32 <= w
                        && sby * 32 + 32 <= h
                })
                .collect();
            let inter32_chunk = if inter32_cands.len() >= 128 { 4 } else { 2 };
            let inter32_res =
                par_map_deterministic(&inter32_cands, cfg_threads, inter32_chunk, |&(sbx, sby)| {
                    let x0 = sbx * 32;
                    let y0 = sby * 32;
                    let mut sy32 = [0i16; 1024];
                    let mut sco32 = [0i16; 1024];
                    let mut scg32 = [0i16; 1024];
                    let mut ty32 = [0i16; 1024];
                    let mut tco32 = [0i16; 1024];
                    let mut tcg32 = [0i16; 1024];
                    let mut oy32 = [0i16; 1024];
                    let mut oco32 = [0i16; 1024];
                    let mut ocg32 = [0i16; 1024];

                    read_block(src, x0, y0, 32, &mut sy32, &mut sco32, &mut scg32);
                    let (mv, (ridx, vx, vy)) = search_motion(
                        &sy32,
                        &ref_views,
                        x0,
                        y0,
                        32,
                        &global_mvs,
                        cfg_ref.enable_qpel,
                        model,
                        lambda,
                    );
                    let rf = ref_views[ridx as usize].unwrap();
                    mc_block_qpel(&rf.y, w, h, x0, y0, 32, vx, vy, 0, &mut ty32);
                    mc_block_qpel(&rf.co, w, h, x0, y0, 32, vx, vy, 1, &mut tco32);
                    mc_block_qpel(&rf.cg, w, h, x0, y0, 32, vx, vy, 2, &mut tcg32);

                    let mv_bits =
                        model.symbol_bits(CTX_SB32_MODE, 5) + cost_mv_spec(model, &mv, has_globals);
                    let sse_nr =
                        block_sse_weighted(&sy32, &sco32, &scg32, &ty32, &tco32, &tcg32, 1024);
                    let mut best_cost32 =
                        sse_nr + lambda * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 0));
                    let mut best_resid32: Option<ResidPayload> = None;
                    oy32.copy_from_slice(&ty32);
                    oco32.copy_from_slice(&tco32);
                    ocg32.copy_from_slice(&tcg32);

                    let sum_dy32: i32 = sy32
                        .iter()
                        .zip(ty32.iter())
                        .map(|(&a, &b)| a as i32 - b as i32)
                        .sum();
                    let sum_dco32: i32 = sco32
                        .iter()
                        .zip(tco32.iter())
                        .map(|(&a, &b)| a as i32 - b as i32)
                        .sum();
                    let sum_dcg32: i32 = scg32
                        .iter()
                        .zip(tcg32.iter())
                        .map(|(&a, &b)| a as i32 - b as i32)
                        .sum();
                    let dc_drift32 =
                        sum_dy32.abs() > 128 || sum_dco32.abs() > 192 || sum_dcg32.abs() > 192;

                    let bimodal_32 = is_bimodal_ui_32(&sy32);
                    let hc_grain = high_churn_fast && !bimodal_32;
                    let mut q_sse_y = [0.0_f64; 4];
                    for i in 0..1024usize {
                        let d = (sy32[i] as i32 - ty32[i] as i32) as f64;
                        let qi = ((i >> 9) << 1) | ((i >> 4) & 1);
                        q_sse_y[qi] += d * d;
                    }
                    let min_q = q_sse_y[0].min(q_sse_y[1]).min(q_sse_y[2]).min(q_sse_y[3]);
                    let max_q = q_sse_y[0].max(q_sse_y[1]).max(q_sse_y[2]).max(q_sse_y[3]);
                    let hc_dc_drift = sum_dy32.abs() > 128.max(qstep * 3)
                        || sum_dco32.abs() > 192.max(chroma_qstep * 3)
                        || sum_dcg32.abs() > 192.max(chroma_qstep * 3);
                    let run_inter32_resid = if hc_grain {
                        hc_dc_drift
                            || max_q > (lambda * 3.5).max(0.065 * q_px * q_px * 256.0)
                            || sse_nr > (lambda * 16.0).max(0.28 * q_px * q_px * 1024.0)
                    } else {
                        dc_drift32 || sse_nr > lambda * 4.0
                    };

                    if run_inter32_resid && sse_nr < 3.5 * q_px * q_px * 1024.0 + 40_000.0 {
                        let mut ry_tmp = [0i16; 1024];
                        let mut rco_tmp = [0i16; 1024];
                        let mut rcg_tmp = [0i16; 1024];
                        let (resid, sse_r, rbits) = encode_residual_rd(
                            &sy32,
                            &sco32,
                            &scg32,
                            &ty32,
                            &tco32,
                            &tcg32,
                            32,
                            false,
                            cfg_ref,
                            model,
                            qstep,
                            chroma_qstep,
                            lambda,
                            &mut ry_tmp,
                            &mut rco_tmp,
                            &mut rcg_tmp,
                        );
                        let cost_r = sse_r
                            + lambda * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 1) + rbits);
                        if cost_r < best_cost32 {
                            best_cost32 = cost_r;
                            best_resid32 = Some(resid);
                            oy32.copy_from_slice(&ry_tmp);
                            oco32.copy_from_slice(&rco_tmp);
                            ocg32.copy_from_slice(&rcg_tmp);
                        }
                    }

                    let hc_accept = hc_grain
                        && ((qstep >= 64 && best_cost32 < 1.25 * q_px * q_px * 1024.0)
                            || (best_cost32 < 1.35 * q_px * q_px * 1024.0
                                && max_q <= min_q * 3.4 + lambda * 64.0));
                    let nr_accept_gate = if hc_grain {
                        (lambda * 16.0).max(0.28 * q_px * q_px * 1024.0)
                    } else {
                        lambda * 12.0
                    };
                    let nr_dc_ok = if hc_grain { !hc_dc_drift } else { !dc_drift32 };

                    let accept_32 = if (best_resid32.is_none()
                        && nr_dc_ok
                        && sse_nr <= nr_accept_gate)
                        || best_cost32 <= lambda * 20.0
                        || hc_accept
                    {
                        true
                    } else if best_cost32 < 0.65 * q_px * q_px * 1024.0 {
                        let mut sy16 = [0i16; 256];
                        let mut sco16 = [0i16; 256];
                        let mut scg16 = [0i16; 256];
                        let mut py16 = [0i16; 256];
                        let mut pco16 = [0i16; 256];
                        let mut pcg16 = [0i16; 256];
                        let mut ry16 = [0i16; 256];
                        let mut rco16 = [0i16; 256];
                        let mut rcg16 = [0i16; 256];
                        let mut split_cost = lambda * model.symbol_bits(CTX_SB32_MODE, 3);
                        let prev0 = ref_views[0].unwrap();
                        'q16: for my in 0..2 {
                            for mx in 0..2 {
                                let qx0 = x0 + mx * 16;
                                let qy0 = y0 + my * 16;
                                read_block(src, qx0, qy0, 16, &mut sy16, &mut sco16, &mut scg16);
                                let (sc, ssse, _, s_rd_ok) =
                                    mean_color_rect_flat(src, qx0, qy0, 16, 16);
                                let mut qbest = if s_rd_ok {
                                    ssse + lambda
                                        * (model.symbol_bits(CTX_MB16_MODE, 3)
                                            + cost_solid_color(model, sc))
                                } else {
                                    1e30
                                };
                                if !high_churn_fast || bimodal_32 || qstep <= 180 {
                                    qbest = qbest.min(mb16_split8_ui_proxy(
                                        &sy16,
                                        &sco16,
                                        &scg16,
                                        lambda,
                                        model.symbol_bits(CTX_MB16_MODE, 4),
                                    ));
                                }
                                read_block(prev0, qx0, qy0, 16, &mut py16, &mut pco16, &mut pcg16);
                                let sse0 = block_sse_weighted(
                                    &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                );
                                qbest =
                                    qbest.min(sse0 + lambda * model.symbol_bits(CTX_MB16_MODE, 0));

                                mc_block_qpel(&rf.y, w, h, qx0, qy0, 16, vx, vy, 0, &mut py16);
                                mc_block_qpel(&rf.co, w, h, qx0, qy0, 16, vx, vy, 1, &mut pco16);
                                mc_block_qpel(&rf.cg, w, h, qx0, qy0, 16, vx, vy, 2, &mut pcg16);
                                let mv16_b = model.symbol_bits(CTX_MB16_MODE, 1)
                                    + cost_mv_spec(model, &mv, has_globals);
                                let qsse_nr = block_sse_weighted(
                                    &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                );
                                qbest = qbest.min(
                                    qsse_nr
                                        + lambda * (mv16_b + model.symbol_bits(CTX_HAS_RESID, 0)),
                                );
                                if qsse_nr > lambda * 2.5 {
                                    let (_, qsse_r, qrb) = encode_residual_rd(
                                        &sy16,
                                        &sco16,
                                        &scg16,
                                        &py16,
                                        &pco16,
                                        &pcg16,
                                        16,
                                        false,
                                        cfg_ref,
                                        model,
                                        qstep,
                                        chroma_qstep,
                                        lambda,
                                        &mut ry16,
                                        &mut rco16,
                                        &mut rcg16,
                                    );
                                    qbest = qbest.min(
                                        qsse_r
                                            + lambda
                                                * (mv16_b
                                                    + model.symbol_bits(CTX_HAS_RESID, 1)
                                                    + qrb),
                                    );
                                }
                                if qbest > lambda * 28.0 {
                                    py16.fill(sc.0);
                                    pco16.fill(sc.1);
                                    pcg16.fill(sc.2);
                                    let (_, isse, irb) = encode_residual_rd(
                                        &sy16,
                                        &sco16,
                                        &scg16,
                                        &py16,
                                        &pco16,
                                        &pcg16,
                                        16,
                                        true,
                                        cfg_ref,
                                        model,
                                        qstep,
                                        chroma_qstep,
                                        lambda,
                                        &mut ry16,
                                        &mut rco16,
                                        &mut rcg16,
                                    );
                                    qbest = qbest.min(
                                        isse + lambda
                                            * (model.symbol_bits(CTX_MB16_MODE, 2) + 2.5 + irb),
                                    );
                                }
                                split_cost += qbest;
                                if split_cost > best_cost32 * 1.02 {
                                    break 'q16;
                                }
                            }
                        }
                        best_cost32 <= split_cost * 1.02
                    } else {
                        false
                    };

                    if accept_32 {
                        (
                            Some(Inter32Out {
                                sbx,
                                sby,
                                dec: Sb32Decision::Inter {
                                    mv,
                                    resid: best_resid32,
                                },
                                px: Box::new((oy32, oco32, ocg32)),
                            }),
                            false,
                        )
                    } else {
                        let raw_poor_thresh =
                            (if high_churn_fast { 1.35 } else { 0.45 }) * q_px * q_px * 1024.0
                                + 3072.0;
                        let poor_cnt_thresh = if qstep <= 32 {
                            raw_poor_thresh.clamp(6144.0, 28_672.0)
                        } else {
                            raw_poor_thresh.max(28_672.0)
                        };
                        let is_poor = sse_nr > poor_cnt_thresh;
                        (None, is_poor)
                    }
                });

            for (item_opt, is_poor) in inter32_res {
                if is_poor {
                    inter32_poor_cnt += 1;
                }
                if let Some(item) = item_opt {
                    let (oy32, oco32, ocg32) = *item.px;
                    write_block(
                        &mut recon,
                        item.sbx * 32,
                        item.sby * 32,
                        32,
                        &oy32,
                        &oco32,
                        &ocg32,
                    );
                    for dy in 0..4 {
                        let by = item.sby * 4 + dy;
                        if by >= bh {
                            break;
                        }
                        for dx in 0..4 {
                            let bx = item.sbx * 4 + dx;
                            if bx >= bw {
                                break;
                            }
                            ready[by * bw + bx] = true;
                        }
                    }
                    sb_fast[item.sby * sb_cols + item.sbx] = Some(item.dec);
                }
            }
        }

        // Write pre-screened sb_fast blocks (SkipZero, SkipGolden, InterGlobalSkip, Solid) into recon!
        {
            let mut ty32 = [0i16; 1024];
            let mut tco32 = [0i16; 1024];
            let mut tcg32 = [0i16; 1024];
            for sby in 0..sb_rows {
                for sbx in 0..sb_cols {
                    if let Some(sb) = &sb_fast[sby * sb_cols + sbx] {
                        let x0 = sbx * 32;
                        let y0 = sby * 32;
                        match sb {
                            Sb32Decision::SkipZero => {
                                copy_rect(&mut recon, ref_views[0].unwrap(), x0, y0, 32, 32)
                            }
                            Sb32Decision::SkipGolden => copy_rect(
                                &mut recon,
                                ref_views[GOLDEN_REF].unwrap(),
                                x0,
                                y0,
                                32,
                                32,
                            ),
                            Sb32Decision::InterGlobalSkip(gi) => {
                                let (ridx, gx_q, gy_q) = global_mvs[*gi as usize];
                                let p = ref_views[ridx as usize].unwrap();
                                mc_block_qpel(&p.y, w, h, x0, y0, 32, gx_q, gy_q, 0, &mut ty32);
                                mc_block_qpel(&p.co, w, h, x0, y0, 32, gx_q, gy_q, 1, &mut tco32);
                                mc_block_qpel(&p.cg, w, h, x0, y0, 32, gx_q, gy_q, 2, &mut tcg32);
                                write_block(&mut recon, x0, y0, 32, &ty32, &tco32, &tcg32);
                            }
                            Sb32Decision::Inter { .. } | Sb32Decision::Intra { .. } => continue,
                            Sb32Decision::Solid(col) => {
                                fill_rect_solid(&mut recon, x0, y0, 32, 32, *col)
                            }
                            Sb32Decision::Split16(_) => unreachable!(),
                        }
                        for dy in 0..4 {
                            let by = sby * 4 + dy;
                            if by >= bh {
                                break;
                            }
                            for dx in 0..4 {
                                let bx = sbx * 4 + dx;
                                if bx >= bw {
                                    break;
                                }
                                ready[by * bw + bx] = true;
                            }
                        }
                    }
                }
            }
        }

        // 3. Pass 1 Coarse Layer: on key frames AND dense uncovered inter frames
        //    (e.g., newly scrolled photo strips / scene cuts; avoids paying coarse tiles for
        //    scattered UI scroll borders where Pass-2 CheckerBorders is sharper at 0 overhead!).
        let base_poor_thresh = (total_sbs / 36).clamp(16, 320);
        let poor_thresh = if high_churn_fast {
            (total_sbs / 5).max(base_poor_thresh)
        } else {
            base_poor_thresh
        };
        let has_coarse = is_key || inter32_poor_cnt >= poor_thresh;
        let c_cols = bw.div_ceil(8);
        let c_rows = bh.div_ceil(8);
        let mut coarse_tiles = Vec::new();
        let coarse = if has_coarse {
            // Only encode 64x64 coarse tiles overlapping (or bordering) undecided superblocks!
            let mut tile_cand = vec![is_key; c_cols * c_rows];
            if !is_key {
                for sby in 0..sb_rows {
                    for sbx in 0..sb_cols {
                        if sb_fast[sby * sb_cols + sbx].is_none() {
                            let tx0 = (sbx / 2).saturating_sub(1);
                            let tx1 = (sbx / 2 + 1).min(c_cols - 1);
                            let ty0 = (sby / 2).saturating_sub(1);
                            let ty1 = (sby / 2 + 1).min(c_rows - 1);
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    tile_cand[ty * c_cols + tx] = true;
                                }
                            }
                        }
                    }
                }
            }
            let raw_coarse = CoarseLayer::from_frame(src);
            let q_coarse = qstep.max(4);
            let q_coarse_c = chroma_qstep.max(4);
            let (wco, wcg) = ycocg_rd_weight_chroma();
            let tile_coords: Vec<(usize, usize, bool)> = (0..c_rows)
                .flat_map(|ty| {
                    let cand_ref = &tile_cand;
                    (0..c_cols).map(move |tx| (tx, ty, cand_ref[ty * c_cols + tx]))
                })
                .collect();
            coarse_tiles =
                par_map_deterministic(&tile_coords, cfg_threads, 16, |&(tx, ty, needed)| {
                    if !needed {
                        return CoarseTile {
                            active: false,
                            y: CoeffBlock::empty(8),
                            co: CoeffBlock::empty(8),
                            cg: CoeffBlock::empty(8),
                        };
                    }
                    let mut by_c = [0i16; 64];
                    let mut bco_c = [0i16; 64];
                    let mut bcg_c = [0i16; 64];
                    for r in 0..8 {
                        let cy = (ty * 8 + r).min(raw_coarse.ch - 1);
                        for c in 0..8 {
                            let cx = (tx * 8 + c).min(raw_coarse.cw - 1);
                            let i = cy * raw_coarse.cw + cx;
                            by_c[r * 8 + c] = raw_coarse.y[i] - 128;
                            bco_c[r * 8 + c] = raw_coarse.co[i];
                            bcg_c[r * 8 + c] = raw_coarse.cg[i];
                        }
                    }
                    let mut q = [0i16; 64];
                    let mut dq = [0i32; 64];
                    let mut rec = [0i16; 64];
                    let ly = quantize_rdoq_model(
                        &by_c,
                        8,
                        TxType::DctDct,
                        q_coarse,
                        false,
                        lambda,
                        model,
                        &mut q,
                        &mut dq,
                        &mut rec,
                    );
                    let cy_blk = CoeffBlock::from_2d(8, &q, ly);
                    let lf_coarse_c = compact_sync_key
                        || (cfg_ref.enable_adaptive_chroma
                            && (cfg_ref.clamp_chroma_lf || qstep >= 330)
                            && qstep >= 320);
                    let lco = quantize_rdoq_model_lf(
                        &bco_c,
                        8,
                        TxType::DctDct,
                        q_coarse_c,
                        true,
                        lf_coarse_c,
                        lambda / wco,
                        model,
                        &mut q,
                        &mut dq,
                        &mut rec,
                    );
                    let cco_blk = CoeffBlock::from_2d(8, &q, lco);
                    let lcg = quantize_rdoq_model_lf(
                        &bcg_c,
                        8,
                        TxType::DctDct,
                        q_coarse_c,
                        true,
                        lf_coarse_c,
                        lambda / wcg,
                        model,
                        &mut q,
                        &mut dq,
                        &mut rec,
                    );
                    let ccg_blk = CoeffBlock::from_2d(8, &q, lcg);
                    CoarseTile {
                        active: true,
                        y: cy_blk,
                        co: cco_blk,
                        cg: ccg_blk,
                    }
                });

            let tmp_plan_coarse = FramePlan {
                width: w,
                height: h,
                has_coarse: true,
                filter_mode: FilterMode::None,
                qstep,
                chroma_qstep,
                global_mvs: Vec::new(),
                ibc_palette: Vec::new(),
                coarse_tiles,
                sb64s: Vec::new(),
            };
            let c = reconstruct_coarse(&tmp_plan_coarse);
            coarse_tiles = tmp_plan_coarse.coarse_tiles;
            c
        } else {
            CoarseLayer::new(w, h)
        };

        // 4. Plan cycle-free parallel IBC on key frames
        let ibc_plan = if cfg_ref.enable_ibc && is_key && !high_q_key {
            let near_sse = (18.0 * q_px * q_px).min(4096.0);
            plan_parallel_ibc(src, &need_ibc_search, near_sse)
        } else {
            crate::screen::IbcPlan {
                copy_mv: vec![None; nblocks],
                pinned_anchor: vec![false; nblocks],
            }
        };

        let mut ibc_freq: HashMap<(i16, i16), u32> = HashMap::new();
        for mv in ibc_plan.copy_mv.iter().flatten() {
            *ibc_freq.entry(*mv).or_insert(0) += 1;
        }
        let mut ibc_ranked: Vec<((i16, i16), u32)> =
            ibc_freq.into_iter().filter(|&(_, c)| c >= 2).collect();
        ibc_ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ibc_ranked.truncate(MAX_IBC_PALETTE);
        let mut ibc_palette: Vec<(i16, i16)> = ibc_ranked.into_iter().map(|(mv, _)| mv).collect();

        // 4A. Parallel 32x32 Coarse Intra (`Sb32Decision::Intra`) when `has_coarse == true`!
        // Collapses smooth 5K photo/gradient/UI superblocks into 32x32 DCTs (4x fewer headers,
        // cleaner smooth transitions for SSIMULACRA2, zero dependency on neighbors!).
        if has_coarse && !lossless {
            struct Intra32Out {
                sbx: usize,
                sby: usize,
                dec: Sb32Decision,
                px: Box<([i16; 1024], [i16; 1024], [i16; 1024])>,
            }
            let ibc_plan_ref = &ibc_plan;
            let coarse_ref = &coarse;
            let intra32_cands: Vec<(usize, usize)> = sb_coords
                .iter()
                .copied()
                .filter(|&(sbx, sby)| {
                    if sb_fast[sby * sb_cols + sbx].is_some()
                        || sbx * 32 + 32 > w
                        || sby * 32 + 32 > h
                    {
                        return false;
                    }
                    // Keep SBs with IBC candidates in Split16/Split8 so glyphs use IBC!
                    for dy in 0..4 {
                        let by = sby * 4 + dy;
                        for dx in 0..4 {
                            let bx = sbx * 4 + dx;
                            if ibc_plan_ref.copy_mv[by * bw + bx].is_some() {
                                return false;
                            }
                        }
                    }
                    // On inter frames, skip if any 16x16 quadrant is an exact SkipZero/SkipGolden!
                    if !is_key {
                        let psrc0 = ref_srcs_opt[0].unwrap();
                        for my in 0..2 {
                            for mx in 0..2 {
                                let qx0 = sbx * 32 + mx * 16;
                                let qy0 = sby * 32 + my * 16;
                                if rect_exact_match(src, psrc0, qx0, qy0, 16, 16, 0, 0) {
                                    return false;
                                }
                                if cfg_ref.enable_golden
                                    && ref_srcs_opt[GOLDEN_REF].is_some_and(|gsrc| {
                                        rect_exact_match(src, gsrc, qx0, qy0, 16, 16, 0, 0)
                                    })
                                {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                })
                .collect();
            let intra32_chunk = if intra32_cands.len() >= 128 { 4 } else { 2 };
            let intra32_res =
                par_map_deterministic(&intra32_cands, cfg_threads, intra32_chunk, |&(sbx, sby)| {
                    let x0 = sbx * 32;
                    let y0 = sby * 32;
                    let mut sy32 = [0i16; 1024];
                    let mut sco32 = [0i16; 1024];
                    let mut scg32 = [0i16; 1024];
                    let mut py32 = [0i16; 1024];
                    let mut pco32 = [0i16; 1024];
                    let mut pcg32 = [0i16; 1024];
                    let mut ry32 = [0i16; 1024];
                    let mut rco32 = [0i16; 1024];
                    let mut rcg32 = [0i16; 1024];
                    read_block(src, x0, y0, 32, &mut sy32, &mut sco32, &mut scg32);

                    let (mode, resid, oy32, oco32, ocg32, cost32) = if compact_sync_key {
                        let mode = IntraPred::CoarseSmooth;
                        predict_coarse_block(coarse_ref, 0, x0, y0, 32, mode, &mut py32);
                        predict_coarse_block(coarse_ref, 1, x0, y0, 32, mode, &mut pco32);
                        predict_coarse_block(coarse_ref, 2, x0, y0, 32, mode, &mut pcg32);
                        let sse_y_nr = plane_sse(&sy32, &py32, 1024);
                        let bimodal_32 = is_bimodal_ui_32(&sy32);
                        let mut qbuf = [0i16; 1024];
                        let mut dqbuf = [0i32; 1024];
                        let mut rbuf = [0i16; 1024];
                        let nz_y = if sse_y_nr
                            > (if bimodal_32 { 0.85 } else { 2.2 }) * q_px * q_px * 1024.0
                        {
                            quantize_rdoq_model_lf(
                                &std::array::from_fn::<i16, 1024, _>(|i| sy32[i] - py32[i]),
                                32,
                                TxType::DctDct,
                                qstep,
                                false,
                                true,
                                lambda,
                                model,
                                &mut qbuf,
                                &mut dqbuf,
                                &mut rbuf,
                            )
                        } else {
                            false
                        };
                        if nz_y {
                            for i in 0..1024 {
                                ry32[i] = (py32[i] + rbuf[i]).clamp(0, 255);
                            }
                        } else {
                            ry32.copy_from_slice(&py32);
                        }
                        rco32.copy_from_slice(&pco32);
                        rcg32.copy_from_slice(&pcg32);
                        let resid = ResidPayload {
                            tx_y: TxType::DctDct,
                            split_4x4: false,
                            chroma_mode: ChromaMode::Zero,
                            y_blocks: vec![CoeffBlock::from_2d(32, &qbuf, nz_y)],
                            co_block: CoeffBlock::empty(32),
                            cg_block: CoeffBlock::empty(32),
                        };
                        (mode, resid, ry32, rco32, rcg32, 0.0)
                    } else {
                        let mut best_m = IntraPred::CoarseSmooth;
                        let mut best_sad = u64::MAX;
                        for &mode in &IntraPred::COARSE_MODES {
                            predict_coarse_block(coarse_ref, 0, x0, y0, 32, mode, &mut py32);
                            let sad: u64 = (0..1024)
                                .map(|i| (sy32[i] - py32[i]).unsigned_abs() as u64)
                                .sum();
                            if sad < best_sad {
                                best_sad = sad;
                                best_m = mode;
                            }
                        }
                        let cands = if best_m == IntraPred::CoarseFlat
                            || best_m == IntraPred::CoarseSmooth
                        {
                            [IntraPred::CoarseFlat, IntraPred::CoarseSmooth]
                        } else {
                            [IntraPred::CoarseSmooth, best_m]
                        };

                        let mut best32: Option<Intra32Cand> = None;
                        for &mode in &cands {
                            predict_coarse_block(coarse_ref, 0, x0, y0, 32, mode, &mut py32);
                            predict_coarse_block(coarse_ref, 1, x0, y0, 32, mode, &mut pco32);
                            predict_coarse_block(coarse_ref, 2, x0, y0, 32, mode, &mut pcg32);
                            let (resid, sse, rbits) = encode_residual_rd(
                                &sy32,
                                &sco32,
                                &scg32,
                                &py32,
                                &pco32,
                                &pcg32,
                                32,
                                true,
                                cfg_ref,
                                model,
                                qstep,
                                chroma_qstep,
                                lambda,
                                &mut ry32,
                                &mut rco32,
                                &mut rcg32,
                            );
                            let bits = model.symbol_bits(CTX_SB32_MODE, 6)
                                + model.symbol_bits(CTX_INTRA_EVEN, mode as u8)
                                + rbits;
                            let cost = sse + lambda * bits;
                            if best32.as_ref().is_none_or(|b| cost < b.5) {
                                best32 = Some((mode, resid, ry32, rco32, rcg32, cost));
                            }
                        }
                        best32.unwrap()
                    };

                    // Accept 32x32 Intra if high-Q/compact sync key, super clean, or beats 4x16x16 split (Skip/Solid/CoarseSmooth16)!
                    let accept_32 = if high_q_key || cost32 <= lambda * 20.0 {
                        true
                    } else if cost32 < 0.65 * q_px * q_px * 1024.0 {
                        let mut split_cost = lambda * model.symbol_bits(CTX_SB32_MODE, 3);
                        let mut sy16 = [0i16; 256];
                        let mut sco16 = [0i16; 256];
                        let mut scg16 = [0i16; 256];
                        let mut py16 = [0i16; 256];
                        let mut pco16 = [0i16; 256];
                        let mut pcg16 = [0i16; 256];
                        let mut ry16 = [0i16; 256];
                        let mut rco16 = [0i16; 256];
                        let mut rcg16 = [0i16; 256];
                        let bimodal_32 = is_bimodal_ui_32(&sy32);
                        'q16i: for my in 0..2 {
                            for mx in 0..2 {
                                let qx0 = x0 + mx * 16;
                                let qy0 = y0 + my * 16;
                                read_block(src, qx0, qy0, 16, &mut sy16, &mut sco16, &mut scg16);
                                let (sc, ssse, _, s_rd_ok) =
                                    mean_color_rect_flat(src, qx0, qy0, 16, 16);
                                let mut qbest = if s_rd_ok {
                                    ssse + lambda
                                        * (model.symbol_bits(CTX_MB16_MODE, 3)
                                            + cost_solid_color(model, sc))
                                } else {
                                    1e30
                                };
                                if !high_q_key && (bimodal_32 || qstep <= 180) {
                                    qbest = qbest.min(mb16_split8_ui_proxy(
                                        &sy16,
                                        &sco16,
                                        &scg16,
                                        lambda,
                                        model.symbol_bits(CTX_MB16_MODE, 4),
                                    ));
                                }
                                if !is_key {
                                    let prev0 = ref_views[0].unwrap();
                                    read_block(
                                        prev0, qx0, qy0, 16, &mut py16, &mut pco16, &mut pcg16,
                                    );
                                    let sse0 = block_sse_weighted(
                                        &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                    );
                                    qbest = qbest
                                        .min(sse0 + lambda * model.symbol_bits(CTX_MB16_MODE, 0));
                                }
                                predict_coarse_block(
                                    coarse_ref,
                                    0,
                                    qx0,
                                    qy0,
                                    16,
                                    IntraPred::CoarseSmooth,
                                    &mut py16,
                                );
                                predict_coarse_block(
                                    coarse_ref,
                                    1,
                                    qx0,
                                    qy0,
                                    16,
                                    IntraPred::CoarseSmooth,
                                    &mut pco16,
                                );
                                predict_coarse_block(
                                    coarse_ref,
                                    2,
                                    qx0,
                                    qy0,
                                    16,
                                    IntraPred::CoarseSmooth,
                                    &mut pcg16,
                                );
                                let (_, isse, irb) = encode_residual_rd(
                                    &sy16,
                                    &sco16,
                                    &scg16,
                                    &py16,
                                    &pco16,
                                    &pcg16,
                                    16,
                                    true,
                                    cfg_ref,
                                    model,
                                    qstep,
                                    chroma_qstep,
                                    lambda,
                                    &mut ry16,
                                    &mut rco16,
                                    &mut rcg16,
                                );
                                qbest = qbest.min(
                                    isse + lambda
                                        * (model.symbol_bits(CTX_MB16_MODE, 2) + 2.0 + irb),
                                );
                                split_cost += qbest;
                                if split_cost > cost32 * 1.02 {
                                    break 'q16i;
                                }
                            }
                        }
                        cost32 <= split_cost * 1.02
                    } else {
                        false
                    };

                    if accept_32 {
                        Some(Intra32Out {
                            sbx,
                            sby,
                            dec: Sb32Decision::Intra { mode, resid },
                            px: Box::new((oy32, oco32, ocg32)),
                        })
                    } else {
                        None
                    }
                });

            for item in intra32_res.into_iter().flatten() {
                let (oy32, oco32, ocg32) = *item.px;
                write_block(
                    &mut recon,
                    item.sbx * 32,
                    item.sby * 32,
                    32,
                    &oy32,
                    &oco32,
                    &ocg32,
                );
                for dy in 0..4 {
                    let by = item.sby * 4 + dy;
                    if by >= bh {
                        break;
                    }
                    for dx in 0..4 {
                        let bx = item.sbx * 4 + dx;
                        if bx >= bw {
                            break;
                        }
                        ready[by * bw + bx] = true;
                    }
                }
                sb_fast[item.sby * sb_cols + item.sbx] = Some(item.dec);
            }
        }

        let mb_cols = bw.div_ceil(2);
        let mb_rows = bh.div_ceil(2);
        let mut mb_dec: Vec<Option<Mb16Decision>> = vec![None; mb_cols * mb_rows];
        let mut b8_dec: Vec<Option<B8Decision>> = vec![None; nblocks];
        let mut pending_mb16_intra: Vec<(usize, usize)> = Vec::new();
        let mut pending_even_intra: Vec<(usize, usize)> = Vec::new();
        type OddCand = (B8Decision, [i16; 64], [i16; 64], [i16; 64], f64);
        let mut pending_odd: Vec<(usize, usize, Option<OddCand>)> = Vec::new();
        let mut pending_ibc: Vec<(usize, usize, (i16, i16))> = Vec::new();

        // 4B. Parallel Pass 2B: independent superblocks (Phase A Mb16 + Phase B B8) with deterministic merge!
        {
            enum Mb16Write {
                CopyRef(usize),
                Solid((i16, i16, i16)),
                Pixels(Box<([i16; 256], [i16; 256], [i16; 256])>),
            }
            struct Mb16Out {
                mi: usize,
                bx0: usize,
                by0: usize,
                dec: Mb16Decision,
                write: Mb16Write,
            }
            enum B8Write {
                CopyRef(usize),
                Pixels(Box<([i16; 64], [i16; 64], [i16; 64])>),
            }
            struct B8Out {
                bi: usize,
                bx: usize,
                by: usize,
                dec: B8Decision,
                write: B8Write,
            }
            struct SbPass2BOut {
                mb_outs: Vec<Mb16Out>,
                b8_outs: Vec<B8Out>,
                exact_ref_hits: [usize; NUM_REFS],
                pending_mb16_intra: Vec<(usize, usize)>,
                pending_even_intra: Vec<(usize, usize)>,
                pending_odd: Vec<(usize, usize, Option<OddCand>)>,
                pending_ibc: Vec<(usize, usize, (i16, i16))>,
            }

            let undecided_sbs: Vec<(usize, usize)> = sb_coords
                .iter()
                .copied()
                .filter(|&(sbx, sby)| sb_fast[sby * sb_cols + sbx].is_none())
                .collect();
            let sb_chunk = if undecided_sbs.len() >= 128 { 4 } else { 2 };
            let ibc_plan_ref = &ibc_plan;
            let ibc_pal_ref = &ibc_palette;
            let coarse_ref = &coarse;

            let sb_outputs =
                par_map_deterministic(&undecided_sbs, cfg_threads, sb_chunk, |&(sbx, sby)| {
                    let mut out = SbPass2BOut {
                        mb_outs: Vec::new(),
                        b8_outs: Vec::new(),
                        exact_ref_hits: [0; NUM_REFS],
                        pending_mb16_intra: Vec::new(),
                        pending_even_intra: Vec::new(),
                        pending_odd: Vec::new(),
                        pending_ibc: Vec::new(),
                    };
                    let mut sy16 = [0i16; 256];
                    let mut sco16 = [0i16; 256];
                    let mut scg16 = [0i16; 256];
                    let mut py16 = [0i16; 256];
                    let mut pco16 = [0i16; 256];
                    let mut pcg16 = [0i16; 256];
                    let mut ry16 = [0i16; 256];
                    let mut rco16 = [0i16; 256];
                    let mut rcg16 = [0i16; 256];
                    let mut ry8_tmp = [0i16; 64];
                    let mut rco8_tmp = [0i16; 64];
                    let mut rcg8_tmp = [0i16; 64];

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
                            let mi = (by0 / 2) * mb_cols + (bx0 / 2);
                            let x0 = bx0 * 8;
                            let y0 = by0 * 8;
                            let full_16 = bx0 + 2 <= bw && by0 + 2 <= bh;

                            // --- Phase A: 16x16 Macroblock Pass-2 (plus Coarse Intra16 on key frames) ---
                            let mut mb_decided = false;
                            let mut any_ibc_cand = false;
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
                                    if ibc_plan_ref.copy_mv[by * bw + bx].is_some() {
                                        any_ibc_cand = true;
                                    }
                                }
                            }

                            if !is_key {
                                let psrc0 = ref_srcs_opt[0].unwrap();
                                if rect_exact_match(src, psrc0, x0, y0, 16, 16, 0, 0) {
                                    out.mb_outs.push(Mb16Out {
                                        mi,
                                        bx0,
                                        by0,
                                        dec: Mb16Decision::SkipZero,
                                        write: Mb16Write::CopyRef(0),
                                    });
                                    mb_decided = true;
                                } else if cfg_ref.enable_golden
                                    && ref_srcs_opt[GOLDEN_REF].is_some_and(|gsrc| {
                                        rect_exact_match(src, gsrc, x0, y0, 16, 16, 0, 0)
                                    })
                                {
                                    out.mb_outs.push(Mb16Out {
                                        mi,
                                        bx0,
                                        by0,
                                        dec: Mb16Decision::SkipGolden,
                                        write: Mb16Write::CopyRef(GOLDEN_REF),
                                    });
                                    mb_decided = true;
                                } else if full_16
                                    && let Some((gi, &(ridx, gx_q, gy_q))) = global_mvs
                                        .iter()
                                        .enumerate()
                                        .find(|&(_, &(ridx, gx_q, gy_q))| {
                                            (gx_q & 3) == 0
                                                && (gy_q & 3) == 0
                                                && ref_srcs_opt[ridx as usize].is_some_and(|rsrc| {
                                                    rect_exact_match(
                                                        src,
                                                        rsrc,
                                                        x0,
                                                        y0,
                                                        16,
                                                        16,
                                                        gx_q >> 2,
                                                        gy_q >> 2,
                                                    )
                                                })
                                        })
                                {
                                    let mv = MvSpec {
                                        base_idx: gi as u8,
                                        dx_q: 0,
                                        dy_q: 0,
                                    };
                                    let rf = ref_views[ridx as usize].unwrap();
                                    mc_block_qpel(
                                        &rf.y, w, h, x0, y0, 16, gx_q, gy_q, 0, &mut py16,
                                    );
                                    mc_block_qpel(
                                        &rf.co, w, h, x0, y0, 16, gx_q, gy_q, 1, &mut pco16,
                                    );
                                    mc_block_qpel(
                                        &rf.cg, w, h, x0, y0, 16, gx_q, gy_q, 2, &mut pcg16,
                                    );
                                    out.mb_outs.push(Mb16Out {
                                        mi,
                                        bx0,
                                        by0,
                                        dec: Mb16Decision::Inter { mv, resid: None },
                                        write: Mb16Write::Pixels(Box::new((py16, pco16, pcg16))),
                                    });
                                    out.exact_ref_hits[ridx as usize] += 1;
                                    mb_decided = true;
                                }
                            }

                            if !mb_decided {
                                let (solid_col, solid_sse, solid_fast_ok, solid_rd_ok) =
                                    mean_color_rect_flat(src, x0, y0, 16, 16);
                                let solid_accept = if lossless {
                                    solid_sse == 0.0
                                } else {
                                    solid_sse <= (lambda * 2.5).min(16.0)
                                };
                                if solid_fast_ok && solid_accept && !any_ibc_cand {
                                    out.mb_outs.push(Mb16Out {
                                        mi,
                                        bx0,
                                        by0,
                                        dec: Mb16Decision::Solid(solid_col),
                                        write: Mb16Write::Solid(solid_col),
                                    });
                                    mb_decided = true;
                                } else if full_16 && !any_ibc_cand && !lossless {
                                    read_block(src, x0, y0, 16, &mut sy16, &mut sco16, &mut scg16);

                                    let mut best16: Option<Mb16Cand> = if solid_rd_ok {
                                        let bits = model.symbol_bits(CTX_MB16_MODE, 3)
                                            + cost_solid_color(model, solid_col);
                                        let cost = solid_sse + lambda * bits;
                                        let mut ry = [0i16; 256];
                                        let mut rco = [0i16; 256];
                                        let mut rcg = [0i16; 256];
                                        ry.fill(solid_col.0);
                                        rco.fill(solid_col.1);
                                        rcg.fill(solid_col.2);
                                        Some((Mb16Decision::Solid(solid_col), ry, rco, rcg, cost))
                                    } else {
                                        None
                                    };

                                    if !is_key {
                                        let prev0 = ref_views[0].unwrap();
                                        read_block(
                                            prev0, x0, y0, 16, &mut py16, &mut pco16, &mut pcg16,
                                        );
                                        let sse0 = block_sse_weighted(
                                            &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                        );
                                        let cost0 =
                                            sse0 + lambda * model.symbol_bits(CTX_MB16_MODE, 0);
                                        if best16.as_ref().is_none_or(|b| cost0 < b.4) {
                                            best16 = Some((
                                                Mb16Decision::SkipZero,
                                                py16,
                                                pco16,
                                                pcg16,
                                                cost0,
                                            ));
                                        }
                                        if cfg_ref.enable_golden
                                            && let Some(g) = ref_views[GOLDEN_REF]
                                        {
                                            read_block(
                                                g, x0, y0, 16, &mut py16, &mut pco16, &mut pcg16,
                                            );
                                            let sseg = block_sse_weighted(
                                                &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                            );
                                            let costg =
                                                sseg + lambda * model.symbol_bits(CTX_MB16_MODE, 5);
                                            if best16.as_ref().is_none_or(|b| costg < b.4) {
                                                best16 = Some((
                                                    Mb16Decision::SkipGolden,
                                                    py16,
                                                    pco16,
                                                    pcg16,
                                                    costg,
                                                ));
                                            }
                                        }
                                        let (mv, (ridx, vx, vy)) = search_motion(
                                            &sy16,
                                            &ref_views,
                                            x0,
                                            y0,
                                            16,
                                            &global_mvs,
                                            cfg_ref.enable_qpel,
                                            model,
                                            lambda,
                                        );
                                        let rf = ref_views[ridx as usize].unwrap();
                                        mc_block_qpel(
                                            &rf.y, w, h, x0, y0, 16, vx, vy, 0, &mut py16,
                                        );
                                        mc_block_qpel(
                                            &rf.co, w, h, x0, y0, 16, vx, vy, 1, &mut pco16,
                                        );
                                        mc_block_qpel(
                                            &rf.cg, w, h, x0, y0, 16, vx, vy, 2, &mut pcg16,
                                        );
                                        let mv_bits = model.symbol_bits(CTX_MB16_MODE, 1)
                                            + cost_mv_spec(model, &mv, has_globals);
                                        let sse_nr = block_sse_weighted(
                                            &sy16, &sco16, &scg16, &py16, &pco16, &pcg16, 256,
                                        );
                                        let cost_nr = sse_nr
                                            + lambda
                                                * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 0));
                                        if best16.as_ref().is_none_or(|b| cost_nr < b.4) {
                                            best16 = Some((
                                                Mb16Decision::Inter {
                                                    mv: mv.clone(),
                                                    resid: None,
                                                },
                                                py16,
                                                pco16,
                                                pcg16,
                                                cost_nr,
                                            ));
                                        }
                                        if sse_nr > lambda * 2.5 {
                                            let (resid, sse, rbits) = encode_residual_rd(
                                                &sy16,
                                                &sco16,
                                                &scg16,
                                                &py16,
                                                &pco16,
                                                &pcg16,
                                                16,
                                                false,
                                                cfg_ref,
                                                model,
                                                qstep,
                                                chroma_qstep,
                                                lambda,
                                                &mut ry16,
                                                &mut rco16,
                                                &mut rcg16,
                                            );
                                            let cost_r = sse
                                                + lambda
                                                    * (mv_bits
                                                        + model.symbol_bits(CTX_HAS_RESID, 1)
                                                        + rbits);
                                            if best16.as_ref().is_none_or(|b| cost_r < b.4) {
                                                best16 = Some((
                                                    Mb16Decision::Inter {
                                                        mv,
                                                        resid: Some(resid),
                                                    },
                                                    ry16,
                                                    rco16,
                                                    rcg16,
                                                    cost_r,
                                                ));
                                            }
                                        }
                                    }

                                    if has_coarse {
                                        let mut best_m = IntraPred::CoarseSmooth;
                                        let mut best_sad = u64::MAX;
                                        for &mode in &IntraPred::COARSE_MODES {
                                            predict_coarse_block(
                                                coarse_ref, 0, x0, y0, 16, mode, &mut py16,
                                            );
                                            let sad: u64 = (0..256)
                                                .map(|i| (sy16[i] - py16[i]).unsigned_abs() as u64)
                                                .sum();
                                            if sad < best_sad {
                                                best_sad = sad;
                                                best_m = mode;
                                            }
                                        }
                                        let cands = if best_m == IntraPred::CoarseFlat
                                            || best_m == IntraPred::CoarseSmooth
                                        {
                                            [IntraPred::CoarseFlat, IntraPred::CoarseSmooth]
                                        } else {
                                            [IntraPred::CoarseSmooth, best_m]
                                        };
                                        for &mode in &cands {
                                            predict_coarse_block(
                                                coarse_ref, 0, x0, y0, 16, mode, &mut py16,
                                            );
                                            predict_coarse_block(
                                                coarse_ref, 1, x0, y0, 16, mode, &mut pco16,
                                            );
                                            predict_coarse_block(
                                                coarse_ref, 2, x0, y0, 16, mode, &mut pcg16,
                                            );
                                            let (resid, sse, rbits) = encode_residual_rd(
                                                &sy16,
                                                &sco16,
                                                &scg16,
                                                &py16,
                                                &pco16,
                                                &pcg16,
                                                16,
                                                true,
                                                cfg_ref,
                                                model,
                                                qstep,
                                                chroma_qstep,
                                                lambda,
                                                &mut ry16,
                                                &mut rco16,
                                                &mut rcg16,
                                            );
                                            let bits = model.symbol_bits(CTX_MB16_MODE, 2)
                                                + model.symbol_bits(CTX_INTRA_EVEN, mode as u8)
                                                + rbits;
                                            let cost = sse + lambda * bits;
                                            if best16.as_ref().is_none_or(|b| cost < b.4) {
                                                best16 = Some((
                                                    Mb16Decision::Intra { mode, resid },
                                                    ry16,
                                                    rco16,
                                                    rcg16,
                                                    cost,
                                                ));
                                            }
                                        }
                                    }

                                    if let Some((dec16, ry, rco, rcg, cost16)) = best16 {
                                        let is_trivial = match &dec16 {
                                            Mb16Decision::SkipZero
                                            | Mb16Decision::SkipGolden
                                            | Mb16Decision::Inter { resid: None, .. } => true,
                                            Mb16Decision::Solid(_) => solid_sse == 0.0,
                                            _ => false,
                                        };
                                        let inter_beats_intra_proxy = if has_coarse
                                            || is_trivial
                                            || cost16 <= lambda * 14.0
                                        {
                                            true
                                        } else {
                                            py16.fill(solid_col.0);
                                            pco16.fill(solid_col.1);
                                            pcg16.fill(solid_col.2);
                                            let (_, isse, irb) = encode_residual_rd(
                                                &sy16,
                                                &sco16,
                                                &scg16,
                                                &py16,
                                                &pco16,
                                                &pcg16,
                                                16,
                                                true,
                                                cfg_ref,
                                                model,
                                                qstep,
                                                chroma_qstep,
                                                lambda,
                                                &mut ry16,
                                                &mut rco16,
                                                &mut rcg16,
                                            );
                                            let intra_proxy = isse
                                                + lambda
                                                    * (model.symbol_bits(CTX_MB16_MODE, 2)
                                                        + 2.5
                                                        + irb);
                                            cost16 <= intra_proxy * 1.03
                                        };

                                        let accept_16 = if !inter_beats_intra_proxy {
                                            false
                                        } else if is_trivial || cost16 <= lambda * 14.0 {
                                            true
                                        } else {
                                            let mut split_cost =
                                                lambda * model.symbol_bits(CTX_MB16_MODE, 4);
                                            let mut sy8 = [0i16; 64];
                                            let mut sco8 = [0i16; 64];
                                            let mut scg8 = [0i16; 64];
                                            let mut py8 = [0i16; 64];
                                            let mut pco8 = [0i16; 64];
                                            let mut pcg8 = [0i16; 64];
                                            let mut ry8 = [0i16; 64];
                                            let mut rco8 = [0i16; 64];
                                            let mut rcg8 = [0i16; 64];
                                            'quads: for qy in 0..2 {
                                                for qx in 0..2 {
                                                    let qx0 = x0 + qx * 8;
                                                    let qy0 = y0 + qy * 8;
                                                    read_block(
                                                        src, qx0, qy0, 8, &mut sy8, &mut sco8,
                                                        &mut scg8,
                                                    );
                                                    let mut qbest = f64::INFINITY;
                                                    if !is_key {
                                                        let prev0 = ref_views[0].unwrap();
                                                        read_block(
                                                            prev0, qx0, qy0, 8, &mut py8,
                                                            &mut pco8, &mut pcg8,
                                                        );
                                                        let sse0 = block_sse_weighted(
                                                            &sy8, &sco8, &scg8, &py8, &pco8, &pcg8,
                                                            64,
                                                        );
                                                        qbest = qbest.min(
                                                            sse0 + lambda
                                                                * model.symbol_bits(CTX_B8_MODE, 0),
                                                        );
                                                        if let Mb16Decision::Inter { mv, .. } =
                                                            &dec16
                                                        {
                                                            let (ridx, vx, vy) =
                                                                mv.resolve(&global_mvs).unwrap();
                                                            let rf =
                                                                ref_views[ridx as usize].unwrap();
                                                            mc_block_qpel(
                                                                &rf.y, w, h, qx0, qy0, 8, vx, vy,
                                                                0, &mut py8,
                                                            );
                                                            mc_block_qpel(
                                                                &rf.co, w, h, qx0, qy0, 8, vx, vy,
                                                                1, &mut pco8,
                                                            );
                                                            mc_block_qpel(
                                                                &rf.cg, w, h, qx0, qy0, 8, vx, vy,
                                                                2, &mut pcg8,
                                                            );
                                                            let (_, sse, rb) = encode_residual_rd(
                                                                &sy8,
                                                                &sco8,
                                                                &scg8,
                                                                &py8,
                                                                &pco8,
                                                                &pcg8,
                                                                8,
                                                                false,
                                                                cfg_ref,
                                                                model,
                                                                qstep,
                                                                chroma_qstep,
                                                                lambda,
                                                                &mut ry8,
                                                                &mut rco8,
                                                                &mut rcg8,
                                                            );
                                                            qbest = qbest.min(
                                                                sse + lambda
                                                                    * (model.symbol_bits(
                                                                        CTX_B8_MODE,
                                                                        1,
                                                                    ) + cost_mv_spec(
                                                                        model,
                                                                        mv,
                                                                        has_globals,
                                                                    ) + rb),
                                                            );
                                                        }
                                                    }
                                                    if has_coarse {
                                                        predict_coarse_block(
                                                            coarse_ref,
                                                            0,
                                                            qx0,
                                                            qy0,
                                                            8,
                                                            IntraPred::CoarseSmooth,
                                                            &mut py8,
                                                        );
                                                        predict_coarse_block(
                                                            coarse_ref,
                                                            1,
                                                            qx0,
                                                            qy0,
                                                            8,
                                                            IntraPred::CoarseSmooth,
                                                            &mut pco8,
                                                        );
                                                        predict_coarse_block(
                                                            coarse_ref,
                                                            2,
                                                            qx0,
                                                            qy0,
                                                            8,
                                                            IntraPred::CoarseSmooth,
                                                            &mut pcg8,
                                                        );
                                                        let (_, sse, rb) = encode_residual_rd(
                                                            &sy8,
                                                            &sco8,
                                                            &scg8,
                                                            &py8,
                                                            &pco8,
                                                            &pcg8,
                                                            8,
                                                            true,
                                                            cfg_ref,
                                                            model,
                                                            qstep,
                                                            chroma_qstep,
                                                            lambda,
                                                            &mut ry8,
                                                            &mut rco8,
                                                            &mut rcg8,
                                                        );
                                                        qbest = qbest.min(
                                                            sse + lambda
                                                                * (model
                                                                    .symbol_bits(CTX_B8_MODE, 2)
                                                                    + 2.5
                                                                    + rb),
                                                        );
                                                    } else if qbest > lambda * 14.0 {
                                                        let (sc, _) =
                                                            mean_color_rect(src, qx0, qy0, 8, 8);
                                                        py8.fill(sc.0);
                                                        pco8.fill(sc.1);
                                                        pcg8.fill(sc.2);
                                                        let (_, sse, rb) = encode_residual_rd(
                                                            &sy8,
                                                            &sco8,
                                                            &scg8,
                                                            &py8,
                                                            &pco8,
                                                            &pcg8,
                                                            8,
                                                            true,
                                                            cfg_ref,
                                                            model,
                                                            qstep,
                                                            chroma_qstep,
                                                            lambda,
                                                            &mut ry8,
                                                            &mut rco8,
                                                            &mut rcg8,
                                                        );
                                                        qbest = qbest.min(
                                                            sse + lambda
                                                                * (model
                                                                    .symbol_bits(CTX_B8_MODE, 2)
                                                                    + 2.5
                                                                    + rb),
                                                        );
                                                    }
                                                    if cfg_ref.enable_palette
                                                        && qbest > lambda * 18.0
                                                        && let Some((pb, sse_p)) =
                                                            fit_palette_8x8(src, qx0, qy0, qstep)
                                                    {
                                                        let pbits = model
                                                            .symbol_bits(CTX_B8_MODE, 5)
                                                            + cost_palette(model, &pb);
                                                        qbest = qbest.min(sse_p + lambda * pbits);
                                                    }
                                                    split_cost += qbest;
                                                    if split_cost > cost16 * 1.02 {
                                                        break 'quads;
                                                    }
                                                }
                                            }
                                            cost16 <= split_cost * 1.02
                                        };
                                        if accept_16 {
                                            out.mb_outs.push(Mb16Out {
                                                mi,
                                                bx0,
                                                by0,
                                                dec: dec16,
                                                write: Mb16Write::Pixels(Box::new((ry, rco, rcg))),
                                            });
                                            mb_decided = true;
                                        }
                                    }
                                }
                            }

                            if mb_decided {
                                continue;
                            }

                            // --- Phase B: 8x8 Pass-2 blocks (Skip, Inter8, Cache8, Palette8) + key-frame Pass-3A Even Intra ---
                            let mut deferred_quads = 0usize;
                            let mut local_b8_decided = [false; 4];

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
                                    let bi = by * bw + bx;
                                    let q_idx = dy * 2 + dx;
                                    let x0 = bx * 8;
                                    let y0 = by * 8;
                                    let is_odd = ((bx + by) & 1) == 1;

                                    let mut sy8 = [0i16; 64];
                                    let mut sco8 = [0i16; 64];
                                    let mut scg8 = [0i16; 64];
                                    read_block(src, x0, y0, 8, &mut sy8, &mut sco8, &mut scg8);

                                    if !is_key {
                                        let prev0 = ref_views[0].unwrap();
                                        let psrc0 = ref_srcs_opt[0].unwrap();
                                        let mut py8 = [0i16; 64];
                                        let mut pco8 = [0i16; 64];
                                        let mut pcg8 = [0i16; 64];
                                        read_block(
                                            prev0, x0, y0, 8, &mut py8, &mut pco8, &mut pcg8,
                                        );
                                        if rect_exact_match(src, psrc0, x0, y0, 8, 8, 0, 0)
                                            || (!lossless
                                                && block_sse_weighted(
                                                    &sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64,
                                                ) <= lambda * 1.8)
                                        {
                                            out.b8_outs.push(B8Out {
                                                bi,
                                                bx,
                                                by,
                                                dec: B8Decision::SkipZero,
                                                write: B8Write::Pixels(Box::new((py8, pco8, pcg8))),
                                            });
                                            local_b8_decided[q_idx] = true;
                                            continue;
                                        }
                                        if cfg_ref.enable_golden
                                            && let Some(gsrc) = ref_srcs_opt[GOLDEN_REF]
                                            && rect_exact_match(src, gsrc, x0, y0, 8, 8, 0, 0)
                                        {
                                            out.b8_outs.push(B8Out {
                                                bi,
                                                bx,
                                                by,
                                                dec: B8Decision::SkipGolden,
                                                write: B8Write::CopyRef(GOLDEN_REF),
                                            });
                                            local_b8_decided[q_idx] = true;
                                            continue;
                                        }
                                        if let Some((gi, &(ridx, gx_q, gy_q))) = global_mvs
                                            .iter()
                                            .enumerate()
                                            .find(|&(_, &(ridx, gx_q, gy_q))| {
                                                (gx_q & 3) == 0
                                                    && (gy_q & 3) == 0
                                                    && ref_srcs_opt[ridx as usize].is_some_and(
                                                        |rsrc| {
                                                            rect_exact_match(
                                                                src,
                                                                rsrc,
                                                                x0,
                                                                y0,
                                                                8,
                                                                8,
                                                                gx_q >> 2,
                                                                gy_q >> 2,
                                                            )
                                                        },
                                                    )
                                            })
                                        {
                                            let mv = MvSpec {
                                                base_idx: gi as u8,
                                                dx_q: 0,
                                                dy_q: 0,
                                            };
                                            let rf = ref_views[ridx as usize].unwrap();
                                            mc_block_qpel(
                                                &rf.y, w, h, x0, y0, 8, gx_q, gy_q, 0, &mut py8,
                                            );
                                            mc_block_qpel(
                                                &rf.co, w, h, x0, y0, 8, gx_q, gy_q, 1, &mut pco8,
                                            );
                                            mc_block_qpel(
                                                &rf.cg, w, h, x0, y0, 8, gx_q, gy_q, 2, &mut pcg8,
                                            );
                                            out.b8_outs.push(B8Out {
                                                bi,
                                                bx,
                                                by,
                                                dec: B8Decision::Inter { mv, resid: None },
                                                write: B8Write::Pixels(Box::new((py8, pco8, pcg8))),
                                            });
                                            local_b8_decided[q_idx] = true;
                                            continue;
                                        }
                                    }

                                    if let Some((idx_dx, idx_dy)) = ibc_plan_ref.copy_mv[bi]
                                        && !ibc_plan_ref.pinned_anchor[bi]
                                    {
                                        let sx = (x0 as isize + idx_dx as isize) as usize;
                                        let sy = (y0 as isize + idx_dy as isize) as usize;
                                        let pal_idx = ibc_pal_ref
                                            .iter()
                                            .position(|&m| m == (idx_dx, idx_dy))
                                            .map_or(IBC_CUSTOM_IDX, |i| i as u8);
                                        let ibc_bits = model.symbol_bits(CTX_B8_MODE, 3)
                                            + model.symbol_bits(CTX_IBC_PAL_IDX, pal_idx)
                                            + if pal_idx == IBC_CUSTOM_IDX {
                                                cost_mv_comp(model, idx_dx)
                                                    + cost_mv_comp(model, idx_dy)
                                            } else {
                                                0.0
                                            }
                                            + model.symbol_bits(CTX_HAS_RESID, 0);
                                        let mut py8 = [0i16; 64];
                                        let mut pco8 = [0i16; 64];
                                        let mut pcg8 = [0i16; 64];
                                        read_block(src, sx, sy, 8, &mut py8, &mut pco8, &mut pcg8);
                                        let ibc_sse = block_sse_weighted(
                                            &sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64,
                                        );
                                        let ibc_est_cost = ibc_sse + lambda * ibc_bits;

                                        predict_coarse_block(
                                            coarse_ref,
                                            0,
                                            x0,
                                            y0,
                                            8,
                                            IntraPred::CoarseFlat,
                                            &mut py8,
                                        );
                                        predict_coarse_block(
                                            coarse_ref,
                                            1,
                                            x0,
                                            y0,
                                            8,
                                            IntraPred::CoarseFlat,
                                            &mut pco8,
                                        );
                                        predict_coarse_block(
                                            coarse_ref,
                                            2,
                                            x0,
                                            y0,
                                            8,
                                            IntraPred::CoarseFlat,
                                            &mut pcg8,
                                        );
                                        let (_, intra_sse, intra_rbits) = encode_residual_rd(
                                            &sy8,
                                            &sco8,
                                            &scg8,
                                            &py8,
                                            &pco8,
                                            &pcg8,
                                            8,
                                            true,
                                            cfg_ref,
                                            model,
                                            qstep,
                                            chroma_qstep,
                                            lambda,
                                            &mut ry8_tmp,
                                            &mut rco8_tmp,
                                            &mut rcg8_tmp,
                                        );
                                        let intra_est_cost = intra_sse
                                            + lambda
                                                * (model.symbol_bits(CTX_B8_MODE, 2)
                                                    + model.symbol_bits(CTX_INTRA_EVEN, 0)
                                                    + intra_rbits);
                                        if ibc_est_cost < intra_est_cost {
                                            out.pending_ibc.push((bx, by, (idx_dx, idx_dy)));
                                            local_b8_decided[q_idx] = true;
                                            continue;
                                        }
                                    }

                                    let mut best: Option<B8Cand> = None;

                                    if !is_key {
                                        let prev0 = ref_views[0].unwrap();
                                        let mut py8 = [0i16; 64];
                                        let mut pco8 = [0i16; 64];
                                        let mut pcg8 = [0i16; 64];
                                        read_block(
                                            prev0, x0, y0, 8, &mut py8, &mut pco8, &mut pcg8,
                                        );
                                        let sse0 = block_sse_weighted(
                                            &sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64,
                                        );
                                        if !lossless || sse0 == 0.0 {
                                            let cost0 =
                                                sse0 + lambda * model.symbol_bits(CTX_B8_MODE, 0);
                                            best = Some((
                                                B8Decision::SkipZero,
                                                py8,
                                                pco8,
                                                pcg8,
                                                cost0,
                                            ));
                                        }

                                        if cfg_ref.enable_golden
                                            && let Some(g) = ref_views[GOLDEN_REF]
                                        {
                                            read_block(
                                                g, x0, y0, 8, &mut py8, &mut pco8, &mut pcg8,
                                            );
                                            let sseg = block_sse_weighted(
                                                &sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64,
                                            );
                                            let costg =
                                                sseg + lambda * model.symbol_bits(CTX_B8_MODE, 6);
                                            if (!lossless || sseg == 0.0)
                                                && best.as_ref().is_none_or(|b| costg < b.4)
                                            {
                                                best = Some((
                                                    B8Decision::SkipGolden,
                                                    py8,
                                                    pco8,
                                                    pcg8,
                                                    costg,
                                                ));
                                            }
                                        }

                                        let (mv, (ridx, vx, vy)) = search_motion(
                                            &sy8,
                                            &ref_views,
                                            x0,
                                            y0,
                                            8,
                                            &global_mvs,
                                            cfg_ref.enable_qpel,
                                            model,
                                            lambda,
                                        );
                                        let rf = ref_views[ridx as usize].unwrap();
                                        mc_block_qpel(&rf.y, w, h, x0, y0, 8, vx, vy, 0, &mut py8);
                                        mc_block_qpel(
                                            &rf.co, w, h, x0, y0, 8, vx, vy, 1, &mut pco8,
                                        );
                                        mc_block_qpel(
                                            &rf.cg, w, h, x0, y0, 8, vx, vy, 2, &mut pcg8,
                                        );
                                        let mv_bits = model.symbol_bits(CTX_B8_MODE, 1)
                                            + cost_mv_spec(model, &mv, has_globals);
                                        let sse_nr = block_sse_weighted(
                                            &sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64,
                                        );
                                        let cost_nr = sse_nr
                                            + lambda
                                                * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 0));
                                        if (!lossless || sse_nr == 0.0)
                                            && best.as_ref().is_none_or(|b| cost_nr < b.4)
                                        {
                                            best = Some((
                                                B8Decision::Inter {
                                                    mv: mv.clone(),
                                                    resid: None,
                                                },
                                                py8,
                                                pco8,
                                                pcg8,
                                                cost_nr,
                                            ));
                                        }
                                        if if lossless {
                                            sse_nr > 0.0
                                        } else {
                                            sse_nr > lambda * 1.5
                                        } {
                                            let (resid, sse, rbits) = encode_residual_rd(
                                                &sy8,
                                                &sco8,
                                                &scg8,
                                                &py8,
                                                &pco8,
                                                &pcg8,
                                                8,
                                                false,
                                                cfg_ref,
                                                model,
                                                qstep,
                                                chroma_qstep,
                                                lambda,
                                                &mut ry8_tmp,
                                                &mut rco8_tmp,
                                                &mut rcg8_tmp,
                                            );
                                            let cost_r = sse
                                                + lambda
                                                    * (mv_bits
                                                        + model.symbol_bits(CTX_HAS_RESID, 1)
                                                        + rbits);
                                            if best.as_ref().is_none_or(|b| cost_r < b.4) {
                                                best = Some((
                                                    B8Decision::Inter {
                                                        mv,
                                                        resid: Some(resid),
                                                    },
                                                    ry8_tmp,
                                                    rco8_tmp,
                                                    rcg8_tmp,
                                                    cost_r,
                                                ));
                                            }
                                        }
                                    }

                                    if cfg_ref.enable_patch_cache
                                        && !is_flat_8x8(src, x0, y0)
                                        && let Some((slot, sse_nr)) = cache_ref.lookup(src, x0, y0)
                                    {
                                        let s = slot as usize;
                                        let hdr_bits = model.symbol_bits(CTX_B8_MODE, 4)
                                            + model.symbol_bits(CTX_CACHE_HI, (slot >> 5) as u8)
                                            + model.symbol_bits(CTX_CACHE_LO, (slot & 31) as u8);
                                        let cost_nr = sse_nr
                                            + lambda
                                                * (hdr_bits + model.symbol_bits(CTX_HAS_RESID, 0));
                                        if (!lossless || sse_nr == 0.0)
                                            && best.as_ref().is_none_or(|b| cost_nr < b.4)
                                        {
                                            best = Some((
                                                B8Decision::Cache { slot, resid: None },
                                                cache_ref.y[s],
                                                cache_ref.co[s],
                                                cache_ref.cg[s],
                                                cost_nr,
                                            ));
                                        }
                                        let run_cache_resid = if lossless {
                                            sse_nr > 0.0 && sse_nr < 4096.0
                                        } else {
                                            sse_nr > lambda * 1.5 && sse_nr < lambda * 80.0
                                        };
                                        if run_cache_resid {
                                            let (resid, sse, rbits) = encode_residual_rd(
                                                &sy8,
                                                &sco8,
                                                &scg8,
                                                &cache_ref.y[s],
                                                &cache_ref.co[s],
                                                &cache_ref.cg[s],
                                                8,
                                                false,
                                                cfg_ref,
                                                model,
                                                qstep,
                                                chroma_qstep,
                                                lambda,
                                                &mut ry8_tmp,
                                                &mut rco8_tmp,
                                                &mut rcg8_tmp,
                                            );
                                            let cost_r = sse
                                                + lambda
                                                    * (hdr_bits
                                                        + model.symbol_bits(CTX_HAS_RESID, 1)
                                                        + rbits);
                                            if best.as_ref().is_none_or(|b| cost_r < b.4) {
                                                best = Some((
                                                    B8Decision::Cache {
                                                        slot,
                                                        resid: Some(resid),
                                                    },
                                                    ry8_tmp,
                                                    rco8_tmp,
                                                    rcg8_tmp,
                                                    cost_r,
                                                ));
                                            }
                                        }
                                    }

                                    if cfg_ref.enable_palette
                                        && let Some((pb, sse_p)) =
                                            fit_palette_8x8(src, x0, y0, qstep)
                                    {
                                        let bits = model.symbol_bits(CTX_B8_MODE, 5)
                                            + cost_palette(model, &pb);
                                        let cost = sse_p + lambda * bits;
                                        if best.as_ref().is_none_or(|b| cost < b.4) {
                                            let mut oy = [0i16; 64];
                                            let mut oco = [0i16; 64];
                                            let mut ocg = [0i16; 64];
                                            for i in 0..64 {
                                                let (cy, cco, ccg) =
                                                    pb.colors[pb.indices[i] as usize];
                                                oy[i] = cy;
                                                oco[i] = cco;
                                                ocg[i] = ccg;
                                            }
                                            best =
                                                Some((B8Decision::Palette(pb), oy, oco, ocg, cost));
                                        }
                                    }

                                    if !has_coarse {
                                        let commit_p2 = if let Some((_, _, _, _, cost_p2)) = &best {
                                            if *cost_p2 <= lambda * 10.0 {
                                                true
                                            } else {
                                                let (sc, _) = mean_color_rect(src, x0, y0, 8, 8);
                                                let py_m = [sc.0; 64];
                                                let pco_m = [sc.1; 64];
                                                let pcg_m = [sc.2; 64];
                                                let (_, isse, irb) = encode_residual_rd(
                                                    &sy8,
                                                    &sco8,
                                                    &scg8,
                                                    &py_m,
                                                    &pco_m,
                                                    &pcg_m,
                                                    8,
                                                    true,
                                                    cfg_ref,
                                                    model,
                                                    qstep,
                                                    chroma_qstep,
                                                    lambda,
                                                    &mut ry8_tmp,
                                                    &mut rco8_tmp,
                                                    &mut rcg8_tmp,
                                                );
                                                let intra_proxy = isse
                                                    + lambda
                                                        * (model.symbol_bits(CTX_B8_MODE, 2)
                                                            + 2.5
                                                            + irb);
                                                *cost_p2 <= intra_proxy * 1.02
                                            }
                                        } else {
                                            false
                                        };
                                        if commit_p2 {
                                            let (dec_b, oy, oco, ocg, _) = best.unwrap();
                                            out.b8_outs.push(B8Out {
                                                bi,
                                                bx,
                                                by,
                                                dec: dec_b,
                                                write: B8Write::Pixels(Box::new((oy, oco, ocg))),
                                            });
                                            local_b8_decided[q_idx] = true;
                                        } else {
                                            deferred_quads += 1;
                                        }
                                        continue;
                                    }

                                    if is_odd {
                                        if let Some((dec_b, oy, oco, ocg, cost_b)) = best {
                                            if cost_b <= lambda * 12.0
                                                && matches!(
                                                    &dec_b,
                                                    B8Decision::SkipZero
                                                        | B8Decision::SkipGolden
                                                        | B8Decision::Inter { resid: None, .. }
                                                        | B8Decision::Cache { resid: None, .. }
                                                )
                                            {
                                                out.b8_outs.push(B8Out {
                                                    bi,
                                                    bx,
                                                    by,
                                                    dec: dec_b,
                                                    write: B8Write::Pixels(Box::new((
                                                        oy, oco, ocg,
                                                    ))),
                                                });
                                                local_b8_decided[q_idx] = true;
                                                continue;
                                            }
                                            out.pending_odd.push((
                                                bx,
                                                by,
                                                Some((dec_b, oy, oco, ocg, cost_b)),
                                            ));
                                        } else {
                                            out.pending_odd.push((bx, by, None));
                                        }
                                        continue;
                                    }

                                    let mut best_m = IntraPred::CoarseSmooth;
                                    let mut best_sad = u64::MAX;
                                    let mut py8 = [0i16; 64];
                                    let mut pco8 = [0i16; 64];
                                    let mut pcg8 = [0i16; 64];
                                    for &mode in &IntraPred::COARSE_MODES {
                                        predict_coarse_block(
                                            coarse_ref, 0, x0, y0, 8, mode, &mut py8,
                                        );
                                        let sad: u64 = (0..64)
                                            .map(|i| (sy8[i] - py8[i]).unsigned_abs() as u64)
                                            .sum();
                                        if sad < best_sad {
                                            best_sad = sad;
                                            best_m = mode;
                                        }
                                    }
                                    let cands = if best_m == IntraPred::CoarseFlat
                                        || best_m == IntraPred::CoarseSmooth
                                    {
                                        [IntraPred::CoarseFlat, IntraPred::CoarseSmooth]
                                    } else {
                                        [IntraPred::CoarseSmooth, best_m]
                                    };
                                    for &mode in &cands {
                                        predict_coarse_block(
                                            coarse_ref, 0, x0, y0, 8, mode, &mut py8,
                                        );
                                        predict_coarse_block(
                                            coarse_ref, 1, x0, y0, 8, mode, &mut pco8,
                                        );
                                        predict_coarse_block(
                                            coarse_ref, 2, x0, y0, 8, mode, &mut pcg8,
                                        );
                                        let (resid, sse, rbits) = encode_residual_rd(
                                            &sy8,
                                            &sco8,
                                            &scg8,
                                            &py8,
                                            &pco8,
                                            &pcg8,
                                            8,
                                            true,
                                            cfg_ref,
                                            model,
                                            qstep,
                                            chroma_qstep,
                                            lambda,
                                            &mut ry8_tmp,
                                            &mut rco8_tmp,
                                            &mut rcg8_tmp,
                                        );
                                        let bits = model.symbol_bits(CTX_B8_MODE, 2)
                                            + model.symbol_bits(CTX_INTRA_EVEN, mode as u8)
                                            + rbits;
                                        let cost = sse + lambda * bits;
                                        if best.as_ref().is_none_or(|b| cost < b.4) {
                                            best = Some((
                                                B8Decision::Intra { mode, resid },
                                                ry8_tmp,
                                                rco8_tmp,
                                                rcg8_tmp,
                                                cost,
                                            ));
                                        }
                                    }

                                    let (dec_b, oy, oco, ocg, _) = best.unwrap();
                                    out.b8_outs.push(B8Out {
                                        bi,
                                        bx,
                                        by,
                                        dec: dec_b,
                                        write: B8Write::Pixels(Box::new((oy, oco, ocg))),
                                    });
                                    local_b8_decided[q_idx] = true;
                                }
                            }

                            if !has_coarse && deferred_quads > 0 {
                                if !lossless && full_16 && deferred_quads == 4 {
                                    out.pending_mb16_intra.push((bx0, by0));
                                } else {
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
                                            if !local_b8_decided[dy * 2 + dx] {
                                                if ((bx + by) & 1) == 1 {
                                                    out.pending_odd.push((bx, by, None));
                                                } else {
                                                    out.pending_even_intra.push((bx, by));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out
                });

            // Deterministic merge of Pass-2B superblock results!
            for sb_out in sb_outputs {
                for r in 0..NUM_REFS {
                    exact_ref_hits[r] += sb_out.exact_ref_hits[r];
                }
                for m in sb_out.mb_outs {
                    let x0 = m.bx0 * 8;
                    let y0 = m.by0 * 8;
                    match m.write {
                        Mb16Write::CopyRef(r) => {
                            copy_rect(&mut recon, ref_views[r].unwrap(), x0, y0, 16, 16)
                        }
                        Mb16Write::Solid(col) => fill_rect_solid(&mut recon, x0, y0, 16, 16, col),
                        Mb16Write::Pixels(px) => {
                            let (ry, rco, rcg) = *px;
                            write_block(&mut recon, x0, y0, 16, &ry, &rco, &rcg);
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            if m.by0 + dy < bh && m.bx0 + dx < bw {
                                ready[(m.by0 + dy) * bw + (m.bx0 + dx)] = true;
                            }
                        }
                    }
                    mb_dec[m.mi] = Some(m.dec);
                }
                for b in sb_out.b8_outs {
                    match b.write {
                        B8Write::CopyRef(r) => {
                            copy_rect(&mut recon, ref_views[r].unwrap(), b.bx * 8, b.by * 8, 8, 8);
                            ready[b.bi] = true;
                        }
                        B8Write::Pixels(px) => {
                            let (oy, oco, ocg) = *px;
                            write_block(&mut recon, b.bx * 8, b.by * 8, 8, &oy, &oco, &ocg);
                            ready[b.bi] = true;
                        }
                    }
                    b8_dec[b.bi] = Some(b.dec);
                }
                pending_mb16_intra.extend(sb_out.pending_mb16_intra);
                pending_even_intra.extend(sb_out.pending_even_intra);
                pending_odd.extend(sb_out.pending_odd);
                pending_ibc.extend(sb_out.pending_ibc);
            }
        }

        // Phase B2 (Inter frames with `!has_coarse`): Parallel Pass 3A (`Mb16::Intra` + Even `B8::Intra`)
        // reading strictly from frozen Pass-2 `recon` + `ready`!
        let mut b8_intra_cost = vec![f64::INFINITY; nblocks];
        if !has_coarse {
            enum Pass3AMb16Out {
                Accept(
                    usize,
                    usize,
                    Mb16Decision,
                    Box<([i16; 256], [i16; 256], [i16; 256])>,
                ),
                Split(usize, usize),
            }
            let recon_ref = &recon;
            let ready_ref = &ready;
            let mb16_res =
                par_map_deterministic(&pending_mb16_intra, cfg_threads, 4, |&(bx0, by0)| {
                    let x0 = bx0 * 8;
                    let y0 = by0 * 8;
                    let mut sy16 = [0i16; 256];
                    let mut sco16 = [0i16; 256];
                    let mut scg16 = [0i16; 256];
                    let mut py16 = [0i16; 256];
                    let mut pco16 = [0i16; 256];
                    let mut pcg16 = [0i16; 256];
                    let mut ry16 = [0i16; 256];
                    let mut rco16 = [0i16; 256];
                    let mut rcg16 = [0i16; 256];
                    read_block(src, x0, y0, 16, &mut sy16, &mut sco16, &mut scg16);
                    let by_b = CheckerBorders::gather_nxn(
                        &recon_ref.y,
                        w,
                        h,
                        ready_ref,
                        bw,
                        bh,
                        bx0,
                        by0,
                        16,
                        128,
                    );
                    let bco_b = CheckerBorders::gather_nxn(
                        &recon_ref.co,
                        w,
                        h,
                        ready_ref,
                        bw,
                        bh,
                        bx0,
                        by0,
                        16,
                        0,
                    );
                    let bcg_b = CheckerBorders::gather_nxn(
                        &recon_ref.cg,
                        w,
                        h,
                        ready_ref,
                        bw,
                        bh,
                        bx0,
                        by0,
                        16,
                        0,
                    );

                    let mut mode_sads: Vec<(IntraPred, u64)> = Vec::with_capacity(6);
                    for &m in &IntraPred::CHECKER_MODES {
                        predict_checker_nxn(&by_b, 0, m, &mut py16);
                        let sad: u64 = (0..256)
                            .map(|i| (sy16[i] - py16[i]).unsigned_abs() as u64)
                            .sum();
                        mode_sads.push((m, sad));
                    }
                    mode_sads.sort_by_key(|&(_, s)| s);
                    mode_sads.truncate(2);

                    let mut best16_i: Option<Intra16Cand> = None;
                    for &(mode, _) in &mode_sads {
                        predict_checker_nxn(&by_b, 0, mode, &mut py16);
                        predict_checker_nxn(&bco_b, 1, mode, &mut pco16);
                        predict_checker_nxn(&bcg_b, 2, mode, &mut pcg16);
                        let (resid, sse, rbits) = encode_residual_rd(
                            &sy16,
                            &sco16,
                            &scg16,
                            &py16,
                            &pco16,
                            &pcg16,
                            16,
                            true,
                            cfg_ref,
                            model,
                            qstep,
                            chroma_qstep,
                            lambda,
                            &mut ry16,
                            &mut rco16,
                            &mut rcg16,
                        );
                        let bits = model.symbol_bits(CTX_MB16_MODE, 2)
                            + model.symbol_bits(CTX_INTRA_EVEN, (mode as u8) - 6)
                            + rbits;
                        let cost = sse + lambda * bits;
                        if best16_i.as_ref().is_none_or(|b| cost < b.5) {
                            best16_i = Some((mode, resid, ry16, rco16, rcg16, cost));
                        }
                    }
                    let (mode, resid, oy, oco, ocg, cost16) = best16_i.unwrap();
                    let accept_16 = if cost16 <= lambda * 14.0 {
                        true
                    } else {
                        let mut split_c = lambda * model.symbol_bits(CTX_MB16_MODE, 4);
                        let mut sy8 = [0i16; 64];
                        let mut sco8 = [0i16; 64];
                        let mut scg8 = [0i16; 64];
                        let mut py8 = [0i16; 64];
                        let mut pco8 = [0i16; 64];
                        let mut pcg8 = [0i16; 64];
                        let mut ry8_t = [0i16; 64];
                        let mut rco8_t = [0i16; 64];
                        let mut rcg8_t = [0i16; 64];
                        'q8: for qy in 0..2 {
                            for qx in 0..2 {
                                let qbx = bx0 + qx;
                                let qby = by0 + qy;
                                read_block(
                                    src,
                                    qbx * 8,
                                    qby * 8,
                                    8,
                                    &mut sy8,
                                    &mut sco8,
                                    &mut scg8,
                                );
                                let qb_y = CheckerBorders::gather(
                                    &recon_ref.y,
                                    w,
                                    h,
                                    ready_ref,
                                    bw,
                                    bh,
                                    qbx,
                                    qby,
                                    128,
                                );
                                let qb_co = CheckerBorders::gather(
                                    &recon_ref.co,
                                    w,
                                    h,
                                    ready_ref,
                                    bw,
                                    bh,
                                    qbx,
                                    qby,
                                    0,
                                );
                                let qb_cg = CheckerBorders::gather(
                                    &recon_ref.cg,
                                    w,
                                    h,
                                    ready_ref,
                                    bw,
                                    bh,
                                    qbx,
                                    qby,
                                    0,
                                );
                                predict_checker_8x8(&qb_y, 0, IntraPred::CheckerPlanar, &mut py8);
                                predict_checker_8x8(&qb_co, 1, IntraPred::CheckerPlanar, &mut pco8);
                                predict_checker_8x8(&qb_cg, 2, IntraPred::CheckerPlanar, &mut pcg8);
                                let (_, sse, rb) = encode_residual_rd(
                                    &sy8,
                                    &sco8,
                                    &scg8,
                                    &py8,
                                    &pco8,
                                    &pcg8,
                                    8,
                                    true,
                                    cfg_ref,
                                    model,
                                    qstep,
                                    chroma_qstep,
                                    lambda,
                                    &mut ry8_t,
                                    &mut rco8_t,
                                    &mut rcg8_t,
                                );
                                split_c +=
                                    sse + lambda * (model.symbol_bits(CTX_B8_MODE, 2) + 2.0 + rb);
                                if split_c > cost16 * 1.02 {
                                    break 'q8;
                                }
                            }
                        }
                        cost16 <= split_c * 1.02
                    };

                    if accept_16 {
                        Pass3AMb16Out::Accept(
                            bx0,
                            by0,
                            Mb16Decision::Intra { mode, resid },
                            Box::new((oy, oco, ocg)),
                        )
                    } else {
                        Pass3AMb16Out::Split(bx0, by0)
                    }
                });

            let mut pass3a_mb16_out: Vec<Pass3AMb16Item> = Vec::new();
            for r in mb16_res {
                match r {
                    Pass3AMb16Out::Accept(bx0, by0, dec, px) => {
                        pass3a_mb16_out.push((bx0, by0, dec, px))
                    }
                    Pass3AMb16Out::Split(bx0, by0) => {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let bx = bx0 + dx;
                                let by = by0 + dy;
                                if ((bx + by) & 1) == 1 {
                                    pending_odd.push((bx, by, None));
                                } else {
                                    pending_even_intra.push((bx, by));
                                }
                            }
                        }
                    }
                }
            }

            let pass3a_even_out =
                par_map_deterministic(&pending_even_intra, cfg_threads, 8, |&(bx, by)| {
                    let x0 = bx * 8;
                    let y0 = by * 8;
                    let mut sy8 = [0i16; 64];
                    let mut sco8 = [0i16; 64];
                    let mut scg8 = [0i16; 64];
                    read_block(src, x0, y0, 8, &mut sy8, &mut sco8, &mut scg8);
                    let by_b =
                        CheckerBorders::gather(&recon_ref.y, w, h, ready_ref, bw, bh, bx, by, 128);
                    let bco_b =
                        CheckerBorders::gather(&recon_ref.co, w, h, ready_ref, bw, bh, bx, by, 0);
                    let bcg_b =
                        CheckerBorders::gather(&recon_ref.cg, w, h, ready_ref, bw, bh, bx, by, 0);

                    let mut mode_sads: Vec<(IntraPred, u64)> = Vec::with_capacity(6);
                    let mut py8 = [0i16; 64];
                    let mut pco8 = [0i16; 64];
                    let mut pcg8 = [0i16; 64];
                    let mut ry8_t = [0i16; 64];
                    let mut rco8_t = [0i16; 64];
                    let mut rcg8_t = [0i16; 64];
                    for &m in &IntraPred::CHECKER_MODES {
                        predict_checker_8x8(&by_b, 0, m, &mut py8);
                        let sad: u64 = (0..64)
                            .map(|i| (sy8[i] - py8[i]).unsigned_abs() as u64)
                            .sum();
                        mode_sads.push((m, sad));
                    }
                    mode_sads.sort_by_key(|&(_, s)| s);
                    mode_sads.truncate(2);

                    let mut best_e: Option<B8Cand> = None;
                    for &(mode, _) in &mode_sads {
                        predict_checker_8x8(&by_b, 0, mode, &mut py8);
                        predict_checker_8x8(&bco_b, 1, mode, &mut pco8);
                        predict_checker_8x8(&bcg_b, 2, mode, &mut pcg8);
                        let (resid, sse, rbits) = encode_residual_rd(
                            &sy8,
                            &sco8,
                            &scg8,
                            &py8,
                            &pco8,
                            &pcg8,
                            8,
                            true,
                            cfg_ref,
                            model,
                            qstep,
                            chroma_qstep,
                            lambda,
                            &mut ry8_t,
                            &mut rco8_t,
                            &mut rcg8_t,
                        );
                        let bits = model.symbol_bits(CTX_B8_MODE, 2)
                            + model.symbol_bits(CTX_INTRA_EVEN, (mode as u8) - 6)
                            + rbits;
                        let cost = sse + lambda * bits;
                        if best_e.as_ref().is_none_or(|b| cost < b.4) {
                            best_e = Some((
                                B8Decision::Intra { mode, resid },
                                ry8_t,
                                rco8_t,
                                rcg8_t,
                                cost,
                            ));
                        }
                    }
                    let (dec_b, oy, oco, ocg, cost_e) = best_e.unwrap();
                    (bx, by, dec_b, oy, oco, ocg, cost_e)
                });

            // Write ALL Pass-3A outputs together into recon and mark ready!
            for (bx0, by0, dec_m, px) in pass3a_mb16_out {
                let (oy, oco, ocg) = *px;
                write_block(&mut recon, bx0 * 8, by0 * 8, 16, &oy, &oco, &ocg);
                for dy in 0..2 {
                    for dx in 0..2 {
                        ready[(by0 + dy) * bw + (bx0 + dx)] = true;
                    }
                }
                mb_dec[(by0 / 2) * mb_cols + (bx0 / 2)] = Some(dec_m);
            }
            for (bx, by, dec_b, oy, oco, ocg, cost_e) in pass3a_even_out {
                write_block(&mut recon, bx * 8, by * 8, 8, &oy, &oco, &ocg);
                let bi = by * bw + bx;
                ready[bi] = true;
                b8_dec[bi] = Some(dec_b);
                b8_intra_cost[bi] = cost_e;
            }
        }

        // Phase C: Parallel Odd 8x8 Blocks (Coarse + 4-Sided Checkerboard on `has_coarse`; Checkerboard on inter!)
        let recon_ref = &recon;
        let ready_ref = &ready;
        let coarse_ref = &coarse;
        let odd_results = par_map_deterministic(&pending_odd, cfg_threads, 8, |item| {
            let (bx, by) = (item.0, item.1);
            let x0 = bx * 8;
            let y0 = by * 8;
            let mut sy8 = [0i16; 64];
            let mut sco8 = [0i16; 64];
            let mut scg8 = [0i16; 64];
            read_block(src, x0, y0, 8, &mut sy8, &mut sco8, &mut scg8);

            let mut best: Option<B8Cand> = item.2.clone();

            let cy = if has_coarse {
                coarse_ref.sample_plane(0, bx as isize, by as isize)
            } else {
                128
            };
            let cco = if has_coarse {
                coarse_ref.sample_plane(1, bx as isize, by as isize)
            } else {
                0
            };
            let ccg = if has_coarse {
                coarse_ref.sample_plane(2, bx as isize, by as isize)
            } else {
                0
            };
            let by_b = CheckerBorders::gather(&recon_ref.y, w, h, ready_ref, bw, bh, bx, by, cy);
            let bco_b = CheckerBorders::gather(&recon_ref.co, w, h, ready_ref, bw, bh, bx, by, cco);
            let bcg_b = CheckerBorders::gather(&recon_ref.cg, w, h, ready_ref, bw, bh, bx, by, ccg);

            let mut mode_sads: Vec<(IntraPred, u64)> = Vec::with_capacity(12);
            let mut py8 = [0i16; 64];
            let mut pco8 = [0i16; 64];
            let mut pcg8 = [0i16; 64];
            let mut ry8_t = [0i16; 64];
            let mut rco8_t = [0i16; 64];
            let mut rcg8_t = [0i16; 64];
            if has_coarse {
                for &m in &IntraPred::COARSE_MODES {
                    predict_coarse_block(coarse_ref, 0, x0, y0, 8, m, &mut py8);
                    let sad: u64 = (0..64)
                        .map(|i| (sy8[i] - py8[i]).unsigned_abs() as u64)
                        .sum();
                    mode_sads.push((m, sad));
                }
                if cfg_ref.enable_checkerboard && by_b.any_available() {
                    for &m in &IntraPred::CHECKER_MODES {
                        predict_checker_8x8(&by_b, 0, m, &mut py8);
                        let sad: u64 = (0..64)
                            .map(|i| (sy8[i] - py8[i]).unsigned_abs() as u64)
                            .sum();
                        mode_sads.push((m, sad));
                    }
                }
            } else {
                for &m in &IntraPred::CHECKER_MODES {
                    predict_checker_8x8(&by_b, 0, m, &mut py8);
                    let sad: u64 = (0..64)
                        .map(|i| (sy8[i] - py8[i]).unsigned_abs() as u64)
                        .sum();
                    mode_sads.push((m, sad));
                }
            }
            mode_sads.sort_by_key(|&(_, s)| s);
            mode_sads.truncate(2);

            for &(mode, _) in &mode_sads {
                if mode.is_checker() {
                    predict_checker_8x8(&by_b, 0, mode, &mut py8);
                    predict_checker_8x8(&bco_b, 1, mode, &mut pco8);
                    predict_checker_8x8(&bcg_b, 2, mode, &mut pcg8);
                } else {
                    predict_coarse_block(coarse_ref, 0, x0, y0, 8, mode, &mut py8);
                    predict_coarse_block(coarse_ref, 1, x0, y0, 8, mode, &mut pco8);
                    predict_coarse_block(coarse_ref, 2, x0, y0, 8, mode, &mut pcg8);
                }
                let (resid, sse, rbits) = encode_residual_rd(
                    &sy8,
                    &sco8,
                    &scg8,
                    &py8,
                    &pco8,
                    &pcg8,
                    8,
                    true,
                    cfg_ref,
                    model,
                    qstep,
                    chroma_qstep,
                    lambda,
                    &mut ry8_t,
                    &mut rco8_t,
                    &mut rcg8_t,
                );
                let mode_bits = if has_coarse {
                    model.symbol_bits(CTX_INTRA_ODD, mode as u8)
                } else {
                    model.symbol_bits(CTX_INTRA_EVEN, (mode as u8) - 6)
                };
                let bits = model.symbol_bits(CTX_B8_MODE, 2) + mode_bits + rbits;
                let cost = sse + lambda * bits;
                if best.as_ref().is_none_or(|b| cost < b.4) {
                    best = Some((
                        B8Decision::Intra { mode, resid },
                        ry8_t,
                        rco8_t,
                        rcg8_t,
                        cost,
                    ));
                }
            }

            let (dec_b, oy, oco, ocg, cost_o) = best.unwrap();
            (bx, by, dec_b, oy, oco, ocg, cost_o)
        });
        for (bx, by, dec_b, oy, oco, ocg, cost_o) in odd_results {
            write_block(&mut recon, bx * 8, by * 8, 8, &oy, &oco, &ocg);
            let bi = by * bw + bx;
            ready[bi] = true;
            b8_dec[bi] = Some(dec_b);
            b8_intra_cost[bi] = cost_o;
        }

        // Phase D: Parallel IBC Pass 2B reading from finished Pass 2/3A/3B `recon`!
        let recon_ref = &recon;
        if cfg_ref.enable_ibc && !is_key && !high_churn_fast {
            let mut inter_elig = vec![false; nblocks];
            let mut elig_cnt = 0usize;
            for by in 0..bh {
                for bx in 0..bw {
                    let bi = by * bw + bx;
                    if !matches!(b8_dec[bi], Some(B8Decision::Intra { .. })) {
                        continue;
                    }
                    let is_odd = ((bx + by) & 1) == 1;
                    let safe = if is_odd {
                        true
                    } else {
                        let has_odd_intra_nb = (bx > 0
                            && matches!(
                                b8_dec[by * bw + (bx - 1)],
                                Some(B8Decision::Intra { .. })
                            ))
                            || (bx + 1 < bw
                                && matches!(
                                    b8_dec[by * bw + (bx + 1)],
                                    Some(B8Decision::Intra { .. })
                                ))
                            || (by > 0
                                && matches!(
                                    b8_dec[(by - 1) * bw + bx],
                                    Some(B8Decision::Intra { .. })
                                ))
                            || (by + 1 < bh
                                && matches!(
                                    b8_dec[(by + 1) * bw + bx],
                                    Some(B8Decision::Intra { .. })
                                ));
                        !has_odd_intra_nb
                    };
                    if safe {
                        inter_elig[bi] = true;
                        elig_cnt += 1;
                    }
                }
            }
            if elig_cnt >= 2 {
                let cands = find_inter_ibc_matches(
                    src,
                    recon_ref,
                    &inter_elig,
                    (18.0 * q_px * q_px).min(4096.0),
                );
                if !cands.is_empty() {
                    let mut cfreq: HashMap<(i16, i16), u32> = HashMap::new();
                    for &(_, _, dx, dy) in &cands {
                        *cfreq.entry((dx, dy)).or_insert(0) += 1;
                    }
                    let mut cranked: Vec<((i16, i16), u32)> =
                        cfreq.into_iter().filter(|&(_, c)| c >= 2).collect();
                    cranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    cranked.truncate(MAX_IBC_PALETTE);
                    let cand_pal: Vec<(i16, i16)> = cranked.into_iter().map(|(mv, _)| mv).collect();

                    let b8_intra_cost_ref = &b8_intra_cost;
                    let cand_pal_ref = &cand_pal;
                    let winners: Vec<(usize, usize, i16, i16, Option<ResidPayload>)> =
                        par_map_deterministic(&cands, cfg_threads, 8, |&(bx, by, dx, dy)| {
                            let bi = by * bw + bx;
                            let x0 = bx * 8;
                            let y0 = by * 8;
                            let sx = (x0 as isize + dx as isize) as usize;
                            let sy = (y0 as isize + dy as isize) as usize;
                            let mut sy8 = [0i16; 64];
                            let mut sco8 = [0i16; 64];
                            let mut scg8 = [0i16; 64];
                            read_block(src, x0, y0, 8, &mut sy8, &mut sco8, &mut scg8);
                            let mut py8 = [0i16; 64];
                            let mut pco8 = [0i16; 64];
                            let mut pcg8 = [0i16; 64];
                            read_block(recon_ref, sx, sy, 8, &mut py8, &mut pco8, &mut pcg8);

                            let pal_idx = cand_pal_ref
                                .iter()
                                .position(|&m| m == (dx, dy))
                                .map_or(IBC_CUSTOM_IDX, |i| i as u8);
                            let mv_bits = model.symbol_bits(CTX_B8_MODE, 3)
                                + model.symbol_bits(CTX_IBC_PAL_IDX, pal_idx)
                                + if pal_idx == IBC_CUSTOM_IDX {
                                    cost_mv_comp(model, dx) + cost_mv_comp(model, dy)
                                } else {
                                    0.0
                                };
                            let sse_nr =
                                block_sse_weighted(&sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64);
                            let mut best_cost = if lossless && sse_nr > 0.0 {
                                f64::INFINITY
                            } else {
                                sse_nr + lambda * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 0))
                            };
                            let mut best_resid: Option<ResidPayload> = None;
                            if if lossless {
                                sse_nr > 0.0
                            } else {
                                sse_nr > lambda * 1.5
                            } {
                                let mut ry8_t = [0i16; 64];
                                let mut rco8_t = [0i16; 64];
                                let mut rcg8_t = [0i16; 64];
                                let (resid, sse_r, rbits) = encode_residual_rd(
                                    &sy8,
                                    &sco8,
                                    &scg8,
                                    &py8,
                                    &pco8,
                                    &pcg8,
                                    8,
                                    false,
                                    cfg_ref,
                                    model,
                                    qstep,
                                    chroma_qstep,
                                    lambda,
                                    &mut ry8_t,
                                    &mut rco8_t,
                                    &mut rcg8_t,
                                );
                                let cost_r = sse_r
                                    + lambda
                                        * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 1) + rbits);
                                if cost_r < best_cost {
                                    best_cost = cost_r;
                                    best_resid = Some(resid);
                                }
                            }
                            if best_cost < b8_intra_cost_ref[bi] {
                                Some((bx, by, dx, dy, best_resid))
                            } else {
                                None
                            }
                        })
                        .into_iter()
                        .flatten()
                        .collect();

                    if !winners.is_empty() {
                        let mut wfreq: HashMap<(i16, i16), u32> = HashMap::new();
                        for &(_, _, dx, dy, _) in &winners {
                            *wfreq.entry((dx, dy)).or_insert(0) += 1;
                        }
                        let mut wranked: Vec<((i16, i16), u32)> =
                            wfreq.into_iter().filter(|&(_, c)| c >= 2).collect();
                        wranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        wranked.truncate(MAX_IBC_PALETTE);
                        ibc_palette = wranked.into_iter().map(|(mv, _)| mv).collect();
                        for (bx, by, dx, dy, resid) in winners {
                            let pal_idx = ibc_palette
                                .iter()
                                .position(|&m| m == (dx, dy))
                                .map_or(IBC_CUSTOM_IDX, |i| i as u8);
                            b8_dec[by * bw + bx] = Some(B8Decision::Ibc {
                                pal_idx,
                                dx,
                                dy,
                                resid,
                            });
                        }
                    }
                }
            }
        }
        let ibc_pal_ref = &ibc_palette;
        let key_ibc_outs =
            par_map_deterministic(&pending_ibc, cfg_threads, 8, |&(bx, by, (dx, dy))| {
                let bi = by * bw + bx;
                let x0 = bx * 8;
                let y0 = by * 8;
                let sx = (x0 as isize + dx as isize) as usize;
                let sy = (y0 as isize + dy as isize) as usize;

                let mut sy8 = [0i16; 64];
                let mut sco8 = [0i16; 64];
                let mut scg8 = [0i16; 64];
                read_block(src, x0, y0, 8, &mut sy8, &mut sco8, &mut scg8);

                let mut py8 = [0i16; 64];
                let mut pco8 = [0i16; 64];
                let mut pcg8 = [0i16; 64];
                read_block(recon_ref, sx, sy, 8, &mut py8, &mut pco8, &mut pcg8);

                let pal_idx = ibc_pal_ref
                    .iter()
                    .position(|&m| m == (dx, dy))
                    .map_or(IBC_CUSTOM_IDX, |i| i as u8);
                let mv_bits = model.symbol_bits(CTX_B8_MODE, 3)
                    + model.symbol_bits(CTX_IBC_PAL_IDX, pal_idx)
                    + if pal_idx == IBC_CUSTOM_IDX {
                        cost_mv_comp(model, dx) + cost_mv_comp(model, dy)
                    } else {
                        0.0
                    };

                let sse_nr = block_sse_weighted(&sy8, &sco8, &scg8, &py8, &pco8, &pcg8, 64);
                let cost_nr = if lossless && sse_nr > 0.0 {
                    f64::INFINITY
                } else {
                    sse_nr + lambda * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 0))
                };

                let mut chosen_resid: Option<ResidPayload> = None;
                if if lossless {
                    sse_nr > 0.0
                } else {
                    sse_nr > lambda * 1.5
                } {
                    let mut ry8_t = [0i16; 64];
                    let mut rco8_t = [0i16; 64];
                    let mut rcg8_t = [0i16; 64];
                    let (resid, sse_r, rbits) = encode_residual_rd(
                        &sy8,
                        &sco8,
                        &scg8,
                        &py8,
                        &pco8,
                        &pcg8,
                        8,
                        false,
                        cfg_ref,
                        model,
                        qstep,
                        chroma_qstep,
                        lambda,
                        &mut ry8_t,
                        &mut rco8_t,
                        &mut rcg8_t,
                    );
                    let cost_r =
                        sse_r + lambda * (mv_bits + model.symbol_bits(CTX_HAS_RESID, 1) + rbits);
                    if cost_r < cost_nr {
                        chosen_resid = Some(resid);
                    }
                }

                (
                    bi,
                    B8Decision::Ibc {
                        pal_idx,
                        dx,
                        dy,
                        resid: chosen_resid,
                    },
                )
            });
        for (bi, dec_b) in key_ibc_outs {
            b8_dec[bi] = Some(dec_b);
        }

        // 5. Assemble FramePlan, prune unused coarse tiles, and tally breakdown.
        let mut coarse_needed = vec![false; if has_coarse { c_cols * c_rows } else { 0 }];
        let mark_coarse_halo = |needed: &mut [bool], bx: usize, by: usize| {
            if needed.is_empty() {
                return;
            }
            let cy0 = by.saturating_sub(1);
            let cy1 = (by + 1).min(bh - 1);
            let cx0 = bx.saturating_sub(1);
            let cx1 = (bx + 1).min(bw - 1);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    needed[(cy / 8) * c_cols + (cx / 8)] = true;
                }
            }
        };
        let mut breakdown = FrameModeBreakdown {
            global_mvs: global_mvs.clone(),
            ..Default::default()
        };
        let mut sb32s = Vec::with_capacity(total_sbs);
        for sby in 0..sb_rows {
            for sbx in 0..sb_cols {
                if let Some(sb) = sb_fast[sby * sb_cols + sbx].take() {
                    match &sb {
                        Sb32Decision::SkipZero => breakdown.sb32_skip += 1,
                        Sb32Decision::SkipGolden => breakdown.sb32_golden += 1,
                        Sb32Decision::InterGlobalSkip(_) => breakdown.sb32_global += 1,
                        Sb32Decision::Inter { resid, .. } => {
                            breakdown.sb32_inter += 1;
                            if let Some(r) = resid {
                                tally_chroma(&mut breakdown, r.chroma_mode);
                            }
                        }
                        Sb32Decision::Intra { resid, .. } => {
                            breakdown.sb32_intra += 1;
                            tally_chroma(&mut breakdown, resid.chroma_mode);
                            if has_coarse {
                                for dy in 0..4 {
                                    for dx in 0..4 {
                                        if sby * 4 + dy < bh && sbx * 4 + dx < bw {
                                            mark_coarse_halo(
                                                &mut coarse_needed,
                                                sbx * 4 + dx,
                                                sby * 4 + dy,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Sb32Decision::Solid(_) => breakdown.sb32_solid += 1,
                        Sb32Decision::Split16(_) => {}
                    }
                    sb32s.push(sb);
                    continue;
                }
                let mut mbs = Vec::with_capacity(4);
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
                        let mi = (by0 / 2) * mb_cols + (bx0 / 2);
                        if let Some(mb) = mb_dec[mi].take() {
                            match &mb {
                                Mb16Decision::SkipZero | Mb16Decision::SkipGolden => {
                                    breakdown.mb16_skip += 1
                                }
                                Mb16Decision::Inter { resid, .. } => {
                                    breakdown.mb16_inter += 1;
                                    if let Some(r) = resid {
                                        tally_chroma(&mut breakdown, r.chroma_mode);
                                    }
                                }
                                Mb16Decision::Intra { resid, .. } => {
                                    breakdown.mb16_intra += 1;
                                    tally_chroma(&mut breakdown, resid.chroma_mode);
                                    if has_coarse {
                                        for dy in 0..2 {
                                            for dx in 0..2 {
                                                if by0 + dy < bh && bx0 + dx < bw {
                                                    mark_coarse_halo(
                                                        &mut coarse_needed,
                                                        bx0 + dx,
                                                        by0 + dy,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                Mb16Decision::Solid(_) => breakdown.mb16_solid += 1,
                                Mb16Decision::Split8(_) => {}
                            }
                            mbs.push(mb);
                        } else {
                            let mut b8s = Vec::with_capacity(4);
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
                                    let b8 =
                                        b8_dec[by * bw + bx].take().expect("every 8x8 decided");
                                    match &b8 {
                                        B8Decision::SkipZero | B8Decision::SkipGolden => {
                                            breakdown.b8_skip += 1
                                        }
                                        B8Decision::Inter { resid, .. } => {
                                            breakdown.b8_inter += 1;
                                            if let Some(r) = resid {
                                                tally_chroma(&mut breakdown, r.chroma_mode);
                                            }
                                        }
                                        B8Decision::Intra { mode, resid } => {
                                            if mode.is_checker() {
                                                breakdown.b8_intra_checker += 1;
                                            } else {
                                                breakdown.b8_intra_coarse += 1;
                                            }
                                            tally_chroma(&mut breakdown, resid.chroma_mode);
                                            if has_coarse {
                                                mark_coarse_halo(&mut coarse_needed, bx, by);
                                            }
                                        }
                                        B8Decision::Ibc { resid, .. } => {
                                            breakdown.b8_ibc += 1;
                                            if let Some(r) = resid {
                                                tally_chroma(&mut breakdown, r.chroma_mode);
                                            }
                                        }
                                        B8Decision::Cache { resid, .. } => {
                                            breakdown.b8_cache += 1;
                                            if let Some(r) = resid {
                                                tally_chroma(&mut breakdown, r.chroma_mode);
                                            }
                                        }
                                        B8Decision::Palette(_) => breakdown.b8_palette += 1,
                                    }
                                    b8s.push(b8);
                                }
                            }
                            mbs.push(Mb16Decision::Split8(b8s));
                        }
                    }
                }
                sb32s.push(Sb32Decision::Split16(mbs));
            }
        }
        let mut eff_has_coarse = has_coarse;
        if has_coarse {
            if !is_key && !coarse_needed.iter().any(|&b| b) {
                eff_has_coarse = false;
                coarse_tiles.clear();
            } else {
                for (i, ct) in coarse_tiles.iter_mut().enumerate() {
                    if !coarse_needed[i] {
                        ct.active = false;
                        ct.y = CoeffBlock::empty(8);
                        ct.co = CoeffBlock::empty(8);
                        ct.cg = CoeffBlock::empty(8);
                    }
                }
            }
        }

        // 5B. Smart 6-slot DPB refresh policy (retains distinct subpixel phases & recent history!)
        let refresh_mask: u8 = if is_key {
            (1u8 << NUM_REFS) - 1
        } else if sb_changed_count == 0 {
            0
        } else {
            let mut mask = 1u8; // Always refresh slot 0 (LAST) on any non-static frame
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
                    // Exact integer match against LAST -> refresh the phase slot LAST belongs to!
                    let s = self.last_stream_slot;
                    mask |= 1u8 << s;
                    self.ref_last_used[s] = self.frame_index as u64;
                }
            } else if sb_changed_count * 12 >= total_sbs {
                // Significant motion with no exact-int match (new subpixel phase or cut):
                // pick duplicate slot first, otherwise LRU slot in 1..GOLDEN_REF!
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
        };

        // Collapse uniform 2x2 quads of 32x32 SBs into lossless 64x64 superblocks!
        let sb64_cols = sb_cols.div_ceil(2);
        let sb64_rows = sb_rows.div_ceil(2);
        let mut sb32_slots: Vec<Option<Sb32Decision>> = sb32s.into_iter().map(Some).collect();
        let mut sb64s = Vec::with_capacity(sb64_cols * sb64_rows);
        for sb64y in 0..sb64_rows {
            for sb64x in 0..sb64_cols {
                let mut children: Vec<Sb32Decision> = Vec::with_capacity(4);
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
                        children.push(sb32_slots[sby * sb_cols + sbx].take().unwrap());
                    }
                }
                let collapsed = match &children[0] {
                    Sb32Decision::SkipZero
                        if children.iter().all(|c| matches!(c, Sb32Decision::SkipZero)) =>
                    {
                        Some(Sb64Decision::SkipZero)
                    }
                    Sb32Decision::SkipGolden
                        if children
                            .iter()
                            .all(|c| matches!(c, Sb32Decision::SkipGolden)) =>
                    {
                        Some(Sb64Decision::SkipGolden)
                    }
                    Sb32Decision::InterGlobalSkip(gi)
                        if children
                            .iter()
                            .all(|c| matches!(c, Sb32Decision::InterGlobalSkip(g) if g == gi)) =>
                    {
                        Some(Sb64Decision::InterGlobalSkip(*gi))
                    }
                    Sb32Decision::Solid(col)
                        if children
                            .iter()
                            .all(|c| matches!(c, Sb32Decision::Solid(c2) if c2 == col)) =>
                    {
                        Some(Sb64Decision::Solid(*col))
                    }
                    _ => None,
                };
                if let Some(sb64) = collapsed {
                    sb64s.push(sb64);
                } else {
                    sb64s.push(Sb64Decision::Split32(children));
                }
            }
        }

        let mut plan = FramePlan {
            width: w,
            height: h,
            has_coarse: eff_has_coarse,
            filter_mode: FilterMode::None,
            qstep,
            chroma_qstep,
            global_mvs,
            ibc_palette,
            coarse_tiles,
            sb64s,
        };

        // 6. Pick optimal parallel post-filter mode by exact frame weighted MSE!
        // Reconstruct unfiltered canvas once, then test filter modes on clones (parallel across modes).
        let (unfiltered_recon, cache_inserts, allow_filter) =
            reconstruct_plan_unfiltered(&plan, &ref_views, &self.cache)
                .expect("encoder plan must reconstruct cleanly");
        let mut best_recon = unfiltered_recon;
        let mut best_fm = FilterMode::None;
        if self.config.enable_postfilter && qstep >= 16 {
            let mut best_sse = frame_sse_weighted(src, &best_recon);
            let filter_cands = [FilterMode::DeblockOnly, FilterMode::DeblockAndDering];
            let base_ref = &best_recon;
            let allow_ref = &allow_filter;
            let cand_res = par_map_deterministic(&filter_cands, cfg_threads, 1, |&fm| {
                let mut cand = base_ref.clone();
                apply_postfilter(&mut cand, allow_ref, plan.qstep, fm);
                let sse = frame_sse_weighted(src, &cand);
                (fm, cand, sse)
            });
            for (fm, cand_recon, sse) in cand_res {
                if sse < best_sse * 0.999 {
                    best_sse = sse;
                    best_recon = cand_recon;
                    best_fm = fm;
                }
            }
            plan.filter_mode = best_fm;
            breakdown.filter_mode = best_fm as u8;
        }

        // 7. Serialize Frame Header + 32-lane Interleaved rANS Stream + exact bit breakdown
        let (tokens, spans) = emit_plan_tokens(&plan, true);
        let (rans_bytes, active_model, next_priors) =
            encode_tokens(&tokens, &ALPHABET_SIZES, &self.rans_priors);
        if let Some(sp) = spans {
            let sum_bits = |indices: &[usize]| -> f64 {
                indices
                    .iter()
                    .map(|&idx| {
                        let t = tokens[idx];
                        active_model.symbol_bits(t.ctx as usize, t.sym)
                    })
                    .sum()
            };
            breakdown.bits_coarse = (0..sp.coarse_end)
                .map(|idx| active_model.symbol_bits(tokens[idx].ctx as usize, tokens[idx].sym))
                .sum();
            breakdown.bits_modes = sum_bits(&sp.modes_idx);
            breakdown.bits_mvs = sum_bits(&sp.mvs_idx);
            breakdown.bits_luma = sum_bits(&sp.luma_idx);
            breakdown.bits_chroma = sum_bits(&sp.chroma_idx);
            breakdown.bits_pal = sum_bits(&sp.pal_idx);
        }
        self.rans_priors = next_priors;

        let header_bytes = 16 + plan.global_mvs.len() * 5 + plan.ibc_palette.len() * 4;
        let mut bytes = Vec::with_capacity(header_bytes + rans_bytes.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(w as u16).to_le_bytes());
        bytes.extend_from_slice(&(h as u16).to_le_bytes());
        let flags =
            u8::from(is_key) | ((plan.filter_mode as u8) << 1) | (u8::from(eff_has_coarse) << 3);
        bytes.push(flags);
        bytes.push(refresh_mask);
        bytes.extend_from_slice(&(qstep as u16).to_le_bytes());
        bytes.extend_from_slice(&(chroma_qstep as u16).to_le_bytes());
        bytes.push(plan.global_mvs.len() as u8);
        for &(ridx, gx, gy) in &plan.global_mvs {
            bytes.push(ridx);
            bytes.extend_from_slice(&gx.to_le_bytes());
            bytes.extend_from_slice(&gy.to_le_bytes());
        }
        bytes.push(plan.ibc_palette.len() as u8);
        for &(dx, dy) in &plan.ibc_palette {
            bytes.extend_from_slice(&dx.to_le_bytes());
            bytes.extend_from_slice(&dy.to_le_bytes());
        }
        bytes.extend_from_slice(&rans_bytes);

        let payload_est_bytes = ((breakdown.bits_coarse
            + breakdown.bits_modes
            + breakdown.bits_mvs
            + breakdown.bits_luma
            + breakdown.bits_chroma
            + breakdown.bits_pal)
            / 8.0) as usize;
        breakdown.bytes_overhead = bytes.len().saturating_sub(payload_est_bytes);

        // 8. Deterministic end-of-frame state update (identical on decoder!)
        if self.config.enable_patch_cache {
            for (x0, y0) in cache_inserts {
                self.cache.maybe_insert(&best_recon, x0, y0, true);
            }
        }
        let fid = self.frame_index as u64 + 1;
        for r in 0..NUM_REFS {
            if (refresh_mask & (1u8 << r)) != 0 {
                self.refs[r] = Some(best_recon.clone());
                self.ref_srcs[r] = Some(src.clone());
                self.ref_ids[r] = fid;
            }
        }
        self.frame_index += 1;

        FrameResult {
            bytes,
            recon: best_recon,
            breakdown,
        }
    }

    /// Dynamically adjust quantizer index (`1..=63`) between frames for rate control.
    #[inline]
    pub fn set_q(&mut self, q: u8) {
        self.config.q = q.clamp(1, 63);
    }
}

fn tally_chroma(b: &mut FrameModeBreakdown, cm: ChromaMode) {
    match cm {
        ChromaMode::Zero => b.chroma_zero += 1,
        ChromaMode::Sub420 => b.chroma_420 += 1,
        ChromaMode::Full444 => b.chroma_444 += 1,
    }
}

/// Stateful video sequence decoder (100% bit-exact mirror of `EncoderSession`, `INV-6` checked).
pub struct DecoderSession {
    refs: [Option<YCoCgFrame>; NUM_REFS],
    cache: PatchCache,
    rans_priors: RansModel,
    update_cache: bool,
    expected_dims: Option<(usize, usize)>,
}

impl Default for DecoderSession {
    fn default() -> Self {
        Self::new(true)
    }
}

impl DecoderSession {
    pub fn new(enable_patch_cache: bool) -> Self {
        Self {
            refs: std::array::from_fn(|_| None),
            cache: PatchCache::new(),
            rans_priors: default_rans_model(),
            update_cache: enable_patch_cache,
            expected_dims: None,
        }
    }

    /// Create a region-size-capped decoder (`INV-6`): rejects any frame header whose `(width, height)`
    /// differs from `(expected_w, expected_h)` before allocating or mutating state.
    pub fn new_capped(
        enable_patch_cache: bool,
        expected_w: u32,
        expected_h: u32,
    ) -> Result<Self, &'static str> {
        if expected_w == 0 || expected_h == 0 || expected_w > 16384 || expected_h > 16384 {
            return Err("invalid expected region dimensions");
        }
        Ok(Self {
            refs: std::array::from_fn(|_| None),
            cache: PatchCache::new(),
            rans_priors: default_rans_model(),
            update_cache: enable_patch_cache,
            expected_dims: Some((expected_w as usize, expected_h as usize)),
        })
    }

    /// Reset all temporal references, glyph cache, and rANS priors while preserving `expected_dims`.
    pub fn reset(&mut self) {
        self.refs.fill(None);
        self.cache.reset();
        self.rans_priors = default_rans_model();
    }

    /// Decode a `GSC4` frame into strided `BGRA8` (`dst_row_bytes >= width * 4`), returning `Ok(is_key)`.
    pub fn decode_frame_bgra_strided(
        &mut self,
        data: &[u8],
        dst: &mut [u8],
        dst_row_bytes: usize,
    ) -> Result<bool, &'static str> {
        let recon = self.decode_frame(data)?;
        let is_key = (data[8] & 1) != 0;
        recon.write_bgra_strided(dst, dst_row_bytes)?;
        Ok(is_key)
    }

    pub fn decode_frame(&mut self, data: &[u8]) -> Result<YCoCgFrame, &'static str> {
        if data.len() < 16 {
            return Err("frame too short");
        }
        if &data[0..4] != MAGIC {
            return Err("bad GSC4 magic");
        }
        let width = u16::from_le_bytes([data[4], data[5]]) as usize;
        let height = u16::from_le_bytes([data[6], data[7]]) as usize;
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("invalid frame dimensions");
        }
        if let Some((ew, eh)) = self.expected_dims
            && (width != ew || height != eh)
        {
            return Err("frame dimensions do not match VIDEO_START region");
        }
        let flags = data[8];
        let is_key = (flags & 1) != 0;
        let filter_mode = FilterMode::from_u8((flags >> 1) & 3)?;
        let has_coarse = (flags & 8) != 0;
        let refresh_mask = data[9];
        let qstep = u16::from_le_bytes([data[10], data[11]]) as i32;
        let chroma_qstep = u16::from_le_bytes([data[12], data[13]]) as i32;
        if qstep == 0 || chroma_qstep == 0 {
            return Err("zero qstep");
        }
        let mut pos = 14usize;
        let num_gmvs = data[pos] as usize;
        pos += 1;
        if num_gmvs > MAX_GLOBAL_MVS || pos + num_gmvs * 5 + 1 > data.len() {
            return Err("invalid global_mvs header");
        }
        let mut global_mvs = Vec::with_capacity(num_gmvs);
        for _ in 0..num_gmvs {
            let ridx = data[pos];
            if (ridx as usize) >= NUM_REFS {
                return Err("global mv ref_idx out of bounds");
            }
            let gx = i16::from_le_bytes([data[pos + 1], data[pos + 2]]);
            let gy = i16::from_le_bytes([data[pos + 3], data[pos + 4]]);
            pos += 5;
            global_mvs.push((ridx, gx, gy));
        }
        let num_ibc_pal = data[pos] as usize;
        pos += 1;
        if num_ibc_pal > MAX_IBC_PALETTE || pos + num_ibc_pal * 4 > data.len() {
            return Err("invalid ibc_palette header");
        }
        let mut ibc_palette = Vec::with_capacity(num_ibc_pal);
        for _ in 0..num_ibc_pal {
            let dx = i16::from_le_bytes([data[pos], data[pos + 1]]);
            let dy = i16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            pos += 4;
            ibc_palette.push((dx, dy));
        }

        if is_key {
            self.cache.reset();
            self.rans_priors = default_rans_model();
            self.refs.fill(None);
        } else if let Some(prev) = &self.refs[0] {
            if prev.width != width || prev.height != height {
                return Err("inter frame size mismatch");
            }
        } else {
            return Err("inter frame without key frame");
        }

        let mut dec = RansDecoder::new(data, &mut pos, &ALPHABET_SIZES, &self.rans_priors)?;
        if pos != data.len() {
            return Err("trailing bytes after rans stream");
        }
        let plan = parse_plan_tokens(
            &mut dec,
            width,
            height,
            is_key,
            has_coarse,
            filter_mode,
            qstep,
            chroma_qstep,
            global_mvs,
            ibc_palette,
        )?;
        dec.finish()?;

        let ref_views: [Option<&YCoCgFrame>; NUM_REFS] =
            std::array::from_fn(|r| self.refs[r].as_ref());
        let (recon, cache_inserts) = reconstruct_plan(&plan, &ref_views, &self.cache)?;
        self.rans_priors = dec.next_priors;
        if self.update_cache {
            for (x0, y0) in cache_inserts {
                self.cache.maybe_insert(&recon, x0, y0, false);
            }
        }
        for (r, slot) in self.refs.iter_mut().enumerate() {
            if (refresh_mask & (1u8 << r)) != 0 {
                *slot = Some(recon.clone());
            }
        }
        Ok(recon)
    }
}

/// Visual coding-mode classification at `8x8` block granularity for `gpu-codec-bench --dump-modes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockVisKind {
    SkipZero = 0,
    SkipGolden = 1,
    GlobalSkip = 2,
    InterNoResid = 3,
    InterResid = 4,
    Solid = 5,
    Palette = 6,
    Ibc = 7,
    Cache = 8,
    IntraCoarse = 9,
    IntraChecker = 10,
}

impl BlockVisKind {
    /// Signature `(R, G, B)` tint and blend weight (`0..=256`, where `0` = pure desaturated luma).
    #[inline]
    pub const fn tint(self) -> (u8, u8, u8, u16) {
        match self {
            Self::SkipZero => (0, 0, 0, 0),
            Self::SkipGolden => (255, 195, 40, 128),
            Self::GlobalSkip => (40, 215, 235, 128),
            Self::InterNoResid => (80, 150, 255, 116),
            Self::InterResid => (45, 95, 245, 140),
            Self::Solid => (175, 95, 255, 128),
            Self::Palette => (40, 225, 95, 136),
            Self::Ibc => (245, 70, 195, 136),
            Self::Cache => (215, 240, 45, 136),
            Self::IntraCoarse => (255, 145, 40, 136),
            Self::IntraChecker => (255, 75, 75, 136),
        }
    }
}

/// Per-`8x8`-block mode & partition metadata for `--dump-modes` visualization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockModeCell {
    pub kind: BlockVisKind,
    /// Block size in pixels (`8`, `16`, `32`, or `64`).
    pub block_size: u8,
    /// Bit 0 = top boundary of coded block, bit 1 = left boundary of coded block.
    pub edge_mask: u8,
}

/// Decoded `8x8`-grid mode map of a single `GSC4` frame.
#[derive(Clone, Debug)]
pub struct FrameModeMap {
    pub width: usize,
    pub height: usize,
    pub bw: usize,
    pub bh: usize,
    pub is_key: bool,
    pub qstep: i32,
    pub cells: Vec<BlockModeCell>,
}

/// Lightweight token-only `GSC4` mode parser (tracks inter-frame rANS priors without allocating
/// or reconstructing `YCoCgFrame` DPB slots, suitable alongside `--metal` in `gpu-codec-bench`).
pub struct ModeParserSession {
    rans_priors: RansModel,
    dims: Option<(usize, usize)>,
}

impl Default for ModeParserSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ModeParserSession {
    pub fn new() -> Self {
        Self {
            rans_priors: default_rans_model(),
            dims: None,
        }
    }

    pub fn parse_frame_modes(&mut self, data: &[u8]) -> Result<FrameModeMap, &'static str> {
        if data.len() < 16 {
            return Err("frame too short");
        }
        if &data[0..4] != MAGIC {
            return Err("bad GSC4 magic");
        }
        let width = u16::from_le_bytes([data[4], data[5]]) as usize;
        let height = u16::from_le_bytes([data[6], data[7]]) as usize;
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("invalid frame dimensions");
        }
        let flags = data[8];
        let is_key = (flags & 1) != 0;
        let filter_mode = FilterMode::from_u8((flags >> 1) & 3)?;
        let has_coarse = (flags & 8) != 0;
        let qstep = u16::from_le_bytes([data[10], data[11]]) as i32;
        let chroma_qstep = u16::from_le_bytes([data[12], data[13]]) as i32;
        if qstep == 0 || chroma_qstep == 0 {
            return Err("zero qstep");
        }
        let mut pos = 14usize;
        let num_gmvs = data[pos] as usize;
        pos += 1;
        if num_gmvs > MAX_GLOBAL_MVS || pos + num_gmvs * 5 + 1 > data.len() {
            return Err("invalid global_mvs header");
        }
        let mut global_mvs = Vec::with_capacity(num_gmvs);
        for _ in 0..num_gmvs {
            let ridx = data[pos];
            if (ridx as usize) >= NUM_REFS {
                return Err("global mv ref_idx out of bounds");
            }
            let gx = i16::from_le_bytes([data[pos + 1], data[pos + 2]]);
            let gy = i16::from_le_bytes([data[pos + 3], data[pos + 4]]);
            pos += 5;
            global_mvs.push((ridx, gx, gy));
        }
        let num_ibc_pal = data[pos] as usize;
        pos += 1;
        if num_ibc_pal > MAX_IBC_PALETTE || pos + num_ibc_pal * 4 > data.len() {
            return Err("invalid ibc_palette header");
        }
        let mut ibc_palette = Vec::with_capacity(num_ibc_pal);
        for _ in 0..num_ibc_pal {
            let dx = i16::from_le_bytes([data[pos], data[pos + 1]]);
            let dy = i16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            pos += 4;
            ibc_palette.push((dx, dy));
        }

        if is_key {
            self.rans_priors = default_rans_model();
            self.dims = Some((width, height));
        } else if self.dims != Some((width, height)) {
            return Err("inter frame without matching key frame");
        }

        let mut dec = RansDecoder::new(data, &mut pos, &ALPHABET_SIZES, &self.rans_priors)?;
        if pos != data.len() {
            return Err("trailing bytes after rans stream");
        }
        let plan = parse_plan_tokens(
            &mut dec,
            width,
            height,
            is_key,
            has_coarse,
            filter_mode,
            qstep,
            chroma_qstep,
            global_mvs,
            ibc_palette,
        )?;
        dec.finish()?;
        self.rans_priors = dec.next_priors;

        Ok(build_frame_mode_map(&plan, is_key))
    }
}

fn build_frame_mode_map(plan: &FramePlan, is_key: bool) -> FrameModeMap {
    let bw = plan.width.div_ceil(8);
    let bh = plan.height.div_ceil(8);
    let sb_cols = bw.div_ceil(4);
    let sb_rows = bh.div_ceil(4);
    let sb64_cols = sb_cols.div_ceil(2);
    let sb64_rows = sb_rows.div_ceil(2);

    let mut cells = vec![
        BlockModeCell {
            kind: BlockVisKind::SkipZero,
            block_size: 8,
            edge_mask: 0,
        };
        bw * bh
    ];

    let mut fill_cells = |bx0: usize, by0: usize, span: usize, kind: BlockVisKind, size_px: u8| {
        let max_dy = span.min(bh.saturating_sub(by0));
        let max_dx = span.min(bw.saturating_sub(bx0));
        for dy in 0..max_dy {
            for dx in 0..max_dx {
                let edge_mask = u8::from(dy == 0) | (u8::from(dx == 0) << 1);
                cells[(by0 + dy) * bw + (bx0 + dx)] = BlockModeCell {
                    kind,
                    block_size: size_px,
                    edge_mask,
                };
            }
        }
    };

    let intra_kind = |mode: IntraPred| -> BlockVisKind {
        if (mode as u8) <= 5 {
            BlockVisKind::IntraCoarse
        } else {
            BlockVisKind::IntraChecker
        }
    };

    let mut sb64_i = 0usize;
    for sb64y in 0..sb64_rows {
        for sb64x in 0..sb64_cols {
            let sb64 = &plan.sb64s[sb64_i];
            sb64_i += 1;
            let bx64 = sb64x * 8;
            let by64 = sb64y * 8;
            let sbs = match sb64 {
                Sb64Decision::SkipZero => {
                    fill_cells(bx64, by64, 8, BlockVisKind::SkipZero, 64);
                    continue;
                }
                Sb64Decision::SkipGolden => {
                    fill_cells(bx64, by64, 8, BlockVisKind::SkipGolden, 64);
                    continue;
                }
                Sb64Decision::InterGlobalSkip(_) => {
                    fill_cells(bx64, by64, 8, BlockVisKind::GlobalSkip, 64);
                    continue;
                }
                Sb64Decision::Solid(_) => {
                    fill_cells(bx64, by64, 8, BlockVisKind::Solid, 64);
                    continue;
                }
                Sb64Decision::Split32(sbs) => sbs,
            };

            let mut sb_i = 0usize;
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
                    let sb = &sbs[sb_i];
                    sb_i += 1;
                    let bx_sb = sbx * 4;
                    let by_sb = sby * 4;
                    match sb {
                        Sb32Decision::SkipZero => {
                            fill_cells(bx_sb, by_sb, 4, BlockVisKind::SkipZero, 32);
                        }
                        Sb32Decision::SkipGolden => {
                            fill_cells(bx_sb, by_sb, 4, BlockVisKind::SkipGolden, 32);
                        }
                        Sb32Decision::InterGlobalSkip(_) => {
                            fill_cells(bx_sb, by_sb, 4, BlockVisKind::GlobalSkip, 32);
                        }
                        Sb32Decision::Inter { resid, .. } => {
                            let k = if resid.is_some() {
                                BlockVisKind::InterResid
                            } else {
                                BlockVisKind::InterNoResid
                            };
                            fill_cells(bx_sb, by_sb, 4, k, 32);
                        }
                        Sb32Decision::Intra { mode, .. } => {
                            fill_cells(bx_sb, by_sb, 4, intra_kind(*mode), 32);
                        }
                        Sb32Decision::Solid(_) => {
                            fill_cells(bx_sb, by_sb, 4, BlockVisKind::Solid, 32);
                        }
                        Sb32Decision::Split16(mbs) => {
                            let mut mb_i = 0usize;
                            for my in 0..2 {
                                let by0 = by_sb + my * 2;
                                if by0 >= bh {
                                    continue;
                                }
                                for mx in 0..2 {
                                    let bx0 = bx_sb + mx * 2;
                                    if bx0 >= bw {
                                        continue;
                                    }
                                    let mb = &mbs[mb_i];
                                    mb_i += 1;
                                    match mb {
                                        Mb16Decision::SkipZero => {
                                            fill_cells(bx0, by0, 2, BlockVisKind::SkipZero, 16);
                                        }
                                        Mb16Decision::SkipGolden => {
                                            fill_cells(bx0, by0, 2, BlockVisKind::SkipGolden, 16);
                                        }
                                        Mb16Decision::Inter { resid, .. } => {
                                            let k = if resid.is_some() {
                                                BlockVisKind::InterResid
                                            } else {
                                                BlockVisKind::InterNoResid
                                            };
                                            fill_cells(bx0, by0, 2, k, 16);
                                        }
                                        Mb16Decision::Intra { mode, .. } => {
                                            fill_cells(bx0, by0, 2, intra_kind(*mode), 16);
                                        }
                                        Mb16Decision::Solid(_) => {
                                            fill_cells(bx0, by0, 2, BlockVisKind::Solid, 16);
                                        }
                                        Mb16Decision::Split8(b8s) => {
                                            let mut b_i = 0usize;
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
                                                    let b8 = &b8s[b_i];
                                                    b_i += 1;
                                                    let k = match b8 {
                                                        B8Decision::SkipZero => {
                                                            BlockVisKind::SkipZero
                                                        }
                                                        B8Decision::SkipGolden => {
                                                            BlockVisKind::SkipGolden
                                                        }
                                                        B8Decision::Inter { resid, .. } => {
                                                            if resid.is_some() {
                                                                BlockVisKind::InterResid
                                                            } else {
                                                                BlockVisKind::InterNoResid
                                                            }
                                                        }
                                                        B8Decision::Intra { mode, .. } => {
                                                            intra_kind(*mode)
                                                        }
                                                        B8Decision::Ibc { .. } => BlockVisKind::Ibc,
                                                        B8Decision::Cache { .. } => {
                                                            BlockVisKind::Cache
                                                        }
                                                        B8Decision::Palette(_) => {
                                                            BlockVisKind::Palette
                                                        }
                                                    };
                                                    fill_cells(bx, by, 1, k, 8);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    FrameModeMap {
        width: plan.width,
        height: plan.height,
        bw,
        bh,
        is_key,
        qstep: plan.qstep,
        cells,
    }
}

/// Render a `BGRA8` visual mode-and-partition overlay over `decoded_bgra` (`gpu-codec-bench --dump-modes`).
pub fn render_mode_overlay_bgra(decoded_bgra: &[u8], map: &FrameModeMap) -> Vec<u8> {
    let w = map.width;
    let h = map.height;
    assert_eq!(decoded_bgra.len(), w * h * 4);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        let by = y / 8;
        let ly = y & 7;
        for x in 0..w {
            let bx = x / 8;
            let lx = x & 7;
            let cell = map.cells[by * map.bw + bx];
            let i = (y * w + x) * 4;
            let b = decoded_bgra[i] as u16;
            let g = decoded_bgra[i + 1] as u16;
            let r = decoded_bgra[i + 2] as u16;
            let luma = (77 * r + 150 * g + 29 * b) >> 8;

            let (tr, tg, tb, alpha) = cell.kind.tint();
            let (mut or, mut og, mut ob) = if alpha == 0 {
                let dim = ((luma * 145) >> 8) + 28;
                (dim as u8, dim as u8, dim as u8)
            } else {
                let inv = 256 - alpha;
                (
                    ((luma * inv + tr as u16 * alpha) >> 8) as u8,
                    ((luma * inv + tg as u16 * alpha) >> 8) as u8,
                    ((luma * inv + tb as u16 * alpha) >> 8) as u8,
                )
            };

            let on_edge =
                (ly == 0 && (cell.edge_mask & 1) != 0) || (lx == 0 && (cell.edge_mask & 2) != 0);
            if on_edge && (cell.kind != BlockVisKind::SkipZero || cell.block_size == 64) {
                let boost: u16 = match cell.block_size {
                    64 => 210,
                    32 => 185,
                    16 => 160,
                    _ => 135,
                };
                if alpha == 0 {
                    or = or.saturating_add(18);
                    og = og.saturating_add(18);
                    ob = ob.saturating_add(18);
                } else {
                    or = ((or as u16 * (256 - boost) + tr as u16 * boost) >> 8) as u8;
                    og = ((og as u16 * (256 - boost) + tg as u16 * boost) >> 8) as u8;
                    ob = ((ob as u16 * (256 - boost) + tb as u16 * boost) >> 8) as u8;
                }
            }

            out[i] = ob;
            out[i + 1] = og;
            out[i + 2] = or;
            out[i + 3] = 255;
        }
    }
    out
}

/// Render a `BGRA8` per-`64x64`-tile perceptual tier & distortion heatmap over `decoded_bgra`
/// (`0` exact = clean untinted luma, `1..=PERCEPTUAL_TIER2_MAX_SCORE` Tier 2 = cool teal,
/// Tier 1C mild = yellow, Tier 1B moderate = orange, Tier 1A severe = crimson).
pub fn render_tile64_error_heatmap_bgra(
    decoded_bgra: &[u8],
    width: usize,
    height: usize,
    stats: &[crate::color::Tile64Stats],
) -> Vec<u8> {
    use crate::color::{
        PERCEPTUAL_TIER1A_MIN_SCORE, PERCEPTUAL_TIER1B_MIN_SCORE, PERCEPTUAL_TIER2_MAX_SCORE,
        TILE64_SIZE,
    };
    assert_eq!(decoded_bgra.len(), width * height * 4);
    let tcols = width.div_ceil(TILE64_SIZE);
    let mut out = vec![0u8; width * height * 4];
    for y in 0..height {
        let ty = y / TILE64_SIZE;
        let ly = y % TILE64_SIZE;
        for x in 0..width {
            let tx = x / TILE64_SIZE;
            let lx = x % TILE64_SIZE;
            let sc = stats[ty * tcols + tx].score;
            let i = (y * width + x) * 4;
            let b = decoded_bgra[i] as u16;
            let g = decoded_bgra[i + 1] as u16;
            let r = decoded_bgra[i + 2] as u16;
            let luma = (77 * r + 150 * g + 29 * b) >> 8;

            let (tr, tg, tb, alpha): (u8, u8, u8, u16) = if sc == 0 {
                (50, 210, 100, 28) // exact: near-pure clean luma with subtle green wash
            } else if sc <= PERCEPTUAL_TIER2_MAX_SCORE {
                (45, 195, 220, 88) // Tier 2: perceptually transparent cool teal
            } else if sc <= PERCEPTUAL_TIER1B_MIN_SCORE {
                (245, 215, 45, 124) // Tier 1C: mild visible error (yellow)
            } else if sc <= PERCEPTUAL_TIER1A_MIN_SCORE {
                (255, 130, 35, 144) // Tier 1B: moderate visible error (orange)
            } else {
                (250, 45, 60, 164) // Tier 1A: severe visible error (crimson)
            };

            let on_tile_grid = ly == 0 || lx == 0;
            let eff_alpha = if on_tile_grid {
                (alpha + 64).min(230)
            } else {
                alpha
            };
            let inv = 256 - eff_alpha;
            out[i] = ((luma * inv + tb as u16 * eff_alpha) >> 8) as u8;
            out[i + 1] = ((luma * inv + tg as u16 * eff_alpha) >> 8) as u8;
            out[i + 2] = ((luma * inv + tr as u16 * eff_alpha) >> 8) as u8;
            out[i + 3] = 255;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::score_bgra;

    fn make_synthetic_screen_frame(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        let scroll = frame_idx * 4;
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let (r, g, b) = if x >= w / 2 && y >= h / 2 {
                    let rx = ((x - w / 2) * 255 / (w / 2).max(1)) as u8;
                    let ry = (((y - h / 2 + scroll) % (h / 2).max(1)) * 255 / (h / 2).max(1)) as u8;
                    (rx, ry, ((rx as u16 + ry as u16) / 2) as u8)
                } else {
                    let gx = x % 14;
                    let gy = (y + scroll) % 20;
                    if (gx == 2 || gx == 10) && (4..16).contains(&gy) {
                        (240, 180, 90)
                    } else if gy == 10 && (2..=10).contains(&gx) {
                        (120, 220, 255)
                    } else {
                        (24, 26, 32)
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
    fn sequence_encode_decode_is_bit_exact_and_high_quality() {
        let (w, h) = (160, 112);
        for q in [12u8, 24, 36] {
            let cfg = EncoderConfig {
                q,
                ..Default::default()
            };
            let mut enc = EncoderSession::new(cfg.clone());
            let mut dec = DecoderSession::new(cfg.enable_patch_cache);
            for f in 0..5 {
                let bgra = make_synthetic_screen_frame(w, h, f);
                let res = enc.encode_bgra(&bgra, w, h, f == 0);
                let decoded = dec.decode_frame(&res.bytes).expect("decode must succeed");
                assert_eq!(res.recon, decoded, "enc vs dec mismatch at q={q} f={f}");
                let m = score_bgra(&bgra, &decoded.to_bgra(), w, h);
                assert!(m.luma_psnr > 28.0, "q={q} f={f} psnr={}", m.luma_psnr);
            }
        }
    }

    #[test]
    fn mode_parser_and_visual_overlays_track_sequence_frames() {
        let (w, h) = (160, 112);
        let mut enc = EncoderSession::new(EncoderConfig {
            q: 24,
            ..Default::default()
        });
        let mut dec = DecoderSession::new(true);
        let mut mode_parser = ModeParserSession::new();
        for f in 0..4 {
            let bgra = make_synthetic_screen_frame(w, h, f);
            let res = enc.encode_bgra(&bgra, w, h, f == 0);
            let decoded = dec.decode_frame(&res.bytes).expect("decode");
            let dec_bgra = decoded.to_bgra();
            let map = mode_parser
                .parse_frame_modes(&res.bytes)
                .expect("parse modes");
            assert_eq!(map.width, w);
            assert_eq!(map.height, h);
            assert_eq!(map.is_key, f == 0);
            assert_eq!(map.cells.len(), w.div_ceil(8) * h.div_ceil(8));
            let mode_img = render_mode_overlay_bgra(&dec_bgra, &map);
            assert_eq!(mode_img.len(), w * h * 4);
            let stats = crate::color::score_tiles_64_detailed_cpu(&bgra, w * 4, &decoded);
            assert_eq!(stats.len(), w.div_ceil(64) * h.div_ceil(64));
            let heat_img = render_tile64_error_heatmap_bgra(&dec_bgra, w, h, &stats);
            assert_eq!(heat_img.len(), w * h * 4);
        }
    }

    #[test]
    fn multi_thread_matches_single_thread_bit_exact() {
        let (w, h) = (256, 160);
        for q in [16u8, 28] {
            let mut enc1 = EncoderSession::new(EncoderConfig {
                q,
                threads: 1,
                ..Default::default()
            });
            let mut enc4 = EncoderSession::new(EncoderConfig {
                q,
                threads: 4,
                ..Default::default()
            });
            let mut enc_auto = EncoderSession::new(EncoderConfig {
                q,
                threads: 0,
                ..Default::default()
            });
            let mut dec = DecoderSession::default();
            for f in 0..6 {
                let bgra = make_synthetic_screen_frame(w, h, f);
                let r1 = enc1.encode_bgra(&bgra, w, h, f == 0);
                let r4 = enc4.encode_bgra(&bgra, w, h, f == 0);
                let ra = enc_auto.encode_bgra(&bgra, w, h, f == 0);
                assert_eq!(
                    r1.bytes, r4.bytes,
                    "threads=1 vs threads=4 bitstream mismatch at q={q} f={f}"
                );
                assert_eq!(
                    r1.recon, r4.recon,
                    "threads=1 vs threads=4 recon mismatch at q={q} f={f}"
                );
                assert_eq!(
                    r1.bytes, ra.bytes,
                    "threads=1 vs auto bitstream mismatch at q={q} f={f}"
                );
                let decoded = dec.decode_frame(&r4.bytes).expect("decode must succeed");
                assert_eq!(r4.recon, decoded, "enc vs dec mismatch at q={q} f={f}");
            }
        }
    }

    #[test]
    fn hostile_bitstream_mutations_fail_safely_without_panicking() {
        let (w, h) = (64, 64);
        let bgra = make_synthetic_screen_frame(w, h, 0);
        let mut enc = EncoderSession::new(EncoderConfig::default());
        let res = enc.encode_bgra(&bgra, w, h, true);
        for len in 0..res.bytes.len().min(64) {
            let mut dec = DecoderSession::default();
            let _ = dec.decode_frame(&res.bytes[..len]);
        }
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        for _ in 0..300 {
            let mut mutated = res.bytes.clone();
            for _ in 0..3 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let idx = (rng as usize) % mutated.len();
                mutated[idx] ^= ((rng >> 24) as u8).max(1);
            }
            let mut dec = DecoderSession::default();
            let _ = dec.decode_frame(&mutated);
        }
    }

    fn serialize_plan_for_test(plan: &FramePlan, is_key: bool, refresh_mask: u8) -> Vec<u8> {
        let priors = default_rans_model();
        let (tokens, _) = emit_plan_tokens(plan, false);
        let (rans_bytes, _, _) = encode_tokens(&tokens, &ALPHABET_SIZES, &priors);
        let mut bytes = Vec::with_capacity(64 + rans_bytes.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(plan.width as u16).to_le_bytes());
        bytes.extend_from_slice(&(plan.height as u16).to_le_bytes());
        let flags =
            u8::from(is_key) | ((plan.filter_mode as u8) << 1) | (u8::from(plan.has_coarse) << 3);
        bytes.push(flags);
        bytes.push(refresh_mask);
        bytes.extend_from_slice(&(plan.qstep as u16).to_le_bytes());
        bytes.extend_from_slice(&(plan.chroma_qstep as u16).to_le_bytes());
        bytes.push(plan.global_mvs.len() as u8);
        for &(ridx, gx, gy) in &plan.global_mvs {
            bytes.push(ridx);
            bytes.extend_from_slice(&gx.to_le_bytes());
            bytes.extend_from_slice(&gy.to_le_bytes());
        }
        bytes.push(plan.ibc_palette.len() as u8);
        for &(dx, dy) in &plan.ibc_palette {
            bytes.extend_from_slice(&dx.to_le_bytes());
            bytes.extend_from_slice(&dy.to_le_bytes());
        }
        bytes.extend_from_slice(&rans_bytes);
        bytes
    }

    #[test]
    fn all_ten_ablation_flags_encode_decode_bit_exact() {
        let (w, h) = (128, 96);
        let frames: Vec<Vec<u8>> = (0..4)
            .map(|f| make_synthetic_screen_frame(w, h, f))
            .collect();
        type AblationCase = (&'static str, fn(&mut EncoderConfig));
        let cases: [AblationCase; 10] = [
            ("no_ibc", |c| c.enable_ibc = false),
            ("no_cache", |c| c.enable_patch_cache = false),
            ("no_palette", |c| c.enable_palette = false),
            ("no_checker", |c| c.enable_checkerboard = false),
            ("no_tx_skip", |c| c.enable_tx_skip = false),
            ("no_adaptive_chroma", |c| c.enable_adaptive_chroma = false),
            ("no_postfilter", |c| c.enable_postfilter = false),
            ("no_qpel", |c| c.enable_qpel = false),
            ("no_golden", |c| c.enable_golden = false),
            ("no_key_boost", |c| c.enable_key_boost = false),
        ];
        for (name, disable) in cases {
            let mut cfg = EncoderConfig {
                q: 24,
                ..Default::default()
            };
            disable(&mut cfg);
            let mut enc = EncoderSession::new(cfg.clone());
            let mut dec = DecoderSession::new(cfg.enable_patch_cache);
            for (fi, bgra) in frames.iter().enumerate() {
                let res = enc.encode_bgra(bgra, w, h, fi == 0);
                let decoded = dec
                    .decode_frame(&res.bytes)
                    .unwrap_or_else(|e| panic!("decode failed for {name} f={fi}: {e}"));
                assert_eq!(res.recon, decoded, "enc/dec mismatch for {name} f={fi}");
                let m = score_bgra(bgra, &decoded.to_bgra(), w, h);
                assert!(m.luma_psnr > 28.0, "{name} f={fi} psnr={}", m.luma_psnr);
            }
        }
    }

    #[test]
    fn non_multiple_dimensions_encode_decode_bit_exact() {
        for &(w, h) in &[(137usize, 83usize), (45, 29), (13, 19)] {
            let cfg = EncoderConfig {
                q: 20,
                ..Default::default()
            };
            let mut enc = EncoderSession::new(cfg.clone());
            let mut dec = DecoderSession::new(cfg.enable_patch_cache);
            for fi in 0..4 {
                let bgra = make_synthetic_screen_frame(w, h, fi);
                let res = enc.encode_bgra(&bgra, w, h, fi == 0);
                let decoded = dec
                    .decode_frame(&res.bytes)
                    .unwrap_or_else(|e| panic!("decode failed at {w}x{h} f={fi}: {e}"));
                assert_eq!(decoded.width, w);
                assert_eq!(decoded.height, h);
                assert_eq!(res.recon, decoded, "enc/dec mismatch at {w}x{h} f={fi}");
                let m = score_bgra(&bgra, &decoded.to_bgra(), w, h);
                assert!(m.luma_psnr > 24.0, "{w}x{h} f={fi} psnr={}", m.luma_psnr);
            }
        }
    }

    #[test]
    fn inv6_ibc_cycle_and_out_of_bounds_rejected() {
        let make_ibc_plan = |b0_dx: i16, b1: B8Decision| FramePlan {
            width: 16,
            height: 16,
            has_coarse: false,
            filter_mode: FilterMode::None,
            qstep: 16,
            chroma_qstep: 40,
            global_mvs: Vec::new(),
            ibc_palette: Vec::new(),
            coarse_tiles: Vec::new(),
            sb64s: vec![Sb64Decision::Split32(vec![Sb32Decision::Split16(vec![
                Mb16Decision::Split8(vec![
                    B8Decision::Ibc {
                        pal_idx: IBC_CUSTOM_IDX,
                        dx: b0_dx,
                        dy: 0,
                        resid: None,
                    },
                    b1,
                    B8Decision::Palette(PaletteBlock {
                        colors: vec![(10, 0, 0), (200, 0, 0)],
                        indices: [0; 64],
                    }),
                    B8Decision::Palette(PaletteBlock {
                        colors: vec![(10, 0, 0), (200, 0, 0)],
                        indices: [0; 64],
                    }),
                ]),
            ])])],
        };

        // 1. Explicit 2-block IBC cycle: (0,0) -> (8,0) and (8,0) -> (0,0).
        let cycle_plan = make_ibc_plan(
            8,
            B8Decision::Ibc {
                pal_idx: IBC_CUSTOM_IDX,
                dx: -8,
                dy: 0,
                resid: None,
            },
        );
        let cycle_bytes = serialize_plan_for_test(&cycle_plan, true, 1);
        let mut dec = DecoderSession::default();
        let err = dec
            .decode_frame(&cycle_bytes)
            .expect_err("INV-6: IBC cycle must be rejected");
        assert!(err.contains("ibc cycle"), "unexpected error: {err}");

        // 2. Out-of-bounds IBC source: (0,0) + (-16, 0) < 0.
        let oob_plan = make_ibc_plan(
            -16,
            B8Decision::Palette(PaletteBlock {
                colors: vec![(10, 0, 0), (200, 0, 0)],
                indices: [0; 64],
            }),
        );
        let oob_bytes = serialize_plan_for_test(&oob_plan, true, 1);
        let mut dec2 = DecoderSession::default();
        let err2 = dec2
            .decode_frame(&oob_bytes)
            .expect_err("INV-6: OOB IBC source must be rejected");
        assert!(
            err2.contains("out of frame bounds"),
            "unexpected error: {err2}"
        );
    }

    #[test]
    fn large_mv_and_ibc_displacement_roundtrip() {
        // 1. Direct rANS MV component roundtrip up to +-16383 (covers 5K/8K/16K displacements).
        let vals = [
            0i16, 1, -1, 7, -7, 255, -255, 1024, -1024, 4095, -4095, 8192, -8192, 16383, -16383,
        ];
        let priors = default_rans_model();
        let mut tokens = Vec::new();
        for &v in &vals {
            emit_mv_comp(&mut tokens, v);
        }
        let (rans_bytes, _, _) = encode_tokens(&tokens, &ALPHABET_SIZES, &priors);
        let mut pos = 0usize;
        let mut rdec =
            RansDecoder::new(&rans_bytes, &mut pos, &ALPHABET_SIZES, &priors).expect("rans init");
        for &expected in &vals {
            let got = parse_mv_comp(&mut rdec).expect("parse mv comp");
            assert_eq!(got, expected, "mv component mismatch for {expected}");
        }
        rdec.finish().expect("rans finish");

        // 2. End-to-end 16384x8 frame with custom IBC displacement dx = -16376 (full 16K span).
        let anchor_block = B8Decision::Palette(PaletteBlock {
            colors: vec![(30, 12, -8), (220, -16, 20)],
            indices: std::array::from_fn(|i| (i & 1) as u8),
        });
        let w = 16384usize;
        let h = 8usize;
        let sb64_cols = w / 64; // 256
        let mut sb64s = Vec::with_capacity(sb64_cols);
        for sb64x in 0..sb64_cols {
            if sb64x == 0 {
                let first_mb = Mb16Decision::Split8(vec![
                    anchor_block.clone(),
                    B8Decision::Ibc {
                        pal_idx: IBC_CUSTOM_IDX,
                        dx: -8,
                        dy: 0,
                        resid: None,
                    },
                ]);
                sb64s.push(Sb64Decision::Split32(vec![
                    Sb32Decision::Split16(vec![first_mb, Mb16Decision::Solid((64, 0, 0))]),
                    Sb32Decision::Solid((64, 0, 0)),
                ]));
            } else if sb64x == sb64_cols - 1 {
                let last_mb = Mb16Decision::Split8(vec![
                    B8Decision::Ibc {
                        pal_idx: IBC_CUSTOM_IDX,
                        dx: -16368,
                        dy: 0,
                        resid: None,
                    },
                    B8Decision::Ibc {
                        pal_idx: IBC_CUSTOM_IDX,
                        dx: -16376,
                        dy: 0,
                        resid: None,
                    },
                ]);
                sb64s.push(Sb64Decision::Split32(vec![
                    Sb32Decision::Solid((64, 0, 0)),
                    Sb32Decision::Split16(vec![Mb16Decision::Solid((64, 0, 0)), last_mb]),
                ]));
            } else {
                sb64s.push(Sb64Decision::Solid((64, 0, 0)));
            }
        }
        let plan = FramePlan {
            width: w,
            height: h,
            has_coarse: false,
            filter_mode: FilterMode::None,
            qstep: 16,
            chroma_qstep: 40,
            global_mvs: Vec::new(),
            ibc_palette: Vec::new(),
            coarse_tiles: Vec::new(),
            sb64s,
        };
        let bytes = serialize_plan_for_test(&plan, true, 1);
        let mut dec = DecoderSession::default();
        let recon = dec
            .decode_frame(&bytes)
            .expect("16K IBC decode must succeed");
        for r in 0..8 {
            for c in 0..8 {
                let src_i = r * w + c;
                let dst_i = r * w + (w - 8 + c);
                assert_eq!(recon.y[dst_i], recon.y[src_i]);
                assert_eq!(recon.co[dst_i], recon.co[src_i]);
                assert_eq!(recon.cg[dst_i], recon.cg[src_i]);
            }
        }
    }

    #[test]
    fn deterministic_bitstream_snapshot_hash() {
        let (w, h) = (160, 112);
        let run = |threads: usize| -> (Vec<usize>, u64) {
            let mut enc = EncoderSession::new(EncoderConfig {
                q: 24,
                threads,
                ..Default::default()
            });
            let mut dec = DecoderSession::default();
            let mut lens = Vec::with_capacity(4);
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for f in 0..4 {
                let bgra = make_synthetic_screen_frame(w, h, f);
                let res = enc.encode_bgra(&bgra, w, h, f == 0);
                let decoded = dec.decode_frame(&res.bytes).expect("decode must succeed");
                assert_eq!(res.recon, decoded);
                lens.push(res.bytes.len());
                for &b in &res.bytes {
                    hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
            (lens, hash)
        };
        let (lens1, hash1) = run(1);
        let (lens4, hash4) = run(4);
        assert_eq!(lens1, lens4, "thread count changed bitstream lengths");
        assert_eq!(hash1, hash4, "thread count changed bitstream hash");
        assert_eq!(
            (lens1, hash1),
            (vec![1215, 496, 186, 178], 14_419_897_317_886_205_056),
            "deterministic GSC4 bitstream snapshot drifted"
        );
    }

    #[test]
    fn hostile_input_gscc_and_capped_decoder_fuzz() {
        // 1. gscC 8-byte VIDEO_START config validation
        let cfg_on = encode_gscc(true);
        assert_eq!(cfg_on, [b'G', b'S', b'C', b'4', 1, 8, 1, 0]);
        assert_eq!(
            parse_gscc(&cfg_on),
            Ok(GscConfigRecord {
                enable_patch_cache: true
            })
        );
        let cfg_off = encode_gscc(false);
        assert_eq!(
            parse_gscc(&cfg_off),
            Ok(GscConfigRecord {
                enable_patch_cache: false
            })
        );
        assert!(parse_gscc(&[]).is_err());
        assert!(parse_gscc(&cfg_on[..7]).is_err());
        assert!(parse_gscc(&[b'G', b'S', b'C', b'3', 1, 8, 1, 0]).is_err());
        assert!(parse_gscc(&[b'G', b'S', b'C', b'4', 2, 8, 1, 0]).is_err());
        assert!(parse_gscc(&[b'G', b'S', b'C', b'4', 1, 10, 1, 0]).is_err());
        assert!(parse_gscc(&[b'G', b'S', b'C', b'4', 1, 8, 2, 0]).is_err());
        assert!(parse_gscc(&[b'G', b'S', b'C', b'4', 1, 8, 1, 1]).is_err());

        // 2. Capped decoder rejects 0/oversized expected dims and 16384x16384 dimension bombs
        assert!(DecoderSession::new_capped(true, 0, 64).is_err());
        assert!(DecoderSession::new_capped(true, 64, 0).is_err());
        assert!(DecoderSession::new_capped(true, 16385, 64).is_err());

        let mut enc = EncoderSession::new(EncoderConfig {
            q: 24,
            threads: 1,
            ..Default::default()
        });
        let f0 = make_synthetic_screen_frame(96, 64, 0);
        let f1 = make_synthetic_screen_frame(96, 64, 1);
        let key_bytes = enc.encode_bgra(&f0, 96, 64, true).bytes;
        let inter_bytes = enc.encode_bgra(&f1, 96, 64, false).bytes;

        let mut dec = DecoderSession::new_capped(true, 96, 64).unwrap();
        // Inter before key must fail cleanly
        assert!(dec.decode_frame(&inter_bytes).is_err());
        // Hostile 16384x16384 dimension bomb in header must be rejected immediately before alloc
        let mut bomb = key_bytes.clone();
        bomb[4..6].copy_from_slice(&16384u16.to_le_bytes());
        bomb[6..8].copy_from_slice(&16384u16.to_le_bytes());
        assert_eq!(
            dec.decode_frame(&bomb).unwrap_err(),
            "frame dimensions do not match VIDEO_START region"
        );
        // Valid 64x64 frame on a 96x64 region must also be rejected
        let mut enc_small = EncoderSession::new(EncoderConfig {
            q: 24,
            threads: 1,
            ..Default::default()
        });
        let small_key = enc_small
            .encode_bgra(&make_synthetic_screen_frame(64, 64, 0), 64, 64, true)
            .bytes;
        assert_eq!(
            dec.decode_frame(&small_key).unwrap_err(),
            "frame dimensions do not match VIDEO_START region"
        );

        // 3. Seeded fuzzing across truncations, bit flips, header corruption, and stream resets
        let expected_key = dec.decode_frame(&key_bytes).unwrap();
        let expected_inter = dec.decode_frame(&inter_bytes).unwrap();
        for cut in 0..key_bytes.len() {
            let _ = dec.decode_frame(&key_bytes[..cut]);
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..300 {
            let src = if (i & 1) == 0 {
                &key_bytes
            } else {
                &inter_bytes
            };
            let mut mutated = src.clone();
            let flips = 1 + ((i % 4) as usize);
            for _ in 0..flips {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let idx = (rng as usize) % mutated.len();
                mutated[idx] ^= ((rng >> 32) as u8).max(1);
            }
            let _ = dec.decode_frame(&mutated);
            if i % 25 == 0 {
                dec.reset();
                // After reset, inter frame must fail until next sync keyframe
                assert!(dec.decode_frame(&inter_bytes).is_err());
            }
        }
        dec.reset();
        assert_eq!(dec.decode_frame(&key_bytes).unwrap(), expected_key);
        assert_eq!(dec.decode_frame(&inter_bytes).unwrap(), expected_inter);
    }

    #[test]
    fn thin_link_chroma_clamps_compact_sync_and_q63_roundtrip() {
        let (w, h) = (194, 130); // non-multiple-of-32 to exercise partial edge MB16/B8 too
        let f0 = make_synthetic_screen_frame(w, h, 0);
        let f1 = make_synthetic_screen_frame(w, h, 2);

        // 1. Constrained 4:2:0 + LF chroma clamp at q = 30..54 emits zero Full444 transform blocks
        //    and decodes bit-exact.
        let mut enc_420 = EncoderSession::new(EncoderConfig {
            q: 30,
            enable_key_boost: false,
            clamp_chroma_420: true,
            threads: 2,
            ..Default::default()
        });
        let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
        let r0 = enc_420.encode_bgra(&f0, w, h, true);
        assert_eq!(r0.breakdown.chroma_444, 0);
        assert_eq!(dec.decode_frame(&r0.bytes).unwrap(), r0.recon);

        enc_420.config.q = 54;
        enc_420.config.clamp_chroma_lf = true;
        enc_420.config.high_churn_fast = true;
        let r1 = enc_420.encode_bgra(&f1, w, h, false);
        assert_eq!(r1.breakdown.chroma_444, 0);
        assert_eq!(dec.decode_frame(&r1.bytes).unwrap(), r1.recon);

        // 2. Compact sync at q = 63 (`qstep = 861 > 512`) skips Key IBC, collapses interior SBs
        //    into Coarse + SB32_INTRA/Solid, shrinks sync size vs boosted q = 63, and decodes bit-exact.
        let boosted_63 = EncoderSession::new(EncoderConfig {
            q: 63,
            threads: 2,
            ..Default::default()
        })
        .encode_bgra(&f0, w, h, true);
        let mut enc_compact = EncoderSession::new(EncoderConfig {
            q: 63,
            enable_key_boost: false,
            clamp_chroma_420: true,
            clamp_chroma_lf: true,
            compact_sync: true,
            threads: 2,
            ..Default::default()
        });
        assert!(enc_compact.config.qstep() > 800);
        let rc = enc_compact.encode_bgra(&f0, w, h, true);
        assert_eq!(rc.breakdown.b8_ibc, 0);
        assert_eq!(rc.breakdown.chroma_444, 0);
        assert!(
            rc.bytes.len() < boosted_63.bytes.len(),
            "compact sync should shrink q=63 keyframe ({} vs {})",
            rc.bytes.len(),
            boosted_63.bytes.len()
        );
        dec.reset();
        assert_eq!(dec.decode_frame(&rc.bytes).unwrap(), rc.recon);
    }

    #[test]
    fn q1_lossless_key_and_inter_settle_after_lossy_motion_are_bit_exact() {
        // Odd dimensions + dense >8-color gradients, sharp antialiased UI edges, 1-px chroma dots,
        // and duplicate glyph patches exercise Solid, Palette, PatchCache, IBC, Skip, Inter, and
        // 8x8 TX_IDTX 4:4:4 residual paths under frozen GSCC_VERSION = 1.
        let (w, h) = (195usize, 131usize);
        let build_frame = |shift: usize| -> Vec<u8> {
            let mut bgra = vec![0u8; w * h * 4];
            let mut rng = 0x517c_c1b7_2722_0a95u64 ^ (shift as u64 * 0x9e37_79b9);
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    let (r, g, b) = if y < 24 && x < 64 {
                        // Exact solid region except a single 1-px +/-1 chroma outlier
                        if x == 19 && y == 11 {
                            (33, 48, 64)
                        } else {
                            (32, 48, 64)
                        }
                    } else if (24..56).contains(&y) && x < 128 {
                        // >8-color antialiased UI edge (would trigger lossy k-means at q > 1)
                        let edge = ((x + shift) % 16) as i32;
                        if edge < 11 {
                            (245, 247, 250)
                        } else {
                            let t = (edge - 10) * 42;
                            (
                                (245 - t).clamp(15, 250) as u8,
                                (247 - t / 2).clamp(20, 250) as u8,
                                (250 - t / 3).clamp(30, 252) as u8,
                            )
                        }
                    } else {
                        // Full-range noisy RGB gradient exercising worst-case YCoCg-R residuals
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let n0 = ((rng >> 40) & 0x1F) as u8;
                        let n1 = ((rng >> 48) & 0x1F) as u8;
                        let n2 = ((rng >> 56) & 0x1F) as u8;
                        (
                            (((x * 7 + shift * 13) & 0xFF) as u8).wrapping_add(n0),
                            (((y * 11 + shift * 5) & 0xFF) as u8).wrapping_add(n1),
                            ((((x ^ y) * 17 + shift * 9) & 0xFF) as u8).wrapping_add(n2),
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

        let f0 = build_frame(0);
        let f1 = build_frame(7);

        // 1. Keyframe at q = 1 (even with constrained chroma/sync flags set) must decode bit-exact.
        let mut enc_key = EncoderSession::new(EncoderConfig {
            q: 1,
            clamp_chroma_420: true,
            clamp_chroma_lf: true,
            compact_sync: true,
            high_churn_fast: true,
            threads: 2,
            ..Default::default()
        });
        let mut dec = DecoderSession::new_capped(true, w as u32, h as u32).unwrap();
        let rk = enc_key.encode_bgra(&f0, w, h, true);
        let dk_bgra = dec.decode_frame(&rk.bytes).unwrap().to_bgra();
        assert_eq!(
            dk_bgra, f0,
            "CPU q=1 keyframe must reconstruct bit-exact BGRA8"
        );

        // 2. Lossy motion frames (`q = 44`) followed by an inter `q = 1` settle frame on the same
        //    unchanged source `f1` must heal all prior lossy DPB artifacts to 100% bit-exact BGRA8.
        let mut enc = EncoderSession::new(EncoderConfig {
            q: 44,
            threads: 2,
            ..Default::default()
        });
        dec.reset();
        let r_m0 = enc.encode_bgra(&f0, w, h, true);
        let _ = dec.decode_frame(&r_m0.bytes).unwrap();
        let r_m1 = enc.encode_bgra(&f1, w, h, false);
        let lossy_bgra = dec.decode_frame(&r_m1.bytes).unwrap().to_bgra();
        assert_ne!(
            lossy_bgra, f1,
            "q=44 motion frame should be lossy before settle"
        );

        enc.config.q = 1;
        let r_settle = enc.encode_bgra(&f1, w, h, false);
        let settled_bgra = dec.decode_frame(&r_settle.bytes).unwrap().to_bgra();
        assert_eq!(
            settled_bgra, f1,
            "inter q=1 settle after lossy q=44 motion must reconstruct 100% bit-exact BGRA8"
        );
    }
}
