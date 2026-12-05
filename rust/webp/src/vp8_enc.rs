//! RFC 6386 / RFC 9649 VP8 intra-only (keyframe) lossy encoder in `std`-only Rust.
//!
//! Features:
//! - Reusable `Vp8Encoder` with zero steady-state heap allocations (`INV-7`)
//! - Exact BT.601 studio-swing BGRA -> YUV420 conversion (NEON/SSE2 accelerated)
//! - Closed-loop RDO intra mode selection (I16x16 vs I4x4 + UV 8x8) using exact
//!   reconstructed neighbors (bit-exact with `vp8::Vp8Decoder`):
//!   fast transform-domain deadzone screening followed by exact backward-DP trellis
//!   quantization and reconstruction on winning modes
//! - Fast 4x4 Hadamard SATD pre-screening + cumulative RD early-out for I4x4
//! - Division-free reciprocal quantization and cached level-cost tables
//! - 2-pass adaptive coefficient probability optimization (`COEFF_UPDATE_PROBS`)
//!   and macroblock skip signaling (`use_skip_proba`)
//! - Quality-adapted normal in-loop deblocking filter

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::vp8_bool_enc::BoolEncoder;
use crate::vp8_dsp::{inverse_dct4x4_add, inverse_dct4x4_dc_add, inverse_wht4x4};
use crate::vp8_enc_dsp::{
    Neighbors4x4, ac_sse16x16, bgra_to_yuv420_planes, forward_dct4x4, forward_dct4x4_tight, forward_wht4x4,
    predict_8x8_tight, predict_16x16_tight, predict_all_4x4, satd4x4_all10, sse4x4, sse8x8, sse16x16,
};
use crate::vp8_tables::{
    AC_QLOOKUP, B_DC_PRED, B_HD_PRED, B_HE_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED, B_VR_PRED,
    CAT3_PROBS, CAT4_PROBS, CAT5_PROBS, CAT6_PROBS, COEFF_BANDS, COEFF_UPDATE_PROBS, DC_PRED, DC_QLOOKUP,
    DEFAULT_COEFF_PROBS, DEFAULT_FLAT_COEFF_PROBS, H_PRED, KF_BMODE_PROBS, NUM_BANDS, NUM_BMODES, NUM_CTX, NUM_PROBAS,
    NUM_TYPES, TM_PRED, V_PRED, ZIGZAG,
};
use crate::{Error, MAX_DIMENSION, MAX_PIXELS, Result};

const VP8_START_CODE: [u8; 3] = [0x9D, 0x01, 0x2A];
const PLANE_PAD: usize = 16;
const MAX_LEVEL: i32 = 2047;
const MAX_PART0_SIZE: usize = (1 << 19) - 1;
const INF_COST: u64 = u64::MAX / 4;
const SMALL_MAG_LIMIT: usize = 16;

/// `-256 * log2(p / 256)` rounded to integer, in 1/256-bit units (`p = 1..=255`).
const BIT_COST: [u16; 256] = [
    2048, 2048, 1792, 1642, 1536, 1454, 1386, 1329, 1280, 1236, 1198, 1162, 1130, 1101, 1073, 1048,
    1024, 1002,  980,  961,  942,  924,  906,  890,  874,  859,  845,  831,  817,  804,  792,  780,
     768,  757,  746,  735,  724,  714,  705,  695,  686,  676,  668,  659,  650,  642,  634,  626,
     618,  611,  603,  596,  589,  582,  575,  568,  561,  555,  548,  542,  536,  530,  524,  518,
     512,  506,  501,  495,  490,  484,  479,  474,  468,  463,  458,  453,  449,  444,  439,  434,
     430,  425,  420,  416,  412,  407,  403,  399,  394,  390,  386,  382,  378,  374,  370,  366,
     362,  358,  355,  351,  347,  343,  340,  336,  333,  329,  326,  322,  319,  315,  312,  309,
     305,  302,  299,  296,  292,  289,  286,  283,  280,  277,  274,  271,  268,  265,  262,  259,
     256,  253,  250,  247,  245,  242,  239,  236,  234,  231,  228,  226,  223,  220,  218,  215,
     212,  210,  207,  205,  202,  200,  197,  195,  193,  190,  188,  185,  183,  181,  178,  176,
     174,  171,  169,  167,  164,  162,  160,  158,  156,  153,  151,  149,  147,  145,  143,  140,
     138,  136,  134,  132,  130,  128,  126,  124,  122,  120,  118,  116,  114,  112,  110,  108,
     106,  104,  102,  101,   99,   97,   95,   93,   91,   89,   87,   86,   84,   82,   80,   78,
      77,   75,   73,   71,   70,   68,   66,   64,   63,   61,   59,   58,   56,   54,   53,   51,
      49,   48,   46,   44,   43,   41,   40,   38,   36,   35,   33,   32,   30,   28,   27,   25,
      24,   22,   21,   19,   18,   16,   15,   13,   12,  10,    9,    7,    6,    4,    3,    1,
];

#[inline(always)]
fn cost0(prob: u8) -> u32 {
    BIT_COST[prob as usize] as u32
}

#[inline(always)]
fn cost1(prob: u8) -> u32 {
    BIT_COST[256 - prob.max(1) as usize] as u32
}

#[inline(always)]
fn bit_cost(bit: bool, prob: u8) -> u32 {
    if bit { cost1(prob) } else { cost0(prob) }
}

/// Precomputed bit-cost tables for `DEFAULT_FLAT_COEFF_PROBS` and `KF_BMODE_PROBS`.
struct DefaultCostTables {
    /// `eob_yes[t][n][ctx]` = `cost1(p[0])`, `eob_no[t][n][ctx]` = `cost0(p[0])`.
    eob_no: [[[u16; NUM_CTX]; 16]; NUM_TYPES],
    eob_yes: [[[u16; NUM_CTX]; 16]; NUM_TYPES],
    /// `zero_bit[t][n][ctx]` = `cost0(p[1])`.
    zero_bit: [[[u16; NUM_CTX]; 16]; NUM_TYPES],
    /// `nz_small[t][n][ctx][mag]` = `cost1(p[1]) + magnitude_cost(mag, p) + 256` (includes sign bit!)
    /// for `mag in 1..SMALL_MAG_LIMIT`.
    nz_small: [[[[u16; SMALL_MAG_LIMIT]; NUM_CTX]; 16]; NUM_TYPES],
    /// `bmode_costs[above][left][mode]` in 1/256-bit units.
    bmode_costs: [[[u16; NUM_BMODES]; NUM_BMODES]; NUM_BMODES],
}

static DEFAULT_COSTS: OnceLock<Box<DefaultCostTables>> = OnceLock::new();

fn default_costs() -> &'static DefaultCostTables {
    DEFAULT_COSTS.get_or_init(|| {
        let mut tbl = Box::new(DefaultCostTables {
            eob_no: [[[0; NUM_CTX]; 16]; NUM_TYPES],
            eob_yes: [[[0; NUM_CTX]; 16]; NUM_TYPES],
            zero_bit: [[[0; NUM_CTX]; 16]; NUM_TYPES],
            nz_small: [[[[0; SMALL_MAG_LIMIT]; NUM_CTX]; 16]; NUM_TYPES],
            bmode_costs: [[[0; NUM_BMODES]; NUM_BMODES]; NUM_BMODES],
        });
        for t in 0..NUM_TYPES {
            for n in 0..16 {
                for c in 0..NUM_CTX {
                    let p = &DEFAULT_FLAT_COEFF_PROBS[t][n][c];
                    tbl.eob_no[t][n][c] = cost0(p[0]) as u16;
                    tbl.eob_yes[t][n][c] = cost1(p[0]) as u16;
                    tbl.zero_bit[t][n][c] = cost0(p[1]) as u16;
                    let base = cost1(p[1]) + 256;
                    for (mag, slot) in tbl.nz_small[t][n][c].iter_mut().enumerate().skip(1) {
                        *slot = (base + magnitude_cost_slow(mag as i32, p)) as u16;
                    }
                }
            }
        }
        for above in 0..NUM_BMODES {
            for left in 0..NUM_BMODES {
                let probs = &KF_BMODE_PROBS[above][left];
                for (m, slot) in tbl.bmode_costs[above][left].iter_mut().enumerate() {
                    *slot = bmode_cost_slow(m as u8, probs) as u16;
                }
            }
        }
        tbl
    })
}

#[inline(always)]
fn i16_mode_cost(mode: u8) -> u32 {
    let base = cost1(145);
    match mode {
        DC_PRED => base + cost0(156) + cost0(163),
        V_PRED => base + cost0(156) + cost1(163),
        H_PRED => base + cost1(156) + cost0(128),
        TM_PRED => base + cost1(156) + cost1(128),
        _ => base,
    }
}

fn bmode_cost_slow(mode: u8, probs: &[u8; 9]) -> u32 {
    match mode {
        B_DC_PRED => cost0(probs[0]),
        B_TM_PRED => cost1(probs[0]) + cost0(probs[1]),
        B_VE_PRED => cost1(probs[0]) + cost1(probs[1]) + cost0(probs[2]),
        B_HE_PRED => cost1(probs[0]) + cost1(probs[1]) + cost1(probs[2]) + cost0(probs[3]) + cost0(probs[4]),
        B_RD_PRED => {
            cost1(probs[0])
                + cost1(probs[1])
                + cost1(probs[2])
                + cost0(probs[3])
                + cost1(probs[4])
                + cost0(probs[5])
        }
        B_VR_PRED => {
            cost1(probs[0])
                + cost1(probs[1])
                + cost1(probs[2])
                + cost0(probs[3])
                + cost1(probs[4])
                + cost1(probs[5])
        }
        B_LD_PRED => cost1(probs[0]) + cost1(probs[1]) + cost1(probs[2]) + cost1(probs[3]) + cost0(probs[6]),
        B_VL_PRED => {
            cost1(probs[0])
                + cost1(probs[1])
                + cost1(probs[2])
                + cost1(probs[3])
                + cost1(probs[6])
                + cost0(probs[7])
        }
        B_HD_PRED => {
            cost1(probs[0])
                + cost1(probs[1])
                + cost1(probs[2])
                + cost1(probs[3])
                + cost1(probs[6])
                + cost1(probs[7])
                + cost0(probs[8])
        }
        _ => {
            cost1(probs[0])
                + cost1(probs[1])
                + cost1(probs[2])
                + cost1(probs[3])
                + cost1(probs[6])
                + cost1(probs[7])
                + cost1(probs[8])
        }
    }
}

#[inline(always)]
fn uv_mode_cost(mode: u8) -> u32 {
    match mode {
        DC_PRED => cost0(142),
        V_PRED => cost1(142) + cost0(114),
        H_PRED => cost1(142) + cost1(114) + cost0(183),
        TM_PRED => cost1(142) + cost1(114) + cost1(183),
        _ => 0,
    }
}

/// Extra-bit cost (in 1/256 bits) for `mag >= 1`, excluding `p[0]`, `p[1]`, and sign (`256`).
#[inline]
fn magnitude_cost_slow(mag: i32, p: &[u8; NUM_PROBAS]) -> u32 {
    if mag == 1 {
        return cost0(p[2]);
    }
    let c = cost1(p[2]);
    if mag <= 4 {
        let c = c + cost0(p[3]);
        return match mag {
            2 => c + cost0(p[4]),
            3 => c + cost1(p[4]) + cost0(p[5]),
            _ => c + cost1(p[4]) + cost1(p[5]),
        };
    }
    let c = c + cost1(p[3]);
    if mag <= 10 {
        let c = c + cost0(p[6]);
        if mag <= 6 {
            c + cost0(p[7]) + bit_cost((mag - 5) != 0, 159)
        } else {
            let v = mag - 7;
            c + cost1(p[7]) + bit_cost((v & 2) != 0, 165) + bit_cost((v & 1) != 0, 145)
        }
    } else {
        let c = c + cost1(p[6]);
        let (cat_cost, rem, probs): (u32, i32, &[u8]) = if mag <= 18 {
            (cost0(p[8]) + cost0(p[9]), mag - 11, CAT3_PROBS)
        } else if mag <= 34 {
            (cost0(p[8]) + cost1(p[9]), mag - 19, CAT4_PROBS)
        } else if mag <= 66 {
            (cost1(p[8]) + cost0(p[10]), mag - 35, CAT5_PROBS)
        } else {
            (cost1(p[8]) + cost1(p[10]), (mag - 67).min(2047), CAT6_PROBS)
        };
        let mut extra = c + cat_cost;
        let nbits = probs.len();
        for (i, &pr) in probs.iter().enumerate() {
            let bit = ((rem >> (nbits - 1 - i)) & 1) != 0;
            extra += bit_cost(bit, pr);
        }
        extra
    }
}

/// Fast cost of coding a non-zero coefficient (`p[1] = 1` + magnitude + sign bit `256`),
/// excluding `p[0]` (EOB).
#[inline(always)]
fn nz_coeff_cost(costs: &DefaultCostTables, t: usize, n: usize, ctx: usize, mag: i32) -> u32 {
    if (mag as usize) < SMALL_MAG_LIMIT {
        costs.nz_small[t][n][ctx][mag as usize] as u32
    } else {
        let p = &DEFAULT_FLAT_COEFF_PROBS[t][n][ctx];
        cost1(p[1]) + magnitude_cost_slow(mag, p) + 256
    }
}

/// Precomputed division-free quantizer for one `[dc, ac]` pair.
#[derive(Clone, Copy)]
struct FastQuant {
    q: [i16; 2],
    /// Exact reciprocal `ceil(2^24 / q)` so `(x * inv) >> 24 == x / q` for `x <= 50_000`.
    inv: [u64; 2],
    /// Deadzone rounding bias for fast screening (~0.40 * q).
    fast_bias: [i32; 2],
}

impl FastQuant {
    fn new(dc: i16, ac: i16) -> Self {
        let inv_of = |q: i16| -> u64 { (1u64 << 24).div_ceil(q as u64) };
        Self {
            q: [dc, ac],
            inv: [inv_of(dc), inv_of(ac)],
            fast_bias: [((dc as i32) * 102) >> 8, ((ac as i32) * 96) >> 8],
        }
    }

    #[inline(always)]
    fn div(&self, x: i32, ac_idx: usize) -> i32 {
        (((x as u64) * self.inv[ac_idx]) >> 24) as i32
    }
}

#[derive(Clone, Copy)]
struct QuantParams {
    base_q: i32,
    dqy1_dc: i32,
    dqy2_dc: i32,
    dqy2_ac: i32,
    dquv_dc: i32,
    dquv_ac: i32,
    y1: FastQuant,
    y2: FastQuant,
    uv: FastQuant,
    /// RD Lagrange multiplier (`SSE / bit`, multiplied by `R_256` against `SSE << 8`).
    lambda_mode: u64,
    lambda_i16: u64,
    lambda_i4: u64,
    lambda_uv: u64,
    lambda_trellis_y1: u64,
    lambda_trellis_y2: u64,
    lambda_trellis_uv: u64,
    filter_level: i32,
    filter_sharpness: i32,
}

impl QuantParams {
    fn from_quality(quality: f32) -> Self {
        let q_f = (quality.clamp(0.0, 100.0) as f64) / 100.0;
        let linear_c = if q_f < 0.75 {
            q_f * (2.0 / 3.0)
        } else {
            2.0 * q_f - 1.0
        };
        let comp = linear_c.cbrt();
        let base_q = ((127.0 * (1.0 - comp)) as i32).clamp(0, 127);

        let dqy1_dc = 0;
        let dqy2_dc = 0;
        let dqy2_ac = 0;
        let dquv_dc = if base_q >= 8 { -3 } else { 0 };
        let dquv_ac = 0;

        let y1_dc = DC_QLOOKUP[(base_q + dqy1_dc).clamp(0, 127) as usize];
        let y1_ac = AC_QLOOKUP[base_q.clamp(0, 127) as usize];
        let y2_dc = DC_QLOOKUP[(base_q + dqy2_dc).clamp(0, 127) as usize] * 2;
        let y2_ac = (((AC_QLOOKUP[(base_q + dqy2_ac).clamp(0, 127) as usize] as i32) * 101_581) >> 16).max(8) as i16;
        let uv_dc = DC_QLOOKUP[(base_q + dquv_dc).clamp(0, 117) as usize];
        let uv_ac = AC_QLOOKUP[(base_q + dquv_ac).clamp(0, 127) as usize];

        let q_y = y1_ac as u64;
        let q_uv = uv_ac as u64;
        let lambda_mode = ((q_y * q_y) >> 7).max(1);
        let lambda_i16 = ((q_y * q_y * 2) >> 7).max(1);
        let lambda_i4 = ((q_y * q_y * 2) >> 7).max(1);
        let lambda_uv = ((q_uv * q_uv) >> 7).max(1);
        let lambda_trellis_y1 = ((q_y * q_y * 7) >> 9).max(1);
        let lambda_trellis_y2 = ((q_y * q_y * 5) >> 9).max(1);
        let lambda_trellis_uv = ((q_uv * q_uv * 3) >> 8).max(1);

        let filter_level = if base_q <= 2 {
            0
        } else {
            ((base_q * 24 + 64) >> 7).clamp(1, 63)
        };
        let filter_sharpness = if filter_level > 0 { 2 } else { 0 };

        Self {
            base_q,
            dqy1_dc,
            dqy2_dc,
            dqy2_ac,
            dquv_dc,
            dquv_ac,
            y1: FastQuant::new(y1_dc, y1_ac),
            y2: FastQuant::new(y2_dc, y2_ac),
            uv: FastQuant::new(uv_dc, uv_ac),
            lambda_mode,
            lambda_i16,
            lambda_i4,
            lambda_uv,
            lambda_trellis_y1,
            lambda_trellis_y2,
            lambda_trellis_uv,
            filter_level,
            filter_sharpness,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MbNonZero {
    nz: u8,
    nz_dc: u8,
}

#[derive(Clone, Copy)]
struct MbRecord {
    is_i4x4: bool,
    skip: bool,
    y_mode: u8,
    uv_mode: u8,
    b_modes: [u8; 16],
}

/// Single-pass division-free deadzone quantization + transform-domain RD score (`dist_256, rate_256, nz`).
/// Used during mode screening so we never run trellis or iDCT on losing candidate modes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fast_screen_block_rd(
    raw: &[i16; 16],
    fq: &FastQuant,
    dist_shift: u32,
    costs: &DefaultCostTables,
    block_type: usize,
    ctx0: usize,
    start: usize,
) -> (u64, u32, bool) {
    let mut dist = 0u64;
    let mut ctx = ctx0;
    let mut rate_nz = 0u32;
    let mut pending_rate = costs.eob_yes[block_type][start][ctx0] as u32;
    let mut best_end_rate = costs.eob_no[block_type][start][ctx0] as u32;
    let mut has_nz = false;

    for n in start..16 {
        let v = raw[ZIGZAG[n]] as i32;
        let abs_v = v.abs();
        let ac = usize::from(n > 0);
        let mag = fq.div(abs_v + fq.fast_bias[ac], ac).min(MAX_LEVEL);
        if mag == 0 {
            dist += ((abs_v as u64) * (abs_v as u64)) << dist_shift;
            pending_rate += costs.zero_bit[block_type][n][ctx] as u32;
            ctx = 0;
        } else {
            let err = (abs_v - mag * fq.q[ac] as i32).unsigned_abs() as u64;
            dist += (err * err) << dist_shift;
            rate_nz += pending_rate + nz_coeff_cost(costs, block_type, n, ctx, mag);
            ctx = if mag == 1 { 1 } else { 2 };
            has_nz = true;
            let next_n = n + 1;
            if next_n < 16 {
                best_end_rate = rate_nz + costs.eob_no[block_type][next_n][ctx] as u32;
                pending_rate = costs.eob_yes[block_type][next_n][ctx] as u32;
            } else {
                best_end_rate = rate_nz;
                pending_rate = 0;
            }
        }
    }
    (dist, best_end_rate, has_nz)
}

/// Exact division-free backward-DP trellis quantizer for one 4x4 block (`start = 0` or `1`).
///
/// Writes chosen quantized levels in **zig-zag** order into `levels_zz[start..16]`,
/// and returns `(last_nz_plus_one, rate_bits_256)` where `last_nz_plus_one == 0` means all-zero.
#[allow(clippy::too_many_arguments)]
fn trellis_quantize_block(
    raw: &[i16; 16],
    fq: &FastQuant,
    dist_shift: u32,
    lambda: u64,
    costs: &DefaultCostTables,
    block_type: usize,
    ctx0: usize,
    start: usize,
    levels_zz: &mut [i16; 16],
) -> (usize, u32) {
    let mut zz = [0i32; 16];
    let mut last_cand: isize = -1;
    let mut total_zero_dist = 0u64;
    for n in start..16 {
        let v = raw[ZIGZAG[n]] as i32;
        zz[n] = v;
        let qstep = fq.q[usize::from(n > 0)] as i32;
        let abs_v = v.abs();
        if (abs_v << 2) >= qstep {
            last_cand = n as isize;
        }
        total_zero_dist += ((abs_v as u64) * (abs_v as u64)) << dist_shift;
    }

    if last_cand < start as isize {
        return (0, costs.eob_no[block_type][start][ctx0] as u32);
    }
    let last_c = last_cand as usize;

    // Fast path for single-coefficient blocks (DC-only Y1/Y2/UV — very frequent).
    if last_c == start {
        let v = zz[start];
        let ac = usize::from(start > 0);
        let qstep = fq.q[ac] as i32;
        let abs_v = v.abs();
        let sign = if v < 0 { -1i32 } else { 1i32 };
        let base_mag = fq.div(abs_v + (qstep >> 1), ac).min(MAX_LEVEL);
        let eob_no = costs.eob_no[block_type][start][ctx0] as u32;
        let eob_yes = costs.eob_yes[block_type][start][ctx0] as u32;
        let mut best_rd = total_zero_dist + lambda * (eob_no as u64);
        let mut best_mag = 0i32;
        let mut best_rate = eob_no;

        let next_pos = start + 1;
        let mut try_mag = |mag: i32| {
            let err = (abs_v - mag * qstep).unsigned_abs() as u64;
            let dist = total_zero_dist - (((abs_v as u64) * (abs_v as u64)) << dist_shift) + ((err * err) << dist_shift);
            let next_ctx = if mag == 1 { 1 } else { 2 };
            let r = eob_yes
                + nz_coeff_cost(costs, block_type, start, ctx0, mag)
                + if next_pos < 16 {
                    costs.eob_no[block_type][next_pos][next_ctx] as u32
                } else {
                    0
                };
            let rd = dist + lambda * (r as u64);
            if rd < best_rd {
                best_rd = rd;
                best_mag = mag;
                best_rate = r;
            }
        };
        if base_mag > 0 {
            try_mag(base_mag);
            if base_mag > 1 {
                try_mag(base_mag - 1);
            }
        } else {
            try_mag(1);
        }
        if best_mag == 0 {
            return (0, best_rate);
        }
        levels_zz[start] = (sign * best_mag) as i16;
        return (start + 1, best_rate);
    }

    let mut zero_tail = [0u64; 17];
    let mut acc = 0u64;
    let mut idx = last_c;
    loop {
        let a = zz[idx].unsigned_abs() as u64;
        acc += (a * a) << dist_shift;
        zero_tail[idx] = acc;
        if idx == start {
            break;
        }
        idx -= 1;
    }

    let mut tail_cost = [INF_COST; 3];
    // Packed `(signed_level << 1) | term_bit` (fits in `i16` since `|level| <= 2047`).
    let mut choice = [[0i16; 3]; 16];

    let mut n = last_c;
    loop {
        let v = zz[n];
        let ac = usize::from(n > 0);
        let qstep = fq.q[ac] as i32;
        let abs_v = v.abs();
        let sign = if v < 0 { -1i32 } else { 1i32 };
        let base_mag = fq.div(abs_v + (qstep >> 1), ac).min(MAX_LEVEL);

        let mut cands = [0i32; 2];
        let mut ncands = 0usize;
        if base_mag > 0 {
            cands[0] = base_mag;
            ncands = 1;
            if base_mag > 1 {
                cands[1] = base_mag - 1;
                ncands = 2;
            }
        } else if (abs_v << 2) >= qstep {
            cands[0] = 1;
            ncands = 1;
        }

        let next_pos = n + 1;
        let rem_dist = zero_tail[next_pos];
        let (eob1, eob2) = if next_pos < 16 {
            (
                rem_dist + lambda * (costs.eob_no[block_type][next_pos][1] as u64),
                rem_dist + lambda * (costs.eob_no[block_type][next_pos][2] as u64),
            )
        } else {
            (0, 0)
        };

        let d0 = ((abs_v as u64) * (abs_v as u64)) << dist_shift;
        let mut new_tail = [INF_COST; 3];
        let ctx_range = if n == start { ctx0..=ctx0 } else { 0..=2 };

        let mut cand_dist = [0u64; 2];
        for i in 0..ncands {
            let err = (abs_v - cands[i] * qstep).unsigned_abs() as u64;
            cand_dist[i] = (err * err) << dist_shift;
        }

        for ctx in ctx_range {
            let eob_yes = if (n == start) || (ctx != 0) {
                costs.eob_yes[block_type][n][ctx] as u32
            } else {
                0
            };
            let mut best = INF_COST;
            let mut best_packed = 0i16;

            if tail_cost[0] < INF_COST {
                let r = (eob_yes + costs.zero_bit[block_type][n][ctx] as u32) as u64;
                let c = d0 + lambda * r + tail_cost[0];
                if c < best {
                    best = c;
                    best_packed = 0;
                }
            }

            for i in 0..ncands {
                let mag = cands[i];
                let r = (eob_yes + nz_coeff_cost(costs, block_type, n, ctx, mag)) as u64;
                let (next_ctx, eob_after) = if mag == 1 { (1, eob1) } else { (2, eob2) };
                let base_c = cand_dist[i] + lambda * r;
                let signed = (sign * mag) as i16;

                let c_term = base_c + eob_after;
                if c_term < best {
                    best = c_term;
                    best_packed = (signed << 1) | 1;
                }
                if tail_cost[next_ctx] < INF_COST {
                    let c_cont = base_c + tail_cost[next_ctx];
                    if c_cont < best {
                        best = c_cont;
                        best_packed = signed << 1;
                    }
                }
            }

            new_tail[ctx] = best;
            choice[n][ctx] = best_packed;
        }

        tail_cost = new_tail;
        if n == start {
            break;
        }
        n -= 1;
    }

    let eob_start_bits = costs.eob_no[block_type][start][ctx0] as u32;
    let all_zero_rd = zero_tail[start] + lambda * (eob_start_bits as u64);
    if all_zero_rd <= tail_cost[ctx0] {
        return (0, eob_start_bits);
    }

    let mut ctx = ctx0;
    let mut last_nz_plus_one = 0usize;
    let mut rate_256 = 0u32;
    let mut pos = start;
    while pos <= last_c {
        if (pos == start) || (ctx != 0) {
            rate_256 += costs.eob_yes[block_type][pos][ctx] as u32;
        }
        let packed = choice[pos][ctx];
        let lvl = packed >> 1;
        let term = (packed & 1) != 0;
        levels_zz[pos] = lvl;
        if lvl == 0 {
            rate_256 += costs.zero_bit[block_type][pos][ctx] as u32;
            ctx = 0;
        } else {
            let mag = (lvl as i32).abs();
            rate_256 += nz_coeff_cost(costs, block_type, pos, ctx, mag);
            last_nz_plus_one = pos + 1;
            ctx = if mag == 1 { 1 } else { 2 };
            if term {
                if pos + 1 < 16 {
                    rate_256 += costs.eob_no[block_type][pos + 1][ctx] as u32;
                }
                break;
            }
        }
        pos += 1;
    }
    (last_nz_plus_one, rate_256)
}

/// Tallies or writes one coded 4x4 block's tokens into either a probability histogram or `BoolEncoder`.
trait TokenSink {
    fn put(&mut self, t: usize, band: usize, ctx: usize, p_idx: usize, bit: bool);
    fn put_fixed(&mut self, bit: bool, prob: u8);
    fn put_sign(&mut self, neg: bool);
}

struct CountSink {
    counts: [[[[[u32; 2]; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
}

impl Default for CountSink {
    fn default() -> Self {
        Self {
            counts: [[[[[0u32; 2]; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
        }
    }
}

impl TokenSink for CountSink {
    #[inline(always)]
    fn put(&mut self, t: usize, band: usize, ctx: usize, p_idx: usize, bit: bool) {
        self.counts[t][band][ctx][p_idx][usize::from(bit)] += 1;
    }

    #[inline(always)]
    fn put_fixed(&mut self, _bit: bool, _prob: u8) {}

    #[inline(always)]
    fn put_sign(&mut self, _neg: bool) {}
}

struct EmitSink<'a> {
    enc: &'a mut BoolEncoder,
    probs: &'a [[[[u8; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
}

impl TokenSink for EmitSink<'_> {
    #[inline(always)]
    fn put(&mut self, t: usize, band: usize, ctx: usize, p_idx: usize, bit: bool) {
        let prob = self.probs[t][band][ctx][p_idx];
        self.enc.put_bit(bit, prob);
    }

    #[inline(always)]
    fn put_fixed(&mut self, bit: bool, prob: u8) {
        self.enc.put_bit(bit, prob);
    }

    #[inline(always)]
    fn put_sign(&mut self, neg: bool) {
        self.enc.put_flag(neg);
    }
}

/// Visits every boolean decision of one 4x4 residual block (exact dual of `vp8::decode_block_reg`).
#[inline(always)]
fn visit_block_tokens<S: TokenSink>(
    sink: &mut S,
    block_type: usize,
    ctx0: usize,
    start: usize,
    coeffs: &[i16],
) {
    if coeffs.is_empty() {
        sink.put(block_type, COEFF_BANDS[start], ctx0, 0, false);
        return;
    }
    let mut ctx = ctx0;
    sink.put(block_type, COEFF_BANDS[start], ctx, 0, true);
    let last_idx = coeffs.len() - 1;
    for (offset, &raw_v) in coeffs.iter().enumerate() {
        let n = start + offset;
        let band = COEFF_BANDS[n];
        let v = raw_v as i32;
        if v == 0 {
            sink.put(block_type, band, ctx, 1, false);
            ctx = 0;
            continue;
        }
        sink.put(block_type, band, ctx, 1, true);
        let mag = v.abs();
        if mag == 1 {
            sink.put(block_type, band, ctx, 2, false);
            ctx = 1;
        } else {
            sink.put(block_type, band, ctx, 2, true);
            if mag <= 4 {
                sink.put(block_type, band, ctx, 3, false);
                if mag == 2 {
                    sink.put(block_type, band, ctx, 4, false);
                } else {
                    sink.put(block_type, band, ctx, 4, true);
                    sink.put(block_type, band, ctx, 5, mag == 4);
                }
            } else {
                sink.put(block_type, band, ctx, 3, true);
                if mag <= 10 {
                    sink.put(block_type, band, ctx, 6, false);
                    if mag <= 6 {
                        sink.put(block_type, band, ctx, 7, false);
                        sink.put_fixed((mag - 5) != 0, 159);
                    } else {
                        sink.put(block_type, band, ctx, 7, true);
                        let rem = mag - 7;
                        sink.put_fixed((rem & 2) != 0, 165);
                        sink.put_fixed((rem & 1) != 0, 145);
                    }
                } else {
                    sink.put(block_type, band, ctx, 6, true);
                    let (b1, b0, rem, extra_probs): (bool, bool, i32, &[u8]) = if mag <= 18 {
                        (false, false, mag - 11, CAT3_PROBS)
                    } else if mag <= 34 {
                        (false, true, mag - 19, CAT4_PROBS)
                    } else if mag <= 66 {
                        (true, false, mag - 35, CAT5_PROBS)
                    } else {
                        (true, true, (mag - 67).min(2047), CAT6_PROBS)
                    };
                    sink.put(block_type, band, ctx, 8, b1);
                    sink.put(block_type, band, ctx, if b1 { 10 } else { 9 }, b0);
                    let nbits = extra_probs.len();
                    for (i, &pr) in extra_probs.iter().enumerate() {
                        sink.put_fixed(((rem >> (nbits - 1 - i)) & 1) != 0, pr);
                    }
                }
            }
            ctx = 2;
        }
        sink.put_sign(v < 0);

        let next_n = n + 1;
        if next_n < 16 {
            let more = offset < last_idx;
            sink.put(block_type, COEFF_BANDS[next_n], ctx, 0, more);
        }
    }
}

/// Reusable VP8 intra-only lossy encoder keeping scratch buffers across frames (INV-7).
#[derive(Default)]
pub struct Vp8Encoder {
    src_y: Vec<u8>,
    src_u: Vec<u8>,
    src_v: Vec<u8>,
    rec_y: Vec<u8>,
    rec_u: Vec<u8>,
    rec_v: Vec<u8>,
    mbs: Vec<MbRecord>,
    block_lens: Vec<u8>,
    coeff_pool: Vec<i16>,
    top_modes: Vec<u8>,
    top_nz: Vec<MbNonZero>,
    part0: BoolEncoder,
    part1: BoolEncoder,
}

impl Vp8Encoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes strided BGRA pixels (`width x height`) as an RFC 9649 lossy `RIFF/WEBP/VP8 `
    /// image at `quality` (`0.0..=100.0`). Returns the number of bytes written to `dst`.
    pub fn encode_bgra_strided(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        bytes_per_row: usize,
        quality: f32,
        dst: &mut [u8],
    ) -> Result<usize> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::DimensionMismatch);
        }
        let w = width as usize;
        let h = height as usize;
        let pixels = w.checked_mul(h).ok_or(Error::DimensionMismatch)?;
        if pixels > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let row_bytes = w.checked_mul(4).ok_or(Error::DimensionMismatch)?;
        if bytes_per_row < row_bytes {
            return Err(Error::DimensionMismatch);
        }
        let min_src = (h - 1)
            .checked_mul(bytes_per_row)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(Error::DimensionMismatch)?;
        if bgra.len() < min_src {
            return Err(Error::DimensionMismatch);
        }
        if !quality.is_finite() {
            return Err(Error::InvalidHeader);
        }

        let costs = default_costs();
        let mb_w = (w + 15) >> 4;
        let mb_h = (h + 15) >> 4;
        let total_mbs = mb_w * mb_h;
        let src_y_stride = mb_w * 16;
        let src_uv_stride = mb_w * 8;
        let rec_y_stride = mb_w * 16 + 2 * PLANE_PAD;
        let rec_uv_stride = mb_w * 8 + 2 * PLANE_PAD;

        let src_y_len = mb_h * 16 * src_y_stride;
        let src_uv_len = mb_h * 8 * src_uv_stride;
        if self.src_y.len() < src_y_len {
            self.src_y.resize(src_y_len, 0);
        }
        if self.src_u.len() < src_uv_len {
            self.src_u.resize(src_uv_len, 0);
        }
        if self.src_v.len() < src_uv_len {
            self.src_v.resize(src_uv_len, 0);
        }

        let rec_y_len = (mb_h * 16 + 1) * rec_y_stride + PLANE_PAD;
        let rec_uv_len = (mb_h * 8 + 1) * rec_uv_stride + PLANE_PAD;
        if self.rec_y.len() < rec_y_len {
            self.rec_y.resize(rec_y_len, 0);
        }
        if self.rec_u.len() < rec_uv_len {
            self.rec_u.resize(rec_uv_len, 0);
        }
        if self.rec_v.len() < rec_uv_len {
            self.rec_v.resize(rec_uv_len, 0);
        }

        self.rec_y[PLANE_PAD - 1..PLANE_PAD + mb_w * 16 + 4].fill(127);
        self.rec_u[PLANE_PAD - 1..PLANE_PAD + mb_w * 8 + 4].fill(127);
        self.rec_v[PLANE_PAD - 1..PLANE_PAD + mb_w * 8 + 4].fill(127);
        for r in 1..=(mb_h * 16) {
            self.rec_y[r * rec_y_stride + PLANE_PAD - 1] = 129;
        }
        for r in 1..=(mb_h * 8) {
            self.rec_u[r * rec_uv_stride + PLANE_PAD - 1] = 129;
            self.rec_v[r * rec_uv_stride + PLANE_PAD - 1] = 129;
        }

        // 1. Convert BGRA -> padded YUV420 planes.
        bgra_to_yuv420_planes(
            bgra,
            w,
            h,
            bytes_per_row,
            &mut self.src_y[..src_y_len],
            src_y_stride,
            &mut self.src_u[..src_uv_len],
            &mut self.src_v[..src_uv_len],
            src_uv_stride,
        );

        let qp = QuantParams::from_quality(quality);

        if self.top_modes.len() < mb_w * 4 {
            self.top_modes.resize(mb_w * 4, B_DC_PRED);
        }
        self.top_modes[..mb_w * 4].fill(B_DC_PRED);
        if self.top_nz.len() < mb_w {
            self.top_nz.resize(mb_w, MbNonZero::default());
        }
        self.top_nz[..mb_w].fill(MbNonZero::default());

        self.mbs.clear();
        self.mbs.reserve(total_mbs);
        self.block_lens.clear();
        self.block_lens.reserve(total_mbs * 25);
        self.coeff_pool.clear();
        self.coeff_pool.reserve(total_mbs * 64);

        let mut skip_count = 0usize;
        let mut src_y_mb = [0u8; 256];
        let mut src_u_mb = [0u8; 64];
        let mut src_v_mb = [0u8; 64];

        // 2. Pass 1: Closed-loop RDO intra mode decision + trellis quantization on winners.
        for mb_y in 0..mb_h {
            let mut left_modes = [B_DC_PRED; 4];
            let mut left_nz = MbNonZero::default();
            let rec_y_row = (mb_y * 16 + 1) * rec_y_stride + PLANE_PAD;
            let rec_uv_row = (mb_y * 8 + 1) * rec_uv_stride + PLANE_PAD;

            for mb_x in 0..mb_w {
                let y_off = rec_y_row + mb_x * 16;
                let uv_off = rec_uv_row + mb_x * 8;

                let sy_base = mb_y * 16 * src_y_stride + mb_x * 16;
                for r in 0..16 {
                    src_y_mb[r * 16..r * 16 + 16]
                        .copy_from_slice(&self.src_y[sy_base + r * src_y_stride..sy_base + r * src_y_stride + 16]);
                }
                let suv_base = mb_y * 8 * src_uv_stride + mb_x * 8;
                for r in 0..8 {
                    src_u_mb[r * 8..r * 8 + 8]
                        .copy_from_slice(&self.src_u[suv_base + r * src_uv_stride..suv_base + r * src_uv_stride + 8]);
                    src_v_mb[r * 8..r * 8 + 8]
                        .copy_from_slice(&self.src_v[suv_base + r * src_uv_stride..suv_base + r * src_uv_stride + 8]);
                }

                let mut y_top = [0u8; 16];
                y_top.copy_from_slice(&self.rec_y[y_off - rec_y_stride..y_off - rec_y_stride + 16]);
                let mut y_left = [0u8; 16];
                for r in 0..16 {
                    y_left[r] = self.rec_y[y_off + r * rec_y_stride - 1];
                }
                let y_tl = self.rec_y[y_off - rec_y_stride - 1];

                let top_nz_in = self.top_nz[mb_x];
                let left_nz_in = left_nz;

                // --- 2a. Screen 4 I16x16 modes fast -> trellis + recon ONLY the winner ---
                let i16_res = choose_best_i16(
                    &src_y_mb,
                    mb_y > 0,
                    mb_x > 0,
                    &y_top,
                    &y_left,
                    y_tl,
                    &qp,
                    costs,
                    top_nz_in,
                    left_nz_in,
                );

                // --- 2b. Evaluate I4x4 (SATD + fast screen -> trellis ONLY on winner, early-out vs I16) ---
                let i4_res = if i16_res.sse == 0 && i16_res.all_zero {
                    None
                } else {
                    let tr_row = y_off - rec_y_stride;
                    let mb_tr = if mb_x + 1 < mb_w || mb_y == 0 {
                        [
                            self.rec_y[tr_row + 16],
                            self.rec_y[tr_row + 17],
                            self.rec_y[tr_row + 18],
                            self.rec_y[tr_row + 19],
                        ]
                    } else {
                        [self.rec_y[tr_row + 15]; 4]
                    };
                    let mut tm_copy = [0u8; 4];
                    tm_copy.copy_from_slice(&self.top_modes[mb_x * 4..mb_x * 4 + 4]);
                    let mut lm_copy = left_modes;
                    try_i4x4(
                        &src_y_mb,
                        &mut self.rec_y,
                        y_off,
                        rec_y_stride,
                        mb_tr,
                        &qp,
                        costs,
                        &mut tm_copy,
                        &mut lm_copy,
                        top_nz_in.nz & 0x0F,
                        left_nz_in.nz & 0x0F,
                        i16_res.rd,
                    )
                };

                let (is_i4x4, y_mode, b_modes, y_all_zero) = if let Some(ref i4) = i4_res {
                    self.top_modes[mb_x * 4..mb_x * 4 + 4].copy_from_slice(&i4.out_top_modes);
                    left_modes = i4.out_left_modes;
                    self.top_nz[mb_x].nz = (self.top_nz[mb_x].nz & 0xF0) | (i4.out_top_nz & 0x0F);
                    left_nz.nz = (left_nz.nz & 0xF0) | (i4.out_left_nz & 0x0F);
                    (true, B_DC_PRED, i4.b_modes, i4.all_zero)
                } else {
                    for r in 0..16 {
                        self.rec_y[y_off + r * rec_y_stride..y_off + r * rec_y_stride + 16]
                            .copy_from_slice(&i16_res.recon[r * 16..r * 16 + 16]);
                    }
                    self.top_modes[mb_x * 4..mb_x * 4 + 4].fill(i16_res.mode);
                    left_modes.fill(i16_res.mode);
                    self.top_nz[mb_x].nz = (self.top_nz[mb_x].nz & 0xF0) | (i16_res.out_top_nz & 0x0F);
                    left_nz.nz = (left_nz.nz & 0xF0) | (i16_res.out_left_nz & 0x0F);
                    self.top_nz[mb_x].nz_dc = i16_res.out_nz_dc;
                    left_nz.nz_dc = i16_res.out_nz_dc;
                    (false, i16_res.mode, [B_DC_PRED; 16], i16_res.all_zero)
                };

                // --- 2c. Screen 4 UV modes fast -> trellis + recon ONLY the winner ---
                let mut u_top = [0u8; 8];
                let mut v_top = [0u8; 8];
                u_top.copy_from_slice(&self.rec_u[uv_off - rec_uv_stride..uv_off - rec_uv_stride + 8]);
                v_top.copy_from_slice(&self.rec_v[uv_off - rec_uv_stride..uv_off - rec_uv_stride + 8]);
                let mut u_left = [0u8; 8];
                let mut v_left = [0u8; 8];
                for r in 0..8 {
                    u_left[r] = self.rec_u[uv_off + r * rec_uv_stride - 1];
                    v_left[r] = self.rec_v[uv_off + r * rec_uv_stride - 1];
                }
                let u_tl = self.rec_u[uv_off - rec_uv_stride - 1];
                let v_tl = self.rec_v[uv_off - rec_uv_stride - 1];

                let uv_res = choose_best_uv(
                    &src_u_mb,
                    &src_v_mb,
                    mb_y > 0,
                    mb_x > 0,
                    &u_top,
                    &u_left,
                    u_tl,
                    &v_top,
                    &v_left,
                    v_tl,
                    &qp,
                    costs,
                    top_nz_in.nz >> 4,
                    left_nz_in.nz >> 4,
                );

                for r in 0..8 {
                    self.rec_u[uv_off + r * rec_uv_stride..uv_off + r * rec_uv_stride + 8]
                        .copy_from_slice(&uv_res.recon_u[r * 8..r * 8 + 8]);
                    self.rec_v[uv_off + r * rec_uv_stride..uv_off + r * rec_uv_stride + 8]
                        .copy_from_slice(&uv_res.recon_v[r * 8..r * 8 + 8]);
                }
                self.top_nz[mb_x].nz = (self.top_nz[mb_x].nz & 0x0F) | (uv_res.out_top_nz << 4);
                left_nz.nz = (left_nz.nz & 0x0F) | (uv_res.out_left_nz << 4);

                let mb_skip = y_all_zero && uv_res.all_zero;
                if mb_skip {
                    skip_count += 1;
                }

                self.mbs.push(MbRecord {
                    is_i4x4,
                    skip: mb_skip,
                    y_mode,
                    uv_mode: uv_res.mode,
                    b_modes,
                });

                if !mb_skip {
                    if let Some(i4) = i4_res {
                        for k in 0..16 {
                            let len = i4.lens[k];
                            self.block_lens.push(len);
                            if len > 0 {
                                self.coeff_pool.extend_from_slice(&i4.levels[k][0..len as usize]);
                            }
                        }
                    } else {
                        self.block_lens.push(i16_res.y2_len);
                        if i16_res.y2_len > 0 {
                            self.coeff_pool
                                .extend_from_slice(&i16_res.y2_levels[0..i16_res.y2_len as usize]);
                        }
                        for k in 0..16 {
                            let len = i16_res.y1_lens[k];
                            self.block_lens.push(len);
                            if len > 0 {
                                self.coeff_pool.extend_from_slice(&i16_res.y1_levels[k][1..len as usize]);
                            }
                        }
                    }
                    for k in 0..4 {
                        let len = uv_res.u_lens[k];
                        self.block_lens.push(len);
                        if len > 0 {
                            self.coeff_pool.extend_from_slice(&uv_res.u_levels[k][0..len as usize]);
                        }
                    }
                    for k in 0..4 {
                        let len = uv_res.v_lens[k];
                        self.block_lens.push(len);
                        if len > 0 {
                            self.coeff_pool.extend_from_slice(&uv_res.v_levels[k][0..len as usize]);
                        }
                    }
                }
            }
        }

        // 3. Decide whether `use_skip_proba` saves bits.
        let (use_skip_proba, skip_prob) = if skip_count > 0 && total_mbs > 0 {
            let non_skip = total_mbs - skip_count;
            let p = (((non_skip * 256) + (total_mbs / 2)) / total_mbs).clamp(1, 255) as u8;
            let flag_bits =
                8 * 256 + (non_skip as u64) * (cost0(p) as u64) + (skip_count as u64) * (cost1(p) as u64);
            let eob_saved = (skip_count as u64) * 24 * 120;
            if eob_saved > flag_bits {
                (true, p)
            } else {
                (false, 255)
            }
        } else {
            (false, 255)
        };

        // 4. Pass 2a: Tally exact token branch statistics & compute optimal probability updates.
        let mut counter = CountSink::default();
        self.visit_all_residuals(mb_w, mb_h, use_skip_proba, &mut counter);

        let mut opt_probs = DEFAULT_COEFF_PROBS;
        let mut updated = [[[[false; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES];
        for t in 0..NUM_TYPES {
            for b in 0..NUM_BANDS {
                for c in 0..NUM_CTX {
                    for p in 0..NUM_PROBAS {
                        let n0 = counter.counts[t][b][c][p][0] as u64;
                        let n1 = counter.counts[t][b][c][p][1] as u64;
                        let tot = n0 + n1;
                        if tot == 0 {
                            continue;
                        }
                        let p_new = (((256 * n0) + (tot >> 1)) / tot).clamp(1, 255) as u8;
                        let p_old = DEFAULT_COEFF_PROBS[t][b][c][p];
                        if p_new == p_old {
                            continue;
                        }
                        let upd_p = COEFF_UPDATE_PROBS[t][b][c][p];
                        let old_cost = n0 * (cost0(p_old) as u64) + n1 * (cost1(p_old) as u64) + (cost0(upd_p) as u64);
                        let new_cost = n0 * (cost0(p_new) as u64)
                            + n1 * (cost1(p_new) as u64)
                            + (cost1(upd_p) as u64)
                            + 8 * 256;
                        if new_cost < old_cost {
                            opt_probs[t][b][c][p] = p_new;
                            updated[t][b][c][p] = true;
                        }
                    }
                }
            }
        }

        // 5. Pass 2b: Emit Partition 0.
        self.part0.reset();
        self.part0.reserve(total_mbs * 3 + 256);

        self.part0.put_flag(false);
        self.part0.put_flag(false);
        self.part0.put_flag(false);
        self.part0.put_flag(false);
        self.part0.put_bits(qp.filter_level as u32, 6);
        self.part0.put_bits(qp.filter_sharpness as u32, 3);
        self.part0.put_flag(false);
        self.part0.put_bits(0, 2);
        self.part0.put_bits(qp.base_q as u32, 7);
        put_optional_delta4(&mut self.part0, qp.dqy1_dc);
        put_optional_delta4(&mut self.part0, qp.dqy2_dc);
        put_optional_delta4(&mut self.part0, qp.dqy2_ac);
        put_optional_delta4(&mut self.part0, qp.dquv_dc);
        put_optional_delta4(&mut self.part0, qp.dquv_ac);
        self.part0.put_flag(false);

        for t in 0..NUM_TYPES {
            for b in 0..NUM_BANDS {
                for c in 0..NUM_CTX {
                    for p in 0..NUM_PROBAS {
                        let upd_p = COEFF_UPDATE_PROBS[t][b][c][p];
                        if updated[t][b][c][p] {
                            self.part0.put_bit(true, upd_p);
                            self.part0.put_bits(opt_probs[t][b][c][p] as u32, 8);
                        } else {
                            self.part0.put_bit(false, upd_p);
                        }
                    }
                }
            }
        }

        if use_skip_proba {
            self.part0.put_flag(true);
            self.part0.put_bits(skip_prob as u32, 8);
        } else {
            self.part0.put_flag(false);
        }

        self.top_modes[..mb_w * 4].fill(B_DC_PRED);
        for mb_y in 0..mb_h {
            let mut left_modes = [B_DC_PRED; 4];
            for mb_x in 0..mb_w {
                let mb = self.mbs[mb_y * mb_w + mb_x];
                if use_skip_proba {
                    self.part0.put_bit(mb.skip, skip_prob);
                }
                if mb.is_i4x4 {
                    self.part0.put_bit(false, 145);
                    for by in 0..4 {
                        let mut left_m = left_modes[by];
                        for bx in 0..4 {
                            let above_m = self.top_modes[mb_x * 4 + bx];
                            let mode = mb.b_modes[by * 4 + bx];
                            encode_bmode(&mut self.part0, mode, &KF_BMODE_PROBS[above_m as usize][left_m as usize]);
                            self.top_modes[mb_x * 4 + bx] = mode;
                            left_m = mode;
                        }
                        left_modes[by] = left_m;
                    }
                } else {
                    self.part0.put_bit(true, 145);
                    encode_i16_mode(&mut self.part0, mb.y_mode);
                    self.top_modes[mb_x * 4..mb_x * 4 + 4].fill(mb.y_mode);
                    left_modes.fill(mb.y_mode);
                }
                encode_uv_mode(&mut self.part0, mb.uv_mode);
            }
        }
        let p0_len = self.part0.finish().len();
        if p0_len > MAX_PART0_SIZE {
            return Err(Error::Unsupported);
        }

        // 6. Pass 2c: Emit Partition 1.
        self.part1.reset();
        self.part1.reserve(self.coeff_pool.len() + 256);
        let mut p1 = core::mem::take(&mut self.part1);
        {
            let mut sink = EmitSink {
                enc: &mut p1,
                probs: &opt_probs,
            };
            self.visit_all_residuals(mb_w, mb_h, use_skip_proba, &mut sink);
        }
        let p1_len = p1.finish().len();

        // 7. Assemble RIFF/WEBP/`VP8 ` container directly into `dst`.
        let vp8_len = 10 + p0_len + p1_len;
        let pad = vp8_len & 1;
        let total_len = 20 + vp8_len + pad;
        let write_result = if total_len > dst.len() {
            Err(Error::BufferTooSmall)
        } else {
            let riff_size = (4 + 8 + vp8_len + pad) as u32;
            dst[0..4].copy_from_slice(b"RIFF");
            dst[4..8].copy_from_slice(&riff_size.to_le_bytes());
            dst[8..12].copy_from_slice(b"WEBP");
            dst[12..16].copy_from_slice(b"VP8 ");
            dst[16..20].copy_from_slice(&(vp8_len as u32).to_le_bytes());

            let frame_tag = (1u32 << 4) | ((p0_len as u32) << 5);
            dst[20] = (frame_tag & 0xFF) as u8;
            dst[21] = ((frame_tag >> 8) & 0xFF) as u8;
            dst[22] = ((frame_tag >> 16) & 0xFF) as u8;
            dst[23..26].copy_from_slice(&VP8_START_CODE);
            dst[26..28].copy_from_slice(&(width as u16).to_le_bytes());
            dst[28..30].copy_from_slice(&(height as u16).to_le_bytes());

            let p0_start = 30;
            let p1_start = p0_start + p0_len;
            dst[p0_start..p1_start].copy_from_slice(self.part0.as_slice());
            dst[p1_start..p1_start + p1_len].copy_from_slice(p1.as_slice());
            if pad == 1 {
                dst[total_len - 1] = 0;
            }
            Ok(total_len)
        };

        self.part1 = p1;
        write_result
    }

    fn visit_all_residuals<S: TokenSink>(&mut self, mb_w: usize, mb_h: usize, use_skip_proba: bool, sink: &mut S) {
        self.top_nz[..mb_w].fill(MbNonZero::default());
        let mut len_cursor = 0usize;
        let mut coeff_cursor = 0usize;

        for mb_y in 0..mb_h {
            let mut left_nz = MbNonZero::default();
            for mb_x in 0..mb_w {
                let mb = self.mbs[mb_y * mb_w + mb_x];
                if mb.skip {
                    if use_skip_proba {
                        self.top_nz[mb_x].nz = 0;
                        left_nz.nz = 0;
                        if !mb.is_i4x4 {
                            self.top_nz[mb_x].nz_dc = 0;
                            left_nz.nz_dc = 0;
                        }
                        continue;
                    }
                    let (first, y_type) = if !mb.is_i4x4 {
                        let ctx = (self.top_nz[mb_x].nz_dc + left_nz.nz_dc) as usize;
                        visit_block_tokens(sink, 1, ctx, 0, &[]);
                        self.top_nz[mb_x].nz_dc = 0;
                        left_nz.nz_dc = 0;
                        (1usize, 0usize)
                    } else {
                        (0usize, 3usize)
                    };
                    let mut tnz = self.top_nz[mb_x].nz & 0x0F;
                    let mut lnz = left_nz.nz & 0x0F;
                    for _by in 0..4 {
                        let mut l = lnz & 1;
                        for _bx in 0..4 {
                            let ctx = (l + (tnz & 1)) as usize;
                            visit_block_tokens(sink, y_type, ctx, first, &[]);
                            l = 0;
                            tnz >>= 1;
                        }
                        tnz >>= 4;
                        lnz >>= 1;
                    }
                    for ch in 0..2 {
                        let shift = 4 + ch * 2;
                        let mut c_tnz = self.top_nz[mb_x].nz >> shift;
                        let mut c_lnz = left_nz.nz >> shift;
                        for _by in 0..2 {
                            let mut l = c_lnz & 1;
                            for _bx in 0..2 {
                                let ctx = (l + (c_tnz & 1)) as usize;
                                visit_block_tokens(sink, 2, ctx, 0, &[]);
                                l = 0;
                                c_tnz >>= 1;
                            }
                            c_tnz >>= 2;
                            c_lnz >>= 1;
                        }
                    }
                    self.top_nz[mb_x].nz = 0;
                    left_nz.nz = 0;
                    continue;
                }

                let (first, y_type) = if !mb.is_i4x4 {
                    let y2_len = self.block_lens[len_cursor] as usize;
                    len_cursor += 1;
                    let y2_slice = &self.coeff_pool[coeff_cursor..coeff_cursor + y2_len];
                    coeff_cursor += y2_len;
                    let ctx = (self.top_nz[mb_x].nz_dc + left_nz.nz_dc) as usize;
                    visit_block_tokens(sink, 1, ctx, 0, y2_slice);
                    let dc_flag = u8::from(y2_len > 0);
                    self.top_nz[mb_x].nz_dc = dc_flag;
                    left_nz.nz_dc = dc_flag;
                    (1usize, 0usize)
                } else {
                    (0usize, 3usize)
                };

                let mut tnz = self.top_nz[mb_x].nz & 0x0F;
                let mut lnz = left_nz.nz & 0x0F;
                for _by in 0..4 {
                    let mut l = lnz & 1;
                    for _bx in 0..4 {
                        let blen = self.block_lens[len_cursor] as usize;
                        len_cursor += 1;
                        let count = blen.saturating_sub(first);
                        let slice = &self.coeff_pool[coeff_cursor..coeff_cursor + count];
                        coeff_cursor += count;
                        let ctx = (l + (tnz & 1)) as usize;
                        visit_block_tokens(sink, y_type, ctx, first, slice);
                        l = u8::from(count > 0);
                        tnz = (tnz >> 1) | (l << 7);
                    }
                    tnz >>= 4;
                    lnz = (lnz >> 1) | (l << 7);
                }
                let mut out_t_nz = tnz;
                let mut out_l_nz = lnz >> 4;

                for ch in 0..2 {
                    let shift = 4 + ch * 2;
                    let mut c_tnz = self.top_nz[mb_x].nz >> shift;
                    let mut c_lnz = left_nz.nz >> shift;
                    for _by in 0..2 {
                        let mut l = c_lnz & 1;
                        for _bx in 0..2 {
                            let blen = self.block_lens[len_cursor] as usize;
                            len_cursor += 1;
                            let slice = &self.coeff_pool[coeff_cursor..coeff_cursor + blen];
                            coeff_cursor += blen;
                            let ctx = (l + (c_tnz & 1)) as usize;
                            visit_block_tokens(sink, 2, ctx, 0, slice);
                            l = u8::from(blen > 0);
                            c_tnz = (c_tnz >> 1) | (l << 3);
                        }
                        c_tnz >>= 2;
                        c_lnz = (c_lnz >> 1) | (l << 5);
                    }
                    out_t_nz |= (c_tnz & 0x03) << shift;
                    out_l_nz |= ((c_lnz >> 4) & 0x03) << shift;
                }
                self.top_nz[mb_x].nz = out_t_nz;
                left_nz.nz = out_l_nz;
            }
        }
    }
}

#[inline]
fn put_optional_delta4(enc: &mut BoolEncoder, delta: i32) {
    if delta == 0 {
        enc.put_flag(false);
    } else {
        enc.put_flag(true);
        enc.put_signed_bits(delta, 4);
    }
}

#[inline]
fn encode_i16_mode(enc: &mut BoolEncoder, mode: u8) {
    match mode {
        DC_PRED => {
            enc.put_bit(false, 156);
            enc.put_bit(false, 163);
        }
        V_PRED => {
            enc.put_bit(false, 156);
            enc.put_bit(true, 163);
        }
        H_PRED => {
            enc.put_bit(true, 156);
            enc.put_bit(false, 128);
        }
        _ => {
            enc.put_bit(true, 156);
            enc.put_bit(true, 128);
        }
    }
}

#[inline]
fn encode_uv_mode(enc: &mut BoolEncoder, mode: u8) {
    match mode {
        DC_PRED => enc.put_bit(false, 142),
        V_PRED => {
            enc.put_bit(true, 142);
            enc.put_bit(false, 114);
        }
        H_PRED => {
            enc.put_bit(true, 142);
            enc.put_bit(true, 114);
            enc.put_bit(false, 183);
        }
        _ => {
            enc.put_bit(true, 142);
            enc.put_bit(true, 114);
            enc.put_bit(true, 183);
        }
    }
}

#[inline]
fn encode_bmode(enc: &mut BoolEncoder, mode: u8, probs: &[u8; 9]) {
    match mode {
        B_DC_PRED => enc.put_bit(false, probs[0]),
        B_TM_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(false, probs[1]);
        }
        B_VE_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(false, probs[2]);
        }
        B_HE_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(false, probs[3]);
            enc.put_bit(false, probs[4]);
        }
        B_RD_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(false, probs[3]);
            enc.put_bit(true, probs[4]);
            enc.put_bit(false, probs[5]);
        }
        B_VR_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(false, probs[3]);
            enc.put_bit(true, probs[4]);
            enc.put_bit(true, probs[5]);
        }
        B_LD_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(true, probs[3]);
            enc.put_bit(false, probs[6]);
        }
        B_VL_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(true, probs[3]);
            enc.put_bit(true, probs[6]);
            enc.put_bit(false, probs[7]);
        }
        B_HD_PRED => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(true, probs[3]);
            enc.put_bit(true, probs[6]);
            enc.put_bit(true, probs[7]);
            enc.put_bit(false, probs[8]);
        }
        _ => {
            enc.put_bit(true, probs[0]);
            enc.put_bit(true, probs[1]);
            enc.put_bit(true, probs[2]);
            enc.put_bit(true, probs[3]);
            enc.put_bit(true, probs[6]);
            enc.put_bit(true, probs[7]);
            enc.put_bit(true, probs[8]);
        }
    }
}

struct I16Result {
    mode: u8,
    rd: u64,
    sse: u32,
    all_zero: bool,
    recon: [u8; 256],
    y2_levels: [i16; 16],
    y2_len: u8,
    y1_levels: [[i16; 16]; 16],
    y1_lens: [u8; 16],
    out_top_nz: u8,
    out_left_nz: u8,
    out_nz_dc: u8,
}

#[allow(clippy::too_many_arguments)]
fn choose_best_i16(
    src: &[u8; 256],
    has_top: bool,
    has_left: bool,
    top: &[u8; 16],
    left: &[u8; 16],
    tl: u8,
    qp: &QuantParams,
    costs: &DefaultCostTables,
    top_nz_in: MbNonZero,
    left_nz_in: MbNonZero,
) -> I16Result {
    const I16_MODES: [u8; 4] = [DC_PRED, V_PRED, H_PRED, TM_PRED];

    // Stage A0: DC-invariant NEON/SSE2 AC-SSE pre-screen of all 4 modes -> pick top 1..2.
    // Subtracting the MB mean matches I16x16 physics because Y2 absorbs a constant DC shift cheaply.
    let mut preds = [[0u8; 256]; 4];
    let mut top0 = (u64::MAX, 0usize);
    let mut top1 = (u64::MAX, 0usize);
    for (mi, &mode) in I16_MODES.iter().enumerate() {
        predict_16x16_tight(mode, has_top, has_left, top, left, tl, &mut preds[mi]);
        let score = ((ac_sse16x16(src, &preds[mi]) as u64) << 8) + qp.lambda_i16 * (i16_mode_cost(mode) as u64);
        if score < top0.0 {
            top1 = top0;
            top0 = (score, mi);
        } else if score < top1.0 {
            top1 = (score, mi);
        }
    }

    // Stage A1: Transform-domain deadzone screening on top 1..2 modes.
    let n_screen = if top0.0.saturating_mul(100) < top1.0.saturating_mul(55) {
        1
    } else {
        2
    };
    let screen_list = [top0.1, top1.1];

    let mut best_mode = I16_MODES[top0.1];
    let mut best_mi = top0.1;
    let mut best_screen_rd = INF_COST;
    let mut best_raw = [[0i16; 16]; 16];
    let mut best_y2_raw = [0i16; 16];

    let mut raw_blocks = [[0i16; 16]; 16];
    let mut dcs = [0i16; 16];
    let mut raw_y2 = [0i16; 16];
    let y2_ctx = (top_nz_in.nz_dc + left_nz_in.nz_dc) as usize;

    for &mi in &screen_list[..n_screen] {
        let mode = I16_MODES[mi];
        let pred = &preds[mi];
        for by in 0..4 {
            for bx in 0..4 {
                let idx = by * 4 + bx;
                let off = by * 64 + bx * 4;
                forward_dct4x4(src, off, 16, pred, off, 16, &mut raw_blocks[idx]);
                dcs[idx] = raw_blocks[idx][0];
            }
        }
        forward_wht4x4(&dcs, &mut raw_y2);

        if n_screen == 1 {
            best_mode = mode;
            best_mi = mi;
            best_raw = raw_blocks;
            best_y2_raw = raw_y2;
            break;
        }

        let (mut dist, mut rate, _) = fast_screen_block_rd(&raw_y2, &qp.y2, 4, costs, 1, y2_ctx, 0);
        rate += i16_mode_cost(mode);

        let mut tnz = top_nz_in.nz & 0x0F;
        let mut lnz = left_nz_in.nz & 0x0F;
        for by in 0..4 {
            let mut l = lnz & 1;
            for bx in 0..4 {
                let idx = by * 4 + bx;
                let ctx = (l + (tnz & 1)) as usize;
                let (bd, br, bnz) = fast_screen_block_rd(&raw_blocks[idx], &qp.y1, 6, costs, 0, ctx, 1);
                dist += bd;
                rate += br;
                l = u8::from(bnz);
                tnz = (tnz >> 1) | (l << 7);
            }
            tnz >>= 4;
            lnz = (lnz >> 1) | (l << 7);
        }

        let rd = dist + qp.lambda_i16 * (rate as u64);
        if rd < best_screen_rd {
            best_screen_rd = rd;
            best_mode = mode;
            best_mi = mi;
            best_raw = raw_blocks;
            best_y2_raw = raw_y2;
        }
    }
    let mut best_pred = preds[best_mi];

    // Stage B: Exact trellis quantization + reconstruction ONLY on the winning I16x16 mode.
    let mut y2_zz = [0i16; 16];
    let (y2_len, y2_rate) = trellis_quantize_block(
        &best_y2_raw,
        &qp.y2,
        4,
        qp.lambda_trellis_y2,
        costs,
        1,
        y2_ctx,
        0,
        &mut y2_zz,
    );

    let mut y_dq = [0i16; 256];
    if y2_len > 1 {
        let mut y2_dq = [0i16; 16];
        for n in 0..y2_len {
            let lv = y2_zz[n];
            if lv != 0 {
                y2_dq[ZIGZAG[n]] = (lv as i32 * qp.y2.q[usize::from(n > 0)] as i32) as i16;
            }
        }
        inverse_wht4x4(&y2_dq, &mut y_dq);
    } else if y2_len == 1 {
        let dc_val = (y2_zz[0] as i32 * qp.y2.q[0] as i32 + 3) >> 3;
        for k in 0..16 {
            y_dq[k * 16] = dc_val as i16;
        }
    }

    let mut y1_zz = [[0i16; 16]; 16];
    let mut y1_lens = [0u8; 16];
    let mut tnz = top_nz_in.nz & 0x0F;
    let mut lnz = left_nz_in.nz & 0x0F;
    let mut rate_bits = i16_mode_cost(best_mode) + y2_rate;
    let mut any_nz = y2_len > 0;

    for by in 0..4 {
        let mut l = lnz & 1;
        for bx in 0..4 {
            let idx = by * 4 + bx;
            let ctx = (l + (tnz & 1)) as usize;
            let (blen, brate) = trellis_quantize_block(
                &best_raw[idx],
                &qp.y1,
                6,
                qp.lambda_trellis_y1,
                costs,
                0,
                ctx,
                1,
                &mut y1_zz[idx],
            );
            y1_lens[idx] = blen as u8;
            rate_bits += brate;
            l = u8::from(blen > 1);
            tnz = (tnz >> 1) | (l << 7);

            let off = by * 64 + bx * 4;
            if blen > 1 {
                any_nz = true;
                let blk = <&mut [i16; 16]>::try_from(&mut y_dq[idx * 16..(idx + 1) * 16]).unwrap();
                for n in 1..blen {
                    let lv = y1_zz[idx][n];
                    if lv != 0 {
                        blk[ZIGZAG[n]] = (lv as i32 * qp.y1.q[1] as i32) as i16;
                    }
                }
                inverse_dct4x4_add(blk, &mut best_pred, off, 16);
            } else if y_dq[idx * 16] != 0 {
                inverse_dct4x4_dc_add(y_dq[idx * 16], &mut best_pred, off, 16);
            }
        }
        tnz >>= 4;
        lnz = (lnz >> 1) | (l << 7);
    }

    let sse = sse16x16(src, &best_pred);
    let rd = ((sse as u64) << 8) + qp.lambda_mode * (rate_bits as u64);

    I16Result {
        mode: best_mode,
        rd,
        sse,
        all_zero: !any_nz,
        recon: best_pred,
        y2_levels: y2_zz,
        y2_len: y2_len as u8,
        y1_levels: y1_zz,
        y1_lens,
        out_top_nz: tnz,
        out_left_nz: lnz >> 4,
        out_nz_dc: u8::from(y2_len > 0),
    }
}

struct I4Result {
    b_modes: [u8; 16],
    levels: [[i16; 16]; 16],
    lens: [u8; 16],
    all_zero: bool,
    out_top_modes: [u8; 4],
    out_left_modes: [u8; 4],
    out_top_nz: u8,
    out_left_nz: u8,
}

#[allow(clippy::too_many_arguments)]
fn try_i4x4(
    src_mb: &[u8; 256],
    rec_y: &mut [u8],
    y_off: usize,
    y_stride: usize,
    mb_tr: [u8; 4],
    qp: &QuantParams,
    costs: &DefaultCostTables,
    top_modes: &mut [u8; 4],
    left_modes: &mut [u8; 4],
    top_nz_in: u8,
    left_nz_in: u8,
    max_rd: u64,
) -> Option<I4Result> {
    let mut total_rd = qp.lambda_mode * (cost0(145) as u64);
    if total_rd >= max_rd {
        return None;
    }

    let mut b_modes = [B_DC_PRED; 16];
    let mut levels = [[0i16; 16]; 16];
    let mut lens = [0u8; 16];
    let mut any_nz = false;

    let mut tnz = top_nz_in & 0x0F;
    let mut lnz = left_nz_in & 0x0F;

    let mut src4 = [0u8; 16];
    let mut preds = [[0u8; 16]; 10];
    let mut raw4 = [0i16; 16];
    let mut dq4 = [0i16; 16];
    let satd_lambda = (qp.y1.q[1] as u64).max(4);

    for (by, left_mode_slot) in left_modes.iter_mut().enumerate() {
        let mut l_nz = lnz & 1;
        let mut left_m = *left_mode_slot;

        for (bx, top_mode_slot) in top_modes.iter_mut().enumerate() {
            let idx = by * 4 + bx;
            let sub_off = y_off + by * 4 * y_stride + bx * 4;

            let mb_o = by * 64 + bx * 4;
            src4[0..4].copy_from_slice(&src_mb[mb_o..mb_o + 4]);
            src4[4..8].copy_from_slice(&src_mb[mb_o + 16..mb_o + 20]);
            src4[8..12].copy_from_slice(&src_mb[mb_o + 32..mb_o + 36]);
            src4[12..16].copy_from_slice(&src_mb[mb_o + 48..mb_o + 52]);

            let top_row = sub_off - y_stride;
            let sub_tr = if bx < 3 {
                [
                    rec_y[top_row + 4],
                    rec_y[top_row + 5],
                    rec_y[top_row + 6],
                    rec_y[top_row + 7],
                ]
            } else {
                mb_tr
            };
            let nb = Neighbors4x4 {
                tl: rec_y[top_row - 1],
                top: [rec_y[top_row], rec_y[top_row + 1], rec_y[top_row + 2], rec_y[top_row + 3]],
                tr: sub_tr,
                left: [
                    rec_y[sub_off - 1],
                    rec_y[sub_off + y_stride - 1],
                    rec_y[sub_off + 2 * y_stride - 1],
                    rec_y[sub_off + 3 * y_stride - 1],
                ],
            };

            let above_m = *top_mode_slot;
            let mcosts = &costs.bmode_costs[above_m as usize][left_m as usize];
            let ctx = (l_nz + (tnz & 1)) as usize;

            // Stage A: Generate all 10 predictions once (sharing edge filters) + batched 128-bit SATD.
            predict_all_4x4(&nb, &mut preds);
            let satds = satd4x4_all10(&src4, &preds);
            let mut best0 = (u64::MAX, 0u8);
            let mut best1 = (u64::MAX, 0u8);
            let mut best2 = (u64::MAX, 0u8);
            for (m, &satd) in satds.iter().enumerate() {
                let mc = mcosts[m] as u64;
                let score = ((satd as u64) << 8) + satd_lambda * mc;
                if score < best0.0 {
                    best2 = best1;
                    best1 = best0;
                    best0 = (score, m as u8);
                } else if score < best1.0 {
                    best2 = best1;
                    best1 = (score, m as u8);
                } else if score < best2.0 {
                    best2 = (score, m as u8);
                }
            }

            // Stage B: Fast transform-domain comparison on top 2..3 SATD candidates
            // (skip only on an exact zero-residual match).
            let mut win_mode = best0.1;
            let mut win_raw = [0i16; 16];
            if satds[win_mode as usize] == 0 {
                // Exact 4x4 match: all DCT coefficients are identically zero.
            } else {
                let mut win_screen_rd = INF_COST;
                let n_cands = if best0.0.saturating_mul(100) < best2.0.saturating_mul(80) {
                    2
                } else {
                    3
                };
                let cands = [best0.1, best1.1, best2.1];
                for &m in &cands[..n_cands] {
                    forward_dct4x4_tight(&src4, &preds[m as usize], &mut raw4);
                    let (bd, br, _) = fast_screen_block_rd(&raw4, &qp.y1, 6, costs, 3, ctx, 0);
                    let rd = bd + qp.lambda_i4 * ((mcosts[m as usize] as u32 + br) as u64);
                    if rd < win_screen_rd {
                        win_screen_rd = rd;
                        win_mode = m;
                        win_raw = raw4;
                    }
                }
            }

            if total_rd + qp.lambda_mode * (mcosts[win_mode as usize] as u64) >= max_rd {
                return None;
            }
            let mut win_pred = preds[win_mode as usize];

            // Stage C: Exact trellis quantization + reconstruction ONLY on the winning 4x4 mode.
            let mut win_lvls = [0i16; 16];
            let (win_len, win_rate) = trellis_quantize_block(
                &win_raw,
                &qp.y1,
                6,
                qp.lambda_trellis_y1,
                costs,
                3,
                ctx,
                0,
                &mut win_lvls,
            );
            if win_len > 1 {
                dq4.fill(0);
                for n in 0..win_len {
                    let lv = win_lvls[n];
                    if lv != 0 {
                        dq4[ZIGZAG[n]] = (lv as i32 * qp.y1.q[usize::from(n > 0)] as i32) as i16;
                    }
                }
                inverse_dct4x4_add(&dq4, &mut win_pred, 0, 4);
            } else if win_len == 1 {
                let dc = (win_lvls[0] as i32 * qp.y1.q[0] as i32) as i16;
                inverse_dct4x4_dc_add(dc, &mut win_pred, 0, 4);
            }

            let sse = sse4x4(&src4, &win_pred);
            let r_total = mcosts[win_mode as usize] as u32 + win_rate;
            total_rd += ((sse as u64) << 8) + qp.lambda_mode * (r_total as u64);
            if total_rd >= max_rd {
                return None;
            }

            rec_y[sub_off..sub_off + 4].copy_from_slice(&win_pred[0..4]);
            rec_y[sub_off + y_stride..sub_off + y_stride + 4].copy_from_slice(&win_pred[4..8]);
            rec_y[sub_off + 2 * y_stride..sub_off + 2 * y_stride + 4].copy_from_slice(&win_pred[8..12]);
            rec_y[sub_off + 3 * y_stride..sub_off + 3 * y_stride + 4].copy_from_slice(&win_pred[12..16]);

            b_modes[idx] = win_mode;
            levels[idx] = win_lvls;
            lens[idx] = win_len as u8;
            if win_len > 0 {
                any_nz = true;
            }

            *top_mode_slot = win_mode;
            left_m = win_mode;
            l_nz = u8::from(win_len > 0);
            tnz = (tnz >> 1) | (l_nz << 7);
        }
        *left_mode_slot = left_m;
        tnz >>= 4;
        lnz = (lnz >> 1) | (l_nz << 7);
    }

    Some(I4Result {
        b_modes,
        levels,
        lens,
        all_zero: !any_nz,
        out_top_modes: *top_modes,
        out_left_modes: *left_modes,
        out_top_nz: tnz,
        out_left_nz: lnz >> 4,
    })
}

struct UvResult {
    mode: u8,
    all_zero: bool,
    recon_u: [u8; 64],
    recon_v: [u8; 64],
    u_levels: [[i16; 16]; 4],
    v_levels: [[i16; 16]; 4],
    u_lens: [u8; 4],
    v_lens: [u8; 4],
    out_top_nz: u8,
    out_left_nz: u8,
}

#[allow(clippy::too_many_arguments)]
fn choose_best_uv(
    src_u: &[u8; 64],
    src_v: &[u8; 64],
    has_top: bool,
    has_left: bool,
    u_top: &[u8; 8],
    u_left: &[u8; 8],
    u_tl: u8,
    v_top: &[u8; 8],
    v_left: &[u8; 8],
    v_tl: u8,
    qp: &QuantParams,
    costs: &DefaultCostTables,
    top_nz_in: u8,
    left_nz_in: u8,
) -> UvResult {
    const UV_MODES: [u8; 4] = [DC_PRED, V_PRED, H_PRED, TM_PRED];

    // Stage A0: Ultra-fast NEON SSE pre-screen over all 4 UV modes -> top 1..2 candidates.
    let mut preds_u = [[0u8; 64]; 4];
    let mut preds_v = [[0u8; 64]; 4];
    let mut top0 = (u64::MAX, 0usize);
    let mut top1 = (u64::MAX, 0usize);
    for (mi, &mode) in UV_MODES.iter().enumerate() {
        predict_8x8_tight(mode, has_top, has_left, u_top, u_left, u_tl, &mut preds_u[mi]);
        predict_8x8_tight(mode, has_top, has_left, v_top, v_left, v_tl, &mut preds_v[mi]);
        let sse = (sse8x8(src_u, &preds_u[mi]) + sse8x8(src_v, &preds_v[mi])) as u64;
        let score = (sse << 8) + qp.lambda_uv * (uv_mode_cost(mode) as u64);
        if score < top0.0 {
            top1 = top0;
            top0 = (score, mi);
        } else if score < top1.0 {
            top1 = (score, mi);
        }
    }

    let n_screen = if top0.0.saturating_mul(100) < top1.0.saturating_mul(55) {
        1
    } else {
        2
    };
    let screen_list = [top0.1, top1.1];

    let mut best_mode = UV_MODES[top0.1];
    let mut best_mi = top0.1;
    let mut best_rd = INF_COST;
    let mut best_raw_u = [[0i16; 16]; 4];
    let mut best_raw_v = [[0i16; 16]; 4];
    let mut raw_u = [[0i16; 16]; 4];
    let mut raw_v = [[0i16; 16]; 4];

    for &mi in &screen_list[..n_screen] {
        let mode = UV_MODES[mi];
        let pred_u = &preds_u[mi];
        let pred_v = &preds_v[mi];

        if n_screen == 1 {
            for by in 0..2 {
                for bx in 0..2 {
                    let idx = by * 2 + bx;
                    let off = by * 32 + bx * 4;
                    forward_dct4x4(src_u, off, 8, pred_u, off, 8, &mut best_raw_u[idx]);
                    forward_dct4x4(src_v, off, 8, pred_v, off, 8, &mut best_raw_v[idx]);
                }
            }
            best_mode = mode;
            best_mi = mi;
            break;
        }

        let mut dist = 0u64;
        let mut rate = uv_mode_cost(mode);

        for (ch, (src_c, pred_c, raw_c)) in [
            (src_u, pred_u, &mut raw_u),
            (src_v, pred_v, &mut raw_v),
        ]
        .into_iter()
        .enumerate()
        {
            let shift = ch * 2;
            let mut c_tnz = top_nz_in >> shift;
            let mut c_lnz = left_nz_in >> shift;
            for by in 0..2 {
                let mut l = c_lnz & 1;
                for bx in 0..2 {
                    let idx = by * 2 + bx;
                    let off = by * 32 + bx * 4;
                    forward_dct4x4(src_c, off, 8, pred_c, off, 8, &mut raw_c[idx]);
                    let ctx = (l + (c_tnz & 1)) as usize;
                    let (bd, br, bnz) = fast_screen_block_rd(&raw_c[idx], &qp.uv, 6, costs, 2, ctx, 0);
                    dist += bd;
                    rate += br;
                    l = u8::from(bnz);
                    c_tnz = (c_tnz >> 1) | (l << 3);
                }
                c_tnz >>= 2;
                c_lnz = (c_lnz >> 1) | (l << 5);
            }
        }

        let rd = dist + qp.lambda_uv * (rate as u64);
        if rd < best_rd {
            best_rd = rd;
            best_mode = mode;
            best_mi = mi;
            best_raw_u = raw_u;
            best_raw_v = raw_v;
        }
    }
    let mut best_pred_u = preds_u[best_mi];
    let mut best_pred_v = preds_v[best_mi];

    // Stage B: Exact trellis quantization + reconstruction ONLY on the winning UV mode.
    let mut u_lvls = [[0i16; 16]; 4];
    let mut v_lvls = [[0i16; 16]; 4];
    let mut u_lens = [0u8; 4];
    let mut v_lens = [0u8; 4];
    let mut dq = [0i16; 16];
    let mut any_nz = false;
    let mut out_t_nz = 0u8;
    let mut out_l_nz = 0u8;

    for (ch, (raw_c, pred_c, lvls, lens)) in [
        (&best_raw_u, &mut best_pred_u, &mut u_lvls, &mut u_lens),
        (&best_raw_v, &mut best_pred_v, &mut v_lvls, &mut v_lens),
    ]
    .into_iter()
    .enumerate()
    {
        let shift = ch * 2;
        let mut c_tnz = top_nz_in >> shift;
        let mut c_lnz = left_nz_in >> shift;
        for by in 0..2 {
            let mut l = c_lnz & 1;
            for bx in 0..2 {
                let idx = by * 2 + bx;
                let off = by * 32 + bx * 4;
                let ctx = (l + (c_tnz & 1)) as usize;
                let (blen, _) = trellis_quantize_block(
                    &raw_c[idx],
                    &qp.uv,
                    6,
                    qp.lambda_trellis_uv,
                    costs,
                    2,
                    ctx,
                    0,
                    &mut lvls[idx],
                );
                lens[idx] = blen as u8;
                l = u8::from(blen > 0);
                c_tnz = (c_tnz >> 1) | (l << 3);
                if blen > 1 {
                    any_nz = true;
                    dq.fill(0);
                    for n in 0..blen {
                        let lv = lvls[idx][n];
                        if lv != 0 {
                            dq[ZIGZAG[n]] = (lv as i32 * qp.uv.q[usize::from(n > 0)] as i32) as i16;
                        }
                    }
                    inverse_dct4x4_add(&dq, pred_c, off, 8);
                } else if blen == 1 {
                    any_nz = true;
                    let dc = (lvls[idx][0] as i32 * qp.uv.q[0] as i32) as i16;
                    inverse_dct4x4_dc_add(dc, pred_c, off, 8);
                }
            }
            c_tnz >>= 2;
            c_lnz = (c_lnz >> 1) | (l << 5);
        }
        out_t_nz |= (c_tnz & 0x03) << shift;
        out_l_nz |= ((c_lnz >> 4) & 0x03) << shift;
    }

    UvResult {
        mode: best_mode,
        all_zero: !any_nz,
        recon_u: best_pred_u,
        recon_v: best_pred_v,
        u_levels: u_lvls,
        v_levels: v_lvls,
        u_lens,
        v_lens,
        out_top_nz: out_t_nz,
        out_left_nz: out_l_nz,
    }
}
