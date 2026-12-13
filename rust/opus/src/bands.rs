//! RFC 6716 §4.3.4–6, §5.3.2/5/7, and RFC 8251 §9 CELT band normalization,
//! denormalization, PVQ band coding/splitting, stereo coding, folding, Haar TF,
//! anti-collapse, and spreading analysis.

#![forbid(unsafe_code)]

use crate::entcode::{BITRES, EntropyCoder};
use crate::math::{bitexact_cos, bitexact_log2tan, celt_exp2, celt_lcg_rand, frac_mul16, isqrt32};
use crate::rate::{QTHETA_OFFSET, QTHETA_OFFSET_TWOPHASE, bits2pulses, get_pulses, pulses2bits};
use crate::tables::{
    CACHE_BITS50, CACHE_INDEX50, EBANDS, LOG_N, NB_EBANDS, SHORT_MDCT_SIZE, SPREAD_AGGRESSIVE, SPREAD_LIGHT,
    SPREAD_NONE, SPREAD_NORMAL,
};
use crate::vq::{alg_quant, alg_unquant, renormalise_vector, stereo_itheta};

const EPSILON: f32 = 1e-15;
const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;

const ORDERY_TABLE: [usize; 30] = [
    1, 0, // N = 2
    3, 0, 2, 1, // N = 4
    7, 0, 4, 3, 6, 1, 5, 2, // N = 8
    15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5, // N = 16
];

const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];

const BIT_INTERLEAVE_TABLE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
const BIT_DEINTERLEAVE_TABLE: [u32; 16] = [
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF,
];

/// Computes L2 amplitude (sqrt energy) per critical band (`compute_band_energies`).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, channels: usize, m: usize) {
    let n = m * SHORT_MDCT_SIZE;
    for c in 0..channels {
        let ch_x = &x[c * n..(c + 1) * n];
        for i in 0..end {
            let slice = &ch_x[m * EBANDS[i]..m * EBANDS[i + 1]];
            let sum = 1e-27_f32 + crate::simd::inner_prod(slice, slice);
            band_e[i + c * NB_EBANDS] = sum.sqrt();
        }
    }
}

/// Normalizes each critical band to unit L2 norm (`normalise_bands`).
pub fn normalise_bands(freq: &[f32], x: &mut [f32], band_e: &[f32], end: usize, channels: usize, m: usize) {
    let n = m * SHORT_MDCT_SIZE;
    for c in 0..channels {
        let ch_f = &freq[c * n..(c + 1) * n];
        let ch_x = &mut x[c * n..(c + 1) * n];
        for i in 0..end {
            let g = 1.0 / (1e-27_f32 + band_e[i + c * NB_EBANDS]);
            for j in m * EBANDS[i]..m * EBANDS[i + 1] {
                ch_x[j] = ch_f[j] * g;
            }
        }
    }
}

/// Scales normalized bands `start..end` by their decoded linear amplitudes (`denormalise_bands`),
/// zeroing out-of-band prefix `0..m*EBANDS[start]` and tail `m*EBANDS[end]..n` once.
pub fn denormalise_bands_range(
    x: &[f32],
    freq: &mut [f32],
    band_e: &[f32],
    start: usize,
    end: usize,
    channels: usize,
    m: usize,
) {
    let n = m * SHORT_MDCT_SIZE;
    let prefix_end = m * EBANDS[start];
    let tail_start = m * EBANDS[end];
    for c in 0..channels {
        let ch_x = &x[c * n..(c + 1) * n];
        let ch_f = &mut freq[c * n..(c + 1) * n];
        if prefix_end > 0 {
            ch_f[..prefix_end].fill(0.0);
        }
        for i in start..end {
            let g = band_e[i + c * NB_EBANDS];
            let s = m * EBANDS[i];
            let e = m * EBANDS[i + 1];
            for (dst, &src) in ch_f[s..e].iter_mut().zip(ch_x[s..e].iter()) {
                *dst = src * g;
            }
        }
        if tail_start < n {
            ch_f[tail_start..n].fill(0.0);
        }
    }
}

/// Scales normalized bands by their decoded linear amplitudes (`denormalise_bands`).
pub fn denormalise_bands(x: &[f32], freq: &mut [f32], band_e: &[f32], end: usize, channels: usize, m: usize) {
    denormalise_bands_range(x, freq, band_e, 0, end, channels, m);
}

/// Prevents energy collapse in short-block transient frames (`anti_collapse`, RFC 6716 §4.3.5).
#[allow(clippy::too_many_arguments)]
pub fn anti_collapse(
    x_all: &mut [f32],
    collapse_masks: &[u8],
    lm: usize,
    channels: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f32],
    prev1_log_e: &[f32],
    prev2_log_e: &[f32],
    pulses: &[i32; NB_EBANDS],
    mut seed: u32,
) {
    let m = 1usize << lm;
    for i in start..end {
        let n0 = EBANDS[i + 1] - EBANDS[i];
        let band_len = n0 << lm;
        let depth = (1 + pulses[i]) / (band_len as i32);
        let thresh = 0.5 * celt_exp2(-0.125 * (depth as f32));
        let sqrt_1 = 1.0 / (band_len as f32).sqrt();

        for c in 0..channels {
            let mut prev1 = prev1_log_e[c * NB_EBANDS + i];
            let mut prev2 = prev2_log_e[c * NB_EBANDS + i];
            if channels == 1 {
                prev1 = prev1.max(prev1_log_e[NB_EBANDS + i]);
                prev2 = prev2.max(prev2_log_e[NB_EBANDS + i]);
            }
            let ediff = (log_e[c * NB_EBANDS + i] - prev1.min(prev2)).max(0.0);
            let mut r = 2.0 * celt_exp2(-ediff);
            if lm == 3 {
                r *= std::f32::consts::SQRT_2;
            }
            r = r.min(thresh) * sqrt_1;

            let x = &mut x_all[c * size + (EBANDS[i] << lm)..c * size + (EBANDS[i + 1] << lm)];
            let mut renormalize = false;
            let mask = collapse_masks[i * channels + c];
            for k in 0..m {
                if (mask & (1u8 << k)) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x[(j << lm) + k] = if (seed & 0x8000) != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector(x, band_len, 1.0);
            }
        }
    }
}

/// Intensity stereo downmix for encoder (`intensity_stereo`).
fn intensity_stereo(x: &mut [f32], y: &[f32], band_e: &[f32], band_id: usize, n: usize) {
    let left = band_e[band_id];
    let right = band_e[band_id + NB_EBANDS];
    let norm = EPSILON + (EPSILON + left * left + right * right).sqrt();
    let a1 = left / norm;
    let a2 = right / norm;
    for j in 0..n {
        x[j] = a1 * x[j] + a2 * y[j];
    }
}

/// Mid-side split for encoder (`stereo_split`).
fn stereo_split(x: &mut [f32], y: &mut [f32], n: usize) {
    for j in 0..n {
        let l = SQRT_HALF * x[j];
        let r = SQRT_HALF * y[j];
        x[j] = l + r;
        y[j] = r - l;
    }
}

/// Mid-side merge back to normalized L/R (`stereo_merge`).
fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    let mut xp = 0.0f32;
    let mut side = 0.0f32;
    for j in 0..n {
        xp += x[j] * y[j];
        side += y[j] * y[j];
    }
    xp *= mid;
    let mid2 = mid * mid;
    let el = mid2 + side - 2.0 * xp;
    let er = mid2 + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }
    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
}

/// Spreading decision based on per-band amplitude histogram (`spreading_decision`, RFC 6716 §5.3.7).
#[allow(clippy::too_many_arguments)]
pub fn spreading_decision(
    x_all: &[f32],
    average: &mut i32,
    last_decision: usize,
    hf_average: &mut i32,
    tapset_decision: &mut usize,
    update_hf: bool,
    end: usize,
    channels: usize,
    m: usize,
) -> usize {
    let n0 = m * SHORT_MDCT_SIZE;
    if m * (EBANDS[end] - EBANDS[end - 1]) <= 8 {
        return SPREAD_NONE;
    }
    let mut sum = 0i32;
    let mut nb_bands = 0i32;
    let mut hf_sum = 0i32;
    for c in 0..channels {
        for i in 0..end {
            let n = m * (EBANDS[i + 1] - EBANDS[i]);
            if n <= 8 {
                continue;
            }
            let x = &x_all[m * EBANDS[i] + c * n0..m * EBANDS[i + 1] + c * n0];
            let mut t0 = 0usize;
            let mut t1 = 0usize;
            let mut t2 = 0usize;
            let nf = n as f32;
            for &v in x {
                let x2n = v * v * nf;
                t0 += usize::from(x2n < 0.25);
                t1 += usize::from(x2n < 0.0625);
                t2 += usize::from(x2n < 0.015_625);
            }
            if i > NB_EBANDS - 4 {
                hf_sum += (32 * (t1 + t0) / n) as i32;
            }
            let tmp = i32::from(2 * t2 >= n) + i32::from(2 * t1 >= n) + i32::from(2 * t0 >= n);
            sum += tmp * 256;
            nb_bands += 1;
        }
    }

    if update_hf {
        if hf_sum != 0 {
            let denom = (channels * (4 + end - NB_EBANDS)) as i32;
            if denom > 0 {
                hf_sum /= denom;
            }
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        let mut hfs = *hf_average;
        if *tapset_decision == 2 {
            hfs += 4;
        } else if *tapset_decision == 0 {
            hfs -= 4;
        }
        *tapset_decision = if hfs > 22 {
            2
        } else if hfs > 18 {
            1
        } else {
            0
        };
    }

    sum /= nb_bands;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - last_decision as i32) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        SPREAD_AGGRESSIVE
    } else if sum < 256 {
        SPREAD_NORMAL
    } else if sum < 384 {
        SPREAD_LIGHT
    } else {
        SPREAD_NONE
    }
}

/// 1-level orthogonal Haar transform (`haar1`).
pub fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    let half = n0 >> 1;
    for i in 0..stride {
        for j in 0..half {
            let a = stride * (2 * j) + i;
            let b = stride * (2 * j + 1) + i;
            let tmp1 = SQRT_HALF * x[a];
            let tmp2 = SQRT_HALF * x[b];
            x[a] = tmp1 + tmp2;
            x[b] = tmp1 - tmp2;
        }
    }
}

/// Reusable per-frame band-coding scratch owned by `CeltEncoder` / `CeltDecoder`.
pub struct BandsScratch {
    pub norm: [f32; 800],
    pub norm2: [f32; 800],
    pub lb_buf1: [f32; 176],
    pub lb_buf2: [f32; 176],
    pub pvq: PvqScratch,
}

/// Scratch buffers passed into recursive `quant_band` -> `alg_quant`/`alg_unquant`.
pub struct PvqScratch {
    pub hadamard_tmp: [f32; 176],
    pub y: [f32; 176],
    pub iy: [i32; 176],
}

impl Default for PvqScratch {
    fn default() -> Self {
        Self {
            hadamard_tmp: [0.0; 176],
            y: [0.0; 176],
            iy: [0; 176],
        }
    }
}

impl Default for BandsScratch {
    fn default() -> Self {
        Self {
            norm: [0.0; 800],
            norm2: [0.0; 800],
            lb_buf1: [0.0; 176],
            lb_buf2: [0.0; 176],
            pvq: PvqScratch::default(),
        }
    }
}

fn deinterleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, tmp: &mut [f32; 176]) {
    if stride == 4 || stride == 2 {
        crate::simd::hadamard_deinterleave_2_4(x, n0, stride, hadamard, tmp);
        return;
    }
    let n = n0 * stride;
    debug_assert!(n <= 176);
    let dst = &mut tmp[..n];
    let src = &x[..n];
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..stride - 2 + stride];
        for (i, &ord) in ordery.iter().enumerate() {
            let row = &mut dst[ord * n0..(ord + 1) * n0];
            for j in 0..n0 {
                row[j] = src[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            let row = &mut dst[i * n0..(i + 1) * n0];
            for j in 0..n0 {
                row[j] = src[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

fn interleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, tmp: &mut [f32; 176]) {
    if stride == 4 || stride == 2 {
        crate::simd::hadamard_interleave_2_4(x, n0, stride, hadamard, tmp);
        return;
    }
    let n = n0 * stride;
    debug_assert!(n <= 176);
    let dst = &mut tmp[..n];
    let src = &x[..n];
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..stride - 2 + stride];
        for (i, &ord) in ordery.iter().enumerate() {
            let row = &src[ord * n0..(ord + 1) * n0];
            for j in 0..n0 {
                dst[j * stride + i] = row[j];
            }
        }
    } else {
        for i in 0..stride {
            let row = &src[i * n0..(i + 1) * n0];
            for j in 0..n0 {
                dst[j * stride + i] = row[j];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

#[inline]
fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    let mut n2 = 2 * (n as i32) - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let mut qn = EXP2_TABLE8[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        qn = ((qn + 1) >> 1) << 1;
        qn
    }
}

/// Recursive band coding/decoding for mono, split, and stereo bands (`quant_band`).
#[allow(clippy::too_many_arguments)]
fn quant_band(
    i: usize,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    mut n: usize,
    mut b: i32,
    spread: usize,
    mut b_blocks: usize,
    intensity: usize,
    mut tf_change: i32,
    mut lowband: Option<&mut [f32]>,
    ec: &mut EntropyCoder<'_, '_>,
    remaining_bits: &mut i32,
    mut lm: i32,
    mut lowband_out: Option<&mut [f32]>,
    band_e: Option<&[f32]>,
    level: usize,
    seed: &mut u32,
    gain: f32,
    mut fill: u32,
    resynth: bool,
    disable_inv: bool,
    pvq_scratch: &mut PvqScratch,
) -> u32 {
    let encode = ec.is_encode();
    let n0 = n;
    let mut b0 = b_blocks;
    let long_blocks = b0 == 1;
    let mut n_b = n / b_blocks;
    let mut n_b0 = n_b;
    let mut time_divide = 0usize;
    let mut recombine = 0usize;
    let mut inv = false;
    let mut mid = 0.0f32;
    let mut cm = 0u32;

    let stereo = y.is_some();

    // Special case: N == 1 (1-bin band: sign bit only).
    if n == 1 {
        let mut sign = 0u32;
        if *remaining_bits >= (1 << BITRES) {
            match ec {
                EntropyCoder::Encode(enc) => {
                    sign = u32::from(x[0] < 0.0);
                    enc.enc_bits(sign, 1);
                }
                EntropyCoder::Decode(dec) => {
                    sign = dec.dec_bits(1);
                }
            }
            *remaining_bits -= 1 << BITRES;
            b -= 1 << BITRES;
        }
        if resynth {
            x[0] = if sign != 0 { -1.0 } else { 1.0 };
        }
        if let Some(yv) = y.as_deref_mut() {
            let mut ysign = 0u32;
            if *remaining_bits >= (1 << BITRES) {
                match ec {
                    EntropyCoder::Encode(enc) => {
                        ysign = u32::from(yv[0] < 0.0);
                        enc.enc_bits(ysign, 1);
                    }
                    EntropyCoder::Decode(dec) => {
                        ysign = dec.dec_bits(1);
                    }
                }
                *remaining_bits -= 1 << BITRES;
                let _ = b;
            }
            if resynth {
                yv[0] = if ysign != 0 { -1.0 } else { 1.0 };
            }
        }
        if let Some(lb_out) = lowband_out {
            lb_out[0] = x[0];
        }
        return 1;
    }

    // Time-frequency transform at level 0 for non-stereo calls.
    // `lowband` is already a disjoint scratch copy from `quant_all_bands` (`lb_buf1`/`lb_buf2`),
    // so transform it in place without a second 704-byte stack clear/copy.
    if !stereo && level == 0 {
        if tf_change > 0 {
            recombine = tf_change as usize;
        }

        for k in 0..recombine {
            if encode {
                haar1(x, n >> k, 1 << k);
            }
            if let Some(lb) = lowband.as_deref_mut() {
                haar1(lb, n >> k, 1 << k);
            }
            fill =
                BIT_INTERLEAVE_TABLE[(fill & 0xF) as usize] | (BIT_INTERLEAVE_TABLE[((fill >> 4) & 0xF) as usize] << 2);
        }
        b_blocks >>= recombine;
        n_b <<= recombine;

        while (n_b & 1) == 0 && tf_change < 0 {
            if encode {
                haar1(x, n_b, b_blocks);
            }
            if let Some(lb) = lowband.as_deref_mut() {
                haar1(lb, n_b, b_blocks);
            }
            fill |= fill << b_blocks;
            b_blocks <<= 1;
            n_b >>= 1;
            time_divide += 1;
            tf_change += 1;
        }
        b0 = b_blocks;
        n_b0 = n_b;

        if b0 > 1 {
            if encode {
                deinterleave_hadamard(
                    x,
                    n_b >> recombine,
                    b0 << recombine,
                    long_blocks,
                    &mut pvq_scratch.hadamard_tmp,
                );
            }
            if let Some(lb) = lowband.as_deref_mut() {
                deinterleave_hadamard(
                    lb,
                    n_b >> recombine,
                    b0 << recombine,
                    long_blocks,
                    &mut pvq_scratch.hadamard_tmp,
                );
            }
        }
    }

    // Decide whether to split a mono band in two (>32-bit PVQ codebook cap).
    let cache_idx = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + i] as usize;
    let cache_max_bits = CACHE_BITS50[cache_idx + (CACHE_BITS50[cache_idx] as usize)] as i32;
    let do_mono_split = !stereo && lm != -1 && b > cache_max_bits + 12 && n > 2;
    let split = stereo || do_mono_split;

    if do_mono_split {
        n >>= 1;
        lm -= 1;
        if b_blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        b_blocks = (b_blocks + 1) >> 1;
    }

    if split {
        // Borrow split halves cleanly: stereo uses (x, y), mono split uses x.split_at_mut(n).
        let (x_half, y_half): (&mut [f32], &mut [f32]) = if let Some(yv) = y.as_deref_mut() {
            (&mut x[..n], &mut yv[..n])
        } else {
            x.split_at_mut(n)
        };

        let pulse_cap = LOG_N[i] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1)
            - if stereo && n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            };
        let mut qn = compute_qn(n, b, offset, pulse_cap, stereo);
        if stereo && i >= intensity {
            qn = 1;
        }

        let mut itheta = if encode {
            stereo_itheta(x_half, y_half, stereo, n)
        } else {
            0
        };

        let tell = ec.tell_frac();
        if qn != 1 {
            if encode {
                itheta = (itheta * qn + 8192) >> 14;
            }
            if stereo && n > 2 {
                let p0 = 3u32;
                let x0 = (qn / 2) as u32;
                let ft = p0 * (x0 + 1) + x0;
                match ec {
                    EntropyCoder::Encode(enc) => {
                        let xu = itheta as u32;
                        let fl = if xu <= x0 {
                            p0 * xu
                        } else {
                            (xu - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if xu <= x0 {
                            p0 * (xu + 1)
                        } else {
                            (xu - x0) + (x0 + 1) * p0
                        };
                        enc.encode(fl, fh, ft);
                    }
                    EntropyCoder::Decode(dec) => {
                        let fs = dec.decode(ft);
                        let xu = if fs < (x0 + 1) * p0 {
                            fs / p0
                        } else {
                            x0 + 1 + (fs - (x0 + 1) * p0)
                        };
                        let fl = if xu <= x0 {
                            p0 * xu
                        } else {
                            (xu - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if xu <= x0 {
                            p0 * (xu + 1)
                        } else {
                            (xu - x0) + (x0 + 1) * p0
                        };
                        dec.update(fl, fh, ft);
                        itheta = xu as i32;
                    }
                }
            } else if b0 > 1 || stereo {
                match ec {
                    EntropyCoder::Encode(enc) => enc.enc_uint(itheta as u32, (qn + 1) as u32),
                    EntropyCoder::Decode(dec) => itheta = dec.dec_uint((qn + 1) as u32) as i32,
                }
            } else {
                let half_q = (qn >> 1) as u32;
                let ft = (half_q + 1) * (half_q + 1);
                match ec {
                    EntropyCoder::Encode(enc) => {
                        let it = itheta as u32;
                        let qnu = qn as u32;
                        let fs = if it <= half_q { it + 1 } else { qnu + 1 - it };
                        let fl = if it <= half_q {
                            (it * (it + 1)) >> 1
                        } else {
                            ft - (((qnu + 1 - it) * (qnu + 2 - it)) >> 1)
                        };
                        enc.encode(fl, fl + fs, ft);
                    }
                    EntropyCoder::Decode(dec) => {
                        let fm = dec.decode(ft);
                        let qnu = qn as u32;
                        let (it, fl, fs) = if fm < ((half_q * (half_q + 1)) >> 1) {
                            let it = (isqrt32(8 * fm + 1) - 1) >> 1;
                            (it, (it * (it + 1)) >> 1, it + 1)
                        } else {
                            let it = (2 * (qnu + 1) - isqrt32(8 * (ft - fm - 1) + 1)) >> 1;
                            let fs = qnu + 1 - it;
                            let fl = ft - (((qnu + 1 - it) * (qnu + 2 - it)) >> 1);
                            (it, fl, fs)
                        };
                        dec.update(fl, fl + fs, ft);
                        itheta = it as i32;
                    }
                }
            }
            itheta = (itheta * 16384) / qn;
            if encode && stereo {
                if itheta == 0 {
                    intensity_stereo(x_half, y_half, band_e.unwrap(), i, n);
                } else {
                    stereo_split(x_half, y_half, n);
                }
            }
        } else if stereo {
            if encode {
                inv = itheta > 8192;
                if inv {
                    for v in y_half.iter_mut() {
                        *v = -*v;
                    }
                }
                intensity_stereo(x_half, y_half, band_e.unwrap(), i, n);
            }
            if b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                match ec {
                    EntropyCoder::Encode(enc) => enc.enc_bit_logp(i32::from(inv), 2),
                    EntropyCoder::Decode(dec) => inv = dec.dec_bit_logp(2) != 0,
                }
            } else {
                inv = false;
            }
            itheta = 0;
        }

        let qalloc = ec.tell_frac() - tell;
        b -= qalloc;

        let orig_fill = fill;
        let (imid, iside, mut delta) = if itheta == 0 {
            fill &= (1u32 << b_blocks) - 1;
            (32767, 0, -16384)
        } else if itheta == 16384 {
            fill &= ((1u32 << b_blocks) - 1) << b_blocks;
            (0, 32767, 16384)
        } else {
            let im = bitexact_cos(itheta);
            let is = bitexact_cos(16384 - itheta);
            let d = frac_mul16(((n - 1) as i32) << 7, bitexact_log2tan(is, im));
            (im, is, d)
        };
        mid = (1.0 / 32768.0) * (imid as f32);
        let side = (1.0 / 32768.0) * (iside as f32);

        if n == 2 && stereo {
            let sbits = if itheta != 0 && itheta != 16384 { 1 << BITRES } else { 0 };
            let mbits = b - sbits;
            let swap = itheta > 8192;
            *remaining_bits -= qalloc + sbits;

            {
                let (x2, y2): (&mut [f32], &mut [f32]) = if swap {
                    (&mut *y_half, &mut *x_half)
                } else {
                    (&mut *x_half, &mut *y_half)
                };
                let mut sign = 0u32;
                if sbits != 0 {
                    match ec {
                        EntropyCoder::Encode(enc) => {
                            sign = u32::from(x2[0] * y2[1] - x2[1] * y2[0] < 0.0);
                            enc.enc_bits(sign, 1);
                        }
                        EntropyCoder::Decode(dec) => {
                            sign = dec.dec_bits(1);
                        }
                    }
                }
                let sign_f = (1 - 2 * (sign as i32)) as f32;
                cm = quant_band(
                    i,
                    x2,
                    None,
                    n,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lowband,
                    ec,
                    remaining_bits,
                    lm,
                    lowband_out.as_deref_mut(),
                    None,
                    level,
                    seed,
                    gain,
                    orig_fill,
                    resynth,
                    disable_inv,
                    pvq_scratch,
                );
                y2[0] = -sign_f * x2[1];
                y2[1] = sign_f * x2[0];
            }
            if resynth {
                x_half[0] *= mid;
                x_half[1] *= mid;
                y_half[0] *= side;
                y_half[1] *= side;
                let t0 = x_half[0];
                x_half[0] = t0 - y_half[0];
                y_half[0] += t0;
                let t1 = x_half[1];
                x_half[1] = t1 - y_half[1];
                y_half[1] += t1;
            }
        } else {
            if b0 > 1 && !stereo && (itheta & 0x3FFF) != 0 {
                if itheta > 8192 {
                    delta -= delta >> ((4 - lm) as u32);
                } else {
                    delta = 0.min(delta + (((n as i32) << BITRES) >> ((5 - lm) as u32)));
                }
            }
            let mut mbits = ((b - delta) / 2).min(b).max(0);
            let mut sbits = b - mbits;
            *remaining_bits -= qalloc;

            let (lb1, lb2): (Option<&mut [f32]>, Option<&mut [f32]>) = match lowband {
                Some(lb) if !stereo => {
                    let (a, b_sl) = lb.split_at_mut(n);
                    (Some(a), Some(b_sl))
                }
                other => (other, None),
            };
            let next_lb_out1 = if stereo { lowband_out.as_deref_mut() } else { None };
            let next_level = if stereo { 0 } else { level + 1 };
            let mid_gain = if stereo { 1.0 } else { gain * mid };
            let side_gain = gain * side;
            let side_cm_shift = if stereo { 0 } else { b0 >> 1 };

            let mut rebalance = *remaining_bits;
            if mbits >= sbits {
                cm = quant_band(
                    i,
                    x_half,
                    None,
                    n,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb1,
                    ec,
                    remaining_bits,
                    lm,
                    next_lb_out1,
                    None,
                    next_level,
                    seed,
                    mid_gain,
                    fill,
                    resynth,
                    disable_inv,
                    pvq_scratch,
                );
                rebalance = mbits - (rebalance - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 0 {
                    sbits += rebalance - (3 << BITRES);
                }
                cm |= quant_band(
                    i,
                    y_half,
                    None,
                    n,
                    sbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb2,
                    ec,
                    remaining_bits,
                    lm,
                    None,
                    None,
                    next_level,
                    seed,
                    side_gain,
                    fill >> b_blocks,
                    resynth,
                    disable_inv,
                    pvq_scratch,
                ) << side_cm_shift;
            } else {
                cm = quant_band(
                    i,
                    y_half,
                    None,
                    n,
                    sbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb2,
                    ec,
                    remaining_bits,
                    lm,
                    None,
                    None,
                    next_level,
                    seed,
                    side_gain,
                    fill >> b_blocks,
                    resynth,
                    disable_inv,
                    pvq_scratch,
                ) << side_cm_shift;
                rebalance = sbits - (rebalance - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 16384 {
                    mbits += rebalance - (3 << BITRES);
                }
                cm |= quant_band(
                    i,
                    x_half,
                    None,
                    n,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb1,
                    ec,
                    remaining_bits,
                    lm,
                    next_lb_out1,
                    None,
                    next_level,
                    seed,
                    mid_gain,
                    fill,
                    resynth,
                    disable_inv,
                    pvq_scratch,
                );
            }
        }
    } else {
        // Basic non-split PVQ band.
        let mut q = bits2pulses(i, lm, b);
        let mut curr_bits = pulses2bits(i, lm, q);
        *remaining_bits -= curr_bits;
        while *remaining_bits < 0 && q > 0 {
            *remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(i, lm, q);
            *remaining_bits -= curr_bits;
        }

        if q != 0 {
            let k = get_pulses(q) as usize;
            cm = match ec {
                EntropyCoder::Encode(enc) => alg_quant(
                    x,
                    n,
                    k,
                    spread,
                    b_blocks,
                    enc,
                    gain,
                    resynth,
                    &mut pvq_scratch.y,
                    &mut pvq_scratch.iy,
                ),
                EntropyCoder::Decode(dec) => alg_unquant(x, n, k, spread, b_blocks, dec, gain, &mut pvq_scratch.iy),
            };
        } else if resynth {
            let cm_mask = (1u32 << b_blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                x[..n].fill(0.0);
            } else {
                if let Some(lb) = lowband.as_deref() {
                    for j in 0..n {
                        *seed = celt_lcg_rand(*seed);
                        let dither = if (*seed & 0x8000) != 0 {
                            1.0 / 256.0
                        } else {
                            -1.0 / 256.0
                        };
                        x[j] = lb[j] + dither;
                    }
                    cm = fill;
                } else {
                    for xj in x.iter_mut().take(n) {
                        *seed = celt_lcg_rand(*seed);
                        *xj = ((*seed as i32) >> 20) as f32;
                    }
                    cm = cm_mask;
                }
                renormalise_vector(x, n, gain);
            }
        }
    }

    if resynth {
        if let Some(yv) = y {
            if n != 2 {
                stereo_merge(x, yv, mid, n);
            }
            if inv && !disable_inv {
                for v in &mut yv[..n] {
                    *v = -*v;
                }
            }
        } else if level == 0 {
            if b0 > 1 {
                interleave_hadamard(
                    x,
                    n_b >> recombine,
                    b0 << recombine,
                    long_blocks,
                    &mut pvq_scratch.hadamard_tmp,
                );
            }
            n_b = n_b0;
            b_blocks = b0;
            for _ in 0..time_divide {
                b_blocks >>= 1;
                n_b <<= 1;
                cm |= cm >> b_blocks;
                haar1(x, n_b, b_blocks);
            }
            for k in 0..recombine {
                cm = BIT_DEINTERLEAVE_TABLE[(cm & 0xF) as usize];
                haar1(x, n0 >> k, 1 << k);
            }
            b_blocks <<= recombine;

            if let Some(lb_out) = lowband_out {
                let scale = (n0 as f32).sqrt();
                for j in 0..n0 {
                    lb_out[j] = scale * x[j];
                }
            }
            cm &= (1u32 << b_blocks) - 1;
        }
    }

    cm
}

/// Encodes or decodes all critical bands `start..end` (`quant_all_bands`, RFC 6716 §4.3.4 + RFC 8251 §9),
/// reusing caller-owned scratch buffers with zero per-frame stack initialization.
#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands_with_scratch(
    start: usize,
    end: usize,
    x_all: &mut [f32],
    mut y_all: Option<&mut [f32]>,
    collapse_masks: &mut [u8],
    band_e: Option<&[f32]>,
    pulses: &[i32; NB_EBANDS],
    short_blocks: usize,
    spread: usize,
    mut dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32; NB_EBANDS],
    total_bits: i32,
    mut balance: i32,
    ec: &mut EntropyCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    resynth: bool,
    disable_inv: bool,
    scratch: &mut BandsScratch,
) {
    let m = 1usize << lm;
    let b_blocks = if short_blocks != 0 { m } else { 1 };
    let channels = if y_all.is_some() { 2 } else { 1 };
    let norm = &mut scratch.norm;
    let norm2 = &mut scratch.norm2;
    let lb_buf1 = &mut scratch.lb_buf1;
    let lb_buf2 = &mut scratch.lb_buf2;
    let pvq_scratch = &mut scratch.pvq;

    let mut lowband_offset = 0usize;
    let mut update_lowband = true;

    for i in start..end {
        let b_start = m * EBANDS[i];
        let b_end = m * EBANDS[i + 1];
        let n = b_end - b_start;

        let tell = ec.tell_frac();
        if i != start {
            balance -= tell;
        }
        let mut remaining_bits = total_bits - tell - 1;
        let b = if i < coded_bands {
            let curr_balance = balance / 3.min((coded_bands - i) as i32);
            (pulses[i] + curr_balance).min(remaining_bits + 1).clamp(0, 16383)
        } else {
            0
        };

        // RFC 8251 §9: hybrid folding update.
        if resynth && (b_start >= m * EBANDS[start] + n || i == start + 1) && (update_lowband || lowband_offset == 0) {
            lowband_offset = i;
        }

        // RFC 8251 §9: duplicate enough of band `start` when `n2 > n1` (Hybrid mode).
        if resynth && i == start + 1 && start + 2 <= NB_EBANDS {
            let n1 = m * (EBANDS[start + 1] - EBANDS[start]);
            let n2 = m * (EBANDS[start + 2] - EBANDS[start + 1]);
            if n2 > n1 {
                let offset = m * EBANDS[start];
                let src_start = offset + 2 * n1 - n2;
                let src_end = offset + n1;
                norm.copy_within(src_start..src_end, offset + n1);
                if channels == 2 {
                    norm2.copy_within(src_start..src_end, offset + n1);
                }
            }
        }

        let tf_change = tf_res[i];

        let mut effective_lowband: Option<usize> = None;
        let (mut x_cm, mut y_cm);
        if lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || b_blocks > 1 || tf_change < 0) {
            let eff_lb = (m * EBANDS[start]).max((m * EBANDS[lowband_offset]).saturating_sub(n));
            effective_lowband = Some(eff_lb);
            let mut fold_start = lowband_offset;
            while fold_start > 0 {
                fold_start -= 1;
                if m * EBANDS[fold_start] <= eff_lb {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            // RFC 8251 §9 bounds check (`fold_end < i`).
            loop {
                fold_end += 1;
                if fold_end >= i || m * EBANDS[fold_end] >= eff_lb + n {
                    break;
                }
            }
            x_cm = 0u32;
            y_cm = 0u32;
            let mut fold_i = fold_start;
            loop {
                x_cm |= collapse_masks[fold_i * channels] as u32;
                y_cm |= collapse_masks[fold_i * channels + channels - 1] as u32;
                fold_i += 1;
                if fold_i >= fold_end {
                    break;
                }
            }
        } else {
            let full = (1u32 << b_blocks) - 1;
            x_cm = full;
            y_cm = full;
        }

        if dual_stereo && i == intensity {
            dual_stereo = false;
            for j in m * EBANDS[start]..b_start {
                norm[j] = 0.5 * (norm[j] + norm2[j]);
            }
        }

        // Copy lowband slices into disjoint scratch buffers so `lowband_out` can write `norm[b_start..b_end]` safely.
        let lb1 = if let Some(eff_lb) = effective_lowband {
            lb_buf1[..n].copy_from_slice(&norm[eff_lb..eff_lb + n]);
            Some(&mut lb_buf1[..n])
        } else {
            None
        };

        if dual_stereo {
            let lb2 = if let Some(eff_lb) = effective_lowband {
                lb_buf2[..n].copy_from_slice(&norm2[eff_lb..eff_lb + n]);
                Some(&mut lb_buf2[..n])
            } else {
                None
            };
            let lb_out1 = if resynth { Some(&mut norm[b_start..b_end]) } else { None };
            let lb_out2 = if resynth {
                Some(&mut norm2[b_start..b_end])
            } else {
                None
            };
            x_cm = quant_band(
                i,
                &mut x_all[b_start..b_end],
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                &mut remaining_bits,
                lm as i32,
                lb_out1,
                band_e,
                0,
                seed,
                1.0,
                x_cm,
                resynth,
                disable_inv,
                pvq_scratch,
            );
            y_cm = quant_band(
                i,
                &mut y_all.as_deref_mut().unwrap()[b_start..b_end],
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb2,
                ec,
                &mut remaining_bits,
                lm as i32,
                lb_out2,
                band_e,
                0,
                seed,
                1.0,
                y_cm,
                resynth,
                disable_inv,
                pvq_scratch,
            );
        } else {
            let y_slice = y_all.as_deref_mut().map(|yv| &mut yv[b_start..b_end]);
            let lb_out = if resynth { Some(&mut norm[b_start..b_end]) } else { None };
            x_cm = quant_band(
                i,
                &mut x_all[b_start..b_end],
                y_slice,
                n,
                b,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                &mut remaining_bits,
                lm as i32,
                lb_out,
                band_e,
                0,
                seed,
                1.0,
                x_cm | y_cm,
                resynth,
                disable_inv,
                pvq_scratch,
            );
            y_cm = x_cm;
        }

        collapse_masks[i * channels] = x_cm as u8;
        collapse_masks[i * channels + channels - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
    }
}
