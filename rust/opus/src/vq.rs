//! RFC 6716 §4.3.4.2–3 and §5.3.8.1 PVQ search (`alg_quant`), decoding (`alg_unquant`),
//! spreading rotation (`exp_rotation`), normalization, and stereo angle calculation.

#![forbid(unsafe_code)]

use crate::cwrs::{decode_pulses, encode_pulses, encode_single_pulse};
use crate::entcode::{RangeDecoder, RangeEncoder};
use crate::math::celt_cos_norm;
use crate::tables::SPREAD_NONE;

const EPSILON: f32 = 1e-15;
const SPREAD_FACTOR: [usize; 3] = [15, 10, 5];

/// Single bidirectional Givens-rotation pass (`exp_rotation1`, RFC 6716 §4.3.4.3).
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    if len <= stride {
        return;
    }
    if stride == 1 {
        let x = &mut x[..len];
        let mut x1 = x[0];
        for i in 0..(len - 1) {
            let x2 = x[i + 1];
            x[i] = c * x1 - s * x2;
            x1 = c * x2 + s * x1;
        }
        x[len - 1] = x1;
        if len > 2 {
            let mut x2 = x[len - 2];
            for i in (0..(len - 2)).rev() {
                let x1 = x[i];
                x[i + 1] = c * x2 + s * x1;
                x2 = c * x1 - s * x2;
            }
            x[0] = x2;
        }
        return;
    }
    if stride >= 4 {
        crate::simd::exp_rotation1_strided(x, len, stride, c, s);
        return;
    }
    for i in 0..(len - stride) {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 - s * x2;
    }
    if len > 2 * stride {
        let mut i = len - 2 * stride;
        while i > 0 {
            i -= 1;
            let x1 = x[i];
            let x2 = x[i + stride];
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 - s * x2;
        }
    }
}

/// Applies forward (`dir > 0`) or inverse (`dir < 0`) spreading rotation (`exp_rotation`).
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    if 2 * k >= len || spread == SPREAD_NONE {
        return;
    }
    let factor = SPREAD_FACTOR[spread - 1];
    let gain = (len as f32) / ((len + factor * k) as f32);
    let theta = 0.5 * gain * gain;
    let c = celt_cos_norm(theta);
    let s = celt_cos_norm(1.0 - theta);

    let mut stride2 = 0usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let sub_len = len / stride;
    for i in 0..stride {
        let block = &mut x[i * sub_len..(i + 1) * sub_len];
        if dir < 0 {
            if stride2 != 0 {
                exp_rotation1(block, sub_len, stride2, s, c);
            }
            exp_rotation1(block, sub_len, 1, c, s);
        } else {
            exp_rotation1(block, sub_len, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(block, sub_len, stride2, s, -c);
            }
        }
    }
}

/// Normalizes integer pulse vector `iy` to L2-norm `gain` (`normalise_residual`).
#[inline]
fn normalise_residual(iy: &[i32], x: &mut [f32], n: usize, ryy: f32, gain: f32) {
    let g = gain / ryy.sqrt();
    crate::simd::scale_i32_to_f32(&iy[..n], &mut x[..n], g);
}

/// Extracts per-subblock non-zero pulse mask (`extract_collapse_mask`).
#[inline]
fn extract_collapse_mask(iy: &[i32], n: usize, b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut mask = 0u32;
    for i in 0..b {
        for &v in &iy[i * n0..(i + 1) * n0] {
            if v != 0 {
                mask |= 1u32 << i;
                break;
            }
        }
    }
    mask
}

/// Normalizes `x[0..n]` to L2 norm `gain` (`renormalise_vector`).
#[inline]
pub fn renormalise_vector(x: &mut [f32], n: usize, gain: f32) {
    let e = EPSILON + crate::simd::inner_prod(&x[..n], &x[..n]);
    let g = gain / e.sqrt();
    for v in &mut x[..n] {
        *v *= g;
    }
}

/// PVQ algebraic search and encoding (`alg_quant`, RFC 6716 §5.3.8.1).
/// Also writes the normalized resynthesized vector back to `x` if `resynth` is true.
#[allow(clippy::too_many_arguments)]
pub fn alg_quant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    enc: &mut RangeEncoder<'_>,
    gain: f32,
    resynth: bool,
    y_scratch: &mut [f32; 176],
    iy_scratch: &mut [i32; 176],
) -> u32 {
    debug_assert!(k > 0 && n > 1 && n <= 176);

    exp_rotation(x, n, 1, b, k, spread);

    // O(1) single-pulse fast path: avoids scratch clears, search loop, and CWRS tables.
    if k == 1 {
        let mut best_id = 0usize;
        let mut best_abs = x[0].abs();
        for (j, &xj) in x.iter().take(n).enumerate().skip(1) {
            let ax = xj.abs();
            if ax > best_abs {
                best_abs = ax;
                best_id = j;
            }
        }
        let neg = x[best_id] <= 0.0;
        encode_single_pulse(best_id, neg, n, enc);
        if resynth {
            x[..n].fill(0.0);
            x[best_id] = if neg { -gain } else { gain };
            exp_rotation(x, n, -1, b, 1, spread);
        }
        return if b <= 1 { 1 } else { 1u32 << (best_id / (n / b)) };
    }

    let mut neg_mask = [0u64; 3];
    let mut sum = 0.0f32;
    for (j, xj) in x.iter_mut().take(n).enumerate() {
        let mut v = *xj;
        if v <= 0.0 {
            neg_mask[j >> 6] |= 1u64 << (j & 63);
            v = -v;
            *xj = v;
        }
        sum += v;
    }

    let y = &mut y_scratch[..n];
    let iy = &mut iy_scratch[..n];
    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    let mut pulses_left = k as i32;

    if k > (n >> 1) {
        if !(sum > EPSILON && sum < 64.0) {
            x[0] = 1.0;
            x[1..n].fill(0.0);
            sum = 1.0;
        }
        let rcp = ((k - 1) as f32) / sum;
        for j in 0..n {
            let p = (rcp * x[j]).floor() as i32;
            iy[j] = p;
            let pf = p as f32;
            yy += pf * pf;
            xy += x[j] * pf;
            y[j] = 2.0 * pf;
            pulses_left -= p;
        }
    } else {
        y.fill(0.0);
        iy.fill(0);
    }

    if pulses_left > (n as i32) + 3 {
        let tmp = pulses_left as f32;
        yy += tmp * tmp + tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    if pulses_left > 0 {
        crate::simd::pvq_search(&x[..n], y, iy, n, &mut xy, &mut yy, pulses_left);
    }

    for (j, iyj) in iy.iter_mut().enumerate() {
        if ((neg_mask[j >> 6] >> (j & 63)) & 1) != 0 {
            *iyj = -*iyj;
        }
    }
    encode_pulses(iy, n, k, enc);

    if resynth {
        normalise_residual(iy, x, n, yy, gain);
        exp_rotation(x, n, -1, b, k, spread);
    }
    extract_collapse_mask(iy, n, b)
}

/// PVQ decoding (`alg_unquant`, RFC 6716 §4.3.4.2–3).
#[allow(clippy::too_many_arguments)]
pub fn alg_unquant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder<'_>,
    gain: f32,
    iy_scratch: &mut [i32; 176],
) -> u32 {
    debug_assert!(k > 0 && n > 1 && n <= 176);
    if k == 1 {
        let idx = dec.dec_uint((2 * n) as u32) as usize;
        x[..n].fill(0.0);
        let pos = if idx < n {
            x[idx] = gain;
            idx
        } else {
            let p = 2 * n - 1 - idx;
            x[p] = -gain;
            p
        };
        exp_rotation(x, n, -1, b, 1, spread);
        return if b <= 1 { 1 } else { 1u32 << (pos / (n / b)) };
    }
    let iy = &mut iy_scratch[..n];
    let ryy = decode_pulses(iy, n, k, dec) as f32;
    normalise_residual(iy, x, n, ryy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(iy, n, b)
}

/// Computes quantized split angle `itheta` in `0..=16384` (`stereo_itheta`).
pub fn stereo_itheta(x: &[f32], y: &[f32], stereo: bool, n: usize) -> i32 {
    let mut emid = EPSILON;
    let mut eside = EPSILON;
    if stereo {
        for i in 0..n {
            let m = x[i] + y[i];
            let s = x[i] - y[i];
            emid += m * m;
            eside += s * s;
        }
    } else {
        for i in 0..n {
            emid += x[i] * x[i];
            eside += y[i] * y[i];
        }
    }
    let mid = emid.sqrt();
    let side = eside.sqrt();
    // Fast quadrant-1 `(2/pi) * atan2(side, mid)` accurate to < 2e-7 (zero libm call).
    let (a, b, swapped) = if side <= mid {
        (side, mid, false)
    } else {
        (mid, side, true)
    };
    let t = a / b;
    let t2 = t * t;
    let atan_t = t
        * (0.999_999_33
            + t2 * (-0.333_298_56
                + t2 * (0.199_465_36
                    + t2 * (-0.139_085_34
                        + t2 * (0.096_420_04 + t2 * (-0.055_909_89 + t2 * (0.021_861_23 - t2 * 0.004_054_06)))))));
    let frac = std::f32::consts::FRAC_2_PI * atan_t;
    let norm = if swapped { 1.0 - frac } else { frac };
    (0.5 + 16384.0 * norm).floor() as i32
}
