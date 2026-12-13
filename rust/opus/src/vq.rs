//! RFC 6716 §4.3.4.2–3 and §5.3.8.1 PVQ search (`alg_quant`), decoding (`alg_unquant`),
//! spreading rotation (`exp_rotation`), normalization, and stereo angle calculation.

#![forbid(unsafe_code)]

use crate::cwrs::{decode_pulses, encode_pulses};
use crate::entcode::{RangeDecoder, RangeEncoder};
use crate::math::celt_cos_norm;
use crate::tables::SPREAD_NONE;

const EPSILON: f32 = 1e-15;
const VERY_LARGE16: f32 = 1e15;
const SPREAD_FACTOR: [usize; 3] = [15, 10, 5];

/// Single bidirectional Givens-rotation pass (`exp_rotation1`, RFC 6716 §4.3.4.3).
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    if len <= stride {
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
    for i in 0..n {
        x[i] = g * (iy[i] as f32);
    }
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
        for j in 0..n0 {
            if iy[i * n0 + j] != 0 {
                mask |= 1u32 << i;
            }
        }
    }
    mask
}

/// Normalizes `x[0..n]` to L2 norm `gain` (`renormalise_vector`).
#[inline]
pub fn renormalise_vector(x: &mut [f32], n: usize, gain: f32) {
    let mut e = EPSILON;
    for &v in &x[..n] {
        e += v * v;
    }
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
) -> u32 {
    debug_assert!(k > 0 && n > 1 && n <= 176);
    let mut y = [0.0f32; 176];
    let mut iy = [0i32; 176];
    let mut signx = [1.0f32; 176];

    exp_rotation(x, n, 1, b, k, spread);

    for j in 0..n {
        if x[j] > 0.0 {
            signx[j] = 1.0;
        } else {
            signx[j] = -1.0;
            x[j] = -x[j];
        }
    }

    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    let mut pulses_left = k as i32;

    if k > (n >> 1) {
        let mut sum = 0.0f32;
        for &v in &x[..n] {
            sum += v;
        }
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
    }

    if pulses_left > (n as i32) + 3 {
        let tmp = pulses_left as f32;
        yy += tmp * tmp + tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        let mut best_num = -VERY_LARGE16;
        let mut best_den = 0.0f32;
        yy += 1.0;
        for j in 0..n {
            let rxy = xy + x[j];
            let ryy = yy + y[j];
            let rxy2 = rxy * rxy;
            if best_den * rxy2 > ryy * best_num {
                best_den = ryy;
                best_num = rxy2;
                best_id = j;
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    for j in 0..n {
        x[j] *= signx[j];
        if signx[j] < 0.0 {
            iy[j] = -iy[j];
        }
    }
    encode_pulses(&iy[..n], n, k, enc);

    if resynth {
        normalise_residual(&iy[..n], x, n, yy, gain);
        exp_rotation(x, n, -1, b, k, spread);
    }
    extract_collapse_mask(&iy[..n], n, b)
}

/// PVQ decoding (`alg_unquant`, RFC 6716 §4.3.4.2–3).
pub fn alg_unquant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder<'_>,
    gain: f32,
) -> u32 {
    debug_assert!(k > 0 && n > 1 && n <= 176);
    let mut iy = [0i32; 176];
    decode_pulses(&mut iy[..n], n, k, dec);
    let mut ryy = 0.0f32;
    for &p in &iy[..n] {
        let pf = p as f32;
        ryy += pf * pf;
    }
    normalise_residual(&iy[..n], x, n, ryy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(&iy[..n], n, b)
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
    let angle = (side as f64).atan2(mid as f64);
    (0.5 + 16384.0 * std::f64::consts::FRAC_2_PI * angle).floor() as i32
}
