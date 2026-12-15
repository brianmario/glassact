//! RFC 6716 §4.3.7.1, §4.4, and §5.3.1 pitch search, comb pre/postfilter,
//! autocorrelation, Levinson-Durbin LPC, FIR, and IIR filters.

#![forbid(unsafe_code)]

use crate::tables::{LPC_ORDER, OVERLAP, POSTFILTER_GAINS, WINDOW120};

const SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

/// Scalar inner product `sum(a[i] * b[i])`.
#[inline]
pub fn inner_prod_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Scalar 4-lag pitch cross-correlation matching `pitch_xcorr`.
pub fn pitch_xcorr_scalar(x: &[f32], y: &[f32], len: usize, max_pitch: usize, xcorr: &mut [f32]) {
    for (i, slot) in xcorr.iter_mut().take(max_pitch).enumerate() {
        let mut sum = 0.0f32;
        for j in 0..len {
            sum += x[j] * y[i + j];
        }
        *slot = sum.max(-1.0);
    }
}

/// Levinson-Durbin LPC solver (`_celt_lpc`).
pub fn celt_lpc(lpc: &mut [f32], ac: &[f32], p: usize) {
    lpc[..p].fill(0.0);
    let mut error = ac[0];
    if error == 0.0 {
        return;
    }
    for i in 0..p {
        let mut rr = 0.0f32;
        for j in 0..i {
            rr += lpc[j] * ac[i - j];
        }
        rr += ac[i + 1];
        let r = -rr / error;
        lpc[i] = r;
        for j in 0..((i + 1) >> 1) {
            let tmp1 = lpc[j];
            let tmp2 = lpc[i - 1 - j];
            lpc[j] = tmp1 + r * tmp2;
            lpc[i - 1 - j] = tmp2 + r * tmp1;
        }
        error -= r * r * error;
        if error < 0.001 * ac[0] {
            break;
        }
    }
}

/// All-zero FIR filter (`celt_fir`, supports in-place `y` aliasing `x` via separate slice variant).
pub fn celt_fir_in_place(xy: &mut [f32], num: &[f32], n: usize, ord: usize, mem: &mut [f32]) {
    for x_slot in xy.iter_mut().take(n) {
        let x0 = *x_slot;
        let mut sum = x0;
        for j in 0..ord {
            sum += num[j] * mem[j];
        }
        for j in (1..ord).rev() {
            mem[j] = mem[j - 1];
        }
        mem[0] = x0;
        *x_slot = sum;
    }
}

/// All-pole IIR synthesis filter (`celt_iir`, in-place).
pub fn celt_iir_in_place(xy: &mut [f32], den: &[f32], n: usize, ord: usize, mem: &mut [f32]) {
    for y_slot in xy.iter_mut().take(n) {
        let mut sum = *y_slot;
        for j in 0..ord {
            sum -= den[j] * mem[j];
        }
        for j in (1..ord).rev() {
            mem[j] = mem[j - 1];
        }
        mem[0] = sum;
        *y_slot = sum;
    }
}

/// Windowed autocorrelation (`_celt_autocorr`).
pub fn celt_autocorr(x: &[f32], ac: &mut [f32], use_window: bool, overlap: usize, lag: usize, n: usize) {
    if !use_window {
        let xs = &x[..n];
        for l in 0..=lag {
            ac[l] = crate::simd::inner_prod(&xs[l..n], &xs[..n - l]);
        }
        ac[0] += 10.0;
        return;
    }
    debug_assert!(n <= 1024);
    let mut xx = [0.0f32; 1024];
    xx[..n].copy_from_slice(&x[..n]);
    for i in 0..overlap {
        let w = WINDOW120[i];
        xx[i] = x[i] * w;
        xx[n - 1 - i] = x[n - 1 - i] * w;
    }
    for l in 0..=lag {
        ac[l] = crate::simd::inner_prod(&xx[l..n], &xx[..n - l]);
    }
    ac[0] += 10.0;
}

/// Downsamples 1- or 2-channel signal by 2 and applies LPC whitening (`pitch_downsample`).
pub fn pitch_downsample(x0: &[f32], x1: Option<&[f32]>, x_lp: &mut [f32], len: usize) {
    let half = len >> 1;
    crate::simd::pitch_downsample_2x(x0, x1, x_lp, half);

    let mut ac = [0.0f32; 5];
    celt_autocorr(&x_lp[..half], &mut ac, false, 0, 4, half);
    ac[0] *= 1.0001;
    for (i, slot) in ac.iter_mut().enumerate().skip(1) {
        let w = 0.008 * (i as f32);
        *slot -= *slot * w * w;
    }

    let mut lpc = [0.0f32; 4];
    celt_lpc(&mut lpc, &ac, 4);
    let mut tmp = 1.0f32;
    for coeff in &mut lpc {
        tmp *= 0.9;
        *coeff *= tmp;
    }
    // Algebraically fuse 4-tap LPC whitening `(1 + sum lpc[k] z^{-(k+1)})` with 1-tap `(1 + 0.8 z^-1)`.
    let c5 = [
        lpc[0] + 0.8,
        lpc[1] + 0.8 * lpc[0],
        lpc[2] + 0.8 * lpc[1],
        lpc[3] + 0.8 * lpc[2],
        0.8 * lpc[3],
    ];
    crate::simd::fir5_in_place(&mut x_lp[..half], c5);
}

fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
    let mut syy = 1.0 + crate::simd::inner_prod(&y[..len], &y[..len]);
    let mut best_num = [-1.0f32; 2];
    let mut best_den = [0.0f32; 2];
    let mut best_pitch = [0usize, 1usize];

    for (i, &xc) in xcorr.iter().take(max_pitch).enumerate() {
        if xc > 0.0 {
            let num = xc * xc;
            if num * best_den[1] > best_num[1] * syy {
                if num * best_den[0] > best_num[0] * syy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best_pitch[1] = best_pitch[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best_pitch[0] = i;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i;
                }
            }
        }
        syy += y[i + len] * y[i + len] - y[i] * y[i];
        syy = syy.max(1.0);
    }
    best_pitch
}

/// Coarse-to-fine pitch lag search (`pitch_search`).
pub fn pitch_search(x_lp: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    let lag = len + max_pitch;
    let len4 = len >> 2;
    let lag4 = lag >> 2;
    let mp4 = max_pitch >> 2;
    let mp2 = max_pitch >> 1;
    let len2 = len >> 1;

    let mut x_lp4 = [0.0f32; 384];
    let mut y_lp4 = [0.0f32; 512];
    let mut xcorr = [0.0f32; 256];

    for j in 0..len4 {
        x_lp4[j] = x_lp[2 * j];
    }
    for j in 0..lag4 {
        y_lp4[j] = y[2 * j];
    }

    // Coarse 4x decimated search.
    crate::simd::pitch_xcorr(&x_lp4[..len4], &y_lp4[..lag4], len4, mp4, &mut xcorr[..mp4]);
    let best_coarse = find_best_pitch(&xcorr[..mp4], &y_lp4[..lag4], len4, mp4);

    // Fine 2x decimated search: evaluate only the <= 10 candidate lags around `2*best_coarse[0..2] +- 2`.
    let c0 = 2 * best_coarse[0];
    let c1 = 2 * best_coarse[1];
    let r0 = (c0.saturating_sub(2), (c0 + 2).min(mp2.saturating_sub(1)));
    let r1 = (c1.saturating_sub(2), (c1 + 2).min(mp2.saturating_sub(1)));
    let (first, second) = if r0.0 <= r1.0 { (r0, r1) } else { (r1, r0) };
    let mut intervals = [(0usize, 0usize); 2];
    let n_intervals = if mp2 == 0 {
        0
    } else if first.1 + 1 >= second.0 {
        intervals[0] = (first.0, first.1.max(second.1));
        1
    } else {
        intervals[0] = first;
        intervals[1] = second;
        2
    };

    let mut eval_lags = [usize::MAX; 10];
    let mut eval_xcs = [0.0f32; 10];
    let mut n_eval = 0usize;
    let mut best_num = -1.0f32;
    let mut best_den = 0.0f32;
    let mut p0 = 0usize;

    for &(lo, hi) in &intervals[..n_intervals] {
        let mut syy = (1.0 + crate::simd::inner_prod(&y[lo..lo + len2], &y[lo..lo + len2])).max(1.0);
        for i in lo..=hi {
            let xc = crate::simd::inner_prod(&x_lp[..len2], &y[i..i + len2]).max(-1.0);
            eval_lags[n_eval] = i;
            eval_xcs[n_eval] = xc;
            n_eval += 1;
            if xc > 0.0 {
                let num = xc * xc;
                if num * best_den > best_num * syy {
                    best_num = num;
                    best_den = syy;
                    p0 = i;
                }
            }
            if i < hi {
                syy = (syy + y[i + len2] * y[i + len2] - y[i] * y[i]).max(1.0);
            }
        }
    }

    let lookup_xc = |target: usize| -> f32 {
        for idx in 0..n_eval {
            if eval_lags[idx] == target {
                return eval_xcs[idx];
            }
        }
        0.0
    };

    let offset = if p0 > 0 && p0 + 1 < mp2 {
        let a = lookup_xc(p0 - 1);
        let b = lookup_xc(p0);
        let c = lookup_xc(p0 + 1);
        if (c - a) > 0.7 * (b - a) {
            1i32
        } else if (a - c) > 0.7 * (b - c) {
            -1i32
        } else {
            0i32
        }
    } else {
        0i32
    };
    ((2 * p0 as i32) - offset).max(0) as usize
}

/// Removes pitch-period doubling and returns normalized pitch gain (`remove_doubling`).
pub fn remove_doubling(
    x_buf: &[f32],
    maxperiod: usize,
    minperiod: usize,
    n_in: usize,
    t0_in: &mut usize,
    prev_period_in: usize,
    prev_gain: f32,
) -> f32 {
    let minperiod0 = minperiod;
    let maxp = maxperiod / 2;
    let minp = minperiod / 2;
    let mut t0 = (*t0_in / 2).min(maxp - 1);
    let prev_period = prev_period_in / 2;
    let n = n_in / 2;

    let mut t = t0;
    let base = maxp;
    let x_cur = &x_buf[base..base + n];
    let x_t0 = &x_buf[base - t0..base - t0 + n];
    let xx = crate::simd::inner_prod(x_cur, x_cur);
    let xy = crate::simd::inner_prod(x_cur, x_t0);
    let yy = crate::simd::inner_prod(x_t0, x_t0);
    let mut best_xy = xy;
    let mut best_yy = yy;
    let g0 = xy / (1.0 + xx * yy).sqrt();
    let mut g = g0;

    for (k, &sc) in SECOND_CHECK.iter().enumerate().skip(2) {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < minp {
            break;
        }
        let t1b = if k == 2 {
            if t1 + t0 > maxp { t0 } else { t0 + t1 }
        } else {
            (2 * sc * t0 + k) / (2 * k)
        };
        let (xy1, yy1) = crate::simd::dual_inner_prod_sum(
            x_cur,
            &x_buf[base - t1..base - t1 + n],
            &x_buf[base - t1b..base - t1b + n],
        );
        let g1 = xy1 / (1.0 + 2.0 * xx * yy1).sqrt();
        let cont = if t1.abs_diff(prev_period) <= 1 {
            prev_gain
        } else if t1.abs_diff(prev_period) <= 2 && 5 * k * k < t0 {
            0.5 * prev_gain
        } else {
            0.0
        };
        if g1 > 0.3 + 0.4 * g0 - cont {
            best_xy = xy1;
            best_yy = yy1;
            t = t1;
            g = g1;
        }
    }

    let mut pg = if best_yy <= best_xy {
        1.0
    } else {
        best_xy / (best_yy + 1.0)
    };

    let mut xcorr = [0.0f32; 3];
    for (k, slot) in xcorr.iter_mut().enumerate() {
        let t1 = (t + k).saturating_sub(1);
        *slot = crate::simd::inner_prod(&x_buf[base..base + n], &x_buf[base - t1..base - t1 + n]);
    }
    let offset = if (xcorr[2] - xcorr[0]) > 0.7 * (xcorr[1] - xcorr[0]) {
        1i32
    } else if (xcorr[0] - xcorr[2]) > 0.7 * (xcorr[1] - xcorr[2]) {
        -1i32
    } else {
        0i32
    };
    if pg > g {
        pg = g;
    }
    t0 = ((2 * t as i32) + offset).max(minperiod0 as i32) as usize;
    *t0_in = t0;
    pg
}

/// FIR comb filter (`y` disjoint from `x`, used by encoder pitch prefilter and PLC overlap prefilter).
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_fir(
    y: &mut [f32],
    x: &[f32],
    x_offset: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
    overlap: usize,
) {
    let g00 = g0 * POSTFILTER_GAINS[tapset0][0];
    let g01 = g0 * POSTFILTER_GAINS[tapset0][1];
    let g02 = g0 * POSTFILTER_GAINS[tapset0][2];
    let g10 = g1 * POSTFILTER_GAINS[tapset1][0];
    let g11 = g1 * POSTFILTER_GAINS[tapset1][1];
    let g12 = g1 * POSTFILTER_GAINS[tapset1][2];

    let ov = overlap.min(n);
    if ov > 0 {
        for (i, &w) in WINDOW120.iter().enumerate().take(ov) {
            let f = w * w;
            let omf = 1.0 - f;
            let xi = x_offset + i;
            let p0 = xi - t0;
            let p1 = xi - t1;
            y[i] = x[xi]
                + (omf * g00) * x[p0]
                + (omf * g01) * (x[p0 - 1] + x[p0 + 1])
                + (omf * g02) * (x[p0 - 2] + x[p0 + 2])
                + (f * g10) * x[p1]
                + (f * g11) * (x[p1 - 1] + x[p1 + 1])
                + (f * g12) * (x[p1 - 2] + x[p1 + 2]);
        }
    }
    crate::simd::comb_filter_fir_tail(y, x, x_offset, t1, ov, n, g10, g11, g12);
}

/// In-place IIR comb filter (`y == x`, used by decoder pitch postfilter, RFC 6716 §4.3.7.1).
/// Updates one sample at a time so `buf[idx - T + 2]` reflects already-filtered past samples.
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_iir(
    buf: &mut [f32],
    offset: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
    overlap: usize,
) {
    if g0 == 0.0 && g1 == 0.0 {
        return;
    }
    let g00 = g0 * POSTFILTER_GAINS[tapset0][0];
    let g01 = g0 * POSTFILTER_GAINS[tapset0][1];
    let g02 = g0 * POSTFILTER_GAINS[tapset0][2];
    let g10 = g1 * POSTFILTER_GAINS[tapset1][0];
    let g11 = g1 * POSTFILTER_GAINS[tapset1][1];
    let g12 = g1 * POSTFILTER_GAINS[tapset1][2];

    let ov = overlap.min(n);
    if ov > 0 {
        for (i, &w) in WINDOW120.iter().enumerate().take(ov) {
            let f = w * w;
            let omf = 1.0 - f;
            let xi = offset + i;
            let p0 = xi - t0;
            let p1 = xi - t1;
            buf[xi] += (omf * g00) * buf[p0]
                + (omf * g01) * (buf[p0 - 1] + buf[p0 + 1])
                + (omf * g02) * (buf[p0 - 2] + buf[p0 + 2])
                + (f * g10) * buf[p1]
                + (f * g11) * (buf[p1 - 1] + buf[p1 + 1])
                + (f * g12) * (buf[p1 - 2] + buf[p1 + 2]);
        }
    }
    if g1 == 0.0 {
        return;
    }
    for i in ov..n {
        let xi = offset + i;
        let p1 = xi - t1;
        buf[xi] += g10 * buf[p1] + g11 * (buf[p1 - 1] + buf[p1 + 1]) + g12 * (buf[p1 - 2] + buf[p1 + 2]);
    }
}

/// Computes PLC LPC coefficients for one channel from `exc[0..1024]`.
pub fn compute_plc_lpc(exc: &[f32], lpc_out: &mut [f32; LPC_ORDER]) {
    let mut ac = [0.0f32; LPC_ORDER + 1];
    celt_autocorr(exc, &mut ac, true, OVERLAP, LPC_ORDER, exc.len());
    ac[0] *= 1.0001;
    for (i, slot) in ac.iter_mut().enumerate().take(LPC_ORDER + 1).skip(1) {
        let w = 0.008 * (i as f32);
        *slot -= *slot * w * w;
    }
    celt_lpc(lpc_out, &ac, LPC_ORDER);
}
