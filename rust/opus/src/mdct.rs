//! RFC 6716 §4.3.7 CELT forward and backward (inverse) MDCT with low-overlap Vorbis window.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::fft::{Cpx, opus_fft, opus_ifft};
use crate::tables::{MAX_LM, OVERLAP, SHORT_MDCT_SIZE, WINDOW120};

const MDCT_MAX_N: usize = 1920; // 2 * 960

static MDCT_TRIG: OnceLock<[f32; 481]> = OnceLock::new();

#[inline]
fn mdct_trig() -> &'static [f32; 481] {
    MDCT_TRIG.get_or_init(|| {
        let mut trig = [0.0f32; 481];
        let pi = std::f64::consts::PI;
        for (i, slot) in trig.iter_mut().enumerate() {
            *slot = (2.0 * pi * (i as f64) / (MDCT_MAX_N as f64)).cos() as f32;
        }
        trig
    })
}

/// Forward MDCT (`clt_mdct_forward`, RFC 6716 `mdct.c`).
/// `input` has length `N/2 + OVERLAP`; writes `N/2` strided spectral bins into `out`.
pub fn mdct_forward(input: &[f32], out: &mut [f32], shift: usize, stride: usize) {
    let n = MDCT_MAX_N >> shift;
    let n2 = n >> 1;
    let n4 = n >> 2;
    let trig = mdct_trig();
    let sine = (2.0 * std::f32::consts::PI * 0.125) / (n as f32);

    let mut f = [Cpx::default(); 480];
    let mut fft_out = [Cpx::default(); 480];

    // Window, shuffle, fold.
    let mut xp1 = OVERLAP >> 1;
    let mut xp2 = n2 + (OVERLAP >> 1) - 1;
    let mut wp1 = OVERLAP >> 1;
    let mut wp2 = (OVERLAP >> 1) - 1;
    let mut i = 0usize;
    while i < (OVERLAP >> 2) {
        let re = WINDOW120[wp2] * input[xp1 + n2] + WINDOW120[wp1] * input[xp2];
        let im = WINDOW120[wp1] * input[xp1] - WINDOW120[wp2] * input[xp2 - n2];
        f[i] = Cpx::new(re, im);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.wrapping_sub(2);
        i += 1;
    }
    while i < n4 - (OVERLAP >> 2) {
        f[i] = Cpx::new(input[xp2], input[xp1]);
        xp1 += 2;
        xp2 -= 2;
        i += 1;
    }
    wp1 = 0;
    wp2 = OVERLAP - 1;
    while i < n4 {
        let re = -WINDOW120[wp1] * input[xp1 - n2] + WINDOW120[wp2] * input[xp2];
        let im = WINDOW120[wp2] * input[xp1] + WINDOW120[wp1] * input[xp2 + n2];
        f[i] = Cpx::new(re, im);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.wrapping_sub(2);
        i += 1;
    }

    // Pre-rotation.
    for (idx, c) in f.iter_mut().take(n4).enumerate() {
        let re = c.r;
        let im = c.i;
        let t0 = trig[idx << shift];
        let t1 = trig[(n4 - idx) << shift];
        let yr = -re * t0 - im * t1;
        let yi = -im * t0 + re * t1;
        *c = Cpx::new(yr + yi * sine, yi - yr * sine);
    }

    // N/4 complex FFT (includes 4/N downscaling).
    opus_fft(shift, &f[..n4], &mut fft_out[..n4]);

    // Post-rotation.
    let mut yp1 = 0usize;
    let mut yp2 = stride * (n2 - 1);
    for (idx, c) in fft_out.iter().take(n4).enumerate() {
        let t0 = trig[idx << shift];
        let t1 = trig[(n4 - idx) << shift];
        let yr = c.i * t1 + c.r * t0;
        let yi = c.r * t1 - c.i * t0;
        out[yp1] = yr - yi * sine;
        out[yp2] = yi + yr * sine;
        yp1 += 2 * stride;
        yp2 = yp2.wrapping_sub(2 * stride);
    }
}

/// Inverse (backward) MDCT (`clt_mdct_backward`, RFC 6716 `mdct.c`).
/// Accumulates into the left overlap `out[0..OVERLAP]` (`+=`), overwrites the middle
/// and right overlap `out[OVERLAP..N/2 + OVERLAP]`.
pub fn mdct_backward(input: &[f32], out: &mut [f32], shift: usize, stride: usize) {
    let n = MDCT_MAX_N >> shift;
    let n2 = n >> 1;
    let n4 = n >> 2;
    let trig = mdct_trig();
    let sine = (2.0 * std::f32::consts::PI * 0.125) / (n as f32);

    let mut f = [Cpx::default(); 480];
    let mut f2 = [Cpx::default(); 480];

    // Pre-rotate.
    let mut xp1 = 0usize;
    let mut xp2 = stride * (n2 - 1);
    for (idx, slot) in f2.iter_mut().take(n4).enumerate() {
        let t0 = trig[idx << shift];
        let t1 = trig[(n4 - idx) << shift];
        let a = input[xp1];
        let b = input[xp2];
        let yr = -b * t0 + a * t1;
        let yi = -b * t1 - a * t0;
        *slot = Cpx::new(yr - yi * sine, yi + yr * sine);
        xp1 += 2 * stride;
        xp2 = xp2.wrapping_sub(2 * stride);
    }

    // Inverse N/4 complex FFT (unscaled).
    opus_ifft(shift, &f2[..n4], &mut f[..n4]);

    // Post-rotate.
    for (idx, c) in f.iter_mut().take(n4).enumerate() {
        let re = c.r;
        let im = c.i;
        let t0 = trig[idx << shift];
        let t1 = trig[(n4 - idx) << shift];
        let yr = re * t0 - im * t1;
        let yi = im * t0 + re * t1;
        *c = Cpx::new(yr - yi * sine, yi + yr * sine);
    }

    // De-shuffle into real buffer `buf[0..n2]`.
    let mut buf = [0.0f32; 960];
    for idx in 0..n4 {
        buf[2 * idx] = -f[idx].r;
        buf[2 * idx + 1] = f[n4 - 1 - idx].i;
    }

    // Mirror and window on both sides for TDAC.
    // All indices are strictly within `out[0 .. n2 + OVERLAP]`.
    let half_non_overlap = n4 - (OVERLAP >> 1);
    let mid = (n2 + OVERLAP) >> 1;

    // Left half (`buf[0..n4]` reversed).
    let mut fp1 = n4;
    let mut ox1 = mid;
    for _ in 0..half_non_overlap {
        fp1 -= 1;
        ox1 -= 1;
        out[ox1] = buf[fp1];
    }
    for w_idx in 0..(OVERLAP >> 1) {
        fp1 -= 1;
        ox1 -= 1;
        let x1 = buf[fp1];
        out[w_idx] += -WINDOW120[w_idx] * x1;
        out[ox1] += WINDOW120[OVERLAP - 1 - w_idx] * x1;
    }

    // Right half (`buf[n4..n2]` forward).
    let mut fp2 = n4;
    let mut ox2 = mid;
    for _ in 0..half_non_overlap {
        out[ox2] = buf[fp2];
        ox2 += 1;
        fp2 += 1;
    }
    let mut oy2 = n2 + OVERLAP;
    for w_idx in 0..(OVERLAP >> 1) {
        oy2 -= 1;
        let x2 = buf[fp2];
        fp2 += 1;
        out[oy2] = WINDOW120[w_idx] * x2;
        out[ox2] = WINDOW120[OVERLAP - 1 - w_idx] * x2;
        ox2 += 1;
    }
}

/// Computes forward MDCTs for all channels and sub-blocks (`compute_mdcts`).
pub fn compute_mdcts(short_blocks: usize, input: &[f32], out: &mut [f32], channels: usize, lm: usize) {
    let n_total = SHORT_MDCT_SIZE << lm;
    if short_blocks == 0 {
        let shift = MAX_LM - lm;
        for c in 0..channels {
            let in_c = &input[c * (n_total + OVERLAP)..(c + 1) * (n_total + OVERLAP)];
            let out_c = &mut out[c * n_total..(c + 1) * n_total];
            mdct_forward(in_c, out_c, shift, 1);
        }
    } else {
        let b_count = short_blocks;
        let n_sub = SHORT_MDCT_SIZE;
        for c in 0..channels {
            let in_base = c * (b_count * n_sub + OVERLAP);
            let out_base = c * b_count * n_sub;
            for b in 0..b_count {
                let in_slice = &input[in_base + b * n_sub..in_base + b * n_sub + n_sub + OVERLAP];
                mdct_forward(in_slice, &mut out[out_base + b..], MAX_LM, b_count);
            }
        }
    }
}

/// Computes inverse MDCTs with overlap-add for all channels (`compute_inv_mdcts`).
pub fn compute_inv_mdcts(
    short_blocks: usize,
    freq: &[f32],
    out_mem: &mut [&mut [f32]],
    overlap_mem: &mut [[f32; OVERLAP]; 2],
    channels: usize,
    lm: usize,
) {
    let n = SHORT_MDCT_SIZE << lm;
    let mut x = [0.0f32; 960 + OVERLAP];
    for c in 0..channels {
        x[..OVERLAP].fill(0.0);
        if short_blocks == 0 {
            let shift = MAX_LM - lm;
            mdct_backward(&freq[c * n..(c + 1) * n], &mut x[..n + OVERLAP], shift, 1);
        } else {
            let b_count = short_blocks;
            let n_sub = SHORT_MDCT_SIZE;
            for b in 0..b_count {
                mdct_backward(
                    &freq[c * n + b..],
                    &mut x[b * n_sub..b * n_sub + n_sub + OVERLAP],
                    MAX_LM,
                    b_count,
                );
            }
        }
        for j in 0..OVERLAP {
            out_mem[c][j] = x[j] + overlap_mem[c][j];
        }
        out_mem[c][OVERLAP..n].copy_from_slice(&x[OVERLAP..n]);
        overlap_mem[c].copy_from_slice(&x[n..n + OVERLAP]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdct_tdac_reconstructs_sine_perfectly() {
        for lm in 0..=3 {
            let n = SHORT_MDCT_SIZE << lm;
            let mut in_buf = vec![0.0f32; n + OVERLAP];
            let mut freq = vec![0.0f32; n];
            let mut overlap = [[0.0f32; OVERLAP]; 2];
            let mut out = vec![0.0f32; n];

            // Feed 4 consecutive frames of a smooth sine wave.
            let mut max_err = 0.0f32;
            for frame in 0..4 {
                in_buf.copy_within(n..n + OVERLAP, 0);
                for i in 0..n {
                    let t = (frame * n + i) as f32;
                    in_buf[OVERLAP + i] = (2.0 * std::f32::consts::PI * 440.0 * t / 48000.0).sin();
                }
                compute_mdcts(0, &in_buf, &mut freq, 1, lm);
                let mut outs: [&mut [f32]; 1] = [&mut out[..n]];
                compute_inv_mdcts(0, &freq, &mut outs, &mut overlap, 1, lm);
                if frame >= 2 {
                    // Output aligns with `in_buf[0..n]` (delayed by OVERLAP = 120 samples).
                    for (i, &val) in out.iter().enumerate().take(n) {
                        let expected =
                            (2.0 * std::f32::consts::PI * 440.0 * ((frame * n + i - OVERLAP) as f32) / 48000.0).sin();
                        max_err = max_err.max((val - expected).abs());
                    }
                }
            }
            assert!(max_err < 1e-4, "lm={lm} max_err={max_err}");
        }
    }
}
