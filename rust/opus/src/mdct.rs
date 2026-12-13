//! RFC 6716 §4.3.7 CELT forward and backward (inverse) MDCT with low-overlap Vorbis window.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::fft::{CeltFftTables, Cpx, fft_tables, opus_fft_in_place, opus_ifft_in_place};
use crate::tables::{MAX_LM, OVERLAP, SHORT_MDCT_SIZE, WINDOW120};

const MDCT_MAX_N: usize = 1920; // 2 * 960

/// Precomputed folded-`sine` MDCT twiddles for a single transform size `N/4`.
pub struct MdctShiftTable {
    /// `rot[i] = Cpx(t0 - t1 * sine, t1 + t0 * sine)` for `i in 0..n4`.
    pub rot: [Cpx; 480],
    /// `rot_fwd_pre[i] = Cpx(-scale * rot[i].r, scale * rot[i].i)` for fused window+pre-rot+scale.
    pub rot_fwd_pre: [Cpx; 480],
}

pub struct MdctTables {
    pub fft: &'static CeltFftTables,
    pub shifts: [MdctShiftTable; 4],
}

static MDCT_TABLES: OnceLock<MdctTables> = OnceLock::new();

pub fn mdct_tables() -> &'static MdctTables {
    MDCT_TABLES.get_or_init(|| {
        let mut trig = [0.0f32; 481];
        let pi = std::f64::consts::PI;
        for (i, slot) in trig.iter_mut().enumerate() {
            *slot = (2.0 * pi * (i as f64) / (MDCT_MAX_N as f64)).cos() as f32;
        }
        let make_shift = |shift: usize| {
            let n = MDCT_MAX_N >> shift;
            let n4 = n >> 2;
            let sine = (2.0 * std::f32::consts::PI * 0.125) / (n as f32);
            let scale = 1.0 / (n4 as f32);
            let mut rot = [Cpx::default(); 480];
            let mut rot_fwd_pre = [Cpx::default(); 480];
            for idx in 0..n4 {
                let t0 = trig[idx << shift];
                let t1 = trig[(n4 - idx) << shift];
                let c = t0 - t1 * sine;
                let s = t1 + t0 * sine;
                rot[idx] = Cpx::new(c, s);
                rot_fwd_pre[idx] = Cpx::new(-scale * c, scale * s);
            }
            MdctShiftTable { rot, rot_fwd_pre }
        };
        MdctTables {
            fft: fft_tables(),
            shifts: [make_shift(0), make_shift(1), make_shift(2), make_shift(3)],
        }
    })
}

/// Reusable MDCT scratch owned by `CeltEncoder` / `CeltDecoder` (zero per-frame stack clearing).
pub struct MdctScratch {
    pub f: [Cpx; 480],
    pub x: [f32; 960 + OVERLAP],
}

impl Default for MdctScratch {
    fn default() -> Self {
        Self {
            f: [Cpx::default(); 480],
            x: [0.0; 960 + OVERLAP],
        }
    }
}

/// Forward MDCT (`clt_mdct_forward`, RFC 6716 `mdct.c`).
/// Fuses window/fold + pre-rotation + `1/N4` scaling directly into the FFT bit-reversed scratch.
pub fn mdct_forward_with_scratch(
    input: &[f32],
    out: &mut [f32],
    shift: usize,
    stride: usize,
    tables: &MdctTables,
    scratch: &mut MdctScratch,
) {
    let n = MDCT_MAX_N >> shift;
    let n2 = n >> 1;
    let n4 = n >> 2;
    let st = &tables.shifts[shift];
    let plan = &tables.fft.plans[shift];
    let f = &mut scratch.f[..n4];
    let bitrev = &plan.bitrev[..n4];
    let rot_pre = &st.rot_fwd_pre[..n4];
    let rot_post = &st.rot[..n4];

    // Window, shuffle, fold, pre-rotate, scale, and bit-reverse scatter in one pass.
    let mut xp1 = OVERLAP >> 1;
    let mut xp2 = n2 + (OVERLAP >> 1) - 1;
    let mut wp1 = OVERLAP >> 1;
    let mut wp2 = (OVERLAP >> 1) - 1;
    let mut i = 0usize;
    while i < (OVERLAP >> 2) {
        let re = WINDOW120[wp2] * input[xp1 + n2] + WINDOW120[wp1] * input[xp2];
        let im = WINDOW120[wp1] * input[xp1] - WINDOW120[wp2] * input[xp2 - n2];
        let rs = rot_pre[i];
        f[bitrev[i] as usize] = Cpx::new(re * rs.r - im * rs.i, im * rs.r + re * rs.i);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.wrapping_sub(2);
        i += 1;
    }
    while i < n4 - (OVERLAP >> 2) {
        let re = input[xp2];
        let im = input[xp1];
        let rs = rot_pre[i];
        f[bitrev[i] as usize] = Cpx::new(re * rs.r - im * rs.i, im * rs.r + re * rs.i);
        xp1 += 2;
        xp2 -= 2;
        i += 1;
    }
    wp1 = 0;
    wp2 = OVERLAP - 1;
    while i < n4 {
        let re = -WINDOW120[wp1] * input[xp1 - n2] + WINDOW120[wp2] * input[xp2];
        let im = WINDOW120[wp2] * input[xp1] + WINDOW120[wp1] * input[xp2 + n2];
        let rs = rot_pre[i];
        f[bitrev[i] as usize] = Cpx::new(re * rs.r - im * rs.i, im * rs.r + re * rs.i);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.wrapping_sub(2);
        i += 1;
    }

    // In-place N/4 complex FFT.
    opus_fft_in_place(shift, f, tables.fft);

    // Post-rotation directly into strided output.
    let mut yp1 = 0usize;
    let mut yp2 = stride * (n2 - 1);
    let step = 2 * stride;
    for (idx, c) in f.iter().enumerate() {
        let tw = rot_post[idx];
        out[yp1] = c.r * tw.r + c.i * tw.i;
        out[yp2] = c.r * tw.i - c.i * tw.r;
        yp1 += step;
        yp2 = yp2.wrapping_sub(step);
    }
}

/// Inverse (backward) MDCT (`clt_mdct_backward`, RFC 6716 `mdct.c`).
/// Accumulates into the left overlap `out[0..OVERLAP]` (`+=`), overwrites the middle
/// and right overlap `out[OVERLAP..N/2 + OVERLAP]`. Zero intermediate `buf` allocation.
pub fn mdct_backward_direct(
    input: &[f32],
    out: &mut [f32],
    shift: usize,
    stride: usize,
    tables: &MdctTables,
    f_buf: &mut [Cpx; 480],
) {
    let n = MDCT_MAX_N >> shift;
    let n2 = n >> 1;
    let n4 = n >> 2;
    let st = &tables.shifts[shift];
    let plan = &tables.fft.plans[shift];
    let f = &mut f_buf[..n4];
    let bitrev = &plan.bitrev[..n4];
    let rot = &st.rot[..n4];

    // Fused pre-rotate + FFT bit-reverse scatter.
    let mut xp1 = 0usize;
    let mut xp2 = stride * (n2 - 1);
    let step = 2 * stride;
    for idx in 0..n4 {
        let tw = rot[idx];
        let a = input[xp1];
        let b = input[xp2];
        f[bitrev[idx] as usize] = Cpx::new(a * tw.i - b * tw.r, -a * tw.r - b * tw.i);
        xp1 += step;
        xp2 = xp2.wrapping_sub(step);
    }

    // In-place inverse N/4 complex FFT (unscaled).
    opus_ifft_in_place(shift, f, tables.fft);

    // Post-rotate in place (SIMD).
    crate::simd::cpx_mul_in_place(f, rot);

    // Direct de-shuffle + mirror + Vorbis TDAC windowing into `out[0 .. n2 + OVERLAP]`.
    // `buf[2*idx] = -f[idx].r`, `buf[2*idx + 1] = f[n4 - 1 - idx].i`.
    let out = &mut out[..n2 + OVERLAP];
    let k = n4 >> 1; // 30, 60, 120, 240
    let non_ov_pairs = (n4 - (OVERLAP >> 1)) >> 1;
    let mid = (n2 + OVERLAP) >> 1;

    // Left non-overlap (`out[OVERLAP .. mid]`): `buf[OVERLAP/2 .. n4]` reversed.
    for t in 0..non_ov_pairs {
        let idx = k - 1 - t;
        out[mid - 1 - 2 * t] = f[n4 - 1 - idx].i;
        out[mid - 2 - 2 * t] = -f[idx].r;
    }

    // Left overlap (`out[0 .. OVERLAP]` `+=`): 30 pairs = 60 samples from `buf[0 .. 60]` reversed.
    for p in 0..(OVERLAP >> 2) {
        let idx = (OVERLAP >> 2) - 1 - p;
        let w0 = 2 * p;
        let w1 = w0 + 1;
        let x_even = f[n4 - 1 - idx].i;
        out[w0] += -WINDOW120[w0] * x_even;
        out[OVERLAP - 1 - w0] += WINDOW120[OVERLAP - 1 - w0] * x_even;
        let x_odd = -f[idx].r;
        out[w1] += -WINDOW120[w1] * x_odd;
        out[OVERLAP - 1 - w1] += WINDOW120[OVERLAP - 1 - w1] * x_odd;
    }

    // Right non-overlap (`out[mid .. n2]`): `buf[n4 .. n2 - OVERLAP/2]` forward.
    for t in 0..non_ov_pairs {
        let idx = k + t;
        out[mid + 2 * t] = -f[idx].r;
        out[mid + 2 * t + 1] = f[n4 - 1 - idx].i;
    }

    // Right overlap (`out[n2 .. n2 + OVERLAP]` `=`): 30 pairs from `buf[n2 - 60 .. n2]`.
    for p in 0..(OVERLAP >> 2) {
        let idx = n4 - (OVERLAP >> 2) + p;
        let w0 = 2 * p;
        let w1 = w0 + 1;
        let x_even = -f[idx].r;
        out[n2 + OVERLAP - 1 - w0] = WINDOW120[w0] * x_even;
        out[n2 + w0] = WINDOW120[OVERLAP - 1 - w0] * x_even;
        let x_odd = f[n4 - 1 - idx].i;
        out[n2 + OVERLAP - 1 - w1] = WINDOW120[w1] * x_odd;
        out[n2 + w1] = WINDOW120[OVERLAP - 1 - w1] * x_odd;
    }
}

/// Computes forward MDCTs for all channels and sub-blocks (`compute_mdcts`).
pub fn compute_mdcts_with_scratch(
    short_blocks: usize,
    input: &[f32],
    out: &mut [f32],
    channels: usize,
    lm: usize,
    tables: &MdctTables,
    scratch: &mut MdctScratch,
) {
    let n_total = SHORT_MDCT_SIZE << lm;
    if short_blocks == 0 {
        let shift = MAX_LM - lm;
        for c in 0..channels {
            let in_c = &input[c * (n_total + OVERLAP)..(c + 1) * (n_total + OVERLAP)];
            let out_c = &mut out[c * n_total..(c + 1) * n_total];
            mdct_forward_with_scratch(in_c, out_c, shift, 1, tables, scratch);
        }
    } else {
        let b_count = short_blocks;
        let n_sub = SHORT_MDCT_SIZE;
        for c in 0..channels {
            let in_base = c * (b_count * n_sub + OVERLAP);
            let out_base = c * b_count * n_sub;
            for b in 0..b_count {
                let in_slice = &input[in_base + b * n_sub..in_base + b * n_sub + n_sub + OVERLAP];
                mdct_forward_with_scratch(in_slice, &mut out[out_base + b..], MAX_LM, b_count, tables, scratch);
            }
        }
    }
}

/// Computes inverse MDCTs with overlap-add for all channels (`compute_inv_mdcts`),
/// seeding left overlap directly from `overlap_mem` with zero per-call stack clearing.
#[allow(clippy::too_many_arguments)]
pub fn compute_inv_mdcts_with_scratch(
    short_blocks: usize,
    freq: &[f32],
    out_mem: &mut [&mut [f32]],
    overlap_mem: &mut [[f32; OVERLAP]; 2],
    channels: usize,
    lm: usize,
    tables: &MdctTables,
    scratch: &mut MdctScratch,
) {
    let n = SHORT_MDCT_SIZE << lm;
    for c in 0..channels {
        scratch.x[..OVERLAP].copy_from_slice(&overlap_mem[c]);
        if short_blocks == 0 {
            let shift = MAX_LM - lm;
            mdct_backward_direct(
                &freq[c * n..(c + 1) * n],
                &mut scratch.x[..n + OVERLAP],
                shift,
                1,
                tables,
                &mut scratch.f,
            );
        } else {
            let b_count = short_blocks;
            let n_sub = SHORT_MDCT_SIZE;
            for b in 0..b_count {
                mdct_backward_direct(
                    &freq[c * n + b..],
                    &mut scratch.x[b * n_sub..b * n_sub + n_sub + OVERLAP],
                    MAX_LM,
                    b_count,
                    tables,
                    &mut scratch.f,
                );
            }
        }
        out_mem[c][..n].copy_from_slice(&scratch.x[..n]);
        overlap_mem[c].copy_from_slice(&scratch.x[n..n + OVERLAP]);
    }
}

pub fn compute_mdcts(short_blocks: usize, input: &[f32], out: &mut [f32], channels: usize, lm: usize) {
    let mut scratch = MdctScratch::default();
    compute_mdcts_with_scratch(short_blocks, input, out, channels, lm, mdct_tables(), &mut scratch);
}

pub fn compute_inv_mdcts(
    short_blocks: usize,
    freq: &[f32],
    out_mem: &mut [&mut [f32]],
    overlap_mem: &mut [[f32; OVERLAP]; 2],
    channels: usize,
    lm: usize,
) {
    let mut scratch = MdctScratch::default();
    compute_inv_mdcts_with_scratch(
        short_blocks,
        freq,
        out_mem,
        overlap_mem,
        channels,
        lm,
        mdct_tables(),
        &mut scratch,
    );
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
