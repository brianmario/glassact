//! Audited NEON (`aarch64`) and SSE2 (`x86_64`) SIMD kernels for CELT DSP hot loops,
//! with scalar reference fallbacks and parity unit tests.

#![forbid(unsafe_op_in_unsafe_fn)]

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
use crate::pitch::{inner_prod_scalar, pitch_xcorr_scalar};

/// Inner product `sum_{i=0..len} a[i] * b[i]`.
#[inline]
pub fn inner_prod(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; slice lengths >= `len` are enforced here.
        unsafe { inner_prod_neon(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; slice lengths >= `len` are enforced here.
        unsafe { inner_prod_sse2(a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        inner_prod_scalar(&a[..len], &b[..len])
    }
}

/// 4-lag unrolled pitch cross-correlation `xcorr[i] = max(-1.0, sum_j x[j] * y[i + j])`.
#[inline]
pub fn pitch_xcorr(x: &[f32], y: &[f32], len: usize, max_pitch: usize, xcorr: &mut [f32]) {
    if max_pitch == 0 || len == 0 {
        xcorr[..max_pitch].fill(0.0);
        return;
    }
    assert!(x.len() >= len);
    assert!(xcorr.len() >= max_pitch);
    assert!(y.len() >= max_pitch + len - 1);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; bounds above guarantee every load/store is in bounds.
        unsafe { pitch_xcorr_neon(x.as_ptr(), y.as_ptr(), len, max_pitch, xcorr.as_mut_ptr()) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; bounds above guarantee every load/store is in bounds.
        unsafe { pitch_xcorr_sse2(x.as_ptr(), y.as_ptr(), len, max_pitch, xcorr.as_mut_ptr()) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        pitch_xcorr_scalar(x, y, len, max_pitch, xcorr);
    }
}

/// Steady-state (post-overlap) 5-tap symmetric FIR comb filter body:
/// `y[i] = x[x_offset + i] + g10 * x[p] + g11 * (x[p - 1] + x[p + 1]) + g12 * (x[p - 2] + x[p + 2])`
/// where `p = x_offset + i - t1`, for `i in ov..n`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn comb_filter_fir_tail(
    y: &mut [f32],
    x: &[f32],
    x_offset: usize,
    t1: usize,
    ov: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    if ov >= n {
        return;
    }
    let count = n - ov;
    let x_start = x_offset + ov;
    assert!(y.len() >= n);
    assert!(x_start >= t1 + 2);
    let p_start = x_start - t1;
    assert!(x.len() >= x_start + count);
    assert!(x.len() >= p_start + count + 2);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; assertions above prove all offsets in `x` and `y` are valid.
        unsafe {
            comb_filter_fir_tail_neon(
                y.as_mut_ptr().add(ov),
                x.as_ptr().add(x_start),
                x.as_ptr().add(p_start),
                count,
                g10,
                g11,
                g12,
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; assertions above prove all offsets in `x` and `y` are valid.
        unsafe {
            comb_filter_fir_tail_sse2(
                y.as_mut_ptr().add(ov),
                x.as_ptr().add(x_start),
                x.as_ptr().add(p_start),
                count,
                g10,
                g11,
                g12,
            );
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        comb_filter_fir_tail_scalar(y, x, x_offset, t1, ov, n, g10, g11, g12);
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn comb_filter_fir_tail_scalar(
    y: &mut [f32],
    x: &[f32],
    x_offset: usize,
    t1: usize,
    ov: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    for (i, y_slot) in y.iter_mut().enumerate().take(n).skip(ov) {
        let xi = x_offset + i;
        let p1 = xi - t1;
        *y_slot = x[xi] + g10 * x[p1] + g11 * (x[p1 - 1] + x[p1 + 1]) + g12 * (x[p1 - 2] + x[p1 + 2]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn inner_prod_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::aarch64::*;

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees 8 readable `f32` elements in `a` and `b`.
        unsafe {
            let va0 = vld1q_f32(a.add(i));
            let vb0 = vld1q_f32(b.add(i));
            let va1 = vld1q_f32(a.add(i + 4));
            let vb1 = vld1q_f32(b.add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
        }
        i += 8;
    }
    acc0 = vaddq_f32(acc0, acc1);
    if i + 4 <= len {
        // SAFETY: `i + 4 <= len` guarantees 4 readable `f32` elements in `a` and `b`.
        unsafe {
            let va = vld1q_f32(a.add(i));
            let vb = vld1q_f32(b.add(i));
            acc0 = vfmaq_f32(acc0, va, vb);
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < len {
        // SAFETY: `i < len`.
        unsafe {
            sum += *a.add(i) * *b.add(i);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pitch_xcorr_neon(x: *const f32, y: *const f32, len: usize, max_pitch: usize, xcorr: *mut f32) {
    use core::arch::aarch64::*;

    let floor_v = vdupq_n_f32(-1.0);
    let mut i = 0usize;
    while i + 4 <= max_pitch {
        let mut sum = vdupq_n_f32(0.0);
        // SAFETY: `i + 3 < max_pitch`, so `y[i + j .. i + j + 4]` is valid for all `j < len`
        // since `y.len() >= max_pitch + len - 1 >= i + 4 + (len - 1) = i + len + 3`.
        let mut j = 0usize;
        while j + 4 <= len {
            unsafe {
                let xv = vld1q_f32(x.add(j));
                let y0 = vld1q_f32(y.add(i + j));
                let y1 = vld1q_f32(y.add(i + j + 1));
                let y2 = vld1q_f32(y.add(i + j + 2));
                let y3 = vld1q_f32(y.add(i + j + 3));
                sum = vfmaq_laneq_f32::<0>(sum, y0, xv);
                sum = vfmaq_laneq_f32::<1>(sum, y1, xv);
                sum = vfmaq_laneq_f32::<2>(sum, y2, xv);
                sum = vfmaq_laneq_f32::<3>(sum, y3, xv);
            }
            j += 4;
        }
        while j < len {
            unsafe {
                let xj = vdupq_n_f32(*x.add(j));
                let yv = vld1q_f32(y.add(i + j));
                sum = vfmaq_f32(sum, yv, xj);
            }
            j += 1;
        }
        sum = vmaxq_f32(sum, floor_v);
        // SAFETY: `i + 4 <= max_pitch <= xcorr.len()`.
        unsafe {
            vst1q_f32(xcorr.add(i), sum);
        }
        i += 4;
    }
    while i < max_pitch {
        // SAFETY: `i < max_pitch`, so `y[i .. i + len]` is in bounds.
        let s = unsafe { inner_prod_neon(x, y.add(i), len) }.max(-1.0);
        // SAFETY: `i < max_pitch <= xcorr.len()`.
        unsafe {
            *xcorr.add(i) = s;
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn comb_filter_fir_tail_neon(
    y: *mut f32,
    x: *const f32,
    p: *const f32,
    count: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    use core::arch::aarch64::*;

    let vg10 = vdupq_n_f32(g10);
    let vg11 = vdupq_n_f32(g11);
    let vg12 = vdupq_n_f32(g12);
    let mut i = 0usize;
    while i + 4 <= count {
        // SAFETY: caller verified `y[..count]`, `x[..count]`, and `p[-2..count+2]` are all in bounds.
        unsafe {
            let mut acc = vld1q_f32(x.add(i));
            let vp0 = vld1q_f32(p.add(i));
            acc = vfmaq_f32(acc, vg10, vp0);
            let vp_m1 = vld1q_f32(p.add(i).sub(1));
            let vp_p1 = vld1q_f32(p.add(i + 1));
            acc = vfmaq_f32(acc, vg11, vaddq_f32(vp_m1, vp_p1));
            let vp_m2 = vld1q_f32(p.add(i).sub(2));
            let vp_p2 = vld1q_f32(p.add(i + 2));
            acc = vfmaq_f32(acc, vg12, vaddq_f32(vp_m2, vp_p2));
            vst1q_f32(y.add(i), acc);
        }
        i += 4;
    }
    while i < count {
        // SAFETY: `i < count` and caller proved `p[-2..count+2]` in bounds.
        unsafe {
            *y.add(i) = *x.add(i)
                + g10 * *p.add(i)
                + g11 * (*p.add(i).sub(1) + *p.add(i + 1))
                + g12 * (*p.add(i).sub(2) + *p.add(i + 2));
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn inner_prod_sse2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;

    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        unsafe {
            let va0 = _mm_loadu_ps(a.add(i));
            let vb0 = _mm_loadu_ps(b.add(i));
            let va1 = _mm_loadu_ps(a.add(i + 4));
            let vb1 = _mm_loadu_ps(b.add(i + 4));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(va0, vb0));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(va1, vb1));
        }
        i += 8;
    }
    acc0 = _mm_add_ps(acc0, acc1);
    if i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        unsafe {
            let va = _mm_loadu_ps(a.add(i));
            let vb = _mm_loadu_ps(b.add(i));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(va, vb));
        }
        i += 4;
    }
    // Horizontal sum of 4 lanes in SSE2.
    let shuf = _mm_shuffle_ps::<0x4E>(acc0, acc0); // [2, 3, 0, 1]
    let sum2 = _mm_add_ps(acc0, shuf);
    let shuf2 = _mm_shuffle_ps::<0xB1>(sum2, sum2); // [1, 0, 3, 2]
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    while i < len {
        // SAFETY: `i < len`.
        unsafe {
            sum += *a.add(i) * *b.add(i);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pitch_xcorr_sse2(x: *const f32, y: *const f32, len: usize, max_pitch: usize, xcorr: *mut f32) {
    use core::arch::x86_64::*;

    let floor_v = _mm_set1_ps(-1.0);
    let mut i = 0usize;
    while i + 4 <= max_pitch {
        let mut sum = _mm_setzero_ps();
        let mut j = 0usize;
        while j < len {
            // SAFETY: `i + 4 <= max_pitch` and `y.len() >= max_pitch + len - 1`.
            unsafe {
                let xj = _mm_set1_ps(*x.add(j));
                let yv = _mm_loadu_ps(y.add(i + j));
                sum = _mm_add_ps(sum, _mm_mul_ps(yv, xj));
            }
            j += 1;
        }
        sum = _mm_max_ps(sum, floor_v);
        // SAFETY: `i + 4 <= max_pitch <= xcorr.len()`.
        unsafe {
            _mm_storeu_ps(xcorr.add(i), sum);
        }
        i += 4;
    }
    while i < max_pitch {
        // SAFETY: `i < max_pitch`.
        let s = unsafe { inner_prod_sse2(x, y.add(i), len) }.max(-1.0);
        // SAFETY: `i < max_pitch <= xcorr.len()`.
        unsafe {
            *xcorr.add(i) = s;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn comb_filter_fir_tail_sse2(
    y: *mut f32,
    x: *const f32,
    p: *const f32,
    count: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    use core::arch::x86_64::*;

    let vg10 = _mm_set1_ps(g10);
    let vg11 = _mm_set1_ps(g11);
    let vg12 = _mm_set1_ps(g12);
    let mut i = 0usize;
    while i + 4 <= count {
        // SAFETY: caller proved `y[..count]`, `x[..count]`, and `p[-2..count+2]` in bounds.
        unsafe {
            let mut acc = _mm_loadu_ps(x.add(i));
            let vp0 = _mm_loadu_ps(p.add(i));
            acc = _mm_add_ps(acc, _mm_mul_ps(vg10, vp0));
            let vp_m1 = _mm_loadu_ps(p.add(i).sub(1));
            let vp_p1 = _mm_loadu_ps(p.add(i + 1));
            acc = _mm_add_ps(acc, _mm_mul_ps(vg11, _mm_add_ps(vp_m1, vp_p1)));
            let vp_m2 = _mm_loadu_ps(p.add(i).sub(2));
            let vp_p2 = _mm_loadu_ps(p.add(i + 2));
            acc = _mm_add_ps(acc, _mm_mul_ps(vg12, _mm_add_ps(vp_m2, vp_p2)));
            _mm_storeu_ps(y.add(i), acc);
        }
        i += 4;
    }
    while i < count {
        // SAFETY: `i < count` and caller proved `p[-2..count+2]` in bounds.
        unsafe {
            *y.add(i) = *x.add(i)
                + g10 * *p.add(i)
                + g11 * (*p.add(i).sub(1) + *p.add(i + 1))
                + g12 * (*p.add(i).sub(2) + *p.add(i + 2));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_vec(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s as i32) >> 16) as f32 / 16384.0
            })
            .collect()
    }

    #[test]
    fn simd_inner_prod_matches_scalar_across_lengths() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 63, 120, 240, 480] {
            let a = synth_vec(len, 11 + len as u32);
            let b = synth_vec(len, 97 + len as u32);
            let expected = inner_prod_scalar(&a, &b);
            let got = inner_prod(&a, &b);
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() <= tol,
                "len={len}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn simd_pitch_xcorr_matches_scalar_across_shapes() {
        for &(len, mp) in &[(1usize, 1usize), (3, 5), (30, 252), (60, 252), (120, 252), (240, 255)] {
            let x = synth_vec(len, 101);
            let y = synth_vec(mp + len, 202);
            let mut expected = vec![0.0f32; mp];
            let mut got = vec![0.0f32; mp];
            pitch_xcorr_scalar(&x, &y, len, mp, &mut expected);
            pitch_xcorr(&x, &y, len, mp, &mut got);
            for i in 0..mp {
                let tol = 1e-4 * expected[i].abs().max(1.0);
                assert!(
                    (got[i] - expected[i]).abs() <= tol,
                    "len={len} mp={mp} i={i}: got={} expected={}",
                    got[i],
                    expected[i]
                );
            }
        }
    }

    #[test]
    fn simd_comb_filter_fir_tail_matches_scalar() {
        let x = synth_vec(1024 + 960, 303);
        for &(ov, n, t1) in &[
            (120usize, 120usize, 15usize),
            (120, 240, 63),
            (120, 480, 197),
            (120, 960, 1022),
            (0, 125, 15),
        ] {
            let mut expected = vec![0.0f32; n];
            let mut got = vec![0.0f32; n];
            comb_filter_fir_tail_scalar(&mut expected, &x, 1024, t1, ov, n, -0.35, -0.20, -0.10);
            comb_filter_fir_tail(&mut got, &x, 1024, t1, ov, n, -0.35, -0.20, -0.10);
            for i in ov..n {
                let tol = 1e-5 * expected[i].abs().max(1.0);
                assert!(
                    (got[i] - expected[i]).abs() <= tol,
                    "ov={ov} n={n} t1={t1} i={i}: got={} expected={}",
                    got[i],
                    expected[i]
                );
            }
        }
    }
}
