//! Audited NEON (`aarch64`) and SSE2 (`x86_64`) SIMD kernels for CELT & SILK DSP
//! hot loops, with scalar reference fallbacks and parity unit tests.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::fft::Cpx;
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
use crate::pitch::{inner_prod_scalar, pitch_xcorr_scalar};
use crate::silk::math::{rshift_round, sat16, smlabb, smlawb, smulbb, smulwb, smulww};
use crate::silk::tables::RESAMPLER_FRAC_FIR_12;

const _: () = assert!(core::mem::size_of::<Cpx>() == 8 && core::mem::align_of::<Cpx>() == 4);

const fn build_fir12_full() -> [[i16; 8]; 12] {
    let mut t = [[0i16; 8]; 12];
    let mut i = 0usize;
    while i < 12 {
        let lo = RESAMPLER_FRAC_FIR_12[i];
        let hi = RESAMPLER_FRAC_FIR_12[11 - i];
        t[i] = [lo[0], lo[1], lo[2], lo[3], hi[3], hi[2], hi[1], hi[0]];
        i += 1;
    }
    t
}

/// Pre-mirrored 8-tap polyphase FIR_12 coefficients for bit-exact SILK resampling.
const FIR12_FULL: [[i16; 8]; 12] = build_fir12_full();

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

/// Fused correlation + energy for `remove_doubling`:
/// returns `(sum_i x[i] * (a[i] + b[i]), sum_i (a[i]*a[i] + b[i]*b[i]))`.
#[inline]
pub fn dual_inner_prod_sum(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let len = x.len().min(a.len()).min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; all three slices have length >= `len`.
        unsafe { dual_inner_prod_sum_neon(x.as_ptr(), a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; all three slices have length >= `len`.
        unsafe { dual_inner_prod_sum_sse2(x.as_ptr(), a.as_ptr(), b.as_ptr(), len) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dual_inner_prod_sum_scalar(&x[..len], &a[..len], &b[..len])
    }
}

#[allow(dead_code)]
pub(crate) fn dual_inner_prod_sum_scalar(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    for ((&xi, &ai), &bi) in x.iter().zip(a.iter()).zip(b.iter()) {
        xy += xi * ai + xi * bi;
        yy += ai * ai + bi * bi;
    }
    (xy, yy)
}

/// 8-lag unrolled pitch cross-correlation `xcorr[i] = max(-1.0, sum_j x[j] * y[i + j])`.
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

/// Fused 2:1 `[0.25, 0.5, 0.25]` decimation for `pitch_downsample` (mono or stereo).
#[inline]
pub fn pitch_downsample_2x(x0: &[f32], x1: Option<&[f32]>, x_lp: &mut [f32], half: usize) {
    if half == 0 {
        return;
    }
    assert!(x0.len() >= 2 * half);
    assert!(x_lp.len() >= half);
    if let Some(c1) = x1 {
        assert!(c1.len() >= 2 * half);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: bounds checked above (`x0.len() >= 2 * half`, `x1.len() >= 2 * half`, `x_lp.len() >= half`).
        unsafe {
            pitch_downsample_2x_neon(
                x0.as_ptr(),
                x1.map_or(core::ptr::null(), |s| s.as_ptr()),
                x_lp.as_mut_ptr(),
                half,
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: bounds checked above.
        unsafe {
            pitch_downsample_2x_sse2(
                x0.as_ptr(),
                x1.map_or(core::ptr::null(), |s| s.as_ptr()),
                x_lp.as_mut_ptr(),
                half,
            );
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        pitch_downsample_2x_scalar(x0, x1, x_lp, half);
    }
}

#[allow(dead_code)]
pub(crate) fn pitch_downsample_2x_scalar(x0: &[f32], x1: Option<&[f32]>, x_lp: &mut [f32], half: usize) {
    x_lp[0] = 0.5 * (0.5 * x0[1] + x0[0]);
    for i in 1..half {
        x_lp[i] = 0.5 * (0.5 * (x0[2 * i - 1] + x0[2 * i + 1]) + x0[2 * i]);
    }
    if let Some(ch1) = x1 {
        x_lp[0] += 0.5 * (0.5 * ch1[1] + ch1[0]);
        for i in 1..half {
            x_lp[i] += 0.5 * (0.5 * (ch1[2 * i - 1] + ch1[2 * i + 1]) + ch1[2 * i]);
        }
    }
}

/// Backward-order in-place 5-tap FIR filter with zero initial memory:
/// `x[i] = x[i] + c0*x[i-1] + c1*x[i-2] + c2*x[i-3] + c3*x[i-4] + c4*x[i-5]`.
#[inline]
pub fn fir5_in_place(x: &mut [f32], c: [f32; 5]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `x` has length `n`.
        unsafe { fir5_in_place_neon(x.as_mut_ptr(), n, c) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; `x` has length `n`.
        unsafe { fir5_in_place_sse2(x.as_mut_ptr(), n, c) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fir5_in_place_scalar(x, c);
    }
}

#[allow(dead_code)]
pub(crate) fn fir5_in_place_scalar(x: &mut [f32], c: [f32; 5]) {
    let n = x.len();
    let mut i = n;
    while i > 5 {
        i -= 1;
        x[i] += c[0] * x[i - 1] + c[1] * x[i - 2] + c[2] * x[i - 3] + c[3] * x[i - 4] + c[4] * x[i - 5];
    }
    while i > 0 {
        i -= 1;
        let mut s = x[i];
        if i >= 1 {
            s += c[0] * x[i - 1];
        }
        if i >= 2 {
            s += c[1] * x[i - 2];
        }
        if i >= 3 {
            s += c[2] * x[i - 3];
        }
        if i >= 4 {
            s += c[3] * x[i - 4];
        }
        x[i] = s;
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

/// PVQ greedy pulse search over non-negative `x[..n]` (`n <= 176`), advancing `y[..n]`, `iy[..n]`, `xy`, `yy`.
#[inline]
pub fn pvq_search(x: &[f32], y: &mut [f32], iy: &mut [i32], n: usize, xy: &mut f32, yy: &mut f32, pulses_left: i32) {
    if pulses_left <= 0 || n == 0 {
        return;
    }
    assert!(n <= 176 && x.len() >= n && y.len() >= n && iy.len() >= n);
    if n < 8 && n != 4 {
        pvq_search_scalar(x, y, iy, n, xy, yy, pulses_left);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if n == 4 {
            // SAFETY: NEON mandatory on aarch64; bounds checked above (`x, y, iy >= 4`).
            unsafe { pvq_search_neon_n4(x.as_ptr(), y.as_mut_ptr(), iy.as_mut_ptr(), xy, yy, pulses_left) };
            return;
        }
        // SAFETY: NEON mandatory on aarch64; bounds checked above.
        unsafe { pvq_search_neon(x, y, iy, n, xy, yy, pulses_left) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n == 4 {
            // SAFETY: SSE2 mandatory on x86_64; bounds checked above (`x, y, iy >= 4`).
            unsafe { pvq_search_sse2_n4(x.as_ptr(), y.as_mut_ptr(), iy.as_mut_ptr(), xy, yy, pulses_left) };
            return;
        }
        // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
        unsafe { pvq_search_sse2(x, y, iy, n, xy, yy, pulses_left) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        pvq_search_scalar(x, y, iy, n, xy, yy, pulses_left);
    }
}

pub(crate) fn pvq_search_scalar(
    x: &[f32],
    y: &mut [f32],
    iy: &mut [i32],
    n: usize,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    let x = &x[..n];
    let y = &mut y[..n];
    let iy = &mut iy[..n];
    let mut cur_xy = *xy;
    let mut cur_yy = *yy;
    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        let mut best_num = -1e15f32;
        let mut best_den = 0.0f32;
        cur_yy += 1.0;
        for j in 0..n {
            let rxy = cur_xy + x[j];
            let ryy = cur_yy + y[j];
            let rxy2 = rxy * rxy;
            if best_den * rxy2 > ryy * best_num {
                best_den = ryy;
                best_num = rxy2;
                best_id = j;
            }
        }
        cur_xy += x[best_id];
        cur_yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }
    *xy = cur_xy;
    *yy = cur_yy;
}

/// Converts and scales integer pulse vector `iy[..n]` to `x[i] = g * (iy[i] as f32)`.
#[inline]
pub fn scale_i32_to_f32(iy: &[i32], x: &mut [f32], g: f32) {
    let n = iy.len().min(x.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; both slices have length >= `n`.
        unsafe { scale_i32_to_f32_neon(iy.as_ptr(), x.as_mut_ptr(), n, g) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; both slices have length >= `n`.
        unsafe { scale_i32_to_f32_sse2(iy.as_ptr(), x.as_mut_ptr(), n, g) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scale_i32_to_f32_scalar(&iy[..n], &mut x[..n], g);
    }
}

#[allow(dead_code)]
pub(crate) fn scale_i32_to_f32_scalar(iy: &[i32], x: &mut [f32], g: f32) {
    for (dst, &src) in x.iter_mut().zip(iy.iter()) {
        *dst = g * (src as f32);
    }
}

/// Vectorized bidirectional Givens rotation pass (`exp_rotation1`) for `stride >= 4`.
#[inline]
pub fn exp_rotation1_strided(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    if len <= stride {
        return;
    }
    assert!(stride >= 4 && x.len() >= len);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `stride >= 4` guarantees `[i..i+4]` and `[i+stride..i+stride+4]` never overlap.
        unsafe { exp_rotation1_strided_neon(x.as_mut_ptr(), len, stride, c, s) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `stride >= 4` guarantees non-overlapping 4-lane pairs.
        unsafe { exp_rotation1_strided_sse2(x.as_mut_ptr(), len, stride, c, s) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        exp_rotation1_strided_scalar(x, len, stride, c, s);
    }
}

#[allow(dead_code)]
pub(crate) fn exp_rotation1_strided_scalar(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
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

/// 4-sample parallel-prefix stereo deemphasis IIR + scale + interleave:
/// `tmp_c[j] = src_c[j] + m_c; m_c = alpha * tmp_c[j]; pcm[2*j + c] = tmp_c[j] * inv_scale`.
#[inline]
pub fn deemphasis_stereo(
    src0: &[f32],
    src1: &[f32],
    pcm: &mut [f32],
    m0: &mut f32,
    m1: &mut f32,
    alpha: f32,
    inv_scale: f32,
) {
    let n = src0.len().min(src1.len());
    assert!(pcm.len() >= 2 * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; bounds checked above.
        unsafe {
            deemphasis_stereo_neon(
                src0.as_ptr(),
                src1.as_ptr(),
                pcm.as_mut_ptr(),
                n,
                m0,
                m1,
                alpha,
                inv_scale,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
        unsafe {
            deemphasis_stereo_sse2(
                src0.as_ptr(),
                src1.as_ptr(),
                pcm.as_mut_ptr(),
                n,
                m0,
                m1,
                alpha,
                inv_scale,
            )
        };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        deemphasis_stereo_scalar(&src0[..n], &src1[..n], &mut pcm[..2 * n], m0, m1, alpha, inv_scale);
    }
}

#[allow(dead_code)]
pub(crate) fn deemphasis_stereo_scalar(
    src0: &[f32],
    src1: &[f32],
    pcm: &mut [f32],
    m0: &mut f32,
    m1: &mut f32,
    alpha: f32,
    inv_scale: f32,
) {
    let mut s0_mem = *m0;
    let mut s1_mem = *m1;
    for ((dst, &x0), &x1) in pcm.as_chunks_mut::<2>().0.iter_mut().zip(src0.iter()).zip(src1.iter()) {
        let t0 = x0 + s0_mem;
        let t1 = x1 + s1_mem;
        s0_mem = alpha * t0;
        s1_mem = alpha * t1;
        dst[0] = t0 * inv_scale;
        dst[1] = t1 * inv_scale;
    }
    *m0 = s0_mem;
    *m1 = s1_mem;
}

/// Stereo deinterleave + scale + NaN/Inf cleanse + optional clamp + 1-tap pre-emphasis FIR
/// into both `in0/in1` and `pre0/pre1`, returning `true` if all emitted samples are `== 0.0`
/// (masking sign bit so `-0.0` counts as silent for `INV-10`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn preemphasis_stereo(
    pcm: &[f32],
    in0: &mut [f32],
    in1: &mut [f32],
    pre0: &mut [f32],
    pre1: &mut [f32],
    mem0: &mut f32,
    mem1: &mut f32,
    scale: f32,
    alpha: f32,
    clip: bool,
) -> bool {
    let n = in0.len().min(in1.len()).min(pre0.len()).min(pre1.len());
    assert!(pcm.len() >= 2 * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; all slice bounds verified above.
        unsafe {
            preemphasis_stereo_neon(
                pcm.as_ptr(),
                in0.as_mut_ptr(),
                in1.as_mut_ptr(),
                pre0.as_mut_ptr(),
                pre1.as_mut_ptr(),
                n,
                mem0,
                mem1,
                scale,
                alpha,
                clip,
            )
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; all slice bounds verified above.
        unsafe {
            preemphasis_stereo_sse2(
                pcm.as_ptr(),
                in0.as_mut_ptr(),
                in1.as_mut_ptr(),
                pre0.as_mut_ptr(),
                pre1.as_mut_ptr(),
                n,
                mem0,
                mem1,
                scale,
                alpha,
                clip,
            )
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        preemphasis_stereo_scalar(
            &pcm[..2 * n],
            &mut in0[..n],
            &mut in1[..n],
            &mut pre0[..n],
            &mut pre1[..n],
            mem0,
            mem1,
            scale,
            alpha,
            clip,
        )
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn preemphasis_stereo_scalar(
    pcm: &[f32],
    in0: &mut [f32],
    in1: &mut [f32],
    pre0: &mut [f32],
    pre1: &mut [f32],
    mem0: &mut f32,
    mem1: &mut f32,
    scale: f32,
    alpha: f32,
    clip: bool,
) -> bool {
    let mut m0 = *mem0;
    let mut m1 = *mem1;
    let mut silence = true;
    for i in 0..in0.len() {
        let mut x0 = pcm[2 * i] * scale;
        let mut x1 = pcm[2 * i + 1] * scale;
        if !x0.is_finite() {
            x0 = 0.0;
        }
        if !x1.is_finite() {
            x1 = 0.0;
        }
        if clip {
            x0 = x0.clamp(-65536.0, 65536.0);
            x1 = x1.clamp(-65536.0, 65536.0);
        }
        let y0 = x0 + m0;
        let y1 = x1 + m1;
        m0 = -alpha * x0;
        m1 = -alpha * x1;
        in0[i] = y0;
        in1[i] = y1;
        pre0[i] = y0;
        pre1[i] = y1;
        if y0 != 0.0 || y1 != 0.0 {
            silence = false;
        }
    }
    *mem0 = m0;
    *mem1 = m1;
    silence
}

// ============================================================================
// Wave 2 public wrappers + scalar references (FFT, Hadamard, bit-exact SILK)
// ============================================================================

/// Zero-twiddle radix-5 FFT butterfly stage (`m == 1`, `mm == 5`).
#[inline]
pub fn fft_bfly5_m1<const INV: bool>(fout: &mut [Cpx], ya: Cpx, yb: Cpx, n: usize) {
    assert!(fout.len() >= 5 * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `Cpx` is `#[repr(C)]` `[f32; 2]` and `fout.len() >= 5 * n`.
        unsafe { fft_bfly5_m1_neon::<INV>(fout.as_mut_ptr() as *mut f32, ya, yb, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; `fout.len() >= 5 * n`.
        unsafe { fft_bfly5_m1_sse2::<INV>(fout.as_mut_ptr() as *mut f32, ya, yb, n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fft_bfly5_m1_scalar::<INV>(fout, ya, yb, n);
    }
}

#[allow(dead_code)]
pub(crate) fn fft_bfly5_m1_scalar<const INV: bool>(fout: &mut [Cpx], ya: Cpx, yb: Cpx, n: usize) {
    let ya_i = if INV { -ya.i } else { ya.i };
    let yb_i = if INV { -yb.i } else { yb.i };
    for c in fout.as_chunks_mut::<5>().0.iter_mut().take(n) {
        let (s0, s1, s2, s3, s4) = (c[0], c[1], c[2], c[3], c[4]);
        let s7 = Cpx::new(s1.r + s4.r, s1.i + s4.i);
        let s10 = Cpx::new(s1.r - s4.r, s1.i - s4.i);
        let s8 = Cpx::new(s2.r + s3.r, s2.i + s3.i);
        let s9 = Cpx::new(s2.r - s3.r, s2.i - s3.i);
        c[0] = Cpx::new(s0.r + s7.r + s8.r, s0.i + s7.i + s8.i);
        let s5 = Cpx::new(s0.r + s7.r * ya.r + s8.r * yb.r, s0.i + s7.i * ya.r + s8.i * yb.r);
        let s6 = Cpx::new(s10.i * ya_i + s9.i * yb_i, -s10.r * ya_i - s9.r * yb_i);
        c[1] = Cpx::new(s5.r - s6.r, s5.i - s6.i);
        c[4] = Cpx::new(s5.r + s6.r, s5.i + s6.i);
        let s11 = Cpx::new(s0.r + s7.r * yb.r + s8.r * ya.r, s0.i + s7.i * yb.r + s8.i * ya.r);
        let s12 = Cpx::new(-s10.i * yb_i + s9.i * ya_i, s10.r * yb_i - s9.r * ya_i);
        c[2] = Cpx::new(s11.r + s12.r, s11.i + s12.i);
        c[3] = Cpx::new(s11.r - s12.r, s11.i - s12.i);
    }
}

/// Specialized radix-3 FFT butterfly stage (`m == 5`, `mm == 15`).
#[inline]
pub fn fft_bfly3_m5<const INV: bool>(fout: &mut [Cpx], tw1: &[Cpx; 5], tw2: &[Cpx; 5], epi3_i: f32, n: usize) {
    assert!(fout.len() >= 15 * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `fout.len() >= 15 * n`.
        unsafe { fft_bfly3_m5_neon::<INV>(fout.as_mut_ptr() as *mut f32, tw1, tw2, epi3_i, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; `fout.len() >= 15 * n`.
        unsafe { fft_bfly3_m5_sse2::<INV>(fout.as_mut_ptr() as *mut f32, tw1, tw2, epi3_i, n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fft_bfly3_m5_scalar::<INV>(fout, tw1, tw2, epi3_i, n);
    }
}

#[allow(dead_code)]
pub(crate) fn fft_bfly3_m5_scalar<const INV: bool>(
    fout: &mut [Cpx],
    tw1: &[Cpx; 5],
    tw2: &[Cpx; 5],
    epi3_i: f32,
    n: usize,
) {
    let epi = if INV { -epi3_i } else { epi3_i };
    for chunk in fout.as_chunks_mut::<15>().0.iter_mut().take(n) {
        let (c0, rest) = chunk.split_at_mut(5);
        let (c1, c2) = rest.split_at_mut(5);
        for j in 0..5 {
            let s1 = if INV {
                Cpx::new(
                    c1[j].r * tw1[j].r + c1[j].i * tw1[j].i,
                    c1[j].i * tw1[j].r - c1[j].r * tw1[j].i,
                )
            } else {
                Cpx::new(
                    c1[j].r * tw1[j].r - c1[j].i * tw1[j].i,
                    c1[j].r * tw1[j].i + c1[j].i * tw1[j].r,
                )
            };
            let s2 = if INV {
                Cpx::new(
                    c2[j].r * tw2[j].r + c2[j].i * tw2[j].i,
                    c2[j].i * tw2[j].r - c2[j].r * tw2[j].i,
                )
            } else {
                Cpx::new(
                    c2[j].r * tw2[j].r - c2[j].i * tw2[j].i,
                    c2[j].r * tw2[j].i + c2[j].i * tw2[j].r,
                )
            };
            let s3 = Cpx::new(s1.r + s2.r, s1.i + s2.i);
            let s0 = Cpx::new(s1.r - s2.r, s1.i - s2.i);
            let f0 = c0[j];
            let fm_r = f0.r - 0.5 * s3.r;
            let fm_i = f0.i - 0.5 * s3.i;
            let s0r = s0.r * epi;
            let s0i = s0.i * epi;
            c0[j] = Cpx::new(f0.r + s3.r, f0.i + s3.i);
            c2[j] = Cpx::new(fm_r + s0i, fm_i - s0r);
            c1[j] = Cpx::new(fm_r - s0i, fm_i + s0r);
        }
    }
}

/// Radix-2 FFT butterfly stage with pre-packed contiguous twiddles `tw1[..m]`.
#[inline]
pub fn fft_bfly2<const INV: bool>(fout: &mut [Cpx], tw1: &[Cpx], m: usize, n: usize) {
    assert!(tw1.len() >= m && fout.len() >= 2 * m * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; slice lengths checked above.
        unsafe { fft_bfly2_neon::<INV>(fout.as_mut_ptr() as *mut f32, tw1.as_ptr() as *const f32, m, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; slice lengths checked above.
        unsafe { fft_bfly2_sse2::<INV>(fout.as_mut_ptr() as *mut f32, tw1.as_ptr() as *const f32, m, n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fft_bfly2_scalar::<INV>(fout, tw1, m, n);
    }
}

#[allow(dead_code)]
pub(crate) fn fft_bfly2_scalar<const INV: bool>(fout: &mut [Cpx], tw1: &[Cpx], m: usize, n: usize) {
    for chunk in fout.chunks_exact_mut(2 * m).take(n) {
        let (c0, c1) = chunk.split_at_mut(m);
        for j in 0..m {
            let a = c0[j];
            let b = c1[j];
            let w = tw1[j];
            let t = if INV {
                Cpx::new(b.r * w.r + b.i * w.i, b.i * w.r - b.r * w.i)
            } else {
                Cpx::new(b.r * w.r - b.i * w.i, b.r * w.i + b.i * w.r)
            };
            c1[j] = Cpx::new(a.r - t.r, a.i - t.i);
            c0[j] = Cpx::new(a.r + t.r, a.i + t.i);
        }
    }
}

/// Radix-4 FFT butterfly stage with pre-packed contiguous twiddles `tw1[..m]`, `tw2[..m]`, `tw3[..m]`.
#[inline]
pub fn fft_bfly4<const INV: bool>(fout: &mut [Cpx], tw1: &[Cpx], tw2: &[Cpx], tw3: &[Cpx], m: usize, n: usize) {
    assert!(tw1.len() >= m && tw2.len() >= m && tw3.len() >= m && fout.len() >= 4 * m * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; slice lengths checked above.
        unsafe {
            fft_bfly4_neon::<INV>(
                fout.as_mut_ptr() as *mut f32,
                tw1.as_ptr() as *const f32,
                tw2.as_ptr() as *const f32,
                tw3.as_ptr() as *const f32,
                m,
                n,
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; slice lengths checked above.
        unsafe {
            fft_bfly4_sse2::<INV>(
                fout.as_mut_ptr() as *mut f32,
                tw1.as_ptr() as *const f32,
                tw2.as_ptr() as *const f32,
                tw3.as_ptr() as *const f32,
                m,
                n,
            );
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fft_bfly4_scalar::<INV>(fout, tw1, tw2, tw3, m, n);
    }
}

#[allow(dead_code)]
pub(crate) fn fft_bfly4_scalar<const INV: bool>(
    fout: &mut [Cpx],
    tw1: &[Cpx],
    tw2: &[Cpx],
    tw3: &[Cpx],
    m: usize,
    n: usize,
) {
    for chunk in fout.chunks_exact_mut(4 * m).take(n) {
        let (c0, rest) = chunk.split_at_mut(m);
        let (c1, rest) = rest.split_at_mut(m);
        let (c2, c3) = rest.split_at_mut(m);
        for j in 0..m {
            let (s0, s1, s2) = if INV {
                (
                    Cpx::new(
                        c1[j].r * tw1[j].r + c1[j].i * tw1[j].i,
                        c1[j].i * tw1[j].r - c1[j].r * tw1[j].i,
                    ),
                    Cpx::new(
                        c2[j].r * tw2[j].r + c2[j].i * tw2[j].i,
                        c2[j].i * tw2[j].r - c2[j].r * tw2[j].i,
                    ),
                    Cpx::new(
                        c3[j].r * tw3[j].r + c3[j].i * tw3[j].i,
                        c3[j].i * tw3[j].r - c3[j].r * tw3[j].i,
                    ),
                )
            } else {
                (
                    Cpx::new(
                        c1[j].r * tw1[j].r - c1[j].i * tw1[j].i,
                        c1[j].r * tw1[j].i + c1[j].i * tw1[j].r,
                    ),
                    Cpx::new(
                        c2[j].r * tw2[j].r - c2[j].i * tw2[j].i,
                        c2[j].r * tw2[j].i + c2[j].i * tw2[j].r,
                    ),
                    Cpx::new(
                        c3[j].r * tw3[j].r - c3[j].i * tw3[j].i,
                        c3[j].r * tw3[j].i + c3[j].i * tw3[j].r,
                    ),
                )
            };
            let f0 = c0[j];
            let s5 = Cpx::new(f0.r - s1.r, f0.i - s1.i);
            let f0p = Cpx::new(f0.r + s1.r, f0.i + s1.i);
            let s3 = Cpx::new(s0.r + s2.r, s0.i + s2.i);
            let s4 = Cpx::new(s0.r - s2.r, s0.i - s2.i);
            c2[j] = Cpx::new(f0p.r - s3.r, f0p.i - s3.i);
            c0[j] = Cpx::new(f0p.r + s3.r, f0p.i + s3.i);
            if INV {
                c1[j] = Cpx::new(s5.r - s4.i, s5.i + s4.r);
                c3[j] = Cpx::new(s5.r + s4.i, s5.i - s4.r);
            } else {
                c1[j] = Cpx::new(s5.r + s4.i, s5.i - s4.r);
                c3[j] = Cpx::new(s5.r - s4.i, s5.i + s4.r);
            }
        }
    }
}

/// Element-wise in-place complex multiplication `f[k] *= rot[k]` (`c_mul`, used in inverse MDCT post-rotation).
#[inline]
pub fn cpx_mul_in_place(f: &mut [Cpx], rot: &[Cpx]) {
    let n = f.len().min(rot.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; both slices have length >= `n`.
        unsafe { cpx_mul_in_place_neon(f.as_mut_ptr() as *mut f32, rot.as_ptr() as *const f32, n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; both slices have length >= `n`.
        unsafe { cpx_mul_in_place_sse2(f.as_mut_ptr() as *mut f32, rot.as_ptr() as *const f32, n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        cpx_mul_in_place_scalar(&mut f[..n], &rot[..n]);
    }
}

#[allow(dead_code)]
pub(crate) fn cpx_mul_in_place_scalar(f: &mut [Cpx], rot: &[Cpx]) {
    for (c, tw) in f.iter_mut().zip(rot.iter()) {
        let re = c.r;
        let im = c.i;
        *c = Cpx::new(re * tw.r - im * tw.i, im * tw.r + re * tw.i);
    }
}

/// Vectorized Hadamard deinterleave for `stride == 2` or `stride == 4` (with inline copy-back, zero `memcpy` PLT).
#[inline]
pub fn hadamard_deinterleave_2_4(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, tmp: &mut [f32]) {
    let n = n0 * stride;
    assert!((stride == 2 || stride == 4) && x.len() >= n && tmp.len() >= n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; bounds checked above.
        unsafe { hadamard_deinterleave_neon(x.as_mut_ptr(), tmp.as_mut_ptr(), n0, stride, hadamard) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
        unsafe { hadamard_deinterleave_sse2(x.as_mut_ptr(), tmp.as_mut_ptr(), n0, stride, hadamard) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        hadamard_deinterleave_2_4_scalar(x, n0, stride, hadamard, tmp);
    }
}

#[allow(dead_code)]
pub(crate) fn hadamard_deinterleave_2_4_scalar(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    hadamard: bool,
    tmp: &mut [f32],
) {
    let n = n0 * stride;
    let map: &[usize] = match (stride, hadamard) {
        (2, true) => &[1, 0],
        (2, false) => &[0, 1],
        (4, true) => &[3, 0, 2, 1],
        _ => &[0, 1, 2, 3],
    };
    for (i, &ord) in map.iter().enumerate() {
        for j in 0..n0 {
            tmp[ord * n0 + j] = x[j * stride + i];
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

/// Vectorized Hadamard interleave for `stride == 2` or `stride == 4` (with inline copy to scratch, zero `memcpy` PLT).
#[inline]
pub fn hadamard_interleave_2_4(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, tmp: &mut [f32]) {
    let n = n0 * stride;
    assert!((stride == 2 || stride == 4) && x.len() >= n && tmp.len() >= n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; bounds checked above.
        unsafe { hadamard_interleave_neon(x.as_mut_ptr(), tmp.as_mut_ptr(), n0, stride, hadamard) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
        unsafe { hadamard_interleave_sse2(x.as_mut_ptr(), tmp.as_mut_ptr(), n0, stride, hadamard) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        hadamard_interleave_2_4_scalar(x, n0, stride, hadamard, tmp);
    }
}

#[allow(dead_code)]
pub(crate) fn hadamard_interleave_2_4_scalar(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, tmp: &mut [f32]) {
    let n = n0 * stride;
    tmp[..n].copy_from_slice(&x[..n]);
    let map: &[usize] = match (stride, hadamard) {
        (2, true) => &[1, 0],
        (2, false) => &[0, 1],
        (4, true) => &[3, 0, 2, 1],
        _ => &[0, 1, 2, 3],
    };
    for (i, &ord) in map.iter().enumerate() {
        for j in 0..n0 {
            x[j * stride + i] = tmp[ord * n0 + j];
        }
    }
}

/// Bit-exact 8-tap polyphase FIR_12 interpolation for SILK resampling (`iir_fir_interpol`).
#[inline]
pub fn silk_resampler_fir12(out: &mut [i16], buf: &[i16], max_index_q16: i32, index_increment_q16: i32) -> usize {
    if max_index_q16 <= 0 {
        return 0;
    }
    debug_assert!(index_increment_q16 > 0);
    let max_off = ((max_index_q16 - 1) >> 16) as usize;
    assert!(buf.len() >= max_off + 8);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `buf` holds at least `max_off + 8` elements and `out.len()` is checked in loop.
        unsafe { silk_resampler_fir12_neon(out, buf, max_index_q16, index_increment_q16) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; bounds verified above and inside loop.
        unsafe { silk_resampler_fir12_sse2(out, buf, max_index_q16, index_increment_q16) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        silk_resampler_fir12_scalar(out, buf, max_index_q16, index_increment_q16)
    }
}

#[allow(dead_code)]
pub(crate) fn silk_resampler_fir12_scalar(
    out: &mut [i16],
    buf: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> usize {
    let mut count = 0usize;
    let mut index_q16 = 0i32;
    while index_q16 < max_index_q16 {
        let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
        let b = &buf[(index_q16 >> 16) as usize..];
        let f = &FIR12_FULL[table_index];
        let mut res_q15 = smulbb(b[0] as i32, f[0] as i32);
        res_q15 = smlabb(res_q15, b[1] as i32, f[1] as i32);
        res_q15 = smlabb(res_q15, b[2] as i32, f[2] as i32);
        res_q15 = smlabb(res_q15, b[3] as i32, f[3] as i32);
        res_q15 = smlabb(res_q15, b[4] as i32, f[4] as i32);
        res_q15 = smlabb(res_q15, b[5] as i32, f[5] as i32);
        res_q15 = smlabb(res_q15, b[6] as i32, f[6] as i32);
        res_q15 = smlabb(res_q15, b[7] as i32, f[7] as i32);
        out[count] = sat16(rshift_round(res_q15, 15));
        count += 1;
        index_q16 += index_increment_q16;
    }
    count
}

/// Bit-exact order-16 SILK LPC synthesis (`decode_core`):
/// writes `s_lpc_q14[16 .. 16 + res_slice.len()]` using history `s_lpc_q14[0..16]`.
#[inline]
pub fn silk_lpc_synth_order16(s_lpc_q14: &mut [i32], res_slice: &[i32], a_q12: &[i16; 16]) {
    assert!(s_lpc_q14.len() >= 16 + res_slice.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `s_lpc_q14.len() >= 16 + res_slice.len()`.
        unsafe { silk_lpc_synth_order16_neon(s_lpc_q14.as_mut_ptr(), res_slice, a_q12) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        silk_lpc_synth_order16_scalar(s_lpc_q14, res_slice, a_q12);
    }
}

#[allow(dead_code)]
pub(crate) fn silk_lpc_synth_order16_scalar(s_lpc_q14: &mut [i32], res_slice: &[i32], a_q12: &[i16; 16]) {
    let a0 = a_q12[0] as i32;
    let a1 = a_q12[1] as i32;
    let a2 = a_q12[2] as i32;
    let a3 = a_q12[3] as i32;
    let a4 = a_q12[4] as i32;
    let a5 = a_q12[5] as i32;
    let a6 = a_q12[6] as i32;
    let a7 = a_q12[7] as i32;
    let a8 = a_q12[8] as i32;
    let a9 = a_q12[9] as i32;
    let a10 = a_q12[10] as i32;
    let a11 = a_q12[11] as i32;
    let a12 = a_q12[12] as i32;
    let a13 = a_q12[13] as i32;
    let a14 = a_q12[14] as i32;
    let a15 = a_q12[15] as i32;
    let mut prev = s_lpc_q14[15];
    for (i, &r) in res_slice.iter().enumerate() {
        let p = 16 + i;
        let s = &s_lpc_q14[i..p];
        let sum0 = smulwb(s[14], a1)
            .wrapping_add(smulwb(s[13], a2))
            .wrapping_add(smulwb(s[12], a3).wrapping_add(smulwb(s[11], a4)));
        let sum1 = smulwb(s[10], a5)
            .wrapping_add(smulwb(s[9], a6))
            .wrapping_add(smulwb(s[8], a7).wrapping_add(smulwb(s[7], a8)));
        let sum2 = smulwb(s[6], a9)
            .wrapping_add(smulwb(s[5], a10))
            .wrapping_add(smulwb(s[4], a11).wrapping_add(smulwb(s[3], a12)));
        let sum3 = smulwb(s[2], a13)
            .wrapping_add(smulwb(s[1], a14))
            .wrapping_add(smulwb(s[0], a15).wrapping_add(8));
        let tail = sum0.wrapping_add(sum1).wrapping_add(sum2.wrapping_add(sum3));
        let lpc_pred_q10 = tail.wrapping_add(smulwb(prev, a0));
        prev = r.wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
        s_lpc_q14[p] = prev;
    }
}

/// Bit-exact order-10 SILK LPC synthesis (`decode_core`):
/// writes `s_lpc_q14[16 .. 16 + res_slice.len()]` using history `s_lpc_q14[6..16]`.
#[inline]
pub fn silk_lpc_synth_order10(s_lpc_q14: &mut [i32], res_slice: &[i32], a_q12: &[i16; 16]) {
    assert!(s_lpc_q14.len() >= 16 + res_slice.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; `s_lpc_q14.len() >= 16 + res_slice.len()`.
        unsafe { silk_lpc_synth_order10_neon(s_lpc_q14.as_mut_ptr(), res_slice, a_q12) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        silk_lpc_synth_order10_scalar(s_lpc_q14, res_slice, a_q12);
    }
}

#[allow(dead_code)]
pub(crate) fn silk_lpc_synth_order10_scalar(s_lpc_q14: &mut [i32], res_slice: &[i32], a_q12: &[i16; 16]) {
    let a0 = a_q12[0] as i32;
    let a1 = a_q12[1] as i32;
    let a2 = a_q12[2] as i32;
    let a3 = a_q12[3] as i32;
    let a4 = a_q12[4] as i32;
    let a5 = a_q12[5] as i32;
    let a6 = a_q12[6] as i32;
    let a7 = a_q12[7] as i32;
    let a8 = a_q12[8] as i32;
    let a9 = a_q12[9] as i32;
    let mut prev = s_lpc_q14[15];
    for (i, &r) in res_slice.iter().enumerate() {
        let p = 16 + i;
        let s = &s_lpc_q14[i + 6..p];
        let sum0 = smulwb(s[8], a1)
            .wrapping_add(smulwb(s[7], a2))
            .wrapping_add(smulwb(s[6], a3).wrapping_add(smulwb(s[5], a4)));
        let sum1 = smulwb(s[4], a5)
            .wrapping_add(smulwb(s[3], a6))
            .wrapping_add(smulwb(s[2], a7).wrapping_add(smulwb(s[1], a8)));
        let tail = sum0.wrapping_add(sum1).wrapping_add(smulwb(s[0], a9).wrapping_add(5));
        let lpc_pred_q10 = tail.wrapping_add(smulwb(prev, a0));
        prev = r.wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
        s_lpc_q14[p] = prev;
    }
}

/// Bit-exact SILK output gain + round + sat16: `dst[i] = sat16(rshift_round(smulww(src[i], gain_q10), 8))`.
#[inline]
pub fn silk_pxq_gain_sat16(dst: &mut [i16], src: &[i32], gain_q10: i32) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; both slices have length >= `n`.
        unsafe { silk_pxq_gain_sat16_neon(dst.as_mut_ptr(), src.as_ptr(), n, gain_q10) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; both slices have length >= `n`.
        unsafe { silk_pxq_gain_sat16_sse2(dst.as_mut_ptr(), src.as_ptr(), n, gain_q10) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        silk_pxq_gain_sat16_scalar(&mut dst[..n], &src[..n], gain_q10);
    }
}

#[allow(dead_code)]
pub(crate) fn silk_pxq_gain_sat16_scalar(dst: &mut [i16], src: &[i32], gain_q10: i32) {
    for (d, &sv) in dst.iter_mut().zip(src.iter()) {
        *d = sat16(rshift_round(smulww(sv, gain_q10), 8));
    }
}

/// Bit-exact SILK steady-state stereo M/S prediction body (`interp_len..frame_length`).
#[inline]
pub fn silk_stereo_ms_to_lr_body(
    x1: &[i16],
    x2: &mut [i16],
    interp_len: usize,
    frame_length: usize,
    pred0_q13: i32,
    pred1_q13: i32,
) {
    if interp_len >= frame_length {
        return;
    }
    assert!(x1.len() >= frame_length + 2 && x2.len() > frame_length);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; bounds verified above.
        unsafe {
            silk_stereo_ms_to_lr_body_neon(
                x1.as_ptr(),
                x2.as_mut_ptr(),
                interp_len,
                frame_length,
                pred0_q13,
                pred1_q13,
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        silk_stereo_ms_to_lr_body_scalar(x1, x2, interp_len, frame_length, pred0_q13, pred1_q13);
    }
}

#[allow(dead_code)]
pub(crate) fn silk_stereo_ms_to_lr_body_scalar(
    x1: &[i16],
    x2: &mut [i16],
    interp_len: usize,
    frame_length: usize,
    pred0_q13: i32,
    pred1_q13: i32,
) {
    for n in interp_len..frame_length {
        let mid_sum = (x1[n] as i32) + (x1[n + 2] as i32) + ((x1[n + 1] as i32) << 1);
        let sum = ((mid_sum as u32) << 9) as i32;
        let sum = smlawb((x2[n + 1] as i32) << 8, sum, pred0_q13);
        let sum = smlawb(sum, (x1[n + 1] as i32) << 11, pred1_q13);
        x2[n + 1] = sat16(rshift_round(sum, 8));
    }
}

/// Bit-exact saturating stereo butterfly: `(x1[i], x2[i]) = (sat16(x1[i] + x2[i]), sat16(x1[i] - x2[i]))`.
#[inline]
pub fn silk_stereo_ms_to_lr_sat16(x1: &mut [i16], x2: &mut [i16]) {
    let n = x1.len().min(x2.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; slices have length >= `n`.
        unsafe { silk_stereo_ms_to_lr_sat16_neon(x1.as_mut_ptr(), x2.as_mut_ptr(), n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; slices have length >= `n`.
        unsafe { silk_stereo_ms_to_lr_sat16_sse2(x1.as_mut_ptr(), x2.as_mut_ptr(), n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        silk_stereo_ms_to_lr_sat16_scalar(&mut x1[..n], &mut x2[..n]);
    }
}

#[allow(dead_code)]
pub(crate) fn silk_stereo_ms_to_lr_sat16_scalar(x1: &mut [i16], x2: &mut [i16]) {
    for (a, b) in x1.iter_mut().zip(x2.iter_mut()) {
        let sum = (*a as i32) + (*b as i32);
        let diff = (*a as i32) - (*b as i32);
        *a = sat16(sum);
        *b = sat16(diff);
    }
}

/// Bit-exact SILK MA LPC analysis filter (`silk_LPC_analysis_filter`).
#[inline]
pub fn silk_lpc_analysis(out: &mut [i16], input: &[i16], b_q12: &[i16], len: usize, d: usize) {
    assert!(d >= 6 && (d & 1) == 0 && d <= len && out.len() >= len && input.len() >= len && b_q12.len() >= d);
    if d == 16 || d == 10 {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON mandatory on aarch64; bounds checked above.
            unsafe { silk_lpc_analysis_neon(out.as_mut_ptr(), input.as_ptr(), b_q12.as_ptr(), len, d) };
            out[..d].fill(0);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
            unsafe { silk_lpc_analysis_sse2(out.as_mut_ptr(), input.as_ptr(), b_q12.as_ptr(), len, d) };
            out[..d].fill(0);
            return;
        }
    }
    silk_lpc_analysis_scalar(out, input, b_q12, len, d);
}

#[allow(dead_code)]
pub(crate) fn silk_lpc_analysis_scalar(out: &mut [i16], input: &[i16], b_q12: &[i16], len: usize, d: usize) {
    for ix in d..len {
        let mut out32_q12 = smulbb(input[ix - 1] as i32, b_q12[0] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 2] as i32, b_q12[1] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 3] as i32, b_q12[2] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 4] as i32, b_q12[3] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 5] as i32, b_q12[4] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 6] as i32, b_q12[5] as i32);
        let mut j = 6usize;
        while j < d {
            out32_q12 = smlabb(out32_q12, input[ix - 1 - j] as i32, b_q12[j] as i32);
            out32_q12 = smlabb(out32_q12, input[ix - 2 - j] as i32, b_q12[j + 1] as i32);
            j += 2;
        }
        out32_q12 = ((((input[ix] as i32) as u32) << 12) as i32).wrapping_sub(out32_q12);
        out[ix] = sat16(rshift_round(out32_q12, 12));
    }
    out[..d].fill(0);
}

/// Interleaves planar `left[..n]` and `right[..n]` `i16` buffers into stereo `out[..2*n]`.
#[inline]
pub fn interleave_stereo_i16(left: &[i16], right: &[i16], out: &mut [i16]) {
    let n = left.len().min(right.len());
    assert!(out.len() >= 2 * n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; bounds checked above.
        unsafe { interleave_stereo_i16_neon(left.as_ptr(), right.as_ptr(), out.as_mut_ptr(), n) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; bounds checked above.
        unsafe { interleave_stereo_i16_sse2(left.as_ptr(), right.as_ptr(), out.as_mut_ptr(), n) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        interleave_stereo_i16_scalar(&left[..n], &right[..n], &mut out[..2 * n]);
    }
}

#[allow(dead_code)]
pub(crate) fn interleave_stereo_i16_scalar(left: &[i16], right: &[i16], out: &mut [i16]) {
    for ((dst, &l), &r) in out.as_chunks_mut::<2>().0.iter_mut().zip(left.iter()).zip(right.iter()) {
        dst[0] = l;
        dst[1] = r;
    }
}

// ============================================================================
// aarch64 NEON implementations
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn inner_prod_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::aarch64::*;

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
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
        // SAFETY: `i + 4 <= len`.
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
unsafe fn dual_inner_prod_sum_neon(x: *const f32, a: *const f32, b: *const f32, len: usize) -> (f32, f32) {
    use core::arch::aarch64::*;

    let mut xy0 = vdupq_n_f32(0.0);
    let mut xy1 = vdupq_n_f32(0.0);
    let mut yy0 = vdupq_n_f32(0.0);
    let mut yy1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        unsafe {
            let vx0 = vld1q_f32(x.add(i));
            let va0 = vld1q_f32(a.add(i));
            let vb0 = vld1q_f32(b.add(i));
            let vx1 = vld1q_f32(x.add(i + 4));
            let va1 = vld1q_f32(a.add(i + 4));
            let vb1 = vld1q_f32(b.add(i + 4));
            xy0 = vfmaq_f32(xy0, vx0, vaddq_f32(va0, vb0));
            yy0 = vfmaq_f32(yy0, va0, va0);
            yy0 = vfmaq_f32(yy0, vb0, vb0);
            xy1 = vfmaq_f32(xy1, vx1, vaddq_f32(va1, vb1));
            yy1 = vfmaq_f32(yy1, va1, va1);
            yy1 = vfmaq_f32(yy1, vb1, vb1);
        }
        i += 8;
    }
    xy0 = vaddq_f32(xy0, xy1);
    yy0 = vaddq_f32(yy0, yy1);
    if i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        unsafe {
            let vx = vld1q_f32(x.add(i));
            let va = vld1q_f32(a.add(i));
            let vb = vld1q_f32(b.add(i));
            xy0 = vfmaq_f32(xy0, vx, vaddq_f32(va, vb));
            yy0 = vfmaq_f32(yy0, va, va);
            yy0 = vfmaq_f32(yy0, vb, vb);
        }
        i += 4;
    }
    let mut s_xy = vaddvq_f32(xy0);
    let mut s_yy = vaddvq_f32(yy0);
    while i < len {
        // SAFETY: `i < len`.
        unsafe {
            let xi = *x.add(i);
            let ai = *a.add(i);
            let bi = *b.add(i);
            s_xy += xi * (ai + bi);
            s_yy += ai * ai + bi * bi;
        }
        i += 1;
    }
    (s_xy, s_yy)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pitch_xcorr_neon(x: *const f32, y: *const f32, len: usize, max_pitch: usize, xcorr: *mut f32) {
    use core::arch::aarch64::*;

    let floor_v = vdupq_n_f32(-1.0);
    let mut i = 0usize;
    // Process 8 lags per outer iteration with 4 independent accumulators + `vextq_f32` sliding loads.
    while i + 8 <= max_pitch {
        let mut s0a = vdupq_n_f32(0.0);
        let mut s0b = vdupq_n_f32(0.0);
        let mut s1a = vdupq_n_f32(0.0);
        let mut s1b = vdupq_n_f32(0.0);
        let mut j = 0usize;
        // For `j + 4 <= len`: highest accessed index in `y` is `i + j + 10` (since `vext` of y4 & y8 needs
        // `y[i + j + 8..i + j + 11]`, wait: `i + 7 + (j + 3) = i + j + 10`, and `y.len() >= max_pitch + len - 1 >= i + 8 + len - 1 = i + len + 7`).
        // Notice `j + 4 <= len => i + j + 11 <= i + len + 7`! So loading `y[i + j + 8..i + j + 12]`
        // requires `j + 5 <= len` (or for the final `j = len - 4` step, `i + len + 7` is the last valid element,
        // meaning `y[i + j + 7..i + j + 11]` is valid while `y[i + j + 11]` would be 1 past end!).
        // Guard `j + 5 <= len` for the 12-element sliding load so every byte is strictly in bounds!
        while j + 5 <= len {
            // SAFETY: `i + 8 <= max_pitch` and `j + 5 <= len` => `i + j + 12 <= max_pitch + len - 1 <= y.len()`.
            unsafe {
                let xv = vld1q_f32(x.add(j));
                let y0 = vld1q_f32(y.add(i + j));
                let y4 = vld1q_f32(y.add(i + j + 4));
                let y8 = vld1q_f32(y.add(i + j + 8));

                let y1 = vextq_f32::<1>(y0, y4);
                let y2 = vextq_f32::<2>(y0, y4);
                let y3 = vextq_f32::<3>(y0, y4);
                let y5 = vextq_f32::<1>(y4, y8);
                let y6 = vextq_f32::<2>(y4, y8);
                let y7 = vextq_f32::<3>(y4, y8);

                s0a = vfmaq_laneq_f32::<0>(s0a, y0, xv);
                s1a = vfmaq_laneq_f32::<0>(s1a, y4, xv);
                s0b = vfmaq_laneq_f32::<1>(s0b, y1, xv);
                s1b = vfmaq_laneq_f32::<1>(s1b, y5, xv);
                s0a = vfmaq_laneq_f32::<2>(s0a, y2, xv);
                s1a = vfmaq_laneq_f32::<2>(s1a, y6, xv);
                s0b = vfmaq_laneq_f32::<3>(s0b, y3, xv);
                s1b = vfmaq_laneq_f32::<3>(s1b, y7, xv);
            }
            j += 4;
        }
        let mut s0 = vaddq_f32(s0a, s0b);
        let mut s1 = vaddq_f32(s1a, s1b);
        while j < len {
            // SAFETY: `i + 8 <= max_pitch` and `j < len` => `i + j + 8 <= max_pitch + len - 1 <= y.len()`.
            unsafe {
                let xj = vdupq_n_f32(*x.add(j));
                let y0 = vld1q_f32(y.add(i + j));
                let y4 = vld1q_f32(y.add(i + j + 4));
                s0 = vfmaq_f32(s0, y0, xj);
                s1 = vfmaq_f32(s1, y4, xj);
            }
            j += 1;
        }
        s0 = vmaxq_f32(s0, floor_v);
        s1 = vmaxq_f32(s1, floor_v);
        // SAFETY: `i + 8 <= max_pitch <= xcorr.len()`.
        unsafe {
            vst1q_f32(xcorr.add(i), s0);
            vst1q_f32(xcorr.add(i + 4), s1);
        }
        i += 8;
    }
    while i + 4 <= max_pitch {
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 4 <= len {
            // SAFETY: `i + 4 <= max_pitch` and `j + 4 <= len` => `i + j + 7 <= max_pitch + len - 1 <= y.len()`.
            unsafe {
                let xv = vld1q_f32(x.add(j));
                let y0 = vld1q_f32(y.add(i + j));
                let y1 = vld1q_f32(y.add(i + j + 1));
                let y2 = vld1q_f32(y.add(i + j + 2));
                let y3 = vld1q_f32(y.add(i + j + 3));
                s0 = vfmaq_laneq_f32::<0>(s0, y0, xv);
                s1 = vfmaq_laneq_f32::<1>(s1, y1, xv);
                s0 = vfmaq_laneq_f32::<2>(s0, y2, xv);
                s1 = vfmaq_laneq_f32::<3>(s1, y3, xv);
            }
            j += 4;
        }
        s0 = vaddq_f32(s0, s1);
        while j < len {
            // SAFETY: `i + 4 <= max_pitch` and `j < len`.
            unsafe {
                let xj = vdupq_n_f32(*x.add(j));
                let yv = vld1q_f32(y.add(i + j));
                s0 = vfmaq_f32(s0, yv, xj);
            }
            j += 1;
        }
        s0 = vmaxq_f32(s0, floor_v);
        // SAFETY: `i + 4 <= max_pitch <= xcorr.len()`.
        unsafe {
            vst1q_f32(xcorr.add(i), s0);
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
unsafe fn pitch_downsample_2x_neon(x0: *const f32, x1: *const f32, x_lp: *mut f32, half: usize) {
    use core::arch::aarch64::*;

    let v_half = vdupq_n_f32(0.5);
    // SAFETY: `half >= 1` and `x0.len() >= 2 * half`.
    unsafe {
        let mut s0 = 0.5 * (0.5 * *x0.add(1) + *x0);
        if !x1.is_null() {
            s0 += 0.5 * (0.5 * *x1.add(1) + *x1);
        }
        *x_lp = s0;
    }

    let mut i = 1usize;
    if x1.is_null() {
        while i + 4 < half {
            // SAFETY: `2*(i+4) + 1 <= 2*half - 1` because `i + 4 < half`.
            unsafe {
                let prev = vld2q_f32(x0.add(2 * i - 1)); // .0 = odd(2i-1, 2i+1, 2i+3, 2i+5), .1 = even(2i, 2i+2, 2i+4, 2i+6)
                let next_odd = vld2q_f32(x0.add(2 * i + 1)).0; // odd(2i+1, 2i+3, 2i+5, 2i+7)
                let lp = vmulq_f32(v_half, vfmaq_f32(prev.1, v_half, vaddq_f32(prev.0, next_odd)));
                vst1q_f32(x_lp.add(i), lp);
            }
            i += 4;
        }
        while i < half {
            // SAFETY: `i < half` => `2*i + 1 < 2*half`.
            unsafe {
                *x_lp.add(i) = 0.5 * (0.5 * (*x0.add(2 * i - 1) + *x0.add(2 * i + 1)) + *x0.add(2 * i));
            }
            i += 1;
        }
    } else {
        while i + 4 < half {
            // SAFETY: `i + 4 < half` => `2*(i+4) + 1 < 2*half`.
            unsafe {
                let p0 = vld2q_f32(x0.add(2 * i - 1));
                let n0 = vld2q_f32(x0.add(2 * i + 1)).0;
                let lp0 = vmulq_f32(v_half, vfmaq_f32(p0.1, v_half, vaddq_f32(p0.0, n0)));
                let p1 = vld2q_f32(x1.add(2 * i - 1));
                let n1 = vld2q_f32(x1.add(2 * i + 1)).0;
                let lp1 = vmulq_f32(v_half, vfmaq_f32(p1.1, v_half, vaddq_f32(p1.0, n1)));
                vst1q_f32(x_lp.add(i), vaddq_f32(lp0, lp1));
            }
            i += 4;
        }
        while i < half {
            // SAFETY: `i < half`.
            unsafe {
                let a = 0.5 * (0.5 * (*x0.add(2 * i - 1) + *x0.add(2 * i + 1)) + *x0.add(2 * i));
                let b = 0.5 * (0.5 * (*x1.add(2 * i - 1) + *x1.add(2 * i + 1)) + *x1.add(2 * i));
                *x_lp.add(i) = a + b;
            }
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fir5_in_place_neon(x: *mut f32, n: usize, c: [f32; 5]) {
    use core::arch::aarch64::*;

    let vc0 = vdupq_n_f32(c[0]);
    let vc1 = vdupq_n_f32(c[1]);
    let vc2 = vdupq_n_f32(c[2]);
    let vc3 = vdupq_n_f32(c[3]);
    let vc4 = vdupq_n_f32(c[4]);
    let mut i = n;
    while i >= 9 {
        let base = i - 4; // writes `[base..base+4]`, reads `[base-5..base+4]` (base >= 5)
        // SAFETY: `base >= 5` and `base + 4 <= n`.
        unsafe {
            let mut acc = vld1q_f32(x.add(base));
            acc = vfmaq_f32(acc, vc0, vld1q_f32(x.add(base - 1)));
            acc = vfmaq_f32(acc, vc1, vld1q_f32(x.add(base - 2)));
            acc = vfmaq_f32(acc, vc2, vld1q_f32(x.add(base - 3)));
            acc = vfmaq_f32(acc, vc3, vld1q_f32(x.add(base - 4)));
            acc = vfmaq_f32(acc, vc4, vld1q_f32(x.add(base - 5)));
            vst1q_f32(x.add(base), acc);
        }
        i = base;
    }
    while i > 0 {
        i -= 1;
        // SAFETY: `i < n`.
        unsafe {
            let mut s = *x.add(i);
            if i >= 1 {
                s += c[0] * *x.add(i - 1);
            }
            if i >= 2 {
                s += c[1] * *x.add(i - 2);
            }
            if i >= 3 {
                s += c[2] * *x.add(i - 3);
            }
            if i >= 4 {
                s += c[3] * *x.add(i - 4);
            }
            if i >= 5 {
                s += c[4] * *x.add(i - 5);
            }
            *x.add(i) = s;
        }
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pvq_search_neon_n4(
    xp: *const f32,
    yp: *mut f32,
    iyp: *mut i32,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    use core::arch::aarch64::*;

    const TWO_LANES: [[f32; 4]; 4] = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
    ];
    // SAFETY: caller verified `xp`, `yp`, `iyp` have length >= 4.
    let (vx, mut vy, x_arr, mut y_arr, idx0123) = unsafe {
        let vx = vld1q_f32(xp);
        let vy = vld1q_f32(yp);
        let mut x_arr = [0.0f32; 4];
        let mut y_arr = [0.0f32; 4];
        vst1q_f32(x_arr.as_mut_ptr(), vx);
        vst1q_f32(y_arr.as_mut_ptr(), vy);
        let idx0123 = vld1q_u32([0u32, 1, 2, 3].as_ptr());
        (vx, vy, x_arr, y_arr, idx0123)
    };
    let max_u32 = vdupq_n_u32(u32::MAX);
    let mut cur_xy = *xy;
    let mut cur_yy = *yy;
    for _ in 0..pulses_left {
        cur_yy += 1.0;
        let rxy = vaddq_f32(vdupq_n_f32(cur_xy), vx);
        let ryy = vaddq_f32(vdupq_n_f32(cur_yy), vy);
        let inv = vrecpeq_f32(ryy);
        let inv = vmulq_f32(inv, vrecpsq_f32(ryy, inv));
        let s = vmulq_f32(vmulq_f32(rxy, rxy), inv);
        let max_s = vmaxvq_f32(s);
        let eq = vceqq_f32(s, vdupq_n_f32(max_s));
        let best_id = vminvq_u32(vbslq_u32(eq, idx0123, max_u32)) as usize;
        cur_xy += x_arr[best_id];
        cur_yy += y_arr[best_id];
        y_arr[best_id] += 2.0;
        // SAFETY: `best_id < 4` and `TWO_LANES[best_id]` has 4 elements.
        unsafe {
            vy = vaddq_f32(vy, vld1q_f32(TWO_LANES[best_id].as_ptr()));
            *iyp.add(best_id) += 1;
        }
    }
    // SAFETY: `yp` has length >= 4.
    unsafe { vst1q_f32(yp, vy) };
    *xy = cur_xy;
    *yy = cur_yy;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pvq_search_neon_aligned8(
    xp: *const f32,
    yp: *mut f32,
    iy: &mut [i32],
    n_pad: usize,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    use core::arch::aarch64::*;

    let mut cur_xy = *xy;
    let mut cur_yy = *yy;
    let idx_init0 = unsafe { vld1q_u32([0u32, 1, 2, 3].as_ptr()) };
    let idx_init1 = unsafe { vld1q_u32([4u32, 5, 6, 7].as_ptr()) };
    let idx_step = vdupq_n_u32(8);

    for _ in 0..pulses_left {
        cur_yy += 1.0;
        let vxy = vdupq_n_f32(cur_xy);
        let vyy = vdupq_n_f32(cur_yy);
        let mut best_s0 = vdupq_n_f32(-1.0e15);
        let mut best_s1 = vdupq_n_f32(-1.0e15);
        let mut best_i0 = vdupq_n_u32(0);
        let mut best_i1 = vdupq_n_u32(0);
        let mut cur_i0 = idx_init0;
        let mut cur_i1 = idx_init1;
        let mut j = 0usize;
        while j < n_pad {
            // SAFETY: caller guarantees `xp` and `yp` have at least `n_pad` valid elements (`n_pad % 8 == 0`).
            unsafe {
                let vx0 = vld1q_f32(xp.add(j));
                let vy0 = vld1q_f32(yp.add(j));
                let vx1 = vld1q_f32(xp.add(j + 4));
                let vy1 = vld1q_f32(yp.add(j + 4));

                let rxy0 = vaddq_f32(vxy, vx0);
                let ryy0 = vaddq_f32(vyy, vy0);
                let rxy1 = vaddq_f32(vxy, vx1);
                let ryy1 = vaddq_f32(vyy, vy1);

                let inv0 = vrecpeq_f32(ryy0);
                let inv0 = vmulq_f32(inv0, vrecpsq_f32(ryy0, inv0));
                let inv1 = vrecpeq_f32(ryy1);
                let inv1 = vmulq_f32(inv1, vrecpsq_f32(ryy1, inv1));
                let s0 = vmulq_f32(vmulq_f32(rxy0, rxy0), inv0);
                let s1 = vmulq_f32(vmulq_f32(rxy1, rxy1), inv1);

                let m0 = vcgtq_f32(s0, best_s0);
                let m1 = vcgtq_f32(s1, best_s1);
                best_s0 = vbslq_f32(m0, s0, best_s0);
                best_i0 = vbslq_u32(m0, cur_i0, best_i0);
                best_s1 = vbslq_f32(m1, s1, best_s1);
                best_i1 = vbslq_u32(m1, cur_i1, best_i1);
            }
            cur_i0 = vaddq_u32(cur_i0, idx_step);
            cur_i1 = vaddq_u32(cur_i1, idx_step);
            j += 8;
        }
        let gt = vcgtq_f32(best_s1, best_s0);
        let best_s = vbslq_f32(gt, best_s1, best_s0);
        let best_i = vbslq_u32(gt, best_i1, best_i0);
        let max_s = vmaxvq_f32(best_s);
        let eq = vceqq_f32(best_s, vdupq_n_f32(max_s));
        let best_id = vminvq_u32(vbslq_u32(eq, best_i, vdupq_n_u32(u32::MAX))) as usize;
        debug_assert!(best_id < iy.len());
        // SAFETY: `best_id < n <= n_pad`.
        unsafe {
            cur_xy += *xp.add(best_id);
            cur_yy += *yp.add(best_id);
            *yp.add(best_id) += 2.0;
        }
        iy[best_id] += 1;
    }
    *xy = cur_xy;
    *yy = cur_yy;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pvq_search_neon(
    x: &[f32],
    y: &mut [f32],
    iy: &mut [i32],
    n: usize,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    if (n & 7) == 0 {
        // Zero-copy fast path: 100% of `n >= 8` bands at 10 ms and 20 ms are multiples of 8.
        // SAFETY: `x.len() >= n`, `y.len() >= n`, `n % 8 == 0`.
        unsafe { pvq_search_neon_aligned8(x.as_ptr(), y.as_mut_ptr(), &mut iy[..n], n, xy, yy, pulses_left) };
        return;
    }
    let n_pad = (n + 7) & !7;
    let mut x_pad = [0.0f32; 176];
    let mut y_pad = [0.0f32; 176];
    x_pad[..n].copy_from_slice(&x[..n]);
    y_pad[..n].copy_from_slice(&y[..n]);
    x_pad[n..n_pad].fill(1.0);
    y_pad[n..n_pad].fill(-1.0e20);
    // SAFETY: `n_pad <= 176` and `n_pad % 8 == 0`; padded lanes have negative score and are never selected.
    unsafe {
        pvq_search_neon_aligned8(
            x_pad.as_ptr(),
            y_pad.as_mut_ptr(),
            &mut iy[..n],
            n_pad,
            xy,
            yy,
            pulses_left,
        )
    };
    y[..n].copy_from_slice(&y_pad[..n]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_i32_to_f32_neon(iy: *const i32, x: *mut f32, n: usize, g: f32) {
    use core::arch::aarch64::*;

    let vg = vdupq_n_f32(g);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = vcvtq_f32_s32(vld1q_s32(iy.add(i)));
            let v1 = vcvtq_f32_s32(vld1q_s32(iy.add(i + 4)));
            vst1q_f32(x.add(i), vmulq_f32(v0, vg));
            vst1q_f32(x.add(i + 4), vmulq_f32(v1, vg));
        }
        i += 8;
    }
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let v = vcvtq_f32_s32(vld1q_s32(iy.add(i)));
            vst1q_f32(x.add(i), vmulq_f32(v, vg));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *x.add(i) = g * (*iy.add(i) as f32);
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn exp_rotation1_strided_neon(x: *mut f32, len: usize, stride: usize, c: f32, s: f32) {
    use core::arch::aarch64::*;

    let vc = vdupq_n_f32(c);
    let vs = vdupq_n_f32(s);
    let end = len - stride;
    let mut i = 0usize;
    while i + 4 <= end {
        // SAFETY: `stride >= 4` guarantees `[i..i+4]` and `[i+stride..i+stride+4]` are disjoint & in bounds.
        unsafe {
            let x1 = vld1q_f32(x.add(i));
            let x2 = vld1q_f32(x.add(i + stride));
            let y2 = vfmaq_f32(vmulq_f32(vc, x2), vs, x1);
            let y1 = vfmsq_f32(vmulq_f32(vc, x1), vs, x2);
            vst1q_f32(x.add(i + stride), y2);
            vst1q_f32(x.add(i), y1);
        }
        i += 4;
    }
    while i < end {
        // SAFETY: `i + stride < len`.
        unsafe {
            let x1 = *x.add(i);
            let x2 = *x.add(i + stride);
            *x.add(i + stride) = c * x2 + s * x1;
            *x.add(i) = c * x1 - s * x2;
        }
        i += 1;
    }
    if len > 2 * stride {
        let mut j = len - 2 * stride;
        while j >= 4 {
            j -= 4;
            // SAFETY: `stride >= 4`, `j + stride + 4 <= len - stride < len`.
            unsafe {
                let x1 = vld1q_f32(x.add(j));
                let x2 = vld1q_f32(x.add(j + stride));
                let y2 = vfmaq_f32(vmulq_f32(vc, x2), vs, x1);
                let y1 = vfmsq_f32(vmulq_f32(vc, x1), vs, x2);
                vst1q_f32(x.add(j + stride), y2);
                vst1q_f32(x.add(j), y1);
            }
        }
        while j > 0 {
            j -= 1;
            // SAFETY: `j + stride < len`.
            unsafe {
                let x1 = *x.add(j);
                let x2 = *x.add(j + stride);
                *x.add(j + stride) = c * x2 + s * x1;
                *x.add(j) = c * x1 - s * x2;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn deemphasis_stereo_neon(
    src0: *const f32,
    src1: *const f32,
    pcm: *mut f32,
    n: usize,
    m0: &mut f32,
    m1: &mut f32,
    alpha: f32,
    inv_scale: f32,
) {
    use core::arch::aarch64::*;

    let a2 = alpha * alpha;
    let a3 = a2 * alpha;
    let zero = vdupq_n_f32(0.0);
    let va = vdupq_n_f32(alpha);
    let va2 = vdupq_n_f32(a2);
    let vinv = vdupq_n_f32(inv_scale);
    let powers = unsafe { vld1q_f32([1.0f32, alpha, a2, a3].as_ptr()) };

    let mut s0_mem = *m0;
    let mut s1_mem = *m1;
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, `pcm.len() >= 2 * n`.
        unsafe {
            let x0 = vld1q_f32(src0.add(i));
            let x1 = vld1q_f32(src1.add(i));

            // 4-sample parallel prefix: y[k] = x[k] + a*x[k-1] + a^2*x[k-2] + a^3*x[k-3] + m*a^k.
            let t0 = vfmaq_f32(x0, va, vextq_f32::<3>(zero, x0));
            let t1 = vfmaq_f32(x1, va, vextq_f32::<3>(zero, x1));
            let p0 = vfmaq_f32(t0, va2, vextq_f32::<2>(zero, t0));
            let p1 = vfmaq_f32(t1, va2, vextq_f32::<2>(zero, t1));

            let y0 = vfmaq_f32(p0, vdupq_n_f32(s0_mem), powers);
            let y1 = vfmaq_f32(p1, vdupq_n_f32(s1_mem), powers);

            s0_mem = alpha * vgetq_lane_f32::<3>(y0);
            s1_mem = alpha * vgetq_lane_f32::<3>(y1);

            let out = float32x4x2_t(vmulq_f32(y0, vinv), vmulq_f32(y1, vinv));
            vst2q_f32(pcm.add(2 * i), out);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let t0 = *src0.add(i) + s0_mem;
            let t1 = *src1.add(i) + s1_mem;
            s0_mem = alpha * t0;
            s1_mem = alpha * t1;
            *pcm.add(2 * i) = t0 * inv_scale;
            *pcm.add(2 * i + 1) = t1 * inv_scale;
        }
        i += 1;
    }
    *m0 = s0_mem;
    *m1 = s1_mem;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn preemphasis_stereo_neon(
    pcm: *const f32,
    in0: *mut f32,
    in1: *mut f32,
    pre0: *mut f32,
    pre1: *mut f32,
    n: usize,
    mem0: &mut f32,
    mem1: &mut f32,
    scale: f32,
    alpha: f32,
    clip: bool,
) -> bool {
    use core::arch::aarch64::*;

    let vscale = vdupq_n_f32(scale);
    let vneg_a = vdupq_n_f32(-alpha);
    let vmin = vdupq_n_f32(-65536.0);
    let vmax = vdupq_n_f32(65536.0);
    let exp_mask = vdupq_n_u32(0x7F80_0000);
    let abs_mask = vdupq_n_u32(0x7FFF_FFFF);
    let zero_f = vdupq_n_f32(0.0);

    // Note: `mem0 = -alpha * prev_x0`, so we carry `prev_mem0 = [0, 0, 0, mem0]` and shift in `vneg_a * x`!
    let mut prev_m0 = vsetq_lane_f32::<3>(*mem0, zero_f);
    let mut prev_m1 = vsetq_lane_f32::<3>(*mem1, zero_f);
    let mut nz_bits = vdupq_n_u32(0);

    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and `pcm.len() >= 2 * n`.
        unsafe {
            let pair = vld2q_f32(pcm.add(2 * i));
            let mut x0 = vmulq_f32(pair.0, vscale);
            let mut x1 = vmulq_f32(pair.1, vscale);

            // Cleanse NaN/Inf: finite iff `(bits & 0x7F80_0000) < 0x7F80_0000`.
            let fin0 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(x0), exp_mask), exp_mask);
            let fin1 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(x1), exp_mask), exp_mask);
            x0 = vbslq_f32(fin0, x0, zero_f);
            x1 = vbslq_f32(fin1, x1, zero_f);

            if clip {
                x0 = vminq_f32(vmaxq_f32(x0, vmin), vmax);
                x1 = vminq_f32(vmaxq_f32(x1, vmin), vmax);
            }

            let nx0 = vmulq_f32(x0, vneg_a);
            let nx1 = vmulq_f32(x1, vneg_a);
            let d0 = vextq_f32::<3>(prev_m0, nx0);
            let d1 = vextq_f32::<3>(prev_m1, nx1);
            prev_m0 = nx0;
            prev_m1 = nx1;

            let y0 = vaddq_f32(x0, d0);
            let y1 = vaddq_f32(x1, d1);
            vst1q_f32(in0.add(i), y0);
            vst1q_f32(in1.add(i), y1);
            vst1q_f32(pre0.add(i), y0);
            vst1q_f32(pre1.add(i), y1);

            // Mask off sign bit so `-0.0` (0x8000_0000) stays silent!
            let b0 = vandq_u32(vreinterpretq_u32_f32(y0), abs_mask);
            let b1 = vandq_u32(vreinterpretq_u32_f32(y1), abs_mask);
            nz_bits = vorrq_u32(nz_bits, vorrq_u32(b0, b1));
        }
        i += 4;
    }

    let mut m0 = vgetq_lane_f32::<3>(prev_m0);
    let mut m1 = vgetq_lane_f32::<3>(prev_m1);
    let mut silence = vmaxvq_u32(nz_bits) == 0;
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let mut x0 = *pcm.add(2 * i) * scale;
            let mut x1 = *pcm.add(2 * i + 1) * scale;
            if !x0.is_finite() {
                x0 = 0.0;
            }
            if !x1.is_finite() {
                x1 = 0.0;
            }
            if clip {
                x0 = x0.clamp(-65536.0, 65536.0);
                x1 = x1.clamp(-65536.0, 65536.0);
            }
            let y0 = x0 + m0;
            let y1 = x1 + m1;
            m0 = -alpha * x0;
            m1 = -alpha * x1;
            *in0.add(i) = y0;
            *in1.add(i) = y1;
            *pre0.add(i) = y0;
            *pre1.add(i) = y1;
            if y0 != 0.0 || y1 != 0.0 {
                silence = false;
            }
        }
        i += 1;
    }
    *mem0 = m0;
    *mem1 = m1;
    silence
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_bfly5_m1_neon<const INV: bool>(p: *mut f32, ya: Cpx, yb: Cpx, n: usize) {
    use core::arch::aarch64::*;

    let ya_i = if INV { -ya.i } else { ya.i };
    let yb_i = if INV { -yb.i } else { yb.i };
    let vyar = vdupq_n_f32(ya.r);
    let vybr = vdupq_n_f32(yb.r);
    // SAFETY: fixed 4-element arrays.
    let (vyai, vybi) = unsafe {
        (
            vld1q_f32([ya_i, -ya_i, ya_i, -ya_i].as_ptr()),
            vld1q_f32([yb_i, -yb_i, yb_i, -yb_i].as_ptr()),
        )
    };

    let mut k = 0usize;
    while k + 2 <= n {
        // SAFETY: `k + 2 <= n` => floats `10*k .. 10*k + 20` are all within `10*n`.
        unsafe {
            let b0 = p.add(10 * k);
            let b1 = b0.add(10);
            let s0 = vcombine_f32(vld1_f32(b0), vld1_f32(b1));
            let s1 = vcombine_f32(vld1_f32(b0.add(2)), vld1_f32(b1.add(2)));
            let s2 = vcombine_f32(vld1_f32(b0.add(4)), vld1_f32(b1.add(4)));
            let s3 = vcombine_f32(vld1_f32(b0.add(6)), vld1_f32(b1.add(6)));
            let s4 = vcombine_f32(vld1_f32(b0.add(8)), vld1_f32(b1.add(8)));

            let s7 = vaddq_f32(s1, s4);
            let s10 = vsubq_f32(s1, s4);
            let s8 = vaddq_f32(s2, s3);
            let s9 = vsubq_f32(s2, s3);

            let out0 = vaddq_f32(vaddq_f32(s0, s7), s8);
            let s5 = vfmaq_f32(vfmaq_f32(s0, vyar, s7), vybr, s8);
            let s11 = vfmaq_f32(vfmaq_f32(s0, vybr, s7), vyar, s8);

            let s10_sw = vrev64q_f32(s10);
            let s9_sw = vrev64q_f32(s9);
            let s6 = vfmaq_f32(vmulq_f32(s10_sw, vyai), s9_sw, vybi);
            let s12 = vfmsq_f32(vmulq_f32(s9_sw, vyai), s10_sw, vybi);

            let out1 = vsubq_f32(s5, s6);
            let out4 = vaddq_f32(s5, s6);
            let out2 = vaddq_f32(s11, s12);
            let out3 = vsubq_f32(s11, s12);

            vst1_f32(b0, vget_low_f32(out0));
            vst1_f32(b1, vget_high_f32(out0));
            vst1_f32(b0.add(2), vget_low_f32(out1));
            vst1_f32(b1.add(2), vget_high_f32(out1));
            vst1_f32(b0.add(4), vget_low_f32(out2));
            vst1_f32(b1.add(4), vget_high_f32(out2));
            vst1_f32(b0.add(6), vget_low_f32(out3));
            vst1_f32(b1.add(6), vget_high_f32(out3));
            vst1_f32(b0.add(8), vget_low_f32(out4));
            vst1_f32(b1.add(8), vget_high_f32(out4));
        }
        k += 2;
    }
    if k < n {
        // SAFETY: `k < n`, last 5 `Cpx` elements.
        let tail = unsafe { core::slice::from_raw_parts_mut((p as *mut Cpx).add(5 * k), 5) };
        fft_bfly5_m1_scalar::<INV>(tail, ya, yb, 1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_bfly3_m5_neon<const INV: bool>(p: *mut f32, tw1: &[Cpx; 5], tw2: &[Cpx; 5], epi3_i: f32, n: usize) {
    use core::arch::aarch64::*;

    let half = vdupq_n_f32(0.5);
    let epi = if INV { -epi3_i } else { epi3_i };
    // SAFETY: fixed 4-element arrays.
    let vepi = unsafe { vld1q_f32([epi, -epi, epi, -epi].as_ptr()) };

    // Preload twiddle vectors for j = 1..5 (`j = 0` has twiddle (1, 0)).
    let mut w1r = [vdupq_n_f32(0.0); 5];
    let mut w1i = [vdupq_n_f32(0.0); 5];
    let mut w2r = [vdupq_n_f32(0.0); 5];
    let mut w2i = [vdupq_n_f32(0.0); 5];
    for j in 1..5 {
        w1r[j] = vdupq_n_f32(tw1[j].r);
        w2r[j] = vdupq_n_f32(tw2[j].r);
        let a1 = if INV { tw1[j].i } else { -tw1[j].i };
        let a2 = if INV { tw2[j].i } else { -tw2[j].i };
        // SAFETY: fixed 4-element arrays.
        unsafe {
            w1i[j] = vld1q_f32([a1, -a1, a1, -a1].as_ptr());
            w2i[j] = vld1q_f32([a2, -a2, a2, -a2].as_ptr());
        }
    }

    let mut k = 0usize;
    while k + 2 <= n {
        // SAFETY: `k + 2 <= n` => `30*k .. 30*k + 60` floats are in bounds.
        unsafe {
            let b0 = p.add(30 * k);
            let b1 = b0.add(30);

            // j = 0: tw1[0] = (1, 0), tw2[0] = (1, 0) -> skip complex multiplies.
            {
                let f0 = vcombine_f32(vld1_f32(b0), vld1_f32(b1));
                let s1 = vcombine_f32(vld1_f32(b0.add(10)), vld1_f32(b1.add(10)));
                let s2 = vcombine_f32(vld1_f32(b0.add(20)), vld1_f32(b1.add(20)));
                let s3 = vaddq_f32(s1, s2);
                let s0 = vsubq_f32(s1, s2);
                let out0 = vaddq_f32(f0, s3);
                let fm = vfmsq_f32(f0, half, s3);
                let rot = vmulq_f32(vrev64q_f32(s0), vepi);
                let out2 = vaddq_f32(fm, rot);
                let out1 = vsubq_f32(fm, rot);
                vst1_f32(b0, vget_low_f32(out0));
                vst1_f32(b1, vget_high_f32(out0));
                vst1_f32(b0.add(10), vget_low_f32(out1));
                vst1_f32(b1.add(10), vget_high_f32(out1));
                vst1_f32(b0.add(20), vget_low_f32(out2));
                vst1_f32(b1.add(20), vget_high_f32(out2));
            }
            for j in 1..5 {
                let off = 2 * j;
                let f0 = vcombine_f32(vld1_f32(b0.add(off)), vld1_f32(b1.add(off)));
                let c1 = vcombine_f32(vld1_f32(b0.add(10 + off)), vld1_f32(b1.add(10 + off)));
                let c2 = vcombine_f32(vld1_f32(b0.add(20 + off)), vld1_f32(b1.add(20 + off)));
                let s1 = vfmaq_f32(vmulq_f32(c1, w1r[j]), vrev64q_f32(c1), w1i[j]);
                let s2 = vfmaq_f32(vmulq_f32(c2, w2r[j]), vrev64q_f32(c2), w2i[j]);
                let s3 = vaddq_f32(s1, s2);
                let s0 = vsubq_f32(s1, s2);
                let out0 = vaddq_f32(f0, s3);
                let fm = vfmsq_f32(f0, half, s3);
                let rot = vmulq_f32(vrev64q_f32(s0), vepi);
                let out2 = vaddq_f32(fm, rot);
                let out1 = vsubq_f32(fm, rot);
                vst1_f32(b0.add(off), vget_low_f32(out0));
                vst1_f32(b1.add(off), vget_high_f32(out0));
                vst1_f32(b0.add(10 + off), vget_low_f32(out1));
                vst1_f32(b1.add(10 + off), vget_high_f32(out1));
                vst1_f32(b0.add(20 + off), vget_low_f32(out2));
                vst1_f32(b1.add(20 + off), vget_high_f32(out2));
            }
        }
        k += 2;
    }
    if k < n {
        // SAFETY: `k < n`, remaining 15 `Cpx` elements.
        let tail = unsafe { core::slice::from_raw_parts_mut((p as *mut Cpx).add(15 * k), 15) };
        fft_bfly3_m5_scalar::<INV>(tail, tw1, tw2, epi3_i, 1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_bfly2_neon<const INV: bool>(p: *mut f32, tw1: *const f32, m: usize, n: usize) {
    use core::arch::aarch64::*;

    let chunk_f32 = 4 * m;
    for chunk in 0..n {
        // SAFETY: `chunk < n` and caller checked `fout.len() >= 2 * m * n`.
        let p0 = unsafe { p.add(chunk * chunk_f32) };
        let p1 = unsafe { p0.add(2 * m) };
        let mut j = 0usize;
        while j + 4 <= m {
            // SAFETY: `j + 4 <= m`.
            unsafe {
                let off = 2 * j;
                let a = vld2q_f32(p0.add(off));
                let b = vld2q_f32(p1.add(off));
                let w = vld2q_f32(tw1.add(off));
                let (tr, ti) = if INV {
                    (
                        vfmaq_f32(vmulq_f32(b.0, w.0), b.1, w.1),
                        vfmsq_f32(vmulq_f32(b.1, w.0), b.0, w.1),
                    )
                } else {
                    (
                        vfmsq_f32(vmulq_f32(b.0, w.0), b.1, w.1),
                        vfmaq_f32(vmulq_f32(b.0, w.1), b.1, w.0),
                    )
                };
                vst2q_f32(p0.add(off), float32x4x2_t(vaddq_f32(a.0, tr), vaddq_f32(a.1, ti)));
                vst2q_f32(p1.add(off), float32x4x2_t(vsubq_f32(a.0, tr), vsubq_f32(a.1, ti)));
            }
            j += 4;
        }
        while j < m {
            // SAFETY: `j < m`.
            unsafe {
                let off = 2 * j;
                let (ar, ai) = (*p0.add(off), *p0.add(off + 1));
                let (br, bi) = (*p1.add(off), *p1.add(off + 1));
                let (wr, wi) = (*tw1.add(off), *tw1.add(off + 1));
                let (tr, ti) = if INV {
                    (br * wr + bi * wi, bi * wr - br * wi)
                } else {
                    (br * wr - bi * wi, br * wi + bi * wr)
                };
                *p0.add(off) = ar + tr;
                *p0.add(off + 1) = ai + ti;
                *p1.add(off) = ar - tr;
                *p1.add(off + 1) = ai - ti;
            }
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_bfly4_neon<const INV: bool>(
    p: *mut f32,
    tw1: *const f32,
    tw2: *const f32,
    tw3: *const f32,
    m: usize,
    n: usize,
) {
    use core::arch::aarch64::*;

    let chunk_f32 = 8 * m;
    for chunk in 0..n {
        // SAFETY: `chunk < n` and caller checked `fout.len() >= 4 * m * n`.
        let p0 = unsafe { p.add(chunk * chunk_f32) };
        let p1 = unsafe { p0.add(2 * m) };
        let p2 = unsafe { p0.add(4 * m) };
        let p3 = unsafe { p0.add(6 * m) };
        let mut j = 0usize;
        while j + 4 <= m {
            // SAFETY: `j + 4 <= m`.
            unsafe {
                let off = 2 * j;
                let c1 = vld2q_f32(p1.add(off));
                let c2 = vld2q_f32(p2.add(off));
                let c3 = vld2q_f32(p3.add(off));
                let w1 = vld2q_f32(tw1.add(off));
                let w2 = vld2q_f32(tw2.add(off));
                let w3 = vld2q_f32(tw3.add(off));

                let (s0r, s0i, s1r, s1i, s2r, s2i) = if INV {
                    (
                        vfmaq_f32(vmulq_f32(c1.0, w1.0), c1.1, w1.1),
                        vfmsq_f32(vmulq_f32(c1.1, w1.0), c1.0, w1.1),
                        vfmaq_f32(vmulq_f32(c2.0, w2.0), c2.1, w2.1),
                        vfmsq_f32(vmulq_f32(c2.1, w2.0), c2.0, w2.1),
                        vfmaq_f32(vmulq_f32(c3.0, w3.0), c3.1, w3.1),
                        vfmsq_f32(vmulq_f32(c3.1, w3.0), c3.0, w3.1),
                    )
                } else {
                    (
                        vfmsq_f32(vmulq_f32(c1.0, w1.0), c1.1, w1.1),
                        vfmaq_f32(vmulq_f32(c1.0, w1.1), c1.1, w1.0),
                        vfmsq_f32(vmulq_f32(c2.0, w2.0), c2.1, w2.1),
                        vfmaq_f32(vmulq_f32(c2.0, w2.1), c2.1, w2.0),
                        vfmsq_f32(vmulq_f32(c3.0, w3.0), c3.1, w3.1),
                        vfmaq_f32(vmulq_f32(c3.0, w3.1), c3.1, w3.0),
                    )
                };

                let f0 = vld2q_f32(p0.add(off));
                let s5r = vsubq_f32(f0.0, s1r);
                let s5i = vsubq_f32(f0.1, s1i);
                let f0pr = vaddq_f32(f0.0, s1r);
                let f0pi = vaddq_f32(f0.1, s1i);
                let s3r = vaddq_f32(s0r, s2r);
                let s3i = vaddq_f32(s0i, s2i);
                let s4r = vsubq_f32(s0r, s2r);
                let s4i = vsubq_f32(s0i, s2i);

                vst2q_f32(p0.add(off), float32x4x2_t(vaddq_f32(f0pr, s3r), vaddq_f32(f0pi, s3i)));
                vst2q_f32(p2.add(off), float32x4x2_t(vsubq_f32(f0pr, s3r), vsubq_f32(f0pi, s3i)));
                if INV {
                    vst2q_f32(p1.add(off), float32x4x2_t(vsubq_f32(s5r, s4i), vaddq_f32(s5i, s4r)));
                    vst2q_f32(p3.add(off), float32x4x2_t(vaddq_f32(s5r, s4i), vsubq_f32(s5i, s4r)));
                } else {
                    vst2q_f32(p1.add(off), float32x4x2_t(vaddq_f32(s5r, s4i), vsubq_f32(s5i, s4r)));
                    vst2q_f32(p3.add(off), float32x4x2_t(vsubq_f32(s5r, s4i), vaddq_f32(s5i, s4r)));
                }
            }
            j += 4;
        }
        while j < m {
            // SAFETY: `j < m`.
            unsafe {
                let off = 2 * j;
                let (c1r, c1i) = (*p1.add(off), *p1.add(off + 1));
                let (c2r, c2i) = (*p2.add(off), *p2.add(off + 1));
                let (c3r, c3i) = (*p3.add(off), *p3.add(off + 1));
                let (w1r, w1i) = (*tw1.add(off), *tw1.add(off + 1));
                let (w2r, w2i) = (*tw2.add(off), *tw2.add(off + 1));
                let (w3r, w3i) = (*tw3.add(off), *tw3.add(off + 1));
                let (s0r, s0i, s1r, s1i, s2r, s2i) = if INV {
                    (
                        c1r * w1r + c1i * w1i,
                        c1i * w1r - c1r * w1i,
                        c2r * w2r + c2i * w2i,
                        c2i * w2r - c2r * w2i,
                        c3r * w3r + c3i * w3i,
                        c3i * w3r - c3r * w3i,
                    )
                } else {
                    (
                        c1r * w1r - c1i * w1i,
                        c1r * w1i + c1i * w1r,
                        c2r * w2r - c2i * w2i,
                        c2r * w2i + c2i * w2r,
                        c3r * w3r - c3i * w3i,
                        c3r * w3i + c3i * w3r,
                    )
                };
                let (f0r, f0i) = (*p0.add(off), *p0.add(off + 1));
                let (s5r, s5i) = (f0r - s1r, f0i - s1i);
                let (f0pr, f0pi) = (f0r + s1r, f0i + s1i);
                let (s3r, s3i) = (s0r + s2r, s0i + s2i);
                let (s4r, s4i) = (s0r - s2r, s0i - s2i);
                *p0.add(off) = f0pr + s3r;
                *p0.add(off + 1) = f0pi + s3i;
                *p2.add(off) = f0pr - s3r;
                *p2.add(off + 1) = f0pi - s3i;
                if INV {
                    *p1.add(off) = s5r - s4i;
                    *p1.add(off + 1) = s5i + s4r;
                    *p3.add(off) = s5r + s4i;
                    *p3.add(off + 1) = s5i - s4r;
                } else {
                    *p1.add(off) = s5r + s4i;
                    *p1.add(off + 1) = s5i - s4r;
                    *p3.add(off) = s5r - s4i;
                    *p3.add(off + 1) = s5i + s4r;
                }
            }
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn cpx_mul_in_place_neon(f: *mut f32, rot: *const f32, n: usize) {
    use core::arch::aarch64::*;
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let off = 2 * i;
            let c = vld2q_f32(f.add(off));
            let w = vld2q_f32(rot.add(off));
            let r = vfmsq_f32(vmulq_f32(c.0, w.0), c.1, w.1);
            let im = vfmaq_f32(vmulq_f32(c.1, w.0), c.0, w.1);
            vst2q_f32(f.add(off), float32x4x2_t(r, im));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let off = 2 * i;
            let (re, im) = (*f.add(off), *f.add(off + 1));
            let (wr, wi) = (*rot.add(off), *rot.add(off + 1));
            *f.add(off) = re * wr - im * wi;
            *f.add(off + 1) = im * wr + re * wi;
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn copy_f32_neon(dst: *mut f32, src: *const f32, n: usize) {
    use core::arch::aarch64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = vld1q_f32(src.add(i));
            let v1 = vld1q_f32(src.add(i + 4));
            vst1q_f32(dst.add(i), v0);
            vst1q_f32(dst.add(i + 4), v1);
        }
        i += 8;
    }
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe { vst1q_f32(dst.add(i), vld1q_f32(src.add(i))) };
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hadamard_deinterleave_neon(x: *mut f32, tmp: *mut f32, n0: usize, stride: usize, hadamard: bool) {
    use core::arch::aarch64::*;

    let n = n0 * stride;
    if stride == 4 {
        let (r0, r1, r2, r3) = if hadamard {
            (3 * n0, 0, 2 * n0, n0)
        } else {
            (0, n0, 2 * n0, 3 * n0)
        };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`, `4*(j+4) <= n`.
            unsafe {
                let v = vld4q_f32(x.add(4 * j));
                vst1q_f32(tmp.add(r0 + j), v.0);
                vst1q_f32(tmp.add(r1 + j), v.1);
                vst1q_f32(tmp.add(r2 + j), v.2);
                vst1q_f32(tmp.add(r3 + j), v.3);
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *tmp.add(r0 + j) = *x.add(4 * j);
                *tmp.add(r1 + j) = *x.add(4 * j + 1);
                *tmp.add(r2 + j) = *x.add(4 * j + 2);
                *tmp.add(r3 + j) = *x.add(4 * j + 3);
            }
            j += 1;
        }
    } else {
        let (r0, r1) = if hadamard { (n0, 0) } else { (0, n0) };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`, `2*(j+4) <= n`.
            unsafe {
                let v = vld2q_f32(x.add(2 * j));
                vst1q_f32(tmp.add(r0 + j), v.0);
                vst1q_f32(tmp.add(r1 + j), v.1);
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *tmp.add(r0 + j) = *x.add(2 * j);
                *tmp.add(r1 + j) = *x.add(2 * j + 1);
            }
            j += 1;
        }
    }
    // SAFETY: `x` and `tmp` have length >= `n`.
    unsafe { copy_f32_neon(x, tmp, n) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hadamard_interleave_neon(x: *mut f32, tmp: *mut f32, n0: usize, stride: usize, hadamard: bool) {
    use core::arch::aarch64::*;

    let n = n0 * stride;
    // SAFETY: `x` and `tmp` have length >= `n`.
    unsafe { copy_f32_neon(tmp, x, n) };
    if stride == 4 {
        let (r0, r1, r2, r3) = if hadamard {
            (3 * n0, 0, 2 * n0, n0)
        } else {
            (0, n0, 2 * n0, 3 * n0)
        };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let v0 = vld1q_f32(tmp.add(r0 + j));
                let v1 = vld1q_f32(tmp.add(r1 + j));
                let v2 = vld1q_f32(tmp.add(r2 + j));
                let v3 = vld1q_f32(tmp.add(r3 + j));
                vst4q_f32(x.add(4 * j), float32x4x4_t(v0, v1, v2, v3));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *x.add(4 * j) = *tmp.add(r0 + j);
                *x.add(4 * j + 1) = *tmp.add(r1 + j);
                *x.add(4 * j + 2) = *tmp.add(r2 + j);
                *x.add(4 * j + 3) = *tmp.add(r3 + j);
            }
            j += 1;
        }
    } else {
        let (r0, r1) = if hadamard { (n0, 0) } else { (0, n0) };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let v0 = vld1q_f32(tmp.add(r0 + j));
                let v1 = vld1q_f32(tmp.add(r1 + j));
                vst2q_f32(x.add(2 * j), float32x4x2_t(v0, v1));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *x.add(2 * j) = *tmp.add(r0 + j);
                *x.add(2 * j + 1) = *tmp.add(r1 + j);
            }
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_resampler_fir12_neon(
    out: &mut [i16],
    buf: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> usize {
    use core::arch::aarch64::*;

    let bp = buf.as_ptr();
    let op = out.as_mut_ptr();
    let out_len = out.len();
    let mut count = 0usize;
    let mut index_q16 = 0i32;
    let inc = index_increment_q16;
    let limit4 = max_index_q16 - 3 * inc;

    while index_q16 < limit4 && count + 4 <= out_len {
        let idx0 = index_q16;
        let idx1 = idx0 + inc;
        let idx2 = idx1 + inc;
        let idx3 = idx2 + inc;
        index_q16 = idx3 + inc;

        let ti0 = (((idx0 & 0xFFFF) * 12) >> 16) as usize;
        let ti1 = (((idx1 & 0xFFFF) * 12) >> 16) as usize;
        let ti2 = (((idx2 & 0xFFFF) * 12) >> 16) as usize;
        let ti3 = (((idx3 & 0xFFFF) * 12) >> 16) as usize;

        // SAFETY: `idx3 < max_index_q16` => `(idx3 >> 16) + 8 <= buf.len()`; `count + 4 <= out_len`; `ti* < 12`.
        unsafe {
            let s0 = vld1q_s16(bp.add((idx0 >> 16) as usize));
            let c0 = vld1q_s16(FIR12_FULL[ti0].as_ptr());
            let p0 = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vget_low_s16(c0)), s0, c0);

            let s1 = vld1q_s16(bp.add((idx1 >> 16) as usize));
            let c1 = vld1q_s16(FIR12_FULL[ti1].as_ptr());
            let p1 = vmlal_high_s16(vmull_s16(vget_low_s16(s1), vget_low_s16(c1)), s1, c1);

            let s2 = vld1q_s16(bp.add((idx2 >> 16) as usize));
            let c2 = vld1q_s16(FIR12_FULL[ti2].as_ptr());
            let p2 = vmlal_high_s16(vmull_s16(vget_low_s16(s2), vget_low_s16(c2)), s2, c2);

            let s3 = vld1q_s16(bp.add((idx3 >> 16) as usize));
            let c3 = vld1q_s16(FIR12_FULL[ti3].as_ptr());
            let p3 = vmlal_high_s16(vmull_s16(vget_low_s16(s3), vget_low_s16(c3)), s3, c3);

            let res4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
            vst1_s16(op.add(count), vqmovn_s32(vrshrq_n_s32::<15>(res4)));
        }
        count += 4;
    }
    while index_q16 < max_index_q16 {
        let ti = (((index_q16 & 0xFFFF) * 12) >> 16) as usize;
        // SAFETY: `index_q16 < max_index_q16` => `(index_q16 >> 16) + 8 <= buf.len()`.
        let sum = unsafe {
            let s = vld1q_s16(bp.add((index_q16 >> 16) as usize));
            let c = vld1q_s16(FIR12_FULL[ti].as_ptr());
            let p = vmlal_high_s16(vmull_s16(vget_low_s16(s), vget_low_s16(c)), s, c);
            vaddvq_s32(p)
        };
        out[count] = sat16(rshift_round(sum, 15));
        count += 1;
        index_q16 += inc;
    }
    count
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_lpc_synth_order16_neon(sp: *mut i32, res_slice: &[i32], a_q12: &[i16; 16]) {
    use core::arch::aarch64::*;

    let a0 = a_q12[0] as i32;
    // Exact proof: `(a as i32) << 15` is in `[-2^30, 2^30 - 32768]`, never `i32::MIN`, so
    // `vqdmulhq_s32(s, a << 15)` == `((2 * s * (a << 15)) >> 32) as i32` == `((s * a) >> 16) as i32` == `smulwb(s, a)`.
    let va0_arr = [
        (a_q12[15] as i32) << 15,
        (a_q12[14] as i32) << 15,
        (a_q12[13] as i32) << 15,
        (a_q12[12] as i32) << 15,
    ];
    let va1_arr = [
        (a_q12[11] as i32) << 15,
        (a_q12[10] as i32) << 15,
        (a_q12[9] as i32) << 15,
        (a_q12[8] as i32) << 15,
    ];
    let va2_arr = [
        (a_q12[7] as i32) << 15,
        (a_q12[6] as i32) << 15,
        (a_q12[5] as i32) << 15,
        (a_q12[4] as i32) << 15,
    ];
    // Load `s[i+11..i+15]` with lane 0 masked to 0 so we never read `s[i+15]` (`prev`), breaking store-forwarding!
    let va3_arr = [
        0i32,
        (a_q12[3] as i32) << 15,
        (a_q12[2] as i32) << 15,
        (a_q12[1] as i32) << 15,
    ];
    // SAFETY: fixed 4-element arrays; caller verified `sp` has length >= `16 + res_slice.len()`.
    let (va0, va1, va2, va3, mut prev) = unsafe {
        (
            vld1q_s32(va0_arr.as_ptr()),
            vld1q_s32(va1_arr.as_ptr()),
            vld1q_s32(va2_arr.as_ptr()),
            vld1q_s32(va3_arr.as_ptr()),
            *sp.add(15),
        )
    };

    for (i, &r) in res_slice.iter().enumerate() {
        // SAFETY: `i + 16 < 16 + res_slice.len()`.
        unsafe {
            let v0 = vld1q_s32(sp.add(i));
            let v1 = vld1q_s32(sp.add(i + 4));
            let v2 = vld1q_s32(sp.add(i + 8));
            let v3 = vld1q_s32(sp.add(i + 11));
            let p0 = vqdmulhq_s32(v0, va0);
            let p1 = vqdmulhq_s32(v1, va1);
            let p2 = vqdmulhq_s32(v2, va2);
            let p3 = vqdmulhq_s32(v3, va3);
            let sum = vaddq_s32(vaddq_s32(p0, p1), vaddq_s32(p2, p3));
            let tail = vaddvq_s32(sum).wrapping_add(8);
            let lpc_pred_q10 = tail.wrapping_add(smulwb(prev, a0));
            prev = r.wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
            *sp.add(i + 16) = prev;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_lpc_synth_order10_neon(sp: *mut i32, res_slice: &[i32], a_q12: &[i16; 16]) {
    use core::arch::aarch64::*;

    let a0 = a_q12[0] as i32;
    let a1 = a_q12[1] as i32;
    let va0_arr = [
        (a_q12[9] as i32) << 15,
        (a_q12[8] as i32) << 15,
        (a_q12[7] as i32) << 15,
        (a_q12[6] as i32) << 15,
    ];
    let va1_arr = [
        (a_q12[5] as i32) << 15,
        (a_q12[4] as i32) << 15,
        (a_q12[3] as i32) << 15,
        (a_q12[2] as i32) << 15,
    ];
    // SAFETY: fixed 4-element arrays; caller verified `sp` has length >= `16 + res_slice.len()`.
    let (va0, va1, mut prev) = unsafe { (vld1q_s32(va0_arr.as_ptr()), vld1q_s32(va1_arr.as_ptr()), *sp.add(15)) };

    for (i, &r) in res_slice.iter().enumerate() {
        // SAFETY: `i + 16 < 16 + res_slice.len()`.
        unsafe {
            let v0 = vld1q_s32(sp.add(i + 6));
            let v1 = vld1q_s32(sp.add(i + 10));
            let s8 = *sp.add(i + 14);
            let sum = vaddq_s32(vqdmulhq_s32(v0, va0), vqdmulhq_s32(v1, va1));
            let tail = vaddvq_s32(sum).wrapping_add(smulwb(s8, a1)).wrapping_add(5);
            let lpc_pred_q10 = tail.wrapping_add(smulwb(prev, a0));
            prev = r.wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
            *sp.add(i + 16) = prev;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_pxq_gain_sat16_neon(dst: *mut i16, src: *const i32, n: usize, gain_q10: i32) {
    use core::arch::aarch64::*;

    let vg4 = vdupq_n_s32(gain_q10);
    let vg2 = vget_low_s32(vg4);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let sv = vld1q_s32(src.add(i));
            let lo = vmull_s32(vget_low_s32(sv), vg2);
            let hi = vmull_high_s32(sv, vg4);
            let m = vcombine_s32(vshrn_n_s64::<16>(lo), vshrn_n_s64::<16>(hi));
            vst1_s16(dst.add(i), vqmovn_s32(vrshrq_n_s32::<8>(m)));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) = sat16(rshift_round(smulww(*src.add(i), gain_q10), 8));
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_stereo_ms_to_lr_body_neon(
    x1: *const i16,
    x2: *mut i16,
    interp_len: usize,
    frame_length: usize,
    pred0_q13: i32,
    pred1_q13: i32,
) {
    use core::arch::aarch64::*;

    let vp0 = vdupq_n_s32(((pred0_q13 as i16) as i32) << 15);
    let vp1 = vdupq_n_s32(((pred1_q13 as i16) as i32) << 15);
    let mut n = interp_len;
    while n + 4 <= frame_length {
        // SAFETY: `n + 4 <= frame_length`, caller checked `x1 >= frame_length + 2`, `x2 >= frame_length + 1`.
        unsafe {
            let a0 = vmovl_s16(vld1_s16(x1.add(n)));
            let a1 = vmovl_s16(vld1_s16(x1.add(n + 1)));
            let a2 = vmovl_s16(vld1_s16(x1.add(n + 2)));
            let b1 = vmovl_s16(vld1_s16(x2.add(n + 1)));

            let mid_sum = vaddq_s32(vaddq_s32(a0, a2), vshlq_n_s32::<1>(a1));
            let s0 = vqdmulhq_s32(vshlq_n_s32::<9>(mid_sum), vp0);
            let s1 = vqdmulhq_s32(vshlq_n_s32::<11>(a1), vp1);
            let acc = vaddq_s32(vaddq_s32(vshlq_n_s32::<8>(b1), s0), s1);
            vst1_s16(x2.add(n + 1), vqmovn_s32(vrshrq_n_s32::<8>(acc)));
        }
        n += 4;
    }
    while n < frame_length {
        // SAFETY: `n < frame_length`.
        unsafe {
            let mid_sum = (*x1.add(n) as i32) + (*x1.add(n + 2) as i32) + ((*x1.add(n + 1) as i32) << 1);
            let sum = ((mid_sum as u32) << 9) as i32;
            let sum = smlawb((*x2.add(n + 1) as i32) << 8, sum, pred0_q13);
            let sum = smlawb(sum, (*x1.add(n + 1) as i32) << 11, pred1_q13);
            *x2.add(n + 1) = sat16(rshift_round(sum, 8));
        }
        n += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_stereo_ms_to_lr_sat16_neon(x1: *mut i16, x2: *mut i16, n: usize) {
    use core::arch::aarch64::*;

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let a = vld1q_s16(x1.add(i));
            let b = vld1q_s16(x2.add(i));
            vst1q_s16(x1.add(i), vqaddq_s16(a, b));
            vst1q_s16(x2.add(i), vqsubq_s16(a, b));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let a = *x1.add(i) as i32;
            let b = *x2.add(i) as i32;
            *x1.add(i) = sat16(a + b);
            *x2.add(i) = sat16(a - b);
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silk_lpc_analysis_neon(out: *mut i16, input: *const i16, b_q12: *const i16, len: usize, d: usize) {
    use core::arch::aarch64::*;

    let mut ix = d;
    if d == 16 {
        let mut rev = [0i16; 16];
        for (j, slot) in rev.iter_mut().enumerate() {
            // SAFETY: caller verified `b_q12.len() >= 16`.
            *slot = unsafe { *b_q12.add(15 - j) };
        }
        // SAFETY: fixed 16-element array.
        let (vb0, vb1) = unsafe { (vld1q_s16(rev.as_ptr()), vld1q_s16(rev.as_ptr().add(8))) };
        let vb0_lo = vget_low_s16(vb0);
        let vb1_lo = vget_low_s16(vb1);
        while ix + 4 <= len {
            // SAFETY: `ix >= 16` and `ix + 4 <= len` => reads `input[ix-16..ix+4]`, writes `out[ix..ix+4]`.
            unsafe {
                let dot = |k: usize| -> int32x4_t {
                    let s0 = vld1q_s16(input.add(ix + k - 16));
                    let s1 = vld1q_s16(input.add(ix + k - 8));
                    let a0 = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vb0_lo), s0, vb0);
                    let a1 = vmlal_high_s16(vmull_s16(vget_low_s16(s1), vb1_lo), s1, vb1);
                    vaddq_s32(a0, a1)
                };
                let pred4 = vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
                let in4 = vshlq_n_s32::<12>(vmovl_s16(vld1_s16(input.add(ix))));
                vst1_s16(out.add(ix), vqmovn_s32(vrshrq_n_s32::<12>(vsubq_s32(in4, pred4))));
            }
            ix += 4;
        }
        while ix < len {
            // SAFETY: `16 <= ix < len`.
            unsafe {
                let s0 = vld1q_s16(input.add(ix - 16));
                let s1 = vld1q_s16(input.add(ix - 8));
                let a0 = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vb0_lo), s0, vb0);
                let a1 = vmlal_high_s16(vmull_s16(vget_low_s16(s1), vb1_lo), s1, vb1);
                let pred = vaddvq_s32(vaddq_s32(a0, a1));
                let diff = ((((*input.add(ix) as i32) as u32) << 12) as i32).wrapping_sub(pred);
                *out.add(ix) = sat16(rshift_round(diff, 12));
            }
            ix += 1;
        }
    } else {
        // d == 10
        let mut rev = [0i16; 12];
        for (j, slot) in rev.iter_mut().enumerate().take(10) {
            // SAFETY: caller verified `b_q12.len() >= 10`.
            *slot = unsafe { *b_q12.add(9 - j) };
        }
        // SAFETY: fixed arrays.
        let (vb0, vb1_lo) = unsafe { (vld1q_s16(rev.as_ptr()), vld1_s16(rev.as_ptr().add(8))) };
        let vb0_lo = vget_low_s16(vb0);
        // Guard `ix + 5 <= len` so `vld1_s16(input.add(ix + 3 - 2))` (`ix+1..ix+5`) is strictly in bounds!
        while ix + 5 <= len {
            // SAFETY: `ix >= 10` and `ix + 5 <= len`.
            unsafe {
                let dot = |k: usize| -> int32x4_t {
                    let s0 = vld1q_s16(input.add(ix + k - 10));
                    let s1 = vld1_s16(input.add(ix + k - 2));
                    let a0 = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vb0_lo), s0, vb0);
                    let a1 = vmull_s16(s1, vb1_lo);
                    vaddq_s32(a0, a1)
                };
                let pred4 = vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
                let in4 = vshlq_n_s32::<12>(vmovl_s16(vld1_s16(input.add(ix))));
                vst1_s16(out.add(ix), vqmovn_s32(vrshrq_n_s32::<12>(vsubq_s32(in4, pred4))));
            }
            ix += 4;
        }
        while ix < len {
            // SAFETY: `10 <= ix < len`.
            unsafe {
                let s0 = vld1q_s16(input.add(ix - 10));
                let a0 = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vb0_lo), s0, vb0);
                let pred = vaddvq_s32(a0)
                    .wrapping_add((*input.add(ix - 2) as i32) * (rev[8] as i32))
                    .wrapping_add((*input.add(ix - 1) as i32) * (rev[9] as i32));
                let diff = ((((*input.add(ix) as i32) as u32) << 12) as i32).wrapping_sub(pred);
                *out.add(ix) = sat16(rshift_round(diff, 12));
            }
            ix += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn interleave_stereo_i16_neon(left: *const i16, right: *const i16, out: *mut i16, n: usize) {
    use core::arch::aarch64::*;

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `out.len() >= 2 * n`.
        unsafe {
            let l = vld1q_s16(left.add(i));
            let r = vld1q_s16(right.add(i));
            vst2q_s16(out.add(2 * i), int16x8x2_t(l, r));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(2 * i) = *left.add(i);
            *out.add(2 * i + 1) = *right.add(i);
        }
        i += 1;
    }
}

// ============================================================================
// x86_64 SSE2 implementations
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn hsum_sse2(v: core::arch::x86_64::__m128) -> f32 {
    use core::arch::x86_64::*;
    let shuf = _mm_shuffle_ps::<0x4E>(v, v);
    let sum2 = _mm_add_ps(v, shuf);
    let shuf2 = _mm_shuffle_ps::<0xB1>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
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
    // SAFETY: SSE2 enabled.
    let mut sum = unsafe { hsum_sse2(acc0) };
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
unsafe fn dual_inner_prod_sum_sse2(x: *const f32, a: *const f32, b: *const f32, len: usize) -> (f32, f32) {
    use core::arch::x86_64::*;

    let mut xy0 = _mm_setzero_ps();
    let mut xy1 = _mm_setzero_ps();
    let mut yy0 = _mm_setzero_ps();
    let mut yy1 = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        unsafe {
            let vx0 = _mm_loadu_ps(x.add(i));
            let va0 = _mm_loadu_ps(a.add(i));
            let vb0 = _mm_loadu_ps(b.add(i));
            let vx1 = _mm_loadu_ps(x.add(i + 4));
            let va1 = _mm_loadu_ps(a.add(i + 4));
            let vb1 = _mm_loadu_ps(b.add(i + 4));
            xy0 = _mm_add_ps(xy0, _mm_mul_ps(vx0, _mm_add_ps(va0, vb0)));
            yy0 = _mm_add_ps(yy0, _mm_add_ps(_mm_mul_ps(va0, va0), _mm_mul_ps(vb0, vb0)));
            xy1 = _mm_add_ps(xy1, _mm_mul_ps(vx1, _mm_add_ps(va1, vb1)));
            yy1 = _mm_add_ps(yy1, _mm_add_ps(_mm_mul_ps(va1, va1), _mm_mul_ps(vb1, vb1)));
        }
        i += 8;
    }
    xy0 = _mm_add_ps(xy0, xy1);
    yy0 = _mm_add_ps(yy0, yy1);
    if i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        unsafe {
            let vx = _mm_loadu_ps(x.add(i));
            let va = _mm_loadu_ps(a.add(i));
            let vb = _mm_loadu_ps(b.add(i));
            xy0 = _mm_add_ps(xy0, _mm_mul_ps(vx, _mm_add_ps(va, vb)));
            yy0 = _mm_add_ps(yy0, _mm_add_ps(_mm_mul_ps(va, va), _mm_mul_ps(vb, vb)));
        }
        i += 4;
    }
    // SAFETY: SSE2 enabled.
    let (mut s_xy, mut s_yy) = unsafe { (hsum_sse2(xy0), hsum_sse2(yy0)) };
    while i < len {
        // SAFETY: `i < len`.
        unsafe {
            let xi = *x.add(i);
            let ai = *a.add(i);
            let bi = *b.add(i);
            s_xy += xi * (ai + bi);
            s_yy += ai * ai + bi * bi;
        }
        i += 1;
    }
    (s_xy, s_yy)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pitch_xcorr_sse2(x: *const f32, y: *const f32, len: usize, max_pitch: usize, xcorr: *mut f32) {
    use core::arch::x86_64::*;

    let floor_v = _mm_set1_ps(-1.0);
    let mut i = 0usize;
    while i + 8 <= max_pitch {
        let mut s0a = _mm_setzero_ps();
        let mut s0b = _mm_setzero_ps();
        let mut s1a = _mm_setzero_ps();
        let mut s1b = _mm_setzero_ps();
        let mut j = 0usize;
        while j + 2 <= len {
            // SAFETY: `i + 8 <= max_pitch` and `j + 2 <= len` => `i + j + 9 <= max_pitch + len - 1 <= y.len()`.
            unsafe {
                let x0 = _mm_set1_ps(*x.add(j));
                let x1 = _mm_set1_ps(*x.add(j + 1));
                s0a = _mm_add_ps(s0a, _mm_mul_ps(_mm_loadu_ps(y.add(i + j)), x0));
                s1a = _mm_add_ps(s1a, _mm_mul_ps(_mm_loadu_ps(y.add(i + j + 4)), x0));
                s0b = _mm_add_ps(s0b, _mm_mul_ps(_mm_loadu_ps(y.add(i + j + 1)), x1));
                s1b = _mm_add_ps(s1b, _mm_mul_ps(_mm_loadu_ps(y.add(i + j + 5)), x1));
            }
            j += 2;
        }
        let mut s0 = _mm_add_ps(s0a, s0b);
        let mut s1 = _mm_add_ps(s1a, s1b);
        while j < len {
            // SAFETY: `i + 8 <= max_pitch` and `j < len`.
            unsafe {
                let xj = _mm_set1_ps(*x.add(j));
                s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(y.add(i + j)), xj));
                s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(y.add(i + j + 4)), xj));
            }
            j += 1;
        }
        s0 = _mm_max_ps(s0, floor_v);
        s1 = _mm_max_ps(s1, floor_v);
        // SAFETY: `i + 8 <= max_pitch <= xcorr.len()`.
        unsafe {
            _mm_storeu_ps(xcorr.add(i), s0);
            _mm_storeu_ps(xcorr.add(i + 4), s1);
        }
        i += 8;
    }
    while i + 4 <= max_pitch {
        let mut sum0 = _mm_setzero_ps();
        let mut sum1 = _mm_setzero_ps();
        let mut j = 0usize;
        while j + 2 <= len {
            // SAFETY: `i + 4 <= max_pitch` and `j + 2 <= len`.
            unsafe {
                let x0 = _mm_set1_ps(*x.add(j));
                let x1 = _mm_set1_ps(*x.add(j + 1));
                sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_loadu_ps(y.add(i + j)), x0));
                sum1 = _mm_add_ps(sum1, _mm_mul_ps(_mm_loadu_ps(y.add(i + j + 1)), x1));
            }
            j += 2;
        }
        let mut sum = _mm_add_ps(sum0, sum1);
        while j < len {
            // SAFETY: `i + 4 <= max_pitch` and `j < len`.
            unsafe {
                let xj = _mm_set1_ps(*x.add(j));
                sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(y.add(i + j)), xj));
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
unsafe fn pitch_downsample_2x_sse2(x0: *const f32, x1: *const f32, x_lp: *mut f32, half: usize) {
    use core::arch::x86_64::*;

    let v_half = _mm_set1_ps(0.5);
    // SAFETY: `half >= 1`.
    unsafe {
        let mut s0 = 0.5 * (0.5 * *x0.add(1) + *x0);
        if !x1.is_null() {
            s0 += 0.5 * (0.5 * *x1.add(1) + *x1);
        }
        *x_lp = s0;
    }

    let mut i = 1usize;
    while i + 4 < half {
        // SAFETY: `i + 4 < half` => `2*(i+4) + 1 < 2*half`.
        unsafe {
            let a0 = _mm_loadu_ps(x0.add(2 * i - 1));
            let a1 = _mm_loadu_ps(x0.add(2 * i + 3));
            let prev_odd = _mm_shuffle_ps::<0x88>(a0, a1);
            let even = _mm_shuffle_ps::<0xDD>(a0, a1);
            let b0 = _mm_loadu_ps(x0.add(2 * i + 1));
            let b1 = _mm_loadu_ps(x0.add(2 * i + 5));
            let next_odd = _mm_shuffle_ps::<0x88>(b0, b1);
            let mut lp = _mm_mul_ps(
                v_half,
                _mm_add_ps(even, _mm_mul_ps(v_half, _mm_add_ps(prev_odd, next_odd))),
            );
            if !x1.is_null() {
                let c0 = _mm_loadu_ps(x1.add(2 * i - 1));
                let c1 = _mm_loadu_ps(x1.add(2 * i + 3));
                let p_odd = _mm_shuffle_ps::<0x88>(c0, c1);
                let ev = _mm_shuffle_ps::<0xDD>(c0, c1);
                let d0 = _mm_loadu_ps(x1.add(2 * i + 1));
                let d1 = _mm_loadu_ps(x1.add(2 * i + 5));
                let n_odd = _mm_shuffle_ps::<0x88>(d0, d1);
                let lp1 = _mm_mul_ps(v_half, _mm_add_ps(ev, _mm_mul_ps(v_half, _mm_add_ps(p_odd, n_odd))));
                lp = _mm_add_ps(lp, lp1);
            }
            _mm_storeu_ps(x_lp.add(i), lp);
        }
        i += 4;
    }
    while i < half {
        // SAFETY: `i < half`.
        unsafe {
            let mut v = 0.5 * (0.5 * (*x0.add(2 * i - 1) + *x0.add(2 * i + 1)) + *x0.add(2 * i));
            if !x1.is_null() {
                v += 0.5 * (0.5 * (*x1.add(2 * i - 1) + *x1.add(2 * i + 1)) + *x1.add(2 * i));
            }
            *x_lp.add(i) = v;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fir5_in_place_sse2(x: *mut f32, n: usize, c: [f32; 5]) {
    use core::arch::x86_64::*;

    let vc0 = _mm_set1_ps(c[0]);
    let vc1 = _mm_set1_ps(c[1]);
    let vc2 = _mm_set1_ps(c[2]);
    let vc3 = _mm_set1_ps(c[3]);
    let vc4 = _mm_set1_ps(c[4]);
    let mut i = n;
    while i >= 9 {
        let base = i - 4;
        // SAFETY: `base >= 5` and `base + 4 <= n`.
        unsafe {
            let mut acc = _mm_loadu_ps(x.add(base));
            acc = _mm_add_ps(acc, _mm_mul_ps(vc0, _mm_loadu_ps(x.add(base - 1))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vc1, _mm_loadu_ps(x.add(base - 2))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vc2, _mm_loadu_ps(x.add(base - 3))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vc3, _mm_loadu_ps(x.add(base - 4))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vc4, _mm_loadu_ps(x.add(base - 5))));
            _mm_storeu_ps(x.add(base), acc);
        }
        i = base;
    }
    while i > 0 {
        i -= 1;
        // SAFETY: `i < n`.
        unsafe {
            let mut s = *x.add(i);
            if i >= 1 {
                s += c[0] * *x.add(i - 1);
            }
            if i >= 2 {
                s += c[1] * *x.add(i - 2);
            }
            if i >= 3 {
                s += c[2] * *x.add(i - 3);
            }
            if i >= 4 {
                s += c[3] * *x.add(i - 4);
            }
            if i >= 5 {
                s += c[4] * *x.add(i - 5);
            }
            *x.add(i) = s;
        }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pvq_search_sse2_n4(
    xp: *const f32,
    yp: *mut f32,
    iyp: *mut i32,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    use core::arch::x86_64::*;

    const TWO_LANES: [[f32; 4]; 4] = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
    ];
    // SAFETY: caller verified `xp`, `yp`, `iyp` have length >= 4.
    let (vx, mut vy, x_arr, mut y_arr) = unsafe {
        let vx = _mm_loadu_ps(xp);
        let vy = _mm_loadu_ps(yp);
        let mut x_arr = [0.0f32; 4];
        let mut y_arr = [0.0f32; 4];
        _mm_storeu_ps(x_arr.as_mut_ptr(), vx);
        _mm_storeu_ps(y_arr.as_mut_ptr(), vy);
        (vx, vy, x_arr, y_arr)
    };
    let two = _mm_set1_ps(2.0);
    let mut cur_xy = *xy;
    let mut cur_yy = *yy;
    for _ in 0..pulses_left {
        cur_yy += 1.0;
        let rxy = _mm_add_ps(_mm_set1_ps(cur_xy), vx);
        let ryy = _mm_add_ps(_mm_set1_ps(cur_yy), vy);
        let inv = _mm_rcp_ps(ryy);
        let inv = _mm_mul_ps(inv, _mm_sub_ps(two, _mm_mul_ps(ryy, inv)));
        let s = _mm_mul_ps(_mm_mul_ps(rxy, rxy), inv);
        let mut s_arr = [0.0f32; 4];
        // SAFETY: fixed 4-element array.
        unsafe { _mm_storeu_ps(s_arr.as_mut_ptr(), s) };
        let mut best_id = 0usize;
        let mut best_s = s_arr[0];
        if s_arr[1] > best_s {
            best_s = s_arr[1];
            best_id = 1;
        }
        if s_arr[2] > best_s {
            best_s = s_arr[2];
            best_id = 2;
        }
        if s_arr[3] > best_s {
            best_id = 3;
        }
        cur_xy += x_arr[best_id];
        cur_yy += y_arr[best_id];
        y_arr[best_id] += 2.0;
        // SAFETY: `best_id < 4`.
        unsafe {
            vy = _mm_add_ps(vy, _mm_loadu_ps(TWO_LANES[best_id].as_ptr()));
            *iyp.add(best_id) += 1;
        }
    }
    // SAFETY: `yp` has length >= 4.
    unsafe { _mm_storeu_ps(yp, vy) };
    *xy = cur_xy;
    *yy = cur_yy;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pvq_search_sse2_aligned8(
    xp: *const f32,
    yp: *mut f32,
    iy: &mut [i32],
    n_pad: usize,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    use core::arch::x86_64::*;

    let mut cur_xy = *xy;
    let mut cur_yy = *yy;
    let two = _mm_set1_ps(2.0);
    let idx_init0 = _mm_setr_epi32(0, 1, 2, 3);
    let idx_init1 = _mm_setr_epi32(4, 5, 6, 7);
    let idx_step = _mm_set1_epi32(8);

    for _ in 0..pulses_left {
        cur_yy += 1.0;
        let vxy = _mm_set1_ps(cur_xy);
        let vyy = _mm_set1_ps(cur_yy);
        let mut best_s0 = _mm_set1_ps(-1.0e15);
        let mut best_s1 = _mm_set1_ps(-1.0e15);
        let mut best_i0 = _mm_setzero_si128();
        let mut best_i1 = _mm_setzero_si128();
        let mut cur_i0 = idx_init0;
        let mut cur_i1 = idx_init1;
        let mut j = 0usize;
        while j < n_pad {
            // SAFETY: caller guarantees `xp` and `yp` have at least `n_pad` valid elements (`n_pad % 8 == 0`).
            unsafe {
                let vx0 = _mm_loadu_ps(xp.add(j));
                let vy0 = _mm_loadu_ps(yp.add(j));
                let vx1 = _mm_loadu_ps(xp.add(j + 4));
                let vy1 = _mm_loadu_ps(yp.add(j + 4));

                let rxy0 = _mm_add_ps(vxy, vx0);
                let ryy0 = _mm_add_ps(vyy, vy0);
                let rxy1 = _mm_add_ps(vxy, vx1);
                let ryy1 = _mm_add_ps(vyy, vy1);

                // 1-step NR reciprocal (~23-bit precision).
                let inv0 = _mm_rcp_ps(ryy0);
                let inv0 = _mm_mul_ps(inv0, _mm_sub_ps(two, _mm_mul_ps(ryy0, inv0)));
                let inv1 = _mm_rcp_ps(ryy1);
                let inv1 = _mm_mul_ps(inv1, _mm_sub_ps(two, _mm_mul_ps(ryy1, inv1)));

                let s0 = _mm_mul_ps(_mm_mul_ps(rxy0, rxy0), inv0);
                let s1 = _mm_mul_ps(_mm_mul_ps(rxy1, rxy1), inv1);

                let m0 = _mm_cmpgt_ps(s0, best_s0);
                let m1 = _mm_cmpgt_ps(s1, best_s1);
                best_s0 = _mm_or_ps(_mm_and_ps(m0, s0), _mm_andnot_ps(m0, best_s0));
                let m0i = _mm_castps_si128(m0);
                best_i0 = _mm_or_si128(_mm_and_si128(m0i, cur_i0), _mm_andnot_si128(m0i, best_i0));
                best_s1 = _mm_or_ps(_mm_and_ps(m1, s1), _mm_andnot_ps(m1, best_s1));
                let m1i = _mm_castps_si128(m1);
                best_i1 = _mm_or_si128(_mm_and_si128(m1i, cur_i1), _mm_andnot_si128(m1i, best_i1));
            }
            cur_i0 = _mm_add_epi32(cur_i0, idx_step);
            cur_i1 = _mm_add_epi32(cur_i1, idx_step);
            j += 8;
        }
        let gt = _mm_cmpgt_ps(best_s1, best_s0);
        let best_s = _mm_or_ps(_mm_and_ps(gt, best_s1), _mm_andnot_ps(gt, best_s0));
        let gti = _mm_castps_si128(gt);
        let best_i = _mm_or_si128(_mm_and_si128(gti, best_i1), _mm_andnot_si128(gti, best_i0));
        let mut s_arr = [0.0f32; 4];
        let mut i_arr = [0i32; 4];
        // SAFETY: fixed 4-element arrays.
        unsafe {
            _mm_storeu_ps(s_arr.as_mut_ptr(), best_s);
            _mm_storeu_si128(i_arr.as_mut_ptr() as *mut __m128i, best_i);
        }
        let mut best_score = s_arr[0];
        let mut best_id = i_arr[0] as usize;
        for lane in 1..4 {
            let sc = s_arr[lane];
            let id = i_arr[lane] as usize;
            if sc > best_score || (sc == best_score && id < best_id) {
                best_score = sc;
                best_id = id;
            }
        }
        debug_assert!(best_id < iy.len());
        // SAFETY: `best_id < n <= n_pad`.
        unsafe {
            cur_xy += *xp.add(best_id);
            cur_yy += *yp.add(best_id);
            *yp.add(best_id) += 2.0;
        }
        iy[best_id] += 1;
    }
    *xy = cur_xy;
    *yy = cur_yy;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pvq_search_sse2(
    x: &[f32],
    y: &mut [f32],
    iy: &mut [i32],
    n: usize,
    xy: &mut f32,
    yy: &mut f32,
    pulses_left: i32,
) {
    if (n & 7) == 0 {
        // SAFETY: `x.len() >= n`, `y.len() >= n`, `n % 8 == 0`.
        unsafe { pvq_search_sse2_aligned8(x.as_ptr(), y.as_mut_ptr(), &mut iy[..n], n, xy, yy, pulses_left) };
        return;
    }
    let n_pad = (n + 7) & !7;
    let mut x_pad = [0.0f32; 176];
    let mut y_pad = [0.0f32; 176];
    x_pad[..n].copy_from_slice(&x[..n]);
    y_pad[..n].copy_from_slice(&y[..n]);
    x_pad[n..n_pad].fill(1.0);
    y_pad[n..n_pad].fill(-1.0e20);
    // SAFETY: `n_pad <= 176`, `n_pad % 8 == 0`.
    unsafe {
        pvq_search_sse2_aligned8(
            x_pad.as_ptr(),
            y_pad.as_mut_ptr(),
            &mut iy[..n],
            n_pad,
            xy,
            yy,
            pulses_left,
        )
    };
    y[..n].copy_from_slice(&y_pad[..n]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scale_i32_to_f32_sse2(iy: *const i32, x: *mut f32, n: usize, g: f32) {
    use core::arch::x86_64::*;

    let vg = _mm_set1_ps(g);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = _mm_cvtepi32_ps(_mm_loadu_si128(iy.add(i) as *const __m128i));
            let v1 = _mm_cvtepi32_ps(_mm_loadu_si128(iy.add(i + 4) as *const __m128i));
            _mm_storeu_ps(x.add(i), _mm_mul_ps(v0, vg));
            _mm_storeu_ps(x.add(i + 4), _mm_mul_ps(v1, vg));
        }
        i += 8;
    }
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let v = _mm_cvtepi32_ps(_mm_loadu_si128(iy.add(i) as *const __m128i));
            _mm_storeu_ps(x.add(i), _mm_mul_ps(v, vg));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *x.add(i) = g * (*iy.add(i) as f32);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn exp_rotation1_strided_sse2(x: *mut f32, len: usize, stride: usize, c: f32, s: f32) {
    use core::arch::x86_64::*;

    let vc = _mm_set1_ps(c);
    let vs = _mm_set1_ps(s);
    let end = len - stride;
    let mut i = 0usize;
    while i + 4 <= end {
        // SAFETY: `stride >= 4` guarantees disjoint 4-lane pairs.
        unsafe {
            let x1 = _mm_loadu_ps(x.add(i));
            let x2 = _mm_loadu_ps(x.add(i + stride));
            let y2 = _mm_add_ps(_mm_mul_ps(vc, x2), _mm_mul_ps(vs, x1));
            let y1 = _mm_sub_ps(_mm_mul_ps(vc, x1), _mm_mul_ps(vs, x2));
            _mm_storeu_ps(x.add(i + stride), y2);
            _mm_storeu_ps(x.add(i), y1);
        }
        i += 4;
    }
    while i < end {
        // SAFETY: `i + stride < len`.
        unsafe {
            let x1 = *x.add(i);
            let x2 = *x.add(i + stride);
            *x.add(i + stride) = c * x2 + s * x1;
            *x.add(i) = c * x1 - s * x2;
        }
        i += 1;
    }
    if len > 2 * stride {
        let mut j = len - 2 * stride;
        while j >= 4 {
            j -= 4;
            // SAFETY: `stride >= 4`, `j + stride + 4 <= len - stride`.
            unsafe {
                let x1 = _mm_loadu_ps(x.add(j));
                let x2 = _mm_loadu_ps(x.add(j + stride));
                let y2 = _mm_add_ps(_mm_mul_ps(vc, x2), _mm_mul_ps(vs, x1));
                let y1 = _mm_sub_ps(_mm_mul_ps(vc, x1), _mm_mul_ps(vs, x2));
                _mm_storeu_ps(x.add(j + stride), y2);
                _mm_storeu_ps(x.add(j), y1);
            }
        }
        while j > 0 {
            j -= 1;
            // SAFETY: `j + stride < len`.
            unsafe {
                let x1 = *x.add(j);
                let x2 = *x.add(j + stride);
                *x.add(j + stride) = c * x2 + s * x1;
                *x.add(j) = c * x1 - s * x2;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn deemphasis_stereo_sse2(
    src0: *const f32,
    src1: *const f32,
    pcm: *mut f32,
    n: usize,
    m0: &mut f32,
    m1: &mut f32,
    alpha: f32,
    inv_scale: f32,
) {
    use core::arch::x86_64::*;

    let a2 = alpha * alpha;
    let a3 = a2 * alpha;
    let va = _mm_set1_ps(alpha);
    let va2 = _mm_set1_ps(a2);
    let vinv = _mm_set1_ps(inv_scale);
    let powers = _mm_setr_ps(1.0, alpha, a2, a3);

    let mut s0_mem = *m0;
    let mut s1_mem = *m1;
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and `pcm.len() >= 2 * n`.
        unsafe {
            let x0 = _mm_loadu_ps(src0.add(i));
            let x1 = _mm_loadu_ps(src1.add(i));

            let x0_s1 = _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(x0)));
            let x1_s1 = _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(x1)));
            let t0 = _mm_add_ps(x0, _mm_mul_ps(va, x0_s1));
            let t1 = _mm_add_ps(x1, _mm_mul_ps(va, x1_s1));

            let t0_s2 = _mm_castsi128_ps(_mm_slli_si128::<8>(_mm_castps_si128(t0)));
            let t1_s2 = _mm_castsi128_ps(_mm_slli_si128::<8>(_mm_castps_si128(t1)));
            let p0 = _mm_add_ps(t0, _mm_mul_ps(va2, t0_s2));
            let p1 = _mm_add_ps(t1, _mm_mul_ps(va2, t1_s2));

            let y0 = _mm_add_ps(p0, _mm_mul_ps(_mm_set1_ps(s0_mem), powers));
            let y1 = _mm_add_ps(p1, _mm_mul_ps(_mm_set1_ps(s1_mem), powers));

            s0_mem = alpha * _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(y0, y0));
            s1_mem = alpha * _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(y1, y1));

            let o0 = _mm_mul_ps(y0, vinv);
            let o1 = _mm_mul_ps(y1, vinv);
            _mm_storeu_ps(pcm.add(2 * i), _mm_unpacklo_ps(o0, o1));
            _mm_storeu_ps(pcm.add(2 * i + 4), _mm_unpackhi_ps(o0, o1));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let t0 = *src0.add(i) + s0_mem;
            let t1 = *src1.add(i) + s1_mem;
            s0_mem = alpha * t0;
            s1_mem = alpha * t1;
            *pcm.add(2 * i) = t0 * inv_scale;
            *pcm.add(2 * i + 1) = t1 * inv_scale;
        }
        i += 1;
    }
    *m0 = s0_mem;
    *m1 = s1_mem;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn preemphasis_stereo_sse2(
    pcm: *const f32,
    in0: *mut f32,
    in1: *mut f32,
    pre0: *mut f32,
    pre1: *mut f32,
    n: usize,
    mem0: &mut f32,
    mem1: &mut f32,
    scale: f32,
    alpha: f32,
    clip: bool,
) -> bool {
    use core::arch::x86_64::*;

    let vscale = _mm_set1_ps(scale);
    let vneg_a = _mm_set1_ps(-alpha);
    let vmin = _mm_set1_ps(-65536.0);
    let vmax = _mm_set1_ps(65536.0);
    let exp_mask = _mm_set1_epi32(0x7F80_0000);
    let abs_mask = _mm_set1_epi32(0x7FFF_FFFF);

    let mut m0 = *mem0;
    let mut m1 = *mem1;
    let mut nz_bits = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and `pcm.len() >= 2 * n`.
        unsafe {
            let lo = _mm_loadu_ps(pcm.add(2 * i));
            let hi = _mm_loadu_ps(pcm.add(2 * i + 4));
            let mut x0 = _mm_mul_ps(_mm_shuffle_ps::<0x88>(lo, hi), vscale);
            let mut x1 = _mm_mul_ps(_mm_shuffle_ps::<0xDD>(lo, hi), vscale);

            // Cleanse NaN/Inf BEFORE min/max clamp!
            let b0 = _mm_and_si128(_mm_castps_si128(x0), exp_mask);
            let b1 = _mm_and_si128(_mm_castps_si128(x1), exp_mask);
            let fin0 = _mm_cmplt_epi32(b0, exp_mask);
            let fin1 = _mm_cmplt_epi32(b1, exp_mask);
            x0 = _mm_and_ps(x0, _mm_castsi128_ps(fin0));
            x1 = _mm_and_ps(x1, _mm_castsi128_ps(fin1));

            if clip {
                x0 = _mm_min_ps(_mm_max_ps(x0, vmin), vmax);
                x1 = _mm_min_ps(_mm_max_ps(x1, vmin), vmax);
            }

            let nx0 = _mm_mul_ps(x0, vneg_a);
            let nx1 = _mm_mul_ps(x1, vneg_a);
            let d0 = _mm_or_ps(
                _mm_set_ss(m0),
                _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(nx0))),
            );
            let d1 = _mm_or_ps(
                _mm_set_ss(m1),
                _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(nx1))),
            );
            m0 = _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(nx0, nx0));
            m1 = _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(nx1, nx1));

            let y0 = _mm_add_ps(x0, d0);
            let y1 = _mm_add_ps(x1, d1);
            _mm_storeu_ps(in0.add(i), y0);
            _mm_storeu_ps(in1.add(i), y1);
            _mm_storeu_ps(pre0.add(i), y0);
            _mm_storeu_ps(pre1.add(i), y1);

            let yb0 = _mm_and_si128(_mm_castps_si128(y0), abs_mask);
            let yb1 = _mm_and_si128(_mm_castps_si128(y1), abs_mask);
            nz_bits = _mm_or_si128(nz_bits, _mm_or_si128(yb0, yb1));
        }
        i += 4;
    }

    let mut nz_arr = [0i32; 4];
    // SAFETY: fixed 4-element array.
    unsafe {
        _mm_storeu_si128(nz_arr.as_mut_ptr() as *mut __m128i, nz_bits);
    }
    let mut silence = (nz_arr[0] | nz_arr[1] | nz_arr[2] | nz_arr[3]) == 0;
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let mut x0 = *pcm.add(2 * i) * scale;
            let mut x1 = *pcm.add(2 * i + 1) * scale;
            if !x0.is_finite() {
                x0 = 0.0;
            }
            if !x1.is_finite() {
                x1 = 0.0;
            }
            if clip {
                x0 = x0.clamp(-65536.0, 65536.0);
                x1 = x1.clamp(-65536.0, 65536.0);
            }
            let y0 = x0 + m0;
            let y1 = x1 + m1;
            m0 = -alpha * x0;
            m1 = -alpha * x1;
            *in0.add(i) = y0;
            *in1.add(i) = y1;
            *pre0.add(i) = y0;
            *pre1.add(i) = y1;
            if y0 != 0.0 || y1 != 0.0 {
                silence = false;
            }
        }
        i += 1;
    }
    *mem0 = m0;
    *mem1 = m1;
    silence
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn load_2cpx_sse2(a: *const f32, b: *const f32) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees `a[..2]` and `b[..2]` are in bounds; `_mm_loadl_epi64` is unaligned.
    unsafe {
        let lo = _mm_loadl_epi64(a as *const __m128i);
        let hi = _mm_loadl_epi64(b as *const __m128i);
        _mm_castsi128_ps(_mm_unpacklo_epi64(lo, hi))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn store_2cpx_sse2(a: *mut f32, b: *mut f32, v: core::arch::x86_64::__m128) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees `a[..2]` and `b[..2]` are in bounds; `_mm_storel_epi64` is unaligned.
    unsafe {
        let vi = _mm_castps_si128(v);
        _mm_storel_epi64(a as *mut __m128i, vi);
        _mm_storel_epi64(b as *mut __m128i, _mm_srli_si128::<8>(vi));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fft_bfly5_m1_sse2<const INV: bool>(p: *mut f32, ya: Cpx, yb: Cpx, n: usize) {
    use core::arch::x86_64::*;

    let ya_i = if INV { -ya.i } else { ya.i };
    let yb_i = if INV { -yb.i } else { yb.i };
    let vyar = _mm_set1_ps(ya.r);
    let vybr = _mm_set1_ps(yb.r);
    let vyai = _mm_setr_ps(ya_i, -ya_i, ya_i, -ya_i);
    let vybi = _mm_setr_ps(yb_i, -yb_i, yb_i, -yb_i);

    let mut k = 0usize;
    while k + 2 <= n {
        // SAFETY: `k + 2 <= n` => `10*k .. 10*k + 20` floats are in bounds.
        unsafe {
            let b0 = p.add(10 * k);
            let b1 = b0.add(10);
            let s0 = load_2cpx_sse2(b0, b1);
            let s1 = load_2cpx_sse2(b0.add(2), b1.add(2));
            let s2 = load_2cpx_sse2(b0.add(4), b1.add(4));
            let s3 = load_2cpx_sse2(b0.add(6), b1.add(6));
            let s4 = load_2cpx_sse2(b0.add(8), b1.add(8));

            let s7 = _mm_add_ps(s1, s4);
            let s10 = _mm_sub_ps(s1, s4);
            let s8 = _mm_add_ps(s2, s3);
            let s9 = _mm_sub_ps(s2, s3);

            let out0 = _mm_add_ps(_mm_add_ps(s0, s7), s8);
            let s5 = _mm_add_ps(_mm_add_ps(s0, _mm_mul_ps(vyar, s7)), _mm_mul_ps(vybr, s8));
            let s11 = _mm_add_ps(_mm_add_ps(s0, _mm_mul_ps(vybr, s7)), _mm_mul_ps(vyar, s8));

            let s10_sw = _mm_shuffle_ps::<0xB1>(s10, s10);
            let s9_sw = _mm_shuffle_ps::<0xB1>(s9, s9);
            let s6 = _mm_add_ps(_mm_mul_ps(s10_sw, vyai), _mm_mul_ps(s9_sw, vybi));
            let s12 = _mm_sub_ps(_mm_mul_ps(s9_sw, vyai), _mm_mul_ps(s10_sw, vybi));

            store_2cpx_sse2(b0, b1, out0);
            store_2cpx_sse2(b0.add(2), b1.add(2), _mm_sub_ps(s5, s6));
            store_2cpx_sse2(b0.add(8), b1.add(8), _mm_add_ps(s5, s6));
            store_2cpx_sse2(b0.add(4), b1.add(4), _mm_add_ps(s11, s12));
            store_2cpx_sse2(b0.add(6), b1.add(6), _mm_sub_ps(s11, s12));
        }
        k += 2;
    }
    if k < n {
        // SAFETY: `k < n`, remaining 5 `Cpx` elements.
        let tail = unsafe { core::slice::from_raw_parts_mut((p as *mut Cpx).add(5 * k), 5) };
        fft_bfly5_m1_scalar::<INV>(tail, ya, yb, 1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fft_bfly3_m5_sse2<const INV: bool>(p: *mut f32, tw1: &[Cpx; 5], tw2: &[Cpx; 5], epi3_i: f32, n: usize) {
    use core::arch::x86_64::*;

    let half = _mm_set1_ps(0.5);
    let epi = if INV { -epi3_i } else { epi3_i };
    let vepi = _mm_setr_ps(epi, -epi, epi, -epi);

    let mut w1r = [_mm_setzero_ps(); 5];
    let mut w1i = [_mm_setzero_ps(); 5];
    let mut w2r = [_mm_setzero_ps(); 5];
    let mut w2i = [_mm_setzero_ps(); 5];
    for j in 1..5 {
        w1r[j] = _mm_set1_ps(tw1[j].r);
        w2r[j] = _mm_set1_ps(tw2[j].r);
        let a1 = if INV { tw1[j].i } else { -tw1[j].i };
        let a2 = if INV { tw2[j].i } else { -tw2[j].i };
        w1i[j] = _mm_setr_ps(a1, -a1, a1, -a1);
        w2i[j] = _mm_setr_ps(a2, -a2, a2, -a2);
    }

    let mut k = 0usize;
    while k + 2 <= n {
        // SAFETY: `k + 2 <= n` => `30*k .. 30*k + 60` floats in bounds.
        unsafe {
            let b0 = p.add(30 * k);
            let b1 = b0.add(30);
            {
                let f0 = load_2cpx_sse2(b0, b1);
                let s1 = load_2cpx_sse2(b0.add(10), b1.add(10));
                let s2 = load_2cpx_sse2(b0.add(20), b1.add(20));
                let s3 = _mm_add_ps(s1, s2);
                let s0 = _mm_sub_ps(s1, s2);
                let fm = _mm_sub_ps(f0, _mm_mul_ps(half, s3));
                let rot = _mm_mul_ps(_mm_shuffle_ps::<0xB1>(s0, s0), vepi);
                store_2cpx_sse2(b0, b1, _mm_add_ps(f0, s3));
                store_2cpx_sse2(b0.add(10), b1.add(10), _mm_sub_ps(fm, rot));
                store_2cpx_sse2(b0.add(20), b1.add(20), _mm_add_ps(fm, rot));
            }
            for j in 1..5 {
                let off = 2 * j;
                let f0 = load_2cpx_sse2(b0.add(off), b1.add(off));
                let c1 = load_2cpx_sse2(b0.add(10 + off), b1.add(10 + off));
                let c2 = load_2cpx_sse2(b0.add(20 + off), b1.add(20 + off));
                let s1 = _mm_add_ps(
                    _mm_mul_ps(c1, w1r[j]),
                    _mm_mul_ps(_mm_shuffle_ps::<0xB1>(c1, c1), w1i[j]),
                );
                let s2 = _mm_add_ps(
                    _mm_mul_ps(c2, w2r[j]),
                    _mm_mul_ps(_mm_shuffle_ps::<0xB1>(c2, c2), w2i[j]),
                );
                let s3 = _mm_add_ps(s1, s2);
                let s0 = _mm_sub_ps(s1, s2);
                let fm = _mm_sub_ps(f0, _mm_mul_ps(half, s3));
                let rot = _mm_mul_ps(_mm_shuffle_ps::<0xB1>(s0, s0), vepi);
                store_2cpx_sse2(b0.add(off), b1.add(off), _mm_add_ps(f0, s3));
                store_2cpx_sse2(b0.add(10 + off), b1.add(10 + off), _mm_sub_ps(fm, rot));
                store_2cpx_sse2(b0.add(20 + off), b1.add(20 + off), _mm_add_ps(fm, rot));
            }
        }
        k += 2;
    }
    if k < n {
        // SAFETY: `k < n`, remaining 15 `Cpx` elements.
        let tail = unsafe { core::slice::from_raw_parts_mut((p as *mut Cpx).add(15 * k), 15) };
        fft_bfly3_m5_scalar::<INV>(tail, tw1, tw2, epi3_i, 1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fft_bfly2_sse2<const INV: bool>(p: *mut f32, tw1: *const f32, m: usize, n: usize) {
    use core::arch::x86_64::*;

    let sign_mul = if INV {
        _mm_setr_ps(1.0, -1.0, 1.0, -1.0)
    } else {
        _mm_setr_ps(-1.0, 1.0, -1.0, 1.0)
    };
    let chunk_f32 = 4 * m;
    for chunk in 0..n {
        // SAFETY: `chunk < n`, caller verified `fout.len() >= 2 * m * n`.
        let p0 = unsafe { p.add(chunk * chunk_f32) };
        let p1 = unsafe { p0.add(2 * m) };
        let mut j = 0usize;
        while j + 2 <= m {
            // SAFETY: `j + 2 <= m`.
            unsafe {
                let off = 2 * j;
                let a = _mm_loadu_ps(p0.add(off));
                let b = _mm_loadu_ps(p1.add(off));
                let w = _mm_loadu_ps(tw1.add(off));
                let wr = _mm_shuffle_ps::<0xA0>(w, w);
                let wi = _mm_mul_ps(_mm_shuffle_ps::<0xF5>(w, w), sign_mul);
                let t = _mm_add_ps(_mm_mul_ps(b, wr), _mm_mul_ps(_mm_shuffle_ps::<0xB1>(b, b), wi));
                _mm_storeu_ps(p0.add(off), _mm_add_ps(a, t));
                _mm_storeu_ps(p1.add(off), _mm_sub_ps(a, t));
            }
            j += 2;
        }
        if j < m {
            // SAFETY: `j < m`.
            unsafe {
                let off = 2 * j;
                let (ar, ai) = (*p0.add(off), *p0.add(off + 1));
                let (br, bi) = (*p1.add(off), *p1.add(off + 1));
                let (wr, wi) = (*tw1.add(off), *tw1.add(off + 1));
                let (tr, ti) = if INV {
                    (br * wr + bi * wi, bi * wr - br * wi)
                } else {
                    (br * wr - bi * wi, br * wi + bi * wr)
                };
                *p0.add(off) = ar + tr;
                *p0.add(off + 1) = ai + ti;
                *p1.add(off) = ar - tr;
                *p1.add(off + 1) = ai - ti;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fft_bfly4_sse2<const INV: bool>(
    p: *mut f32,
    tw1: *const f32,
    tw2: *const f32,
    tw3: *const f32,
    m: usize,
    n: usize,
) {
    use core::arch::x86_64::*;

    let sign_mul = if INV {
        _mm_setr_ps(1.0, -1.0, 1.0, -1.0)
    } else {
        _mm_setr_ps(-1.0, 1.0, -1.0, 1.0)
    };
    let sign_rot = if INV {
        _mm_setr_ps(-1.0, 1.0, -1.0, 1.0)
    } else {
        _mm_setr_ps(1.0, -1.0, 1.0, -1.0)
    };
    let chunk_f32 = 8 * m;
    for chunk in 0..n {
        // SAFETY: `chunk < n`, caller verified `fout.len() >= 4 * m * n`.
        let p0 = unsafe { p.add(chunk * chunk_f32) };
        let p1 = unsafe { p0.add(2 * m) };
        let p2 = unsafe { p0.add(4 * m) };
        let p3 = unsafe { p0.add(6 * m) };
        let mut j = 0usize;
        while j + 2 <= m {
            // SAFETY: `j + 2 <= m`.
            unsafe {
                let off = 2 * j;
                let c1 = _mm_loadu_ps(p1.add(off));
                let c2 = _mm_loadu_ps(p2.add(off));
                let c3 = _mm_loadu_ps(p3.add(off));
                let w1 = _mm_loadu_ps(tw1.add(off));
                let w2 = _mm_loadu_ps(tw2.add(off));
                let w3 = _mm_loadu_ps(tw3.add(off));

                let s0 = _mm_add_ps(
                    _mm_mul_ps(c1, _mm_shuffle_ps::<0xA0>(w1, w1)),
                    _mm_mul_ps(
                        _mm_shuffle_ps::<0xB1>(c1, c1),
                        _mm_mul_ps(_mm_shuffle_ps::<0xF5>(w1, w1), sign_mul),
                    ),
                );
                let s1 = _mm_add_ps(
                    _mm_mul_ps(c2, _mm_shuffle_ps::<0xA0>(w2, w2)),
                    _mm_mul_ps(
                        _mm_shuffle_ps::<0xB1>(c2, c2),
                        _mm_mul_ps(_mm_shuffle_ps::<0xF5>(w2, w2), sign_mul),
                    ),
                );
                let s2 = _mm_add_ps(
                    _mm_mul_ps(c3, _mm_shuffle_ps::<0xA0>(w3, w3)),
                    _mm_mul_ps(
                        _mm_shuffle_ps::<0xB1>(c3, c3),
                        _mm_mul_ps(_mm_shuffle_ps::<0xF5>(w3, w3), sign_mul),
                    ),
                );

                let f0 = _mm_loadu_ps(p0.add(off));
                let s5 = _mm_sub_ps(f0, s1);
                let f0p = _mm_add_ps(f0, s1);
                let s3 = _mm_add_ps(s0, s2);
                let s4 = _mm_sub_ps(s0, s2);
                let rot = _mm_mul_ps(_mm_shuffle_ps::<0xB1>(s4, s4), sign_rot);

                _mm_storeu_ps(p0.add(off), _mm_add_ps(f0p, s3));
                _mm_storeu_ps(p2.add(off), _mm_sub_ps(f0p, s3));
                _mm_storeu_ps(p1.add(off), _mm_add_ps(s5, rot));
                _mm_storeu_ps(p3.add(off), _mm_sub_ps(s5, rot));
            }
            j += 2;
        }
        if j < m {
            // SAFETY: `j < m`.
            unsafe {
                let off = 2 * j;
                let (c1r, c1i) = (*p1.add(off), *p1.add(off + 1));
                let (c2r, c2i) = (*p2.add(off), *p2.add(off + 1));
                let (c3r, c3i) = (*p3.add(off), *p3.add(off + 1));
                let (w1r, w1i) = (*tw1.add(off), *tw1.add(off + 1));
                let (w2r, w2i) = (*tw2.add(off), *tw2.add(off + 1));
                let (w3r, w3i) = (*tw3.add(off), *tw3.add(off + 1));
                let (s0r, s0i, s1r, s1i, s2r, s2i) = if INV {
                    (
                        c1r * w1r + c1i * w1i,
                        c1i * w1r - c1r * w1i,
                        c2r * w2r + c2i * w2i,
                        c2i * w2r - c2r * w2i,
                        c3r * w3r + c3i * w3i,
                        c3i * w3r - c3r * w3i,
                    )
                } else {
                    (
                        c1r * w1r - c1i * w1i,
                        c1r * w1i + c1i * w1r,
                        c2r * w2r - c2i * w2i,
                        c2r * w2i + c2i * w2r,
                        c3r * w3r - c3i * w3i,
                        c3r * w3i + c3i * w3r,
                    )
                };
                let (f0r, f0i) = (*p0.add(off), *p0.add(off + 1));
                let (s5r, s5i) = (f0r - s1r, f0i - s1i);
                let (f0pr, f0pi) = (f0r + s1r, f0i + s1i);
                let (s3r, s3i) = (s0r + s2r, s0i + s2i);
                let (s4r, s4i) = (s0r - s2r, s0i - s2i);
                *p0.add(off) = f0pr + s3r;
                *p0.add(off + 1) = f0pi + s3i;
                *p2.add(off) = f0pr - s3r;
                *p2.add(off + 1) = f0pi - s3i;
                if INV {
                    *p1.add(off) = s5r - s4i;
                    *p1.add(off + 1) = s5i + s4r;
                    *p3.add(off) = s5r + s4i;
                    *p3.add(off + 1) = s5i - s4r;
                } else {
                    *p1.add(off) = s5r + s4i;
                    *p1.add(off + 1) = s5i - s4r;
                    *p3.add(off) = s5r - s4i;
                    *p3.add(off + 1) = s5i + s4r;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn cpx_mul_in_place_sse2(f: *mut f32, rot: *const f32, n: usize) {
    use core::arch::x86_64::*;
    let sign_mul = _mm_setr_ps(-1.0, 1.0, -1.0, 1.0);
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n`.
        unsafe {
            let off = 2 * i;
            let c = _mm_loadu_ps(f.add(off));
            let w = _mm_loadu_ps(rot.add(off));
            let wr = _mm_shuffle_ps::<0xA0>(w, w);
            let wi = _mm_mul_ps(_mm_shuffle_ps::<0xF5>(w, w), sign_mul);
            let res = _mm_add_ps(_mm_mul_ps(c, wr), _mm_mul_ps(_mm_shuffle_ps::<0xB1>(c, c), wi));
            _mm_storeu_ps(f.add(off), res);
        }
        i += 2;
    }
    if i < n {
        // SAFETY: `i < n`.
        unsafe {
            let off = 2 * i;
            let (re, im) = (*f.add(off), *f.add(off + 1));
            let (wr, wi) = (*rot.add(off), *rot.add(off + 1));
            *f.add(off) = re * wr - im * wi;
            *f.add(off + 1) = im * wr + re * wi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn copy_f32_sse2(dst: *mut f32, src: *const f32, n: usize) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = _mm_loadu_ps(src.add(i));
            let v1 = _mm_loadu_ps(src.add(i + 4));
            _mm_storeu_ps(dst.add(i), v0);
            _mm_storeu_ps(dst.add(i + 4), v1);
        }
        i += 8;
    }
    if i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe { _mm_storeu_ps(dst.add(i), _mm_loadu_ps(src.add(i))) };
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn hadamard_deinterleave_sse2(x: *mut f32, tmp: *mut f32, n0: usize, stride: usize, hadamard: bool) {
    use core::arch::x86_64::*;

    let n = n0 * stride;
    if stride == 4 {
        let (r0, r1, r2, r3) = if hadamard {
            (3 * n0, 0, 2 * n0, n0)
        } else {
            (0, n0, 2 * n0, 3 * n0)
        };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let v0 = _mm_loadu_ps(x.add(4 * j));
                let v1 = _mm_loadu_ps(x.add(4 * j + 4));
                let v2 = _mm_loadu_ps(x.add(4 * j + 8));
                let v3 = _mm_loadu_ps(x.add(4 * j + 12));
                let t0 = _mm_unpacklo_ps(v0, v1);
                let t1 = _mm_unpackhi_ps(v0, v1);
                let t2 = _mm_unpacklo_ps(v2, v3);
                let t3 = _mm_unpackhi_ps(v2, v3);
                _mm_storeu_ps(tmp.add(r0 + j), _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(tmp.add(r1 + j), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(tmp.add(r2 + j), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(tmp.add(r3 + j), _mm_movehl_ps(t3, t1));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *tmp.add(r0 + j) = *x.add(4 * j);
                *tmp.add(r1 + j) = *x.add(4 * j + 1);
                *tmp.add(r2 + j) = *x.add(4 * j + 2);
                *tmp.add(r3 + j) = *x.add(4 * j + 3);
            }
            j += 1;
        }
    } else {
        let (r0, r1) = if hadamard { (n0, 0) } else { (0, n0) };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let lo = _mm_loadu_ps(x.add(2 * j));
                let hi = _mm_loadu_ps(x.add(2 * j + 4));
                _mm_storeu_ps(tmp.add(r0 + j), _mm_shuffle_ps::<0x88>(lo, hi));
                _mm_storeu_ps(tmp.add(r1 + j), _mm_shuffle_ps::<0xDD>(lo, hi));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *tmp.add(r0 + j) = *x.add(2 * j);
                *tmp.add(r1 + j) = *x.add(2 * j + 1);
            }
            j += 1;
        }
    }
    // SAFETY: `x` and `tmp` have length >= `n`.
    unsafe { copy_f32_sse2(x, tmp, n) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn hadamard_interleave_sse2(x: *mut f32, tmp: *mut f32, n0: usize, stride: usize, hadamard: bool) {
    use core::arch::x86_64::*;

    let n = n0 * stride;
    // SAFETY: `x` and `tmp` have length >= `n`.
    unsafe { copy_f32_sse2(tmp, x, n) };
    if stride == 4 {
        let (r0, r1, r2, r3) = if hadamard {
            (3 * n0, 0, 2 * n0, n0)
        } else {
            (0, n0, 2 * n0, 3 * n0)
        };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let v0 = _mm_loadu_ps(tmp.add(r0 + j));
                let v1 = _mm_loadu_ps(tmp.add(r1 + j));
                let v2 = _mm_loadu_ps(tmp.add(r2 + j));
                let v3 = _mm_loadu_ps(tmp.add(r3 + j));
                let t0 = _mm_unpacklo_ps(v0, v1);
                let t1 = _mm_unpackhi_ps(v0, v1);
                let t2 = _mm_unpacklo_ps(v2, v3);
                let t3 = _mm_unpackhi_ps(v2, v3);
                _mm_storeu_ps(x.add(4 * j), _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(x.add(4 * j + 4), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(x.add(4 * j + 8), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(x.add(4 * j + 12), _mm_movehl_ps(t3, t1));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *x.add(4 * j) = *tmp.add(r0 + j);
                *x.add(4 * j + 1) = *tmp.add(r1 + j);
                *x.add(4 * j + 2) = *tmp.add(r2 + j);
                *x.add(4 * j + 3) = *tmp.add(r3 + j);
            }
            j += 1;
        }
    } else {
        let (r0, r1) = if hadamard { (n0, 0) } else { (0, n0) };
        let mut j = 0usize;
        while j + 4 <= n0 {
            // SAFETY: `j + 4 <= n0`.
            unsafe {
                let v0 = _mm_loadu_ps(tmp.add(r0 + j));
                let v1 = _mm_loadu_ps(tmp.add(r1 + j));
                _mm_storeu_ps(x.add(2 * j), _mm_unpacklo_ps(v0, v1));
                _mm_storeu_ps(x.add(2 * j + 4), _mm_unpackhi_ps(v0, v1));
            }
            j += 4;
        }
        while j < n0 {
            // SAFETY: `j < n0`.
            unsafe {
                *x.add(2 * j) = *tmp.add(r0 + j);
                *x.add(2 * j + 1) = *tmp.add(r1 + j);
            }
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn silk_resampler_fir12_sse2(
    out: &mut [i16],
    buf: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> usize {
    use core::arch::x86_64::*;

    let bp = buf.as_ptr();
    let op = out.as_mut_ptr();
    let out_len = out.len();
    let ones = _mm_set1_epi32(1);
    let mut count = 0usize;
    let mut index_q16 = 0i32;
    let inc = index_increment_q16;
    let limit4 = max_index_q16 - 3 * inc;

    while index_q16 < limit4 && count + 4 <= out_len {
        let idx0 = index_q16;
        let idx1 = idx0 + inc;
        let idx2 = idx1 + inc;
        let idx3 = idx2 + inc;
        index_q16 = idx3 + inc;

        let ti0 = (((idx0 & 0xFFFF) * 12) >> 16) as usize;
        let ti1 = (((idx1 & 0xFFFF) * 12) >> 16) as usize;
        let ti2 = (((idx2 & 0xFFFF) * 12) >> 16) as usize;
        let ti3 = (((idx3 & 0xFFFF) * 12) >> 16) as usize;

        // SAFETY: `idx3 < max_index_q16` => `(idx3 >> 16) + 8 <= buf.len()`; `count + 4 <= out_len`; `ti* < 12`.
        unsafe {
            let m0 = _mm_madd_epi16(
                _mm_loadu_si128(bp.add((idx0 >> 16) as usize) as *const __m128i),
                _mm_loadu_si128(FIR12_FULL[ti0].as_ptr() as *const __m128i),
            );
            let m1 = _mm_madd_epi16(
                _mm_loadu_si128(bp.add((idx1 >> 16) as usize) as *const __m128i),
                _mm_loadu_si128(FIR12_FULL[ti1].as_ptr() as *const __m128i),
            );
            let m2 = _mm_madd_epi16(
                _mm_loadu_si128(bp.add((idx2 >> 16) as usize) as *const __m128i),
                _mm_loadu_si128(FIR12_FULL[ti2].as_ptr() as *const __m128i),
            );
            let m3 = _mm_madd_epi16(
                _mm_loadu_si128(bp.add((idx3 >> 16) as usize) as *const __m128i),
                _mm_loadu_si128(FIR12_FULL[ti3].as_ptr() as *const __m128i),
            );
            let s01 = _mm_add_epi32(_mm_unpacklo_epi32(m0, m1), _mm_unpackhi_epi32(m0, m1));
            let s23 = _mm_add_epi32(_mm_unpacklo_epi32(m2, m3), _mm_unpackhi_epi32(m2, m3));
            let res4 = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));
            // Overflow-safe exact `rshift_round(res4, 15) = ((res4 >> 14) + 1) >> 1`.
            let r4 = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<14>(res4), ones));
            _mm_storel_epi64(op.add(count) as *mut __m128i, _mm_packs_epi32(r4, r4));
        }
        count += 4;
    }
    while index_q16 < max_index_q16 {
        let ti = (((index_q16 & 0xFFFF) * 12) >> 16) as usize;
        let b = &buf[(index_q16 >> 16) as usize..];
        let f = &FIR12_FULL[ti];
        let mut res_q15 = smulbb(b[0] as i32, f[0] as i32);
        res_q15 = smlabb(res_q15, b[1] as i32, f[1] as i32);
        res_q15 = smlabb(res_q15, b[2] as i32, f[2] as i32);
        res_q15 = smlabb(res_q15, b[3] as i32, f[3] as i32);
        res_q15 = smlabb(res_q15, b[4] as i32, f[4] as i32);
        res_q15 = smlabb(res_q15, b[5] as i32, f[5] as i32);
        res_q15 = smlabb(res_q15, b[6] as i32, f[6] as i32);
        res_q15 = smlabb(res_q15, b[7] as i32, f[7] as i32);
        out[count] = sat16(rshift_round(res_q15, 15));
        count += 1;
        index_q16 += inc;
    }
    count
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn silk_pxq_gain_sat16_sse2(dst: *mut i16, src: *const i32, n: usize, gain_q10: i32) {
    use core::arch::x86_64::*;

    let ones = _mm_set1_epi32(1);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let m0 = smulww(*src.add(i), gain_q10);
            let m1 = smulww(*src.add(i + 1), gain_q10);
            let m2 = smulww(*src.add(i + 2), gain_q10);
            let m3 = smulww(*src.add(i + 3), gain_q10);
            let mv = _mm_setr_epi32(m0, m1, m2, m3);
            // Overflow-safe exact `rshift_round(m, 8) = ((m >> 7) + 1) >> 1`.
            let r4 = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<7>(mv), ones));
            _mm_storel_epi64(dst.add(i) as *mut __m128i, _mm_packs_epi32(r4, r4));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) = sat16(rshift_round(smulww(*src.add(i), gain_q10), 8));
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn silk_stereo_ms_to_lr_sat16_sse2(x1: *mut i16, x2: *mut i16, n: usize) {
    use core::arch::x86_64::*;

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let a = _mm_loadu_si128(x1.add(i) as *const __m128i);
            let b = _mm_loadu_si128(x2.add(i) as *const __m128i);
            _mm_storeu_si128(x1.add(i) as *mut __m128i, _mm_adds_epi16(a, b));
            _mm_storeu_si128(x2.add(i) as *mut __m128i, _mm_subs_epi16(a, b));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let a = *x1.add(i) as i32;
            let b = *x2.add(i) as i32;
            *x1.add(i) = sat16(a + b);
            *x2.add(i) = sat16(a - b);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn silk_lpc_analysis_sse2(out: *mut i16, input: *const i16, b_q12: *const i16, len: usize, d: usize) {
    use core::arch::x86_64::*;

    let ones = _mm_set1_epi32(1);
    let mut ix = d;
    if d == 16 {
        let mut rev = [0i16; 16];
        for (j, slot) in rev.iter_mut().enumerate() {
            // SAFETY: caller verified `b_q12.len() >= 16`.
            *slot = unsafe { *b_q12.add(15 - j) };
        }
        // SAFETY: fixed 16-element array.
        let (vb0, vb1) = unsafe {
            (
                _mm_loadu_si128(rev.as_ptr() as *const __m128i),
                _mm_loadu_si128(rev.as_ptr().add(8) as *const __m128i),
            )
        };
        while ix + 4 <= len {
            // SAFETY: `ix >= 16`, `ix + 4 <= len`.
            unsafe {
                let dot = |k: usize| -> __m128i {
                    let s0 = _mm_loadu_si128(input.add(ix + k - 16) as *const __m128i);
                    let s1 = _mm_loadu_si128(input.add(ix + k - 8) as *const __m128i);
                    _mm_add_epi32(_mm_madd_epi16(s0, vb0), _mm_madd_epi16(s1, vb1))
                };
                let (m0, m1, m2, m3) = (dot(0), dot(1), dot(2), dot(3));
                let s01 = _mm_add_epi32(_mm_unpacklo_epi32(m0, m1), _mm_unpackhi_epi32(m0, m1));
                let s23 = _mm_add_epi32(_mm_unpacklo_epi32(m2, m3), _mm_unpackhi_epi32(m2, m3));
                let pred4 = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));
                let in16 = _mm_loadl_epi64(input.add(ix) as *const __m128i);
                let in32 = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(_mm_setzero_si128(), in16));
                let diff4 = _mm_sub_epi32(_mm_slli_epi32::<12>(in32), pred4);
                let r4 = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<11>(diff4), ones));
                _mm_storel_epi64(out.add(ix) as *mut __m128i, _mm_packs_epi32(r4, r4));
            }
            ix += 4;
        }
    } else {
        // d == 10
        let mut rev = [0i16; 16];
        for (j, slot) in rev.iter_mut().enumerate().take(10) {
            // SAFETY: caller verified `b_q12.len() >= 10`.
            *slot = unsafe { *b_q12.add(9 - j) };
        }
        // SAFETY: fixed 16-element array.
        let (vb0, vb1) = unsafe {
            (
                _mm_loadu_si128(rev.as_ptr() as *const __m128i),
                _mm_loadu_si128(rev.as_ptr().add(8) as *const __m128i),
            )
        };
        // Guard `ix + 9 <= len` so loading 8 `i16`s from `input + ix + 3 - 2` (`ix + 1 .. ix + 9`) is strictly in bounds!
        while ix + 9 <= len {
            // SAFETY: `ix >= 10` and `ix + 9 <= len`.
            unsafe {
                let dot = |k: usize| -> __m128i {
                    let s0 = _mm_loadu_si128(input.add(ix + k - 10) as *const __m128i);
                    let s1 = _mm_loadu_si128(input.add(ix + k - 2) as *const __m128i);
                    _mm_add_epi32(_mm_madd_epi16(s0, vb0), _mm_madd_epi16(s1, vb1))
                };
                let (m0, m1, m2, m3) = (dot(0), dot(1), dot(2), dot(3));
                let s01 = _mm_add_epi32(_mm_unpacklo_epi32(m0, m1), _mm_unpackhi_epi32(m0, m1));
                let s23 = _mm_add_epi32(_mm_unpacklo_epi32(m2, m3), _mm_unpackhi_epi32(m2, m3));
                let pred4 = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));
                let in16 = _mm_loadl_epi64(input.add(ix) as *const __m128i);
                let in32 = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(_mm_setzero_si128(), in16));
                let diff4 = _mm_sub_epi32(_mm_slli_epi32::<12>(in32), pred4);
                let r4 = _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<11>(diff4), ones));
                _mm_storel_epi64(out.add(ix) as *mut __m128i, _mm_packs_epi32(r4, r4));
            }
            ix += 4;
        }
    }
    while ix < len {
        // SAFETY: `d <= ix < len`.
        unsafe {
            let mut pred = 0i32;
            for j in 0..d {
                pred = smlabb(pred, *input.add(ix - 1 - j) as i32, *b_q12.add(j) as i32);
            }
            let diff = ((((*input.add(ix) as i32) as u32) << 12) as i32).wrapping_sub(pred);
            *out.add(ix) = sat16(rshift_round(diff, 12));
        }
        ix += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn interleave_stereo_i16_sse2(left: *const i16, right: *const i16, out: *mut i16, n: usize) {
    use core::arch::x86_64::*;

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `out.len() >= 2 * n`.
        unsafe {
            let l = _mm_loadu_si128(left.add(i) as *const __m128i);
            let r = _mm_loadu_si128(right.add(i) as *const __m128i);
            _mm_storeu_si128(out.add(2 * i) as *mut __m128i, _mm_unpacklo_epi16(l, r));
            _mm_storeu_si128(out.add(2 * i + 8) as *mut __m128i, _mm_unpackhi_epi16(l, r));
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(2 * i) = *left.add(i);
            *out.add(2 * i + 1) = *right.add(i);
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
    fn simd_dual_inner_prod_sum_matches_scalar() {
        for len in [0usize, 1, 3, 7, 8, 15, 120, 240] {
            let x = synth_vec(len, 13 + len as u32);
            let a = synth_vec(len, 29 + len as u32);
            let b = synth_vec(len, 47 + len as u32);
            let (e_xy, e_yy) = dual_inner_prod_sum_scalar(&x, &a, &b);
            let (g_xy, g_yy) = dual_inner_prod_sum(&x, &a, &b);
            assert!((g_xy - e_xy).abs() <= 1e-4 * e_xy.abs().max(1.0));
            assert!((g_yy - e_yy).abs() <= 1e-4 * e_yy.abs().max(1.0));
        }
    }

    #[test]
    fn simd_pitch_xcorr_matches_scalar_across_shapes() {
        for &(len, mp) in &[
            (1usize, 1usize),
            (3, 5),
            (4, 8),
            (5, 9),
            (30, 252),
            (60, 252),
            (120, 252),
            (240, 255),
        ] {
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
    fn simd_pitch_downsample_and_fir5_match_scalar() {
        for half in [1usize, 2, 5, 8, 9, 16, 120, 752] {
            let x0 = synth_vec(2 * half, 401 + half as u32);
            let x1 = synth_vec(2 * half, 501 + half as u32);
            for stereo in [false, true] {
                let mut e = vec![0.0f32; half];
                let mut g = vec![0.0f32; half];
                let c1 = stereo.then_some(x1.as_slice());
                pitch_downsample_2x_scalar(&x0, c1, &mut e, half);
                pitch_downsample_2x(&x0, c1, &mut g, half);
                for i in 0..half {
                    assert!((g[i] - e[i]).abs() <= 1e-5, "half={half} stereo={stereo} i={i}");
                }
            }
            let c = [0.65f32, -0.22, 0.14, -0.08, 0.03];
            let mut e = synth_vec(half, 601 + half as u32);
            let mut g = e.clone();
            fir5_in_place_scalar(&mut e, c);
            fir5_in_place(&mut g, c);
            for i in 0..half {
                assert!((g[i] - e[i]).abs() <= 1e-5, "fir5 half={half} i={i}");
            }
        }
    }

    #[test]
    fn simd_pvq_search_and_scale_match_scalar() {
        for &(n, k) in &[(4usize, 5usize), (8, 6), (12, 7), (16, 10), (32, 8), (64, 5), (176, 4)] {
            let x: Vec<f32> = synth_vec(n, 700 + n as u32).into_iter().map(|v| v.abs()).collect();
            let mut y_s = vec![0.0f32; n];
            let mut iy_s = vec![0i32; n];
            let mut xy_s = 0.0f32;
            let mut yy_s = 0.0f32;
            pvq_search_scalar(&x, &mut y_s, &mut iy_s, n, &mut xy_s, &mut yy_s, k as i32);

            let mut y_v = vec![0.0f32; n];
            let mut iy_v = vec![0i32; n];
            let mut xy_v = 0.0f32;
            let mut yy_v = 0.0f32;
            pvq_search(&x, &mut y_v, &mut iy_v, n, &mut xy_v, &mut yy_v, k as i32);
            let sum_k: i32 = iy_v.iter().sum();
            assert_eq!(sum_k, k as i32);
            assert_eq!(iy_v, iy_s, "pvq_search mismatch n={n} k={k}");

            let mut out_s = vec![0.0f32; n];
            let mut out_v = vec![0.0f32; n];
            scale_i32_to_f32_scalar(&iy_s, &mut out_s, 0.37);
            scale_i32_to_f32(&iy_s, &mut out_v, 0.37);
            for i in 0..n {
                assert!((out_v[i] - out_s[i]).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn simd_exp_rotation_deemphasis_and_preemphasis_match_scalar() {
        for &(len, stride) in &[(16usize, 4usize), (32, 5), (64, 7), (176, 13)] {
            let mut e = synth_vec(len, 801 + len as u32);
            let mut g = e.clone();
            exp_rotation1_strided_scalar(&mut e, len, stride, 0.85, 0.526);
            exp_rotation1_strided(&mut g, len, stride, 0.85, 0.526);
            for i in 0..len {
                assert!((g[i] - e[i]).abs() <= 1e-5, "exp_rot len={len} stride={stride} i={i}");
            }
        }

        for n in [1usize, 3, 4, 7, 120, 480] {
            let s0 = synth_vec(n, 901);
            let s1 = synth_vec(n, 902);
            let mut pcm_e = vec![0.0f32; 2 * n];
            let mut pcm_g = vec![0.0f32; 2 * n];
            let (mut em0, mut em1) = (0.12f32, -0.34f32);
            let (mut gm0, mut gm1) = (0.12f32, -0.34f32);
            deemphasis_stereo_scalar(&s0, &s1, &mut pcm_e, &mut em0, &mut em1, 0.85, 1.0 / 32768.0);
            deemphasis_stereo(&s0, &s1, &mut pcm_g, &mut gm0, &mut gm1, 0.85, 1.0 / 32768.0);
            for i in 0..2 * n {
                assert!((pcm_g[i] - pcm_e[i]).abs() <= 1e-6, "deemph n={n} i={i}");
            }
            assert!((gm0 - em0).abs() <= 1e-5 && (gm1 - em1).abs() <= 1e-5);
        }

        // Pre-emphasis: check normal audio + NaN/Inf + `-0.0` silence preservation.
        let mut pcm = vec![0.0f32; 2 * 13];
        pcm[0] = f32::NAN;
        pcm[1] = f32::INFINITY;
        pcm[2] = -3.0;
        pcm[3] = 2.5;
        let (mut in0_e, mut in1_e, mut p0_e, mut p1_e) = (vec![0.0; 13], vec![0.0; 13], vec![0.0; 13], vec![0.0; 13]);
        let (mut in0_g, mut in1_g, mut p0_g, mut p1_g) = (vec![0.0; 13], vec![0.0; 13], vec![0.0; 13], vec![0.0; 13]);
        let (mut em0, mut em1) = (0.0f32, 0.0f32);
        let (mut gm0, mut gm1) = (0.0f32, 0.0f32);
        let sil_e = preemphasis_stereo_scalar(
            &pcm, &mut in0_e, &mut in1_e, &mut p0_e, &mut p1_e, &mut em0, &mut em1, 32768.0, 0.85, true,
        );
        let sil_g = preemphasis_stereo(
            &pcm, &mut in0_g, &mut in1_g, &mut p0_g, &mut p1_g, &mut gm0, &mut gm1, 32768.0, 0.85, true,
        );
        assert_eq!(sil_g, sil_e);
        assert_eq!(in0_g, in0_e);
        assert_eq!(in1_g, in1_e);
        // Now feed all zeros right after -> must become silent despite `-0.0`!
        let zeros = vec![0.0f32; 2 * 16];
        let (mut z0, mut z1, mut zp0, mut zp1) = (vec![0.0; 16], vec![0.0; 16], vec![0.0; 16], vec![0.0; 16]);
        let (mut zm0, mut zm1) = (-0.0f32, -0.0f32);
        assert!(preemphasis_stereo(
            &zeros, &mut z0, &mut z1, &mut zp0, &mut zp1, &mut zm0, &mut zm1, 32768.0, 0.85, true,
        ));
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

    #[test]
    fn simd_fft_butterflies_match_scalar() {
        let tables = crate::fft::fft_tables();
        let tw = &tables.twiddles;

        // Radix-5 (m=1)
        for n in [12usize, 24, 48, 96] {
            let src: Vec<Cpx> = synth_vec(10 * n, 1100 + n as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            for inv in [false, true] {
                let mut e = src.clone();
                let mut g = src.clone();
                if inv {
                    fft_bfly5_m1_scalar::<true>(&mut e, tw[96], tw[192], n);
                    fft_bfly5_m1::<true>(&mut g, tw[96], tw[192], n);
                } else {
                    fft_bfly5_m1_scalar::<false>(&mut e, tw[96], tw[192], n);
                    fft_bfly5_m1::<false>(&mut g, tw[96], tw[192], n);
                }
                for i in 0..5 * n {
                    assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
                }
            }
        }

        // Radix-3 (m=5)
        let tw1_3 = [tw[0], tw[32], tw[64], tw[96], tw[128]];
        let tw2_3 = [tw[0], tw[64], tw[128], tw[192], tw[256]];
        for n in [4usize, 8, 16, 32] {
            let src: Vec<Cpx> = synth_vec(30 * n, 1200 + n as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            for inv in [false, true] {
                let mut e = src.clone();
                let mut g = src.clone();
                if inv {
                    fft_bfly3_m5_scalar::<true>(&mut e, &tw1_3, &tw2_3, tw[160].i, n);
                    fft_bfly3_m5::<true>(&mut g, &tw1_3, &tw2_3, tw[160].i, n);
                } else {
                    fft_bfly3_m5_scalar::<false>(&mut e, &tw1_3, &tw2_3, tw[160].i, n);
                    fft_bfly3_m5::<false>(&mut g, &tw1_3, &tw2_3, tw[160].i, n);
                }
                for i in 0..15 * n {
                    assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
                }
            }
        }

        // Radix-2 & Radix-4
        for &(fstride, m, n) in &[(16usize, 15usize, 4usize), (16, 15, 16)] {
            let w1: Vec<Cpx> = (0..m).map(|j| tw[j * fstride]).collect();
            let src: Vec<Cpx> = synth_vec(4 * m * n, 1300 + n as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            let (mut e, mut g) = (src.clone(), src.clone());
            fft_bfly2_scalar::<false>(&mut e, &w1, m, n);
            fft_bfly2::<false>(&mut g, &w1, m, n);
            for i in 0..2 * m * n {
                assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
            }
            let (mut e, mut g) = (src.clone(), src);
            fft_bfly2_scalar::<true>(&mut e, &w1, m, n);
            fft_bfly2::<true>(&mut g, &w1, m, n);
            for i in 0..2 * m * n {
                assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
            }
        }
        for &(fstride, m, n) in &[(8usize, 15usize, 4usize), (4, 30, 4), (2, 60, 1), (1, 120, 1)] {
            let w1: Vec<Cpx> = (0..m).map(|j| tw[j * fstride]).collect();
            let w2: Vec<Cpx> = (0..m).map(|j| tw[j * 2 * fstride]).collect();
            let w3: Vec<Cpx> = (0..m).map(|j| tw[j * 3 * fstride]).collect();
            let src: Vec<Cpx> = synth_vec(8 * m * n, 1400 + m as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            let (mut e, mut g) = (src.clone(), src.clone());
            fft_bfly4_scalar::<false>(&mut e, &w1, &w2, &w3, m, n);
            fft_bfly4::<false>(&mut g, &w1, &w2, &w3, m, n);
            for i in 0..4 * m * n {
                assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
            }
            let (mut e, mut g) = (src.clone(), src);
            fft_bfly4_scalar::<true>(&mut e, &w1, &w2, &w3, m, n);
            fft_bfly4::<true>(&mut g, &w1, &w2, &w3, m, n);
            for i in 0..4 * m * n {
                assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
            }
        }

        // Complex elementwise multiply (MDCT post-rotation)
        for n in [15usize, 60, 120, 240, 480] {
            let a: Vec<Cpx> = synth_vec(2 * n, 1450 + n as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            let b: Vec<Cpx> = synth_vec(2 * n, 1460 + n as u32)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| Cpx::new(c[0], c[1]))
                .collect();
            let (mut e, mut g) = (a.clone(), a);
            cpx_mul_in_place_scalar(&mut e, &b);
            cpx_mul_in_place(&mut g, &b);
            for i in 0..n {
                assert!((g[i].r - e[i].r).abs() <= 1e-5 && (g[i].i - e[i].i).abs() <= 1e-5);
            }
        }
    }

    #[test]
    fn simd_hadamard_2_4_matches_scalar_bit_exact() {
        for stride in [2usize, 4] {
            for n0 in [1usize, 2, 3, 4, 6, 8, 12, 22, 44] {
                for hadamard in [false, true] {
                    let src = synth_vec(n0 * stride, 1500 + (n0 * 7 + stride) as u32);
                    let mut e = src.clone();
                    let mut g = src.clone();
                    let mut te = vec![0.0f32; n0 * stride];
                    let mut tg = vec![0.0f32; n0 * stride];
                    hadamard_deinterleave_2_4_scalar(&mut e, n0, stride, hadamard, &mut te);
                    hadamard_deinterleave_2_4(&mut g, n0, stride, hadamard, &mut tg);
                    assert_eq!(g, e, "deinterleave stride={stride} n0={n0} had={hadamard}");

                    let mut e2 = e.clone();
                    let mut g2 = g.clone();
                    hadamard_interleave_2_4_scalar(&mut e2, n0, stride, hadamard, &mut te);
                    hadamard_interleave_2_4(&mut g2, n0, stride, hadamard, &mut tg);
                    assert_eq!(g2, e2, "interleave stride={stride} n0={n0} had={hadamard}");
                    assert_eq!(g2, src, "roundtrip stride={stride} n0={n0} had={hadamard}");
                }
            }
        }
    }

    #[test]
    fn simd_silk_kernels_are_bit_exact() {
        let mut s = 0x1234_5678u32;
        let next_u32 = |st: &mut u32| -> u32 {
            *st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            *st
        };
        let next_i16 = |st: &mut u32| -> i16 { (next_u32(st) >> 16) as i16 };
        let next_i32 = |st: &mut u32| -> i32 { next_u32(st) as i32 };

        // 1. FIR_12 resampler across all 3 SILK rates (8, 12, 16 kHz -> 48 kHz)
        for &(n_in, inc) in &[(80usize, 21846i32), (120, 32768), (160, 43691), (16, 43691)] {
            let mut buf = vec![0i16; 2 * n_in + 8];
            for v in &mut buf {
                *v = next_i16(&mut s);
            }
            buf[0] = i16::MIN;
            buf[1] = i16::MAX;
            let max_q16 = (n_in as i32) << 17;
            let mut e = vec![0i16; 480];
            let mut g = vec![0i16; 480];
            let ce = silk_resampler_fir12_scalar(&mut e, &buf, max_q16, inc);
            let cg = silk_resampler_fir12(&mut g, &buf, max_q16, inc);
            assert_eq!(cg, ce);
            assert_eq!(g[..cg], e[..ce], "fir12 mismatch n_in={n_in} inc={inc}");
        }

        // 2. LPC synthesis (order 16 & order 10) including extreme i32/i16 boundary values
        let mut a16 = [0i16; 16];
        for slot in &mut a16 {
            *slot = (next_i16(&mut s) >> 2).clamp(-8192, 8192);
        }
        a16[0] = i16::MIN;
        a16[15] = i16::MAX;
        let mut res = vec![0i32; 80];
        for r in &mut res {
            *r = next_i32(&mut s) >> 6;
        }
        let mut hist = [0i32; 96];
        for h in &mut hist[..16] {
            *h = next_i32(&mut s) >> 4;
        }
        hist[0] = i32::MIN;
        hist[15] = i32::MAX;
        let (mut s16_e, mut s16_g) = (hist, hist);
        silk_lpc_synth_order16_scalar(&mut s16_e, &res, &a16);
        silk_lpc_synth_order16(&mut s16_g, &res, &a16);
        assert_eq!(s16_g, s16_e, "lpc_synth_order16 mismatch");

        let (mut s10_e, mut s10_g) = (hist, hist);
        silk_lpc_synth_order10_scalar(&mut s10_e, &res, &a16);
        silk_lpc_synth_order10(&mut s10_g, &res, &a16);
        assert_eq!(s10_g, s10_e, "lpc_synth_order10 mismatch");

        // 3. pxq gain + rshift_round(8) + sat16 including extreme overflow boundaries
        let mut pxq_src: Vec<i32> = (0..83).map(|_| next_i32(&mut s)).collect();
        pxq_src[0] = i32::MAX;
        pxq_src[1] = i32::MIN;
        pxq_src[2] = -128;
        pxq_src[3] = 128;
        for gain in [1024i32, 65536, 1_000_000, 0x7FFF_0000] {
            let mut e = vec![0i16; pxq_src.len()];
            let mut g = vec![0i16; pxq_src.len()];
            silk_pxq_gain_sat16_scalar(&mut e, &pxq_src, gain);
            silk_pxq_gain_sat16(&mut g, &pxq_src, gain);
            assert_eq!(g, e, "pxq_gain_sat16 mismatch gain={gain}");
        }

        // 4. Stereo M/S -> L/R prediction body + saturating butterfly
        let frame_len = 320usize;
        let interp = 64usize;
        let mut x1: Vec<i16> = (0..frame_len + 2).map(|_| next_i16(&mut s)).collect();
        let mut x2: Vec<i16> = (0..frame_len + 2).map(|_| next_i16(&mut s)).collect();
        x1[interp] = i16::MAX;
        x2[interp + 1] = i16::MAX;
        x1[interp + 2] = i16::MIN;
        x2[interp + 3] = i16::MIN;
        let mut x2_e = x2.clone();
        let mut x2_g = x2.clone();
        silk_stereo_ms_to_lr_body_scalar(&x1, &mut x2_e, interp, frame_len, 4123, -2789);
        silk_stereo_ms_to_lr_body(&x1, &mut x2_g, interp, frame_len, 4123, -2789);
        assert_eq!(x2_g, x2_e, "stereo_ms_to_lr_body mismatch");

        let (mut a_e, mut b_e) = (x1[1..1 + frame_len].to_vec(), x2_e[1..1 + frame_len].to_vec());
        let (mut a_g, mut b_g) = (a_e.clone(), b_e.clone());
        silk_stereo_ms_to_lr_sat16_scalar(&mut a_e, &mut b_e);
        silk_stereo_ms_to_lr_sat16(&mut a_g, &mut b_g);
        assert_eq!(a_g, a_e);
        assert_eq!(b_g, b_e);

        // 5. LPC analysis filter (order 16 & order 10)
        for &(d, len) in &[(16usize, 263usize), (16, 320), (10, 173), (10, 240)] {
            let mut input: Vec<i16> = (0..len).map(|_| next_i16(&mut s)).collect();
            input[0] = i16::MIN;
            input[1] = i16::MAX;
            let mut b: Vec<i16> = (0..d).map(|_| next_i16(&mut s) >> 2).collect();
            b[0] = i16::MIN;
            let mut e = vec![7i16; len];
            let mut g = vec![7i16; len];
            silk_lpc_analysis_scalar(&mut e, &input, &b, len, d);
            silk_lpc_analysis(&mut g, &input, &b, len, d);
            assert_eq!(g, e, "lpc_analysis mismatch d={d} len={len}");
        }

        // 6. Stereo i16 interleave
        for n in [1usize, 7, 8, 15, 480, 960] {
            let l: Vec<i16> = (0..n).map(|_| next_i16(&mut s)).collect();
            let r: Vec<i16> = (0..n).map(|_| next_i16(&mut s)).collect();
            let mut e = vec![0i16; 2 * n];
            let mut g = vec![0i16; 2 * n];
            interleave_stereo_i16_scalar(&l, &r, &mut e);
            interleave_stereo_i16(&l, &r, &mut g);
            assert_eq!(g, e, "interleave_stereo_i16 mismatch n={n}");
        }
    }
}
