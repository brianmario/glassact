//! Baseline SIMD kernels (aarch64 NEON + x86_64 SSE2) for VP8L lossless encoding:
//! - `has_non_opaque_alpha`: fast 4/8-pixel alpha scan
//! - `forward_subtract_green`: `R -= G`, `B -= G` mod 256 (`vqtbl1q_u8` on NEON)
//! - `predictor_block_sads_14`: computes wrapped-signed L1 SAD for ALL 14 VP8L
//!   predictors simultaneously in a single pass over a block (4 pixels/step)
//! - `predictor_span_residuals`: computes forward residuals for a chosen mode (4 pixels/step)
//!
//! Every kernel is mathematically bit-exact against its scalar reference in
//! `vp8l_enc_transforms.rs` and verified by unit tests on both `aarch64` and `x86_64`.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8l_enc_transforms::{
    apply_cross_color_span_scalar, cross_color_stats_block_scalar, forward_subtract_green_scalar,
    has_non_opaque_alpha_scalar, nearest_argb_l1_scalar, predictor_block_sad_scalar, sub_pixels,
};
use crate::vp8l_transforms::predict_pixel;

/// Returns `true` if any pixel in `pixels` has `alpha != 0xFF`.
#[inline]
pub fn has_non_opaque_alpha(pixels: &[u32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::has_non_opaque_alpha(pixels) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::has_non_opaque_alpha(pixels) };
    }
    #[allow(unreachable_code)]
    has_non_opaque_alpha_scalar(pixels)
}

/// Forward Subtract-Green transform (`R -= G`, `B -= G` mod 256) in place.
#[inline]
pub fn forward_subtract_green(pixels: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::forward_subtract_green(pixels) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::forward_subtract_green(pixels) };
        return;
    }
    #[allow(unreachable_code)]
    forward_subtract_green_scalar(pixels);
}

/// Computes exact wrapped-signed L1 SAD across all 14 VP8L predictor modes (`0..14`)
/// for block `[x0..x1) x [y0..y1)` of `src` (`width` stride) in a single pass.
pub fn predictor_block_sads_14(src: &[u32], width: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> [u32; 14] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::predictor_block_sads_14(src, width, x0, x1, y0, y1) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::predictor_block_sads_14(src, width, x0, x1, y0, y1) };
    }
    #[allow(unreachable_code)]
    predictor_block_sads_14_scalar(src, width, x0, x1, y0, y1)
}

/// Scalar reference for `predictor_block_sads_14`.
pub fn predictor_block_sads_14_scalar(
    src: &[u32],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> [u32; 14] {
    let mut out = [0u32; 14];
    for (m, slot) in out.iter_mut().enumerate() {
        *slot = predictor_block_sad_scalar(src, width, x0, x1, y0, y1, m as u32);
    }
    out
}

/// Computes forward predictor residuals `dst[i] = sub_pixels(cur[i], predict(mode, left[i], tl[i], top[i], tr[i]))`
/// across a contiguous interior row span of length `n`.
#[inline]
pub fn predictor_span_residuals(
    mode: u32,
    cur: &[u32],
    left: &[u32],
    tl: &[u32],
    top: &[u32],
    tr: &[u32],
    dst: &mut [u32],
) {
    let n = dst.len();
    debug_assert!(cur.len() >= n && left.len() >= n && tl.len() >= n && top.len() >= n && tr.len() >= n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::predictor_span_residuals(mode, cur, left, tl, top, tr, dst) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::predictor_span_residuals(mode, cur, left, tl, top, tr, dst) };
        return;
    }
    #[allow(unreachable_code)]
    predictor_span_residuals_scalar(mode, cur, left, tl, top, tr, dst);
}

/// Scalar reference for `predictor_span_residuals`.
pub fn predictor_span_residuals_scalar(
    mode: u32,
    cur: &[u32],
    left: &[u32],
    tl: &[u32],
    top: &[u32],
    tr: &[u32],
    dst: &mut [u32],
) {
    for i in 0..dst.len() {
        let pred = predict_pixel(mode, left[i], tl[i], top[i], tr[i]);
        dst[i] = sub_pixels(cur[i], pred);
    }
}

/// Computes the 5 signed-byte dot products `(sum_gg, sum_rr, sum_rg, sum_bg, sum_br)` over
/// block `[x0..x1) x [y0..y1)` of `pixels` (`width` stride) for Cross-Color least-squares.
#[inline]
pub fn cross_color_stats_block(
    pixels: &[u32],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> [i64; 5] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::cross_color_stats_block(pixels, width, x0, x1, y0, y1) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::cross_color_stats_block(pixels, width, x0, x1, y0, y1) };
    }
    #[allow(unreachable_code)]
    cross_color_stats_block_scalar(pixels, width, x0, x1, y0, y1)
}

/// Applies forward Cross-Color transform in place over a contiguous pixel span.
#[inline]
pub fn apply_cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::apply_cross_color_span(pixels, g2r, g2b, r2b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::apply_cross_color_span(pixels, g2r, g2b, r2b) };
        return;
    }
    #[allow(unreachable_code)]
    apply_cross_color_span_scalar(pixels, g2r, g2b, r2b);
}

/// Returns the lowest index `i` in `candidates` (`len <= 256`) minimizing ARGB L1 distance to `target`.
/// Bit-exact tie-breaking (strict `<` / lowest index wins) against `nearest_argb_l1_scalar`.
#[inline]
pub fn nearest_argb_l1(target: u32, candidates: &[u32]) -> usize {
    debug_assert!(!candidates.is_empty() && candidates.len() <= 256);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::nearest_argb_l1(target, candidates) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::nearest_argb_l1(target, candidates) };
    }
    #[allow(unreachable_code)]
    nearest_argb_l1_scalar(target, candidates)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use crate::vp8l_enc_transforms::sub_pixels;
    use crate::vp8l_transforms::predict_pixel;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_u8x16(ptr: *const u32) -> uint8x16_t {
        // SAFETY: caller guarantees >= 4 readable `u32` elements at `ptr`.
        unsafe { vld1q_u8(ptr as *const u8) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_u8x16(ptr: *mut u32, v: uint8x16_t) {
        // SAFETY: caller guarantees >= 4 writable `u32` elements at `ptr`.
        unsafe { vst1q_u8(ptr as *mut u8, v) };
    }

    #[target_feature(enable = "neon")]
    pub fn has_non_opaque_alpha(pixels: &[u32]) -> bool {
        let n = pixels.len();
        let ptr = pixels.as_ptr();
        let mut acc0 = vdupq_n_u32(0xFF00_0000);
        let mut acc1 = vdupq_n_u32(0xFF00_0000);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            let (v0, v1) = unsafe { (vld1q_u32(ptr.add(i)), vld1q_u32(ptr.add(i + 4))) };
            acc0 = vandq_u32(acc0, v0);
            acc1 = vandq_u32(acc1, v1);
            i += 8;
        }
        acc0 = vandq_u32(acc0, acc1);
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            let v = unsafe { vld1q_u32(ptr.add(i)) };
            acc0 = vandq_u32(acc0, v);
            i += 4;
        }
        let mut scalar_acc = vminvq_u32(acc0);
        while i < n {
            scalar_acc &= pixels[i];
            i += 1;
        }
        (scalar_acc >> 24) != 0xFF
    }

    #[target_feature(enable = "neon")]
    pub fn forward_subtract_green(pixels: &mut [u32]) {
        // Little-endian `[B, G, R, A]`: shuffle maps green into B and R lanes, 0 into G and A.
        const GREEN_TBL: [u8; 16] = [1, 16, 1, 16, 5, 16, 5, 16, 9, 16, 9, 16, 13, 16, 13, 16];
        // SAFETY: `GREEN_TBL` is a 16-byte stack constant.
        let tbl = unsafe { vld1q_u8(GREEN_TBL.as_ptr()) };
        let n = pixels.len();
        let ptr = pixels.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let p0 = load_u8x16(ptr.add(i));
                let p1 = load_u8x16(ptr.add(i + 4));
                let g0 = vqtbl1q_u8(p0, tbl);
                let g1 = vqtbl1q_u8(p1, tbl);
                store_u8x16(ptr.add(i), vsubq_u8(p0, g0));
                store_u8x16(ptr.add(i + 4), vsubq_u8(p1, g1));
            }
            i += 8;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let p = load_u8x16(ptr.add(i));
                let g = vqtbl1q_u8(p, tbl);
                store_u8x16(ptr.add(i), vsubq_u8(p, g));
            }
            i += 4;
        }
        while i < n {
            let p = pixels[i];
            let g = (p >> 8) & 0xFF;
            let r = ((p >> 16) & 0xFF).wrapping_sub(g) & 0xFF;
            let b = (p & 0xFF).wrapping_sub(g) & 0xFF;
            pixels[i] = (p & 0xFF00_FF00) | (r << 16) | b;
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn predict4_mode11(left: uint8x16_t, tl: uint8x16_t, top: uint8x16_t) -> uint8x16_t {
        let dt = vpaddlq_u16(vpaddlq_u8(vabdq_u8(top, tl)));
        let dl = vpaddlq_u16(vpaddlq_u8(vabdq_u8(left, tl)));
        let mask = vreinterpretq_u8_u32(vcleq_u32(dl, dt));
        vbslq_u8(mask, top, left)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn predict4_mode12(left: uint8x16_t, tl: uint8x16_t, top: uint8x16_t) -> uint8x16_t {
        let sum_lo = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(left), vget_low_u8(top)));
        let sum_hi = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(left), vget_high_u8(top)));
        let tl_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(tl)));
        let tl_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(tl)));
        vcombine_u8(
            vqmovun_s16(vsubq_s16(sum_lo, tl_lo)),
            vqmovun_s16(vsubq_s16(sum_hi, tl_hi)),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn predict4_mode13_from_ave(ave: uint8x16_t, tl: uint8x16_t) -> uint8x16_t {
        let ave_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ave)));
        let ave_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ave)));
        let tl_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(tl)));
        let tl_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(tl)));
        let d_lo = vsubq_s16(ave_lo, tl_lo);
        let d_hi = vsubq_s16(ave_hi, tl_hi);
        // Exact signed truncation toward zero `d / 2 = (d - (d >> 15)) >> 1`.
        let h_lo = vshrq_n_s16::<1>(vsubq_s16(d_lo, vshrq_n_s16::<15>(d_lo)));
        let h_hi = vshrq_n_s16::<1>(vsubq_s16(d_hi, vshrq_n_s16::<15>(d_hi)));
        vcombine_u8(
            vqmovun_s16(vaddq_s16(ave_lo, h_lo)),
            vqmovun_s16(vaddq_s16(ave_hi, h_hi)),
        )
    }

    /// Accumulates wrapped-signed L1 magnitude `|cur - pred|` (exact for all `u8`, including `0x80 -> 128`)
    /// into a `uint32x4_t` accumulator.
    #[inline]
    #[target_feature(enable = "neon")]
    fn acc_sad(acc: uint32x4_t, cur: uint8x16_t, pred: uint8x16_t) -> uint32x4_t {
        let diff = vreinterpretq_s8_u8(vsubq_u8(cur, pred));
        let abs8 = vreinterpretq_u8_s8(vabsq_s8(diff));
        vpadalq_u16(acc, vpaddlq_u8(abs8))
    }

    #[inline(always)]
    fn scalar_sad(res: u32) -> u32 {
        let a = ((res >> 24) as u8 as i8 as i32).unsigned_abs();
        let r = ((res >> 16) as u8 as i8 as i32).unsigned_abs();
        let g = ((res >> 8) as u8 as i8 as i32).unsigned_abs();
        let b = (res as u8 as i8 as i32).unsigned_abs();
        a + r + g + b
    }

    #[target_feature(enable = "neon")]
    pub fn predictor_block_sads_14(src: &[u32], width: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> [u32; 14] {
        let mut acc = [vdupq_n_u32(0); 14];
        let mut tail = [0u32; 14];
        let black = vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000));
        let xs = x0.max(1);
        let xe = x1.min(width.saturating_sub(1));

        for y in y0.max(1)..y1 {
            let row = &src[y * width..(y + 1) * width];
            let upper = &src[(y - 1) * width..y * width];
            let rptr = row.as_ptr();
            let uptr = upper.as_ptr();

            let mut x = xs;
            while x + 4 <= xe {
                // SAFETY: `x >= 1` and `x + 4 <= width - 1`, so `x - 1..x + 5` are all in bounds.
                let (cur, left, tl, top, tr) = unsafe {
                    (
                        load_u8x16(rptr.add(x)),
                        load_u8x16(rptr.add(x - 1)),
                        load_u8x16(uptr.add(x - 1)),
                        load_u8x16(uptr.add(x)),
                        load_u8x16(uptr.add(x + 1)),
                    )
                };
                let p6 = vhaddq_u8(left, tl);
                let p7 = vhaddq_u8(left, top);
                let p8 = vhaddq_u8(tl, top);
                let p9 = vhaddq_u8(top, tr);
                let p5 = vhaddq_u8(vhaddq_u8(left, tr), top);
                let p10 = vhaddq_u8(p6, p9);
                let p11 = predict4_mode11(left, tl, top);
                let p12 = predict4_mode12(left, tl, top);
                let p13 = predict4_mode13_from_ave(p7, tl);

                acc[0] = acc_sad(acc[0], cur, black);
                acc[1] = acc_sad(acc[1], cur, left);
                acc[2] = acc_sad(acc[2], cur, top);
                acc[3] = acc_sad(acc[3], cur, tr);
                acc[4] = acc_sad(acc[4], cur, tl);
                acc[5] = acc_sad(acc[5], cur, p5);
                acc[6] = acc_sad(acc[6], cur, p6);
                acc[7] = acc_sad(acc[7], cur, p7);
                acc[8] = acc_sad(acc[8], cur, p8);
                acc[9] = acc_sad(acc[9], cur, p9);
                acc[10] = acc_sad(acc[10], cur, p10);
                acc[11] = acc_sad(acc[11], cur, p11);
                acc[12] = acc_sad(acc[12], cur, p12);
                acc[13] = acc_sad(acc[13], cur, p13);
                x += 4;
            }
            while x < xe {
                let c = row[x];
                let l = row[x - 1];
                let a = upper[x - 1];
                let t = upper[x];
                let r = upper[x + 1];
                for m in 0..14u32 {
                    tail[m as usize] += scalar_sad(sub_pixels(c, predict_pixel(m, l, a, t, r)));
                }
                x += 1;
            }
            if x1 == width && width > 1 {
                let last = width - 1;
                let c = row[last];
                let l = row[last - 1];
                let a = upper[last - 1];
                let t = upper[last];
                let r = row[0];
                for m in 0..14u32 {
                    tail[m as usize] += scalar_sad(sub_pixels(c, predict_pixel(m, l, a, t, r)));
                }
            }
        }

        let mut out = [0u32; 14];
        for m in 0..14 {
            out[m] = vaddvq_u32(acc[m]) + tail[m];
        }
        out
    }

    #[target_feature(enable = "neon")]
    pub fn predictor_span_residuals(
        mode: u32,
        cur: &[u32],
        left: &[u32],
        tl: &[u32],
        top: &[u32],
        tr: &[u32],
        dst: &mut [u32],
    ) {
        let n = dst.len();
        assert!(cur.len() >= n && left.len() >= n && tl.len() >= n && top.len() >= n && tr.len() >= n);
        let cp = cur.as_ptr();
        let lp = left.as_ptr();
        let tlp = tl.as_ptr();
        let tp = top.as_ptr();
        let trp = tr.as_ptr();
        let dp = dst.as_mut_ptr();
        let black = vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000));

        // Hoist `mode` dispatch outside the inner SIMD loop so every mode executes a branchless
        // 4/8-pixel loop without a per-quad jump table.
        macro_rules! span_loop {
            (|$i:ident| $pred_expr:expr) => {{
                let mut $i = 0usize;
                while $i + 4 <= n {
                    // SAFETY: `$i + 4 <= n` and slice lengths asserted `>= n`.
                    unsafe {
                        let c = load_u8x16(cp.add($i));
                        let pred = $pred_expr;
                        store_u8x16(dp.add($i), vsubq_u8(c, pred));
                    }
                    $i += 4;
                }
                $i
            }};
        }

        let mut i = match mode {
            0 => {
                let mut i = 0usize;
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n` and slice lengths asserted `>= n`.
                    unsafe {
                        let c0 = load_u8x16(cp.add(i));
                        let c1 = load_u8x16(cp.add(i + 4));
                        store_u8x16(dp.add(i), vsubq_u8(c0, black));
                        store_u8x16(dp.add(i + 4), vsubq_u8(c1, black));
                    }
                    i += 8;
                }
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n`.
                    unsafe {
                        store_u8x16(dp.add(i), vsubq_u8(load_u8x16(cp.add(i)), black));
                    }
                    i += 4;
                }
                i
            }
            1 => {
                let mut i = 0usize;
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n`.
                    unsafe {
                        let c0 = load_u8x16(cp.add(i));
                        let c1 = load_u8x16(cp.add(i + 4));
                        let l0 = load_u8x16(lp.add(i));
                        let l1 = load_u8x16(lp.add(i + 4));
                        store_u8x16(dp.add(i), vsubq_u8(c0, l0));
                        store_u8x16(dp.add(i + 4), vsubq_u8(c1, l1));
                    }
                    i += 8;
                }
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n`.
                    unsafe {
                        store_u8x16(dp.add(i), vsubq_u8(load_u8x16(cp.add(i)), load_u8x16(lp.add(i))));
                    }
                    i += 4;
                }
                i
            }
            2 => {
                let mut i = 0usize;
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n`.
                    unsafe {
                        let c0 = load_u8x16(cp.add(i));
                        let c1 = load_u8x16(cp.add(i + 4));
                        let t0 = load_u8x16(tp.add(i));
                        let t1 = load_u8x16(tp.add(i + 4));
                        store_u8x16(dp.add(i), vsubq_u8(c0, t0));
                        store_u8x16(dp.add(i + 4), vsubq_u8(c1, t1));
                    }
                    i += 8;
                }
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n`.
                    unsafe {
                        store_u8x16(dp.add(i), vsubq_u8(load_u8x16(cp.add(i)), load_u8x16(tp.add(i))));
                    }
                    i += 4;
                }
                i
            }
            3 => span_loop!(|i| load_u8x16(trp.add(i))),
            4 => span_loop!(|i| load_u8x16(tlp.add(i))),
            5 => span_loop!(|i| vhaddq_u8(
                vhaddq_u8(load_u8x16(lp.add(i)), load_u8x16(trp.add(i))),
                load_u8x16(tp.add(i)),
            )),
            6 => span_loop!(|i| vhaddq_u8(load_u8x16(lp.add(i)), load_u8x16(tlp.add(i)))),
            7 => span_loop!(|i| vhaddq_u8(load_u8x16(lp.add(i)), load_u8x16(tp.add(i)))),
            8 => span_loop!(|i| vhaddq_u8(load_u8x16(tlp.add(i)), load_u8x16(tp.add(i)))),
            9 => span_loop!(|i| vhaddq_u8(load_u8x16(tp.add(i)), load_u8x16(trp.add(i)))),
            10 => span_loop!(|i| vhaddq_u8(
                vhaddq_u8(load_u8x16(lp.add(i)), load_u8x16(tlp.add(i))),
                vhaddq_u8(load_u8x16(tp.add(i)), load_u8x16(trp.add(i))),
            )),
            11 => span_loop!(|i| predict4_mode11(
                load_u8x16(lp.add(i)),
                load_u8x16(tlp.add(i)),
                load_u8x16(tp.add(i)),
            )),
            12 => span_loop!(|i| predict4_mode12(
                load_u8x16(lp.add(i)),
                load_u8x16(tlp.add(i)),
                load_u8x16(tp.add(i)),
            )),
            13 => span_loop!(|i| {
                let ave = vhaddq_u8(load_u8x16(lp.add(i)), load_u8x16(tp.add(i)));
                predict4_mode13_from_ave(ave, load_u8x16(tlp.add(i)))
            }),
            _ => span_loop!(|_i| black),
        };
        while i < n {
            dst[i] = sub_pixels(cur[i], predict_pixel(mode, left[i], tl[i], top[i], tr[i]));
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub fn cross_color_stats_block(
        pixels: &[u32],
        width: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> [i64; 5] {
        let mut sum_gg = 0i64;
        let mut sum_rr = 0i64;
        let mut sum_rg = 0i64;
        let mut sum_bg = 0i64;
        let mut sum_br = 0i64;

        for y in y0..y1 {
            let row = &pixels[y * width + x0..y * width + x1];
            let n = row.len();
            let ptr = row.as_ptr() as *const i8;
            let mut acc_gg = vdupq_n_s32(0);
            let mut acc_rr = vdupq_n_s32(0);
            let mut acc_rg = vdupq_n_s32(0);
            let mut acc_bg = vdupq_n_s32(0);
            let mut acc_br = vdupq_n_s32(0);

            let mut x = 0usize;
            while x + 16 <= n {
                // SAFETY: `x + 16 <= n` so 64 bytes (`16 * 4`) are readable at `ptr.add(x * 4)`.
                let q = unsafe { vld4q_s8(ptr.add(x * 4)) };
                let b_lo = vget_low_s8(q.0);
                let b_hi = vget_high_s8(q.0);
                let g_lo = vget_low_s8(q.1);
                let g_hi = vget_high_s8(q.1);
                let r_lo = vget_low_s8(q.2);
                let r_hi = vget_high_s8(q.2);
                acc_gg = vpadalq_s16(acc_gg, vmull_s8(g_lo, g_lo));
                acc_gg = vpadalq_s16(acc_gg, vmull_s8(g_hi, g_hi));
                acc_rr = vpadalq_s16(acc_rr, vmull_s8(r_lo, r_lo));
                acc_rr = vpadalq_s16(acc_rr, vmull_s8(r_hi, r_hi));
                acc_rg = vpadalq_s16(acc_rg, vmull_s8(r_lo, g_lo));
                acc_rg = vpadalq_s16(acc_rg, vmull_s8(r_hi, g_hi));
                acc_bg = vpadalq_s16(acc_bg, vmull_s8(b_lo, g_lo));
                acc_bg = vpadalq_s16(acc_bg, vmull_s8(b_hi, g_hi));
                acc_br = vpadalq_s16(acc_br, vmull_s8(b_lo, r_lo));
                acc_br = vpadalq_s16(acc_br, vmull_s8(b_hi, r_hi));
                x += 16;
            }
            while x + 8 <= n {
                // SAFETY: `x + 8 <= n` so 32 bytes (`8 * 4`) are readable at `ptr.add(x * 4)`.
                let q = unsafe { vld4_s8(ptr.add(x * 4)) };
                acc_gg = vpadalq_s16(acc_gg, vmull_s8(q.1, q.1));
                acc_rr = vpadalq_s16(acc_rr, vmull_s8(q.2, q.2));
                acc_rg = vpadalq_s16(acc_rg, vmull_s8(q.2, q.1));
                acc_bg = vpadalq_s16(acc_bg, vmull_s8(q.0, q.1));
                acc_br = vpadalq_s16(acc_br, vmull_s8(q.0, q.2));
                x += 8;
            }
            sum_gg += vaddvq_s32(acc_gg) as i64;
            sum_rr += vaddvq_s32(acc_rr) as i64;
            sum_rg += vaddvq_s32(acc_rg) as i64;
            sum_bg += vaddvq_s32(acc_bg) as i64;
            sum_br += vaddvq_s32(acc_br) as i64;

            while x < n {
                let p = row[x];
                let g = ((p >> 8) as u8 as i8) as i64;
                let r = ((p >> 16) as u8 as i8) as i64;
                let b = (p as u8 as i8) as i64;
                sum_gg += g * g;
                sum_rr += r * r;
                sum_rg += r * g;
                sum_bg += b * g;
                sum_br += b * r;
                x += 1;
            }
        }
        [sum_gg, sum_rr, sum_rg, sum_bg, sum_br]
    }

    #[target_feature(enable = "neon")]
    pub fn apply_cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
        let n = pixels.len();
        let ptr = pixels.as_mut_ptr() as *mut i8;
        let vg2r = vdup_n_s8(g2r);
        let vg2b = vdup_n_s8(g2b);
        let vr2b = vdup_n_s8(r2b);
        let mut x = 0usize;
        while x + 16 <= n {
            // SAFETY: `x + 16 <= n` so 64 bytes (`16 * 4`) are readable/writable at `ptr.add(x * 4)`.
            unsafe {
                let mut q = vld4q_s8(ptr.add(x * 4));
                let g_lo = vget_low_s8(q.1);
                let g_hi = vget_high_s8(q.1);
                let r_lo = vget_low_s8(q.2);
                let r_hi = vget_high_s8(q.2);
                let dg2r = vcombine_s8(
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(g_lo, vg2r))),
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(g_hi, vg2r))),
                );
                let dg2b = vcombine_s8(
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(g_lo, vg2b))),
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(g_hi, vg2b))),
                );
                let dr2b = vcombine_s8(
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(r_lo, vr2b))),
                    vmovn_s16(vshrq_n_s16::<5>(vmull_s8(r_hi, vr2b))),
                );
                q.2 = vsubq_s8(q.2, dg2r);
                q.0 = vsubq_s8(vsubq_s8(q.0, dg2b), dr2b);
                vst4q_s8(ptr.add(x * 4), q);
            }
            x += 16;
        }
        while x + 8 <= n {
            // SAFETY: `x + 8 <= n` so 32 bytes (`8 * 4`) are readable/writable at `ptr.add(x * 4)`.
            unsafe {
                let mut q = vld4_s8(ptr.add(x * 4));
                let dg2r = vmovn_s16(vshrq_n_s16::<5>(vmull_s8(q.1, vg2r)));
                let dg2b = vmovn_s16(vshrq_n_s16::<5>(vmull_s8(q.1, vg2b)));
                let dr2b = vmovn_s16(vshrq_n_s16::<5>(vmull_s8(q.2, vr2b)));
                q.2 = vsub_s8(q.2, dg2r);
                q.0 = vsub_s8(vsub_s8(q.0, dg2b), dr2b);
                vst4_s8(ptr.add(x * 4), q);
            }
            x += 8;
        }
        while x < n {
            let v = pixels[x];
            let g = (v >> 8) as u8;
            let r = (v >> 16) as u8;
            let b = v as u8;
            let nr = r.wrapping_sub((((g2r as i32) * (g as i8 as i32)) >> 5) as u8);
            let nb = b
                .wrapping_sub((((g2b as i32) * (g as i8 as i32)) >> 5) as u8)
                .wrapping_sub((((r2b as i32) * (r as i8 as i32)) >> 5) as u8);
            pixels[x] = (v & 0xFF00_FF00) | ((nr as u32) << 16) | (nb as u32);
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub fn nearest_argb_l1(target: u32, candidates: &[u32]) -> usize {
        let n = candidates.len();
        let ptr = candidates.as_ptr();
        let vtarget = vreinterpretq_u8_u32(vdupq_n_u32(target));
        let mut best_vec = vdupq_n_u32(u32::MAX);
        const INIT_IDX: [u32; 4] = [0, 1, 2, 3];
        // SAFETY: `INIT_IDX` is a 4-element `u32` constant.
        let mut vidx = unsafe { vld1q_u32(INIT_IDX.as_ptr()) };
        let vstep = vdupq_n_u32(4);

        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            let vc = unsafe { load_u8x16(ptr.add(i)) };
            let dist = vpaddlq_u16(vpaddlq_u8(vabdq_u8(vtarget, vc)));
            // Pack `(dist << 8) | idx`: `vminq_u32` minimizes `dist`, breaking ties by lowest `idx`.
            let key = vorrq_u32(vshlq_n_u32::<8>(dist), vidx);
            best_vec = vminq_u32(best_vec, key);
            vidx = vaddq_u32(vidx, vstep);
            i += 4;
        }
        let mut best_key = vminvq_u32(best_vec);
        while i < n {
            let c = candidates[i];
            let d = ((target >> 24) & 0xFF).abs_diff((c >> 24) & 0xFF)
                + ((target >> 16) & 0xFF).abs_diff((c >> 16) & 0xFF)
                + ((target >> 8) & 0xFF).abs_diff((c >> 8) & 0xFF)
                + (target & 0xFF).abs_diff(c & 0xFF);
            let key = (d << 8) | (i as u32);
            if key < best_key {
                best_key = key;
            }
            i += 1;
        }
        (best_key & 0xFF) as usize
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    use crate::vp8l_enc_transforms::sub_pixels;
    use crate::vp8l_transforms::predict_pixel;

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load128(ptr: *const u32) -> __m128i {
        // SAFETY: caller guarantees >= 4 readable `u32` elements at `ptr`.
        unsafe { _mm_loadu_si128(ptr as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn store128(ptr: *mut u32, v: __m128i) {
        // SAFETY: caller guarantees >= 4 writable `u32` elements at `ptr`.
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, v) };
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn floor_avg_u8(a: __m128i, b: __m128i) -> __m128i {
        let mask = _mm_set1_epi8(0x7F);
        let xor = _mm_and_si128(_mm_srli_epi16::<1>(_mm_xor_si128(a, b)), mask);
        _mm_add_epi8(_mm_and_si128(a, b), xor)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn abs_diff_u8(a: __m128i, b: __m128i) -> __m128i {
        _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn predict4_mode11(left: __m128i, tl: __m128i, top: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let dt = abs_diff_u8(top, tl);
        let dl = abs_diff_u8(left, tl);
        // Sum 4 channel abs-diffs per pixel via 16-bit unpack + horizontal pair add.
        let dt_lo = _mm_unpacklo_epi8(dt, zero);
        let dt_hi = _mm_unpackhi_epi8(dt, zero);
        let dl_lo = _mm_unpacklo_epi8(dl, zero);
        let dl_hi = _mm_unpackhi_epi8(dl, zero);
        let ones = _mm_set1_epi16(1);
        let st_lo = _mm_madd_epi16(dt_lo, ones); // [p0_bg, p0_ra, p1_bg, p1_ra]
        let st_hi = _mm_madd_epi16(dt_hi, ones); // [p2_bg, p2_ra, p3_bg, p3_ra]
        let sl_lo = _mm_madd_epi16(dl_lo, ones);
        let sl_hi = _mm_madd_epi16(dl_hi, ones);
        let st = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(st_lo), _mm_shuffle_epi32::<0xDD>(st_lo));
        let st2 = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(st_hi), _mm_shuffle_epi32::<0xDD>(st_hi));
        let sum_t = _mm_unpacklo_epi64(st, st2);
        let sl = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(sl_lo), _mm_shuffle_epi32::<0xDD>(sl_lo));
        let sl2 = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(sl_hi), _mm_shuffle_epi32::<0xDD>(sl_hi));
        let sum_l = _mm_unpacklo_epi64(sl, sl2);
        // `pick_left = sum_l > sum_t`; otherwise `top`.
        let pick_left = _mm_cmpgt_epi32(sum_l, sum_t);
        _mm_or_si128(_mm_and_si128(pick_left, left), _mm_andnot_si128(pick_left, top))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn predict4_mode12(left: __m128i, tl: __m128i, top: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let lo = _mm_sub_epi16(
            _mm_add_epi16(_mm_unpacklo_epi8(left, zero), _mm_unpacklo_epi8(top, zero)),
            _mm_unpacklo_epi8(tl, zero),
        );
        let hi = _mm_sub_epi16(
            _mm_add_epi16(_mm_unpackhi_epi8(left, zero), _mm_unpackhi_epi8(top, zero)),
            _mm_unpackhi_epi8(tl, zero),
        );
        _mm_packus_epi16(lo, hi)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn predict4_mode13_from_ave(ave: __m128i, tl: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let ave_lo = _mm_unpacklo_epi8(ave, zero);
        let ave_hi = _mm_unpackhi_epi8(ave, zero);
        let d_lo = _mm_sub_epi16(ave_lo, _mm_unpacklo_epi8(tl, zero));
        let d_hi = _mm_sub_epi16(ave_hi, _mm_unpackhi_epi8(tl, zero));
        let h_lo = _mm_srai_epi16::<1>(_mm_sub_epi16(d_lo, _mm_srai_epi16::<15>(d_lo)));
        let h_hi = _mm_srai_epi16::<1>(_mm_sub_epi16(d_hi, _mm_srai_epi16::<15>(d_hi)));
        _mm_packus_epi16(_mm_add_epi16(ave_lo, h_lo), _mm_add_epi16(ave_hi, h_hi))
    }

    /// Accumulates wrapped-signed L1 magnitude `|cur - pred|` across 16 bytes into a 2x`u64` SAD vector.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn acc_sad(acc: __m128i, cur: __m128i, pred: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let diff = _mm_sub_epi8(cur, pred);
        // `abs(x: i8) as u8 = min(x as u8, (-x) as u8)`: exact for all 0..=255 including 128 (`-128 -> 128`)!
        let neg = _mm_sub_epi8(zero, diff);
        let abs8 = _mm_min_epu8(diff, neg);
        _mm_add_epi64(acc, _mm_sad_epu8(abs8, zero))
    }

    #[inline(always)]
    fn scalar_sad(res: u32) -> u32 {
        let a = ((res >> 24) as u8 as i8 as i32).unsigned_abs();
        let r = ((res >> 16) as u8 as i8 as i32).unsigned_abs();
        let g = ((res >> 8) as u8 as i8 as i32).unsigned_abs();
        let b = (res as u8 as i8 as i32).unsigned_abs();
        a + r + g + b
    }

    #[target_feature(enable = "sse2")]
    pub fn has_non_opaque_alpha(pixels: &[u32]) -> bool {
        let n = pixels.len();
        let ptr = pixels.as_ptr();
        let mut acc = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            acc = _mm_and_si128(acc, unsafe { load128(ptr.add(i)) });
            i += 4;
        }
        let cmp = _mm_cmpeq_epi32(
            _mm_and_si128(acc, _mm_set1_epi32(0xFF00_0000u32 as i32)),
            _mm_set1_epi32(0xFF00_0000u32 as i32),
        );
        if _mm_movemask_epi8(cmp) != 0xFFFF {
            return true;
        }
        while i < n {
            if (pixels[i] >> 24) != 0xFF {
                return true;
            }
            i += 1;
        }
        false
    }

    #[target_feature(enable = "sse2")]
    pub fn forward_subtract_green(pixels: &mut [u32]) {
        let n = pixels.len();
        let ptr = pixels.as_mut_ptr();
        let mask_g = _mm_set1_epi32(0x0000_FF00);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let p = load128(ptr.add(i));
                let g_lo = _mm_srli_epi32::<8>(_mm_and_si128(p, mask_g)); // [G, 0, 0, 0]
                let g_rb = _mm_or_si128(g_lo, _mm_slli_epi32::<16>(g_lo)); // [G, 0, G, 0]
                store128(ptr.add(i), _mm_sub_epi8(p, g_rb));
            }
            i += 4;
        }
        while i < n {
            let p = pixels[i];
            let g = (p >> 8) & 0xFF;
            let r = ((p >> 16) & 0xFF).wrapping_sub(g) & 0xFF;
            let b = (p & 0xFF).wrapping_sub(g) & 0xFF;
            pixels[i] = (p & 0xFF00_FF00) | (r << 16) | b;
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn predictor_block_sads_14(src: &[u32], width: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> [u32; 14] {
        let mut acc = [_mm_setzero_si128(); 14];
        let mut tail = [0u32; 14];
        let black = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let xs = x0.max(1);
        let xe = x1.min(width.saturating_sub(1));

        for y in y0.max(1)..y1 {
            let row = &src[y * width..(y + 1) * width];
            let upper = &src[(y - 1) * width..y * width];
            let rptr = row.as_ptr();
            let uptr = upper.as_ptr();

            let mut x = xs;
            while x + 4 <= xe {
                // SAFETY: `x >= 1` and `x + 4 <= width - 1`.
                let (cur, left, tl, top, tr) = unsafe {
                    (
                        load128(rptr.add(x)),
                        load128(rptr.add(x - 1)),
                        load128(uptr.add(x - 1)),
                        load128(uptr.add(x)),
                        load128(uptr.add(x + 1)),
                    )
                };
                let p6 = floor_avg_u8(left, tl);
                let p7 = floor_avg_u8(left, top);
                let p8 = floor_avg_u8(tl, top);
                let p9 = floor_avg_u8(top, tr);
                let p5 = floor_avg_u8(floor_avg_u8(left, tr), top);
                let p10 = floor_avg_u8(p6, p9);
                let p11 = predict4_mode11(left, tl, top);
                let p12 = predict4_mode12(left, tl, top);
                let p13 = predict4_mode13_from_ave(p7, tl);

                acc[0] = acc_sad(acc[0], cur, black);
                acc[1] = acc_sad(acc[1], cur, left);
                acc[2] = acc_sad(acc[2], cur, top);
                acc[3] = acc_sad(acc[3], cur, tr);
                acc[4] = acc_sad(acc[4], cur, tl);
                acc[5] = acc_sad(acc[5], cur, p5);
                acc[6] = acc_sad(acc[6], cur, p6);
                acc[7] = acc_sad(acc[7], cur, p7);
                acc[8] = acc_sad(acc[8], cur, p8);
                acc[9] = acc_sad(acc[9], cur, p9);
                acc[10] = acc_sad(acc[10], cur, p10);
                acc[11] = acc_sad(acc[11], cur, p11);
                acc[12] = acc_sad(acc[12], cur, p12);
                acc[13] = acc_sad(acc[13], cur, p13);
                x += 4;
            }
            while x < xe {
                let c = row[x];
                let l = row[x - 1];
                let a = upper[x - 1];
                let t = upper[x];
                let r = upper[x + 1];
                for m in 0..14u32 {
                    tail[m as usize] += scalar_sad(sub_pixels(c, predict_pixel(m, l, a, t, r)));
                }
                x += 1;
            }
            if x1 == width && width > 1 {
                let last = width - 1;
                let c = row[last];
                let l = row[last - 1];
                let a = upper[last - 1];
                let t = upper[last];
                let r = row[0];
                for m in 0..14u32 {
                    tail[m as usize] += scalar_sad(sub_pixels(c, predict_pixel(m, l, a, t, r)));
                }
            }
        }

        let mut out = [0u32; 14];
        for m in 0..14 {
            let lo = _mm_cvtsi128_si32(acc[m]) as u32;
            let hi = _mm_cvtsi128_si32(_mm_srli_si128::<8>(acc[m])) as u32;
            out[m] = lo + hi + tail[m];
        }
        out
    }

    #[target_feature(enable = "sse2")]
    pub fn predictor_span_residuals(
        mode: u32,
        cur: &[u32],
        left: &[u32],
        tl: &[u32],
        top: &[u32],
        tr: &[u32],
        dst: &mut [u32],
    ) {
        let n = dst.len();
        assert!(cur.len() >= n && left.len() >= n && tl.len() >= n && top.len() >= n && tr.len() >= n);
        let cp = cur.as_ptr();
        let lp = left.as_ptr();
        let tlp = tl.as_ptr();
        let tp = top.as_ptr();
        let trp = tr.as_ptr();
        let dp = dst.as_mut_ptr();
        let black = _mm_set1_epi32(0xFF00_0000u32 as i32);

        macro_rules! span_loop {
            (|$i:ident| $pred_expr:expr) => {{
                let mut $i = 0usize;
                while $i + 4 <= n {
                    // SAFETY: `$i + 4 <= n` and slice lengths asserted `>= n`.
                    unsafe {
                        let c = load128(cp.add($i));
                        let pred = $pred_expr;
                        store128(dp.add($i), _mm_sub_epi8(c, pred));
                    }
                    $i += 4;
                }
                $i
            }};
        }

        let mut i = match mode {
            0 => span_loop!(|_i| black),
            1 => span_loop!(|i| load128(lp.add(i))),
            2 => span_loop!(|i| load128(tp.add(i))),
            3 => span_loop!(|i| load128(trp.add(i))),
            4 => span_loop!(|i| load128(tlp.add(i))),
            5 => span_loop!(|i| floor_avg_u8(
                floor_avg_u8(load128(lp.add(i)), load128(trp.add(i))),
                load128(tp.add(i)),
            )),
            6 => span_loop!(|i| floor_avg_u8(load128(lp.add(i)), load128(tlp.add(i)))),
            7 => span_loop!(|i| floor_avg_u8(load128(lp.add(i)), load128(tp.add(i)))),
            8 => span_loop!(|i| floor_avg_u8(load128(tlp.add(i)), load128(tp.add(i)))),
            9 => span_loop!(|i| floor_avg_u8(load128(tp.add(i)), load128(trp.add(i)))),
            10 => span_loop!(|i| floor_avg_u8(
                floor_avg_u8(load128(lp.add(i)), load128(tlp.add(i))),
                floor_avg_u8(load128(tp.add(i)), load128(trp.add(i))),
            )),
            11 => span_loop!(|i| predict4_mode11(
                load128(lp.add(i)),
                load128(tlp.add(i)),
                load128(tp.add(i)),
            )),
            12 => span_loop!(|i| predict4_mode12(
                load128(lp.add(i)),
                load128(tlp.add(i)),
                load128(tp.add(i)),
            )),
            13 => span_loop!(|i| {
                let ave = floor_avg_u8(load128(lp.add(i)), load128(tp.add(i)));
                predict4_mode13_from_ave(ave, load128(tlp.add(i)))
            }),
            _ => span_loop!(|_i| black),
        };
        while i < n {
            dst[i] = sub_pixels(cur[i], predict_pixel(mode, left[i], tl[i], top[i], tr[i]));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn hsum_epi32(v: __m128i) -> i64 {
        let hi = _mm_unpackhi_epi64(v, v);
        let s1 = _mm_add_epi32(v, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0x01>(s1));
        _mm_cvtsi128_si32(s2) as i64
    }

    #[target_feature(enable = "sse2")]
    pub fn cross_color_stats_block(
        pixels: &[u32],
        width: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> [i64; 5] {
        let mut sum_gg = 0i64;
        let mut sum_rr = 0i64;
        let mut sum_rg = 0i64;
        let mut sum_bg = 0i64;
        let mut sum_br = 0i64;

        for y in y0..y1 {
            let row = &pixels[y * width + x0..y * width + x1];
            let n = row.len();
            let ptr = row.as_ptr();
            let mut acc_gg = _mm_setzero_si128();
            let mut acc_rr = _mm_setzero_si128();
            let mut acc_rg = _mm_setzero_si128();
            let mut acc_bg = _mm_setzero_si128();
            let mut acc_br = _mm_setzero_si128();

            let mut x = 0usize;
            while x + 8 <= n {
                // SAFETY: `x + 8 <= n`.
                let (p0, p1) = unsafe { (load128(ptr.add(x)), load128(ptr.add(x + 4))) };
                let b0 = _mm_srai_epi32::<24>(_mm_slli_epi32::<24>(p0));
                let b1 = _mm_srai_epi32::<24>(_mm_slli_epi32::<24>(p1));
                let g0 = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(p0));
                let g1 = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(p1));
                let r0 = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(p0));
                let r1 = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(p1));
                let b16 = _mm_packs_epi32(b0, b1);
                let g16 = _mm_packs_epi32(g0, g1);
                let r16 = _mm_packs_epi32(r0, r1);
                acc_gg = _mm_add_epi32(acc_gg, _mm_madd_epi16(g16, g16));
                acc_rr = _mm_add_epi32(acc_rr, _mm_madd_epi16(r16, r16));
                acc_rg = _mm_add_epi32(acc_rg, _mm_madd_epi16(r16, g16));
                acc_bg = _mm_add_epi32(acc_bg, _mm_madd_epi16(b16, g16));
                acc_br = _mm_add_epi32(acc_br, _mm_madd_epi16(b16, r16));
                x += 8;
            }
            sum_gg += hsum_epi32(acc_gg);
            sum_rr += hsum_epi32(acc_rr);
            sum_rg += hsum_epi32(acc_rg);
            sum_bg += hsum_epi32(acc_bg);
            sum_br += hsum_epi32(acc_br);

            while x < n {
                let p = row[x];
                let g = ((p >> 8) as u8 as i8) as i64;
                let r = ((p >> 16) as u8 as i8) as i64;
                let b = (p as u8 as i8) as i64;
                sum_gg += g * g;
                sum_rr += r * r;
                sum_rg += r * g;
                sum_bg += b * g;
                sum_br += b * r;
                x += 1;
            }
        }
        [sum_gg, sum_rr, sum_rg, sum_bg, sum_br]
    }

    #[target_feature(enable = "sse2")]
    pub fn apply_cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
        let n = pixels.len();
        let ptr = pixels.as_mut_ptr();
        let zero = _mm_setzero_si128();
        let mask_ff = _mm_set1_epi16(0x00FF);
        let vg2r = _mm_set1_epi16(g2r as i16);
        let vg2b = _mm_set1_epi16(g2b as i16);
        let vr2b = _mm_set1_epi16(r2b as i16);
        let mut x = 0usize;
        while x + 4 <= n {
            // SAFETY: `x + 4 <= n`.
            unsafe {
                let p = load128(ptr.add(x));
                let g32 = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(p));
                let r32 = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(p));
                let g16 = _mm_packs_epi32(g32, zero);
                let r16 = _mm_packs_epi32(r32, zero);
                let dg2r = _mm_and_si128(_mm_srai_epi16::<5>(_mm_mullo_epi16(g16, vg2r)), mask_ff);
                let dg2b = _mm_and_si128(_mm_srai_epi16::<5>(_mm_mullo_epi16(g16, vg2b)), mask_ff);
                let dr2b = _mm_and_si128(_mm_srai_epi16::<5>(_mm_mullo_epi16(r16, vr2b)), mask_ff);
                let dr32 = _mm_slli_epi32::<16>(_mm_unpacklo_epi16(dg2r, zero));
                let db1_32 = _mm_unpacklo_epi16(dg2b, zero);
                let db2_32 = _mm_unpacklo_epi16(dr2b, zero);
                let p1 = _mm_sub_epi8(p, _mm_or_si128(dr32, db1_32));
                store128(ptr.add(x), _mm_sub_epi8(p1, db2_32));
            }
            x += 4;
        }
        while x < n {
            let v = pixels[x];
            let g = (v >> 8) as u8;
            let r = (v >> 16) as u8;
            let b = v as u8;
            let nr = r.wrapping_sub((((g2r as i32) * (g as i8 as i32)) >> 5) as u8);
            let nb = b
                .wrapping_sub((((g2b as i32) * (g as i8 as i32)) >> 5) as u8)
                .wrapping_sub((((r2b as i32) * (r as i8 as i32)) >> 5) as u8);
            pixels[x] = (v & 0xFF00_FF00) | ((nr as u32) << 16) | (nb as u32);
            x += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn nearest_argb_l1(target: u32, candidates: &[u32]) -> usize {
        let n = candidates.len();
        let ptr = candidates.as_ptr();
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(1);
        let vtarget = _mm_set1_epi32(target as i32);

        let mut best_dist = u32::MAX;
        let mut best_idx = 0usize;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            let vc = unsafe { load128(ptr.add(i)) };
            let diff = abs_diff_u8(vtarget, vc);
            let lo = _mm_madd_epi16(_mm_unpacklo_epi8(diff, zero), ones); // [p0_bg, p0_ra, p1_bg, p1_ra]
            let hi = _mm_madd_epi16(_mm_unpackhi_epi8(diff, zero), ones); // [p2_bg, p2_ra, p3_bg, p3_ra]
            let s01 = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(lo), _mm_shuffle_epi32::<0xDD>(lo));
            let s23 = _mm_add_epi32(_mm_shuffle_epi32::<0x88>(hi), _mm_shuffle_epi32::<0xDD>(hi));
            let sums = _mm_unpacklo_epi64(s01, s23);
            let mut lane = [0u32; 4];
            // SAFETY: `lane` is 16 bytes.
            unsafe { _mm_storeu_si128(lane.as_mut_ptr() as *mut __m128i, sums) };
            for (k, &d) in lane.iter().enumerate() {
                if d < best_dist {
                    best_dist = d;
                    best_idx = i + k;
                }
            }
            i += 4;
        }
        while i < n {
            let c = candidates[i];
            let d = ((target >> 24) & 0xFF).abs_diff((c >> 24) & 0xFF)
                + ((target >> 16) & 0xFF).abs_diff((c >> 16) & 0xFF)
                + ((target >> 8) & 0xFF).abs_diff((c >> 8) & 0xFF)
                + (target & 0xFF).abs_diff(c & 0xFF);
            if d < best_dist {
                best_dist = d;
                best_idx = i;
            }
            i += 1;
        }
        best_idx
    }
}
