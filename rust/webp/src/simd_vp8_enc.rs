//! Baseline SIMD kernels for the VP8 lossy encoder:
//! - BGRA -> YUV 4:2:0 row-pair conversion
//! - Forward 4x4 DCT
//! - SSE (4x4, 8x8, 16x16) and 4x4 Hadamard SATD
//!
//! - `aarch64`: baseline NEON (`core::arch::aarch64`)
//! - `x86_64`: baseline SSE2 (`core::arch::x86_64`)
//! - All outputs are verified 100% bit-exact with `vp8_enc_dsp` scalar references.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8_enc_dsp::{
    ac_sse16x16_scalar, bgra_to_yuv420_row_pair_scalar, forward_dct4x4_scalar, forward_wht4x4_scalar,
    predict_8x8_tm_scalar, predict_16x16_tm_scalar, satd4x4_all10_scalar, satd4x4_scalar, sse4x4_scalar, sse8x8_scalar,
    sse16x16_scalar,
};

#[inline]
pub fn bgra_to_yuv420_row_pair(
    row0: &[u8],
    row1: &[u8],
    width: usize,
    y0: &mut [u8],
    y1: &mut [u8],
    u_out: &mut [u8],
    v_out: &mut [u8],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::bgra_to_yuv420_row_pair(row0, row1, width, y0, y1, u_out, v_out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::bgra_to_yuv420_row_pair(row0, row1, width, y0, y1, u_out, v_out) };
        return;
    }
    #[allow(unreachable_code)]
    bgra_to_yuv420_row_pair_scalar(row0, row1, width, y0, y1, u_out, v_out);
}

#[inline]
pub fn forward_dct4x4_tight(src: &[u8; 16], pred: &[u8; 16], out: &mut [i16; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::forward_dct4x4_tight(src, pred, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::forward_dct4x4_tight(src, pred, out) };
        return;
    }
    #[allow(unreachable_code)]
    forward_dct4x4_scalar(src, 0, 4, pred, 0, 4, out);
}

#[inline]
pub fn predict_16x16_tm(top: &[u8; 16], left: &[u8; 16], tl: u8, out: &mut [u8; 256]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::predict_16x16_tm(top, left, tl, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::predict_16x16_tm(top, left, tl, out) };
        return;
    }
    #[allow(unreachable_code)]
    predict_16x16_tm_scalar(top, left, tl, out);
}

#[inline]
pub fn predict_8x8_tm(top: &[u8; 8], left: &[u8; 8], tl: u8, out: &mut [u8; 64]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::predict_8x8_tm(top, left, tl, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::predict_8x8_tm(top, left, tl, out) };
        return;
    }
    #[allow(unreachable_code)]
    predict_8x8_tm_scalar(top, left, tl, out);
}

#[inline]
pub fn forward_wht4x4(dcs: &[i16; 16], out: &mut [i16; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::forward_wht4x4(dcs, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::forward_wht4x4(dcs, out) };
        return;
    }
    #[allow(unreachable_code)]
    forward_wht4x4_scalar(dcs, out);
}

#[inline]
pub fn forward_dct4x4(
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    pred: &[u8],
    pred_off: usize,
    pred_stride: usize,
    out: &mut [i16; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::forward_dct4x4(src, src_off, src_stride, pred, pred_off, pred_stride, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::forward_dct4x4(src, src_off, src_stride, pred, pred_off, pred_stride, out) };
        return;
    }
    #[allow(unreachable_code)]
    forward_dct4x4_scalar(src, src_off, src_stride, pred, pred_off, pred_stride, out);
}

#[inline]
pub fn sse4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::sse4x4(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::sse4x4(a, b) };
    }
    #[allow(unreachable_code)]
    sse4x4_scalar(a, b)
}

#[inline]
pub fn sse8x8(a: &[u8; 64], b: &[u8; 64]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::sse8x8(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::sse8x8(a, b) };
    }
    #[allow(unreachable_code)]
    sse8x8_scalar(a, b)
}

#[inline]
pub fn sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::sse16x16(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::sse16x16(a, b) };
    }
    #[allow(unreachable_code)]
    sse16x16_scalar(a, b)
}

#[inline]
pub fn ac_sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::ac_sse16x16(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::ac_sse16x16(a, b) };
    }
    #[allow(unreachable_code)]
    ac_sse16x16_scalar(a, b)
}

#[inline]
pub fn satd4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::satd4x4(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::satd4x4(a, b) };
    }
    #[allow(unreachable_code)]
    satd4x4_scalar(a, b)
}

#[inline]
pub fn satd4x4_all10(src: &[u8; 16], preds: &[[u8; 16]; 10]) -> [u32; 10] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::satd4x4_all10(src, preds) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::satd4x4_all10(src, preds) };
    }
    #[allow(unreachable_code)]
    satd4x4_all10_scalar(src, preds)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use crate::vp8_enc_dsp::bgra_to_yuv420_row_pair_scalar;

    #[target_feature(enable = "neon")]
    pub unsafe fn bgra_to_yuv420_row_pair(
        row0: &[u8],
        row1: &[u8],
        width: usize,
        y0: &mut [u8],
        y1: &mut [u8],
        u_out: &mut [u8],
        v_out: &mut [u8],
    ) {
        let uv_w = (width + 1) >> 1;
        assert!(row0.len() >= width * 4 && row1.len() >= width * 4);
        assert!(y0.len() >= width && y1.len() >= width);
        assert!(u_out.len() >= uv_w && v_out.len() >= uv_w);

        let y_bias = vdupq_n_u32((16u32 << 16) + 32768);
        let y_r = vdup_n_u16(16839);
        let y_g = vdup_n_u16(33059);
        let y_b = vdup_n_u16(6420);

        let uv_bias = vdupq_n_s32((128i32 << 18) + (1 << 17));
        let u_r = vdupq_n_s32(9719);
        let u_g = vdupq_n_s32(19081);
        let uv_28800 = vdupq_n_s32(28800);
        let v_g = vdupq_n_s32(24116);
        let v_b = vdupq_n_s32(4684);

        let mut x = 0usize;
        let mut p = 0usize;
        while x + 8 <= width {
            // SAFETY: `x + 8 <= width`, asserted slice lengths above.
            let (p0, p1) = unsafe { (vld4_u8(row0.as_ptr().add(x * 4)), vld4_u8(row1.as_ptr().add(x * 4))) };
            let (b0, g0, r0) = (p0.0, p0.1, p0.2);
            let (b1, g1, r1) = (p1.0, p1.1, p1.2);

            let compute_y = |r: uint8x8_t, g: uint8x8_t, b: uint8x8_t| -> uint8x8_t {
                let r16 = vmovl_u8(r);
                let g16 = vmovl_u8(g);
                let b16 = vmovl_u8(b);
                let lo = vmlal_u16(
                    vmlal_u16(vmlal_u16(y_bias, vget_low_u16(r16), y_r), vget_low_u16(g16), y_g),
                    vget_low_u16(b16),
                    y_b,
                );
                let hi = vmlal_u16(
                    vmlal_u16(vmlal_u16(y_bias, vget_high_u16(r16), y_r), vget_high_u16(g16), y_g),
                    vget_high_u16(b16),
                    y_b,
                );
                let lo16 = vshrn_n_u32::<16>(lo);
                let hi16 = vshrn_n_u32::<16>(hi);
                vmovn_u16(vcombine_u16(lo16, hi16))
            };

            let y0_vec = compute_y(r0, g0, b0);
            let y1_vec = compute_y(r1, g1, b1);

            // 2x2 pixel sums (4 chroma samples from 8x2 luma block).
            let sr = vreinterpretq_s32_u32(vmovl_u16(vadd_u16(vpaddl_u8(r0), vpaddl_u8(r1))));
            let sg = vreinterpretq_s32_u32(vmovl_u16(vadd_u16(vpaddl_u8(g0), vpaddl_u8(g1))));
            let sb = vreinterpretq_s32_u32(vmovl_u16(vadd_u16(vpaddl_u8(b0), vpaddl_u8(b1))));

            let u32 = vshrq_n_s32::<18>(vmlsq_s32(vmlsq_s32(vmlaq_s32(uv_bias, sb, uv_28800), sg, u_g), sr, u_r));
            let v32 = vshrq_n_s32::<18>(vmlsq_s32(vmlsq_s32(vmlaq_s32(uv_bias, sr, uv_28800), sg, v_g), sb, v_b));

            let u8v = vqmovn_u16(vcombine_u16(vqmovun_s32(u32), vdup_n_u16(0)));
            let v8v = vqmovn_u16(vcombine_u16(vqmovun_s32(v32), vdup_n_u16(0)));

            // SAFETY: `x + 8 <= width` and `p + 4 <= uv_w`.
            unsafe {
                vst1_u8(y0.as_mut_ptr().add(x), y0_vec);
                vst1_u8(y1.as_mut_ptr().add(x), y1_vec);
                let u_word = vget_lane_u32::<0>(vreinterpret_u32_u8(u8v));
                let v_word = vget_lane_u32::<0>(vreinterpret_u32_u8(v8v));
                (u_out.as_mut_ptr().add(p) as *mut u32).write_unaligned(u_word);
                (v_out.as_mut_ptr().add(p) as *mut u32).write_unaligned(v_word);
            }
            x += 8;
            p += 4;
        }
        if x < width {
            bgra_to_yuv420_row_pair_scalar(
                &row0[x * 4..],
                &row1[x * 4..],
                width - x,
                &mut y0[x..],
                &mut y1[x..],
                &mut u_out[p..],
                &mut v_out[p..],
            );
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_row4_diff(src: *const u8, pred: *const u8) -> int32x4_t {
        // SAFETY: caller ensures 4 bytes readable at `src` and `pred`.
        let sw = unsafe { (src as *const u32).read_unaligned() };
        let pw = unsafe { (pred as *const u32).read_unaligned() };
        let sv = vreinterpret_u8_u32(vdup_n_u32(sw));
        let pv = vreinterpret_u8_u32(vdup_n_u32(pw));
        let d16 = vreinterpretq_s16_u16(vsubl_u8(sv, pv));
        vmovl_s16(vget_low_s16(d16))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn transpose_4x4_s32(
        r0: int32x4_t,
        r1: int32x4_t,
        r2: int32x4_t,
        r3: int32x4_t,
    ) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
        let t01 = vtrnq_s32(r0, r1);
        let t23 = vtrnq_s32(r2, r3);
        let c0 = vcombine_s32(vget_low_s32(t01.0), vget_low_s32(t23.0));
        let c1 = vcombine_s32(vget_low_s32(t01.1), vget_low_s32(t23.1));
        let c2 = vcombine_s32(vget_high_s32(t01.0), vget_high_s32(t23.0));
        let c3 = vcombine_s32(vget_high_s32(t01.1), vget_high_s32(t23.1));
        (c0, c1, c2, c3)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn forward_dct4x4(
        src: &[u8],
        src_off: usize,
        src_stride: usize,
        pred: &[u8],
        pred_off: usize,
        pred_stride: usize,
        out: &mut [i16; 16],
    ) {
        assert!(src_off + 3 * src_stride + 4 <= src.len());
        assert!(pred_off + 3 * pred_stride + 4 <= pred.len());

        // SAFETY: asserted bounds above.
        let (r0, r1, r2, r3) = unsafe {
            let sp = src.as_ptr().add(src_off);
            let pp = pred.as_ptr().add(pred_off);
            (
                load_row4_diff(sp, pp),
                load_row4_diff(sp.add(src_stride), pp.add(pred_stride)),
                load_row4_diff(sp.add(2 * src_stride), pp.add(2 * pred_stride)),
                load_row4_diff(sp.add(3 * src_stride), pp.add(3 * pred_stride)),
            )
        };

        // Transpose so `d0..d3` hold the 4 columns (each lane = one row 0..3).
        let (d0, d1, d2, d3) = unsafe { transpose_4x4_s32(r0, r1, r2, r3) };

        let c2217 = vdupq_n_s32(2217);
        let c5352 = vdupq_n_s32(5352);

        // Pass 1 (horizontal across all 4 rows in parallel).
        let a0 = vaddq_s32(d0, d3);
        let a1 = vaddq_s32(d1, d2);
        let a2 = vsubq_s32(d1, d2);
        let a3 = vsubq_s32(d0, d3);

        let t0 = vshlq_n_s32::<3>(vaddq_s32(a0, a1));
        let t1 = vshrq_n_s32::<9>(vmlaq_s32(vmlaq_s32(vdupq_n_s32(1812), a2, c2217), a3, c5352));
        let t2 = vshlq_n_s32::<3>(vsubq_s32(a0, a1));
        let t3 = vshrq_n_s32::<9>(vmlsq_s32(vmlaq_s32(vdupq_n_s32(937), a3, c2217), a2, c5352));

        // Transpose back so `row0..row3` hold rows of `tmp` (each lane = one column 0..3).
        let (row0, row1, row2, row3) = unsafe { transpose_4x4_s32(t0, t1, t2, t3) };

        // Pass 2 (vertical across all 4 columns in parallel).
        let b0 = vaddq_s32(row0, row3);
        let b1 = vaddq_s32(row1, row2);
        let b2 = vsubq_s32(row1, row2);
        let b3 = vsubq_s32(row0, row3);

        let c7 = vdupq_n_s32(7);
        let zero = vdupq_n_s32(0);
        let one = vdupq_n_s32(1);

        let o0 = vshrq_n_s32::<4>(vaddq_s32(vaddq_s32(b0, b1), c7));
        let nz_b3 = vaddq_s32(one, vreinterpretq_s32_u32(vceqq_s32(b3, zero)));
        let o1 = vaddq_s32(
            vshrq_n_s32::<16>(vmlaq_s32(vmlaq_s32(vdupq_n_s32(12000), b2, c2217), b3, c5352)),
            nz_b3,
        );
        let o2 = vshrq_n_s32::<4>(vaddq_s32(vsubq_s32(b0, b1), c7));
        let o3 = vshrq_n_s32::<16>(vmlsq_s32(vmlaq_s32(vdupq_n_s32(51000), b3, c2217), b2, c5352));

        let q01 = vcombine_s16(vmovn_s32(o0), vmovn_s32(o1));
        let q23 = vcombine_s16(vmovn_s32(o2), vmovn_s32(o3));
        // SAFETY: `out` has 16 `i16` elements.
        unsafe {
            vst1q_s16(out.as_mut_ptr(), q01);
            vst1q_s16(out.as_mut_ptr().add(8), q23);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn forward_wht4x4(dcs: &[i16; 16], out: &mut [i16; 16]) {
        // SAFETY: `dcs` has 16 `i16` elements.
        let (v01, v23) = unsafe { (vld1q_s16(dcs.as_ptr()), vld1q_s16(dcs.as_ptr().add(8))) };
        let r0 = vmovl_s16(vget_low_s16(v01));
        let r1 = vmovl_s16(vget_high_s16(v01));
        let r2 = vmovl_s16(vget_low_s16(v23));
        let r3 = vmovl_s16(vget_high_s16(v23));

        // Transpose so `d0..d3` hold columns (horizontal butterfly across all 4 rows in parallel).
        let (d0, d1, d2, d3) = unsafe { transpose_4x4_s32(r0, r1, r2, r3) };
        let a0 = vaddq_s32(d0, d2);
        let a1 = vaddq_s32(d1, d3);
        let a2 = vsubq_s32(d1, d3);
        let a3 = vsubq_s32(d0, d2);
        let t0 = vaddq_s32(a0, a1);
        let t1 = vaddq_s32(a3, a2);
        let t2 = vsubq_s32(a3, a2);
        let t3 = vsubq_s32(a0, a1);

        // Transpose back for vertical butterfly + `>> 1`.
        let (row0, row1, row2, row3) = unsafe { transpose_4x4_s32(t0, t1, t2, t3) };
        let b0 = vaddq_s32(row0, row2);
        let b1 = vaddq_s32(row1, row3);
        let b2 = vsubq_s32(row1, row3);
        let b3 = vsubq_s32(row0, row2);

        let o0 = vshrq_n_s32::<1>(vaddq_s32(b0, b1));
        let o1 = vshrq_n_s32::<1>(vaddq_s32(b3, b2));
        let o2 = vshrq_n_s32::<1>(vsubq_s32(b3, b2));
        let o3 = vshrq_n_s32::<1>(vsubq_s32(b0, b1));

        let q01 = vcombine_s16(vmovn_s32(o0), vmovn_s32(o1));
        let q23 = vcombine_s16(vmovn_s32(o2), vmovn_s32(o3));
        // SAFETY: `out` has 16 `i16` elements.
        unsafe {
            vst1q_s16(out.as_mut_ptr(), q01);
            vst1q_s16(out.as_mut_ptr().add(8), q23);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn forward_dct4x4_tight(src: &[u8; 16], pred: &[u8; 16], out: &mut [i16; 16]) {
        // Two 128-bit loads instead of eight 32-bit loads.
        // SAFETY: `src` and `pred` are 16 bytes each.
        let (sv, pv) = unsafe { (vld1q_u8(src.as_ptr()), vld1q_u8(pred.as_ptr())) };
        let d01 = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(sv), vget_low_u8(pv)));
        let d23 = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(sv), vget_high_u8(pv)));
        let r0 = vmovl_s16(vget_low_s16(d01));
        let r1 = vmovl_s16(vget_high_s16(d01));
        let r2 = vmovl_s16(vget_low_s16(d23));
        let r3 = vmovl_s16(vget_high_s16(d23));

        let (d0, d1, d2, d3) = unsafe { transpose_4x4_s32(r0, r1, r2, r3) };
        let c2217 = vdupq_n_s32(2217);
        let c5352 = vdupq_n_s32(5352);

        let a0 = vaddq_s32(d0, d3);
        let a1 = vaddq_s32(d1, d2);
        let a2 = vsubq_s32(d1, d2);
        let a3 = vsubq_s32(d0, d3);

        let t0 = vshlq_n_s32::<3>(vaddq_s32(a0, a1));
        let t1 = vshrq_n_s32::<9>(vmlaq_s32(vmlaq_s32(vdupq_n_s32(1812), a2, c2217), a3, c5352));
        let t2 = vshlq_n_s32::<3>(vsubq_s32(a0, a1));
        let t3 = vshrq_n_s32::<9>(vmlsq_s32(vmlaq_s32(vdupq_n_s32(937), a3, c2217), a2, c5352));

        let (row0, row1, row2, row3) = unsafe { transpose_4x4_s32(t0, t1, t2, t3) };

        let b0 = vaddq_s32(row0, row3);
        let b1 = vaddq_s32(row1, row2);
        let b2 = vsubq_s32(row1, row2);
        let b3 = vsubq_s32(row0, row3);

        let c7 = vdupq_n_s32(7);
        let zero = vdupq_n_s32(0);
        let one = vdupq_n_s32(1);

        let o0 = vshrq_n_s32::<4>(vaddq_s32(vaddq_s32(b0, b1), c7));
        let nz_b3 = vaddq_s32(one, vreinterpretq_s32_u32(vceqq_s32(b3, zero)));
        let o1 = vaddq_s32(
            vshrq_n_s32::<16>(vmlaq_s32(vmlaq_s32(vdupq_n_s32(12000), b2, c2217), b3, c5352)),
            nz_b3,
        );
        let o2 = vshrq_n_s32::<4>(vaddq_s32(vsubq_s32(b0, b1), c7));
        let o3 = vshrq_n_s32::<16>(vmlsq_s32(vmlaq_s32(vdupq_n_s32(51000), b3, c2217), b2, c5352));

        let q01 = vcombine_s16(vmovn_s32(o0), vmovn_s32(o1));
        let q23 = vcombine_s16(vmovn_s32(o2), vmovn_s32(o3));
        // SAFETY: `out` has 16 `i16` elements.
        unsafe {
            vst1q_s16(out.as_mut_ptr(), q01);
            vst1q_s16(out.as_mut_ptr().add(8), q23);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn predict_16x16_tm(top: &[u8; 16], left: &[u8; 16], tl: u8, out: &mut [u8; 256]) {
        // SAFETY: `top` is 16 bytes.
        let top_v = unsafe { vld1q_u8(top.as_ptr()) };
        let tl_v = vdupq_n_s16(tl as i16);
        let top_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(top_v))), tl_v);
        let top_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(top_v))), tl_v);
        for (y, &l) in left.iter().enumerate() {
            let lv = vdupq_n_s16(l as i16);
            let lo = vqmovun_s16(vaddq_s16(top_lo, lv));
            let hi = vqmovun_s16(vaddq_s16(top_hi, lv));
            // SAFETY: `y * 16 + 16 <= 256`.
            unsafe { vst1q_u8(out.as_mut_ptr().add(y * 16), vcombine_u8(lo, hi)) };
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn predict_8x8_tm(top: &[u8; 8], left: &[u8; 8], tl: u8, out: &mut [u8; 64]) {
        // SAFETY: `top` is 8 bytes.
        let top_v = unsafe { vld1_u8(top.as_ptr()) };
        let base = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(top_v)), vdupq_n_s16(tl as i16));
        for (y, &l) in left.iter().enumerate() {
            let row = vqmovun_s16(vaddq_s16(base, vdupq_n_s16(l as i16)));
            // SAFETY: `y * 8 + 8 <= 64`.
            unsafe { vst1_u8(out.as_mut_ptr().add(y * 8), row) };
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sse_chunk16(a: *const u8, b: *const u8, acc: uint32x4_t) -> uint32x4_t {
        // SAFETY: caller ensures 16 bytes readable at `a` and `b`.
        let va = unsafe { vld1q_u8(a) };
        let vb = unsafe { vld1q_u8(b) };
        let diff = vabdq_u8(va, vb);
        let lo = vmovl_u8(vget_low_u8(diff));
        let hi = vmovl_u8(vget_high_u8(diff));
        let acc = vmlal_u16(acc, vget_low_u16(lo), vget_low_u16(lo));
        let acc = vmlal_u16(acc, vget_high_u16(lo), vget_high_u16(lo));
        let acc = vmlal_u16(acc, vget_low_u16(hi), vget_low_u16(hi));
        vmlal_u16(acc, vget_high_u16(hi), vget_high_u16(hi))
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sse4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
        let acc = unsafe { sse_chunk16(a.as_ptr(), b.as_ptr(), vdupq_n_u32(0)) };
        vaddvq_u32(acc)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sse8x8(a: &[u8; 64], b: &[u8; 64]) -> u32 {
        let mut acc = vdupq_n_u32(0);
        for i in 0..4 {
            acc = unsafe { sse_chunk16(a.as_ptr().add(i * 16), b.as_ptr().add(i * 16), acc) };
        }
        vaddvq_u32(acc)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
        let mut acc = vdupq_n_u32(0);
        for i in 0..16 {
            acc = unsafe { sse_chunk16(a.as_ptr().add(i * 16), b.as_ptr().add(i * 16), acc) };
        }
        vaddvq_u32(acc)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn ac_sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
        let mut acc = vdupq_n_u32(0);
        let mut sum_a = vdupq_n_u16(0);
        let mut sum_b = vdupq_n_u16(0);
        for i in 0..16 {
            // SAFETY: `i * 16 + 16 <= 256`.
            let (va, vb) = unsafe { (vld1q_u8(a.as_ptr().add(i * 16)), vld1q_u8(b.as_ptr().add(i * 16))) };
            sum_a = vpadalq_u8(sum_a, va);
            sum_b = vpadalq_u8(sum_b, vb);
            let diff = vabdq_u8(va, vb);
            let lo = vmovl_u8(vget_low_u8(diff));
            let hi = vmovl_u8(vget_high_u8(diff));
            acc = vmlal_u16(acc, vget_low_u16(lo), vget_low_u16(lo));
            acc = vmlal_u16(acc, vget_high_u16(lo), vget_high_u16(lo));
            acc = vmlal_u16(acc, vget_low_u16(hi), vget_low_u16(hi));
            acc = vmlal_u16(acc, vget_high_u16(hi), vget_high_u16(hi));
        }
        let sse = vaddvq_u32(acc);
        let sum = vaddlvq_u16(sum_a) as i64 - vaddlvq_u16(sum_b) as i64;
        let dc = ((sum * sum) >> 8) as u32;
        sse.saturating_sub(dc)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn transpose_4x4_s16(
        r0: int16x4_t,
        r1: int16x4_t,
        r2: int16x4_t,
        r3: int16x4_t,
    ) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
        let t01 = vtrn_s16(r0, r1);
        let t23 = vtrn_s16(r2, r3);
        let u02 = vtrn_s32(vreinterpret_s32_s16(t01.0), vreinterpret_s32_s16(t23.0));
        let u13 = vtrn_s32(vreinterpret_s32_s16(t01.1), vreinterpret_s32_s16(t23.1));
        (
            vreinterpret_s16_s32(u02.0),
            vreinterpret_s16_s32(u13.0),
            vreinterpret_s16_s32(u02.1),
            vreinterpret_s16_s32(u13.1),
        )
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn satd4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
        // SAFETY: `a` and `b` are 16 bytes each.
        let (va, vb) = unsafe { (vld1q_u8(a.as_ptr()), vld1q_u8(b.as_ptr())) };
        let d01 = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(va), vget_low_u8(vb)));
        let d23 = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(va), vget_high_u8(vb)));

        let (r0, r1, r2, r3) = (
            vget_low_s16(d01),
            vget_high_s16(d01),
            vget_low_s16(d23),
            vget_high_s16(d23),
        );

        // Pass 1 (vertical butterfly across 4 columns).
        let a0 = vadd_s16(r0, r2);
        let a1 = vadd_s16(r1, r3);
        let a2 = vsub_s16(r1, r3);
        let a3 = vsub_s16(r0, r2);
        let t0 = vadd_s16(a0, a1);
        let t1 = vadd_s16(a3, a2);
        let t2 = vsub_s16(a3, a2);
        let t3 = vsub_s16(a0, a1);

        let (c0, c1, c2, c3) = unsafe { transpose_4x4_s16(t0, t1, t2, t3) };

        // Pass 2 (horizontal butterfly).
        let b0 = vadd_s16(c0, c2);
        let b1 = vadd_s16(c1, c3);
        let b2 = vsub_s16(c1, c3);
        let b3 = vsub_s16(c0, c2);

        let s0 = vreinterpret_u16_s16(vabs_s16(vadd_s16(b0, b1)));
        let s1 = vreinterpret_u16_s16(vabs_s16(vadd_s16(b3, b2)));
        let s2 = vreinterpret_u16_s16(vabs_s16(vsub_s16(b3, b2)));
        let s3 = vreinterpret_u16_s16(vabs_s16(vsub_s16(b0, b1)));

        let sum16 = vaddq_u16(vcombine_u16(s0, s1), vcombine_u16(s2, s3));
        let sum = vaddlvq_u16(sum16);
        (sum + 1) >> 1
    }

    /// Computes all 10 4x4 SATD scores in 5 full-width 128-bit NEON passes (2 modes per pass),
    /// loading `src` once into registers.
    #[target_feature(enable = "neon")]
    pub unsafe fn satd4x4_all10(src: &[u8; 16], preds: &[[u8; 16]; 10]) -> [u32; 10] {
        // SAFETY: `src` is 16 bytes.
        let sv = unsafe { vld1q_u8(src.as_ptr()) };
        let s_lo = vget_low_u8(sv);
        let s_hi = vget_high_u8(sv);
        let mut out = [0u32; 10];

        for pair in 0..5 {
            let m0 = pair * 2;
            // SAFETY: `m0 + 1 < 10`, each `preds[i]` is 16 bytes.
            let (pa, pb) = unsafe { (vld1q_u8(preds[m0].as_ptr()), vld1q_u8(preds[m0 + 1].as_ptr())) };
            let da01 = vreinterpretq_s16_u16(vsubl_u8(s_lo, vget_low_u8(pa)));
            let da23 = vreinterpretq_s16_u16(vsubl_u8(s_hi, vget_high_u8(pa)));
            let db01 = vreinterpretq_s16_u16(vsubl_u8(s_lo, vget_low_u8(pb)));
            let db23 = vreinterpretq_s16_u16(vsubl_u8(s_hi, vget_high_u8(pb)));

            // Low 4 lanes = mode m0, high 4 lanes = mode m0 + 1.
            let r0 = vcombine_s16(vget_low_s16(da01), vget_low_s16(db01));
            let r1 = vcombine_s16(vget_high_s16(da01), vget_high_s16(db01));
            let r2 = vcombine_s16(vget_low_s16(da23), vget_low_s16(db23));
            let r3 = vcombine_s16(vget_high_s16(da23), vget_high_s16(db23));

            // Pass 1 (vertical butterfly across both 4x4 blocks simultaneously).
            let a0 = vaddq_s16(r0, r2);
            let a1 = vaddq_s16(r1, r3);
            let a2 = vsubq_s16(r1, r3);
            let a3 = vsubq_s16(r0, r2);
            let t0 = vaddq_s16(a0, a1);
            let t1 = vaddq_s16(a3, a2);
            let t2 = vsubq_s16(a3, a2);
            let t3 = vsubq_s16(a0, a1);

            // Simultaneous in-lane 4x4 transpose of both 64-bit halves.
            let u01 = vtrnq_s16(t0, t1);
            let u23 = vtrnq_s16(t2, t3);
            let v02 = vtrnq_s32(vreinterpretq_s32_s16(u01.0), vreinterpretq_s32_s16(u23.0));
            let v13 = vtrnq_s32(vreinterpretq_s32_s16(u01.1), vreinterpretq_s32_s16(u23.1));
            let c0 = vreinterpretq_s16_s32(v02.0);
            let c1 = vreinterpretq_s16_s32(v13.0);
            let c2 = vreinterpretq_s16_s32(v02.1);
            let c3 = vreinterpretq_s16_s32(v13.1);

            // Pass 2 (horizontal butterfly + absolute sum).
            let b0 = vaddq_s16(c0, c2);
            let b1 = vaddq_s16(c1, c3);
            let b2 = vsubq_s16(c1, c3);
            let b3 = vsubq_s16(c0, c2);

            let s0 = vreinterpretq_u16_s16(vabsq_s16(vaddq_s16(b0, b1)));
            let s1 = vreinterpretq_u16_s16(vabsq_s16(vaddq_s16(b3, b2)));
            let s2 = vreinterpretq_u16_s16(vabsq_s16(vsubq_s16(b3, b2)));
            let s3 = vreinterpretq_u16_s16(vabsq_s16(vsubq_s16(b0, b1)));
            let tot = vaddq_u16(vaddq_u16(s0, s1), vaddq_u16(s2, s3));

            out[m0] = (vaddlv_u16(vget_low_u16(tot)) + 1) >> 1;
            out[m0 + 1] = (vaddlv_u16(vget_high_u16(tot)) + 1) >> 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    use crate::vp8_enc_dsp::bgra_to_yuv420_row_pair_scalar;

    #[target_feature(enable = "sse2")]
    pub unsafe fn bgra_to_yuv420_row_pair(
        row0: &[u8],
        row1: &[u8],
        width: usize,
        y0: &mut [u8],
        y1: &mut [u8],
        u_out: &mut [u8],
        v_out: &mut [u8],
    ) {
        let uv_w = (width + 1) >> 1;
        assert!(row0.len() >= width * 4 && row1.len() >= width * 4);
        assert!(y0.len() >= width && y1.len() >= width);
        assert!(u_out.len() >= uv_w && v_out.len() >= uv_w);

        // Process 4 pixels (16 BGRA bytes -> 4 Y0, 4 Y1, 2 U, 2 V) per iteration.
        // Note: `_mm_madd_epi16` multiplies signed `i16`, so split `33059 = 32768 + 291`.
        let coeff_y_bg = _mm_set1_epi32((291 << 16) | 6420); // [B=6420, G=291]
        let coeff_y_ra = _mm_set1_epi32(16839); // [R=16839, A=0]
        let y_bias = _mm_set1_epi32((16 << 16) + 32768);
        let zero = _mm_setzero_si128();

        let mut x = 0usize;
        let mut p = 0usize;
        while x + 4 <= width {
            // SAFETY: `x + 4 <= width`, asserted slice lengths above.
            let (raw0, raw1) = unsafe {
                (
                    _mm_loadu_si128(row0.as_ptr().add(x * 4) as *const __m128i),
                    _mm_loadu_si128(row1.as_ptr().add(x * 4) as *const __m128i),
                )
            };

            // Unpack 4 BGRA pixels into 2x [B0, G0, R0, A0, B1, G1, R1, A1] i16 vectors.
            let compute_y4 = |raw: __m128i| -> u32 {
                let lo = _mm_unpacklo_epi8(raw, zero); // px0, px1
                let hi = _mm_unpackhi_epi8(raw, zero); // px2, px3
                // Separate [B, G] pairs and [R, A] pairs in 32-bit lanes.
                let bg01 = _mm_unpacklo_epi32(lo, hi); // Wait: unpacklo_epi32 gives [BG0, BG2, RA0, RA2]
                let ra01 = _mm_unpackhi_epi32(lo, hi); // [BG1, BG3, RA1, RA3]
                let bg = _mm_unpacklo_epi32(bg01, ra01); // [BG0, BG1, BG2, BG3]
                let ra = _mm_unpackhi_epi32(bg01, ra01); // [RA0, RA1, RA2, RA3]
                let sum_bg = _mm_madd_epi16(bg, coeff_y_bg);
                let sum_g_hi = _mm_slli_epi32::<15>(_mm_srli_epi32::<16>(bg));
                let sum_r = _mm_madd_epi16(ra, coeff_y_ra);
                let y32 = _mm_srli_epi32::<16>(_mm_add_epi32(
                    _mm_add_epi32(_mm_add_epi32(sum_bg, sum_g_hi), sum_r),
                    y_bias,
                ));
                let y16 = _mm_packs_epi32(y32, zero);
                let y8 = _mm_packus_epi16(y16, zero);
                _mm_cvtsi128_si32(y8) as u32
            };

            let y0_w = compute_y4(raw0);
            let y1_w = compute_y4(raw1);

            // Pairwise 2x2 sum of (B, G, R, A) for 2 chroma pairs using SSE2 16-bit add.
            let lo0 = _mm_unpacklo_epi8(raw0, zero);
            let hi0 = _mm_unpackhi_epi8(raw0, zero);
            let lo1 = _mm_unpacklo_epi8(raw1, zero);
            let hi1 = _mm_unpackhi_epi8(raw1, zero);
            let v0 = _mm_add_epi16(lo0, lo1); // [px00+10 (4xi16), px01+11 (4xi16)]
            let v1 = _mm_add_epi16(hi0, hi1); // [px02+12 (4xi16), px03+13 (4xi16)]
            // Horizontal add pair 0 (lo64+hi64 of v0) and pair 1 (lo64+hi64 of v1).
            let pair0 = _mm_add_epi16(v0, _mm_srli_si128::<8>(v0));
            let pair1 = _mm_add_epi16(v1, _mm_srli_si128::<8>(v1));
            let pairs = _mm_unpacklo_epi64(pair0, pair1); // [sb0, sg0, sr0, sa0, sb1, sg1, sr1, sa1]

            let sb0 = _mm_extract_epi16::<0>(pairs);
            let sg0 = _mm_extract_epi16::<1>(pairs);
            let sr0 = _mm_extract_epi16::<2>(pairs);
            let sb1 = _mm_extract_epi16::<4>(pairs);
            let sg1 = _mm_extract_epi16::<5>(pairs);
            let sr1 = _mm_extract_epi16::<6>(pairs);

            let u0 = ((-9719 * sr0 - 19081 * sg0 + 28800 * sb0 + (1 << 17) + (128 << 18)) >> 18).clamp(0, 255) as u8;
            let v0_c = ((28800 * sr0 - 24116 * sg0 - 4684 * sb0 + (1 << 17) + (128 << 18)) >> 18).clamp(0, 255) as u8;
            let u1 = ((-9719 * sr1 - 19081 * sg1 + 28800 * sb1 + (1 << 17) + (128 << 18)) >> 18).clamp(0, 255) as u8;
            let v1_c = ((28800 * sr1 - 24116 * sg1 - 4684 * sb1 + (1 << 17) + (128 << 18)) >> 18).clamp(0, 255) as u8;

            // SAFETY: `x + 4 <= width` and `p + 2 <= uv_w`.
            unsafe {
                (y0.as_mut_ptr().add(x) as *mut u32).write_unaligned(y0_w);
                (y1.as_mut_ptr().add(x) as *mut u32).write_unaligned(y1_w);
            }
            u_out[p] = u0;
            u_out[p + 1] = u1;
            v_out[p] = v0_c;
            v_out[p + 1] = v1_c;

            x += 4;
            p += 2;
        }
        if x < width {
            bgra_to_yuv420_row_pair_scalar(
                &row0[x * 4..],
                &row1[x * 4..],
                width - x,
                &mut y0[x..],
                &mut y1[x..],
                &mut u_out[p..],
                &mut v_out[p..],
            );
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load_row4_diff(src: *const u8, pred: *const u8) -> __m128i {
        let zero = _mm_setzero_si128();
        // SAFETY: caller ensures 4 bytes readable at `src` and `pred`.
        let sw = unsafe { (src as *const i32).read_unaligned() };
        let pw = unsafe { (pred as *const i32).read_unaligned() };
        let sv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(sw), zero), zero);
        let pv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(pw), zero), zero);
        _mm_sub_epi32(sv, pv)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn transpose_4x4_epi32(
        r0: __m128i,
        r1: __m128i,
        r2: __m128i,
        r3: __m128i,
    ) -> (__m128i, __m128i, __m128i, __m128i) {
        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);
        (
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        )
    }

    /// Computes `a * c0 + b * c1` for 4 signed 16-bit-range `i32` lanes using `_mm_madd_epi16` (pure SSE2).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn lincomb_epi32(a: __m128i, b: __m128i, c0: i16, c1: i16) -> __m128i {
        let a16 = _mm_packs_epi32(a, a);
        let b16 = _mm_packs_epi32(b, b);
        let ab = _mm_unpacklo_epi16(a16, b16); // [a0, b0, a1, b1, a2, b2, a3, b3]
        let coeff = _mm_set1_epi32(((c1 as u16 as u32) << 16) as i32 | (c0 as u16 as i32));
        _mm_madd_epi16(ab, coeff)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn forward_dct4x4(
        src: &[u8],
        src_off: usize,
        src_stride: usize,
        pred: &[u8],
        pred_off: usize,
        pred_stride: usize,
        out: &mut [i16; 16],
    ) {
        assert!(src_off + 3 * src_stride + 4 <= src.len());
        assert!(pred_off + 3 * pred_stride + 4 <= pred.len());

        // SAFETY: asserted bounds above.
        let (r0, r1, r2, r3) = unsafe {
            let sp = src.as_ptr().add(src_off);
            let pp = pred.as_ptr().add(pred_off);
            (
                load_row4_diff(sp, pp),
                load_row4_diff(sp.add(src_stride), pp.add(pred_stride)),
                load_row4_diff(sp.add(2 * src_stride), pp.add(2 * pred_stride)),
                load_row4_diff(sp.add(3 * src_stride), pp.add(3 * pred_stride)),
            )
        };

        let (d0, d1, d2, d3) = unsafe { transpose_4x4_epi32(r0, r1, r2, r3) };

        let a0 = _mm_add_epi32(d0, d3);
        let a1 = _mm_add_epi32(d1, d2);
        let a2 = _mm_sub_epi32(d1, d2);
        let a3 = _mm_sub_epi32(d0, d3);

        let t0 = _mm_slli_epi32::<3>(_mm_add_epi32(a0, a1));
        let t1 = _mm_srai_epi32::<9>(_mm_add_epi32(
            unsafe { lincomb_epi32(a2, a3, 2217, 5352) },
            _mm_set1_epi32(1812),
        ));
        let t2 = _mm_slli_epi32::<3>(_mm_sub_epi32(a0, a1));
        let t3 = _mm_srai_epi32::<9>(_mm_add_epi32(
            unsafe { lincomb_epi32(a3, a2, 2217, -5352) },
            _mm_set1_epi32(937),
        ));

        let (row0, row1, row2, row3) = unsafe { transpose_4x4_epi32(t0, t1, t2, t3) };

        let b0 = _mm_add_epi32(row0, row3);
        let b1 = _mm_add_epi32(row1, row2);
        let b2 = _mm_sub_epi32(row1, row2);
        let b3 = _mm_sub_epi32(row0, row3);

        let c7 = _mm_set1_epi32(7);
        let zero = _mm_setzero_si128();
        let one = _mm_set1_epi32(1);

        let o0 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_add_epi32(b0, b1), c7));
        let nz_b3 = _mm_add_epi32(one, _mm_cmpeq_epi32(b3, zero));
        let o1 = _mm_add_epi32(
            _mm_srai_epi32::<16>(_mm_add_epi32(
                unsafe { lincomb_epi32(b2, b3, 2217, 5352) },
                _mm_set1_epi32(12000),
            )),
            nz_b3,
        );
        let o2 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_sub_epi32(b0, b1), c7));
        let o3 = _mm_srai_epi32::<16>(_mm_add_epi32(
            unsafe { lincomb_epi32(b3, b2, 2217, -5352) },
            _mm_set1_epi32(51000),
        ));

        let q01 = _mm_packs_epi32(o0, o1);
        let q23 = _mm_packs_epi32(o2, o3);
        // SAFETY: `out` has 16 `i16` elements.
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, q01);
            _mm_storeu_si128(out.as_mut_ptr().add(8) as *mut __m128i, q23);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn forward_wht4x4(dcs: &[i16; 16], out: &mut [i16; 16]) {
        // SAFETY: `dcs` has 16 `i16` elements.
        let (v01, v23) = unsafe {
            (
                _mm_loadu_si128(dcs.as_ptr() as *const __m128i),
                _mm_loadu_si128(dcs.as_ptr().add(8) as *const __m128i),
            )
        };
        let s01 = _mm_srai_epi16::<15>(v01);
        let s23 = _mm_srai_epi16::<15>(v23);
        let r0 = _mm_unpacklo_epi16(v01, s01);
        let r1 = _mm_unpackhi_epi16(v01, s01);
        let r2 = _mm_unpacklo_epi16(v23, s23);
        let r3 = _mm_unpackhi_epi16(v23, s23);

        let (d0, d1, d2, d3) = unsafe { transpose_4x4_epi32(r0, r1, r2, r3) };
        let a0 = _mm_add_epi32(d0, d2);
        let a1 = _mm_add_epi32(d1, d3);
        let a2 = _mm_sub_epi32(d1, d3);
        let a3 = _mm_sub_epi32(d0, d2);
        let t0 = _mm_add_epi32(a0, a1);
        let t1 = _mm_add_epi32(a3, a2);
        let t2 = _mm_sub_epi32(a3, a2);
        let t3 = _mm_sub_epi32(a0, a1);

        let (row0, row1, row2, row3) = unsafe { transpose_4x4_epi32(t0, t1, t2, t3) };
        let b0 = _mm_add_epi32(row0, row2);
        let b1 = _mm_add_epi32(row1, row3);
        let b2 = _mm_sub_epi32(row1, row3);
        let b3 = _mm_sub_epi32(row0, row2);

        let o0 = _mm_srai_epi32::<1>(_mm_add_epi32(b0, b1));
        let o1 = _mm_srai_epi32::<1>(_mm_add_epi32(b3, b2));
        let o2 = _mm_srai_epi32::<1>(_mm_sub_epi32(b3, b2));
        let o3 = _mm_srai_epi32::<1>(_mm_sub_epi32(b0, b1));

        // Low-16 truncation (wrapping `as i16` matching scalar even for extreme synthetic inputs).
        let q01 = _mm_packs_epi32(
            _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(o0)),
            _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(o1)),
        );
        let q23 = _mm_packs_epi32(
            _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(o2)),
            _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(o3)),
        );
        // SAFETY: `out` has 16 `i16` elements.
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, q01);
            _mm_storeu_si128(out.as_mut_ptr().add(8) as *mut __m128i, q23);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn forward_dct4x4_tight(src: &[u8; 16], pred: &[u8; 16], out: &mut [i16; 16]) {
        unsafe { forward_dct4x4(src, 0, 4, pred, 0, 4, out) };
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn predict_16x16_tm(top: &[u8; 16], left: &[u8; 16], tl: u8, out: &mut [u8; 256]) {
        let zero = _mm_setzero_si128();
        let tl_v = _mm_set1_epi16(tl as i16);
        // SAFETY: `top` is 16 bytes.
        let tv = unsafe { _mm_loadu_si128(top.as_ptr() as *const __m128i) };
        let top_lo = _mm_sub_epi16(_mm_unpacklo_epi8(tv, zero), tl_v);
        let top_hi = _mm_sub_epi16(_mm_unpackhi_epi8(tv, zero), tl_v);
        for (y, &l) in left.iter().enumerate() {
            let lv = _mm_set1_epi16(l as i16);
            let row = _mm_packus_epi16(_mm_add_epi16(top_lo, lv), _mm_add_epi16(top_hi, lv));
            // SAFETY: `y * 16 + 16 <= 256`.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(y * 16) as *mut __m128i, row) };
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn predict_8x8_tm(top: &[u8; 8], left: &[u8; 8], tl: u8, out: &mut [u8; 64]) {
        let zero = _mm_setzero_si128();
        let tl_v = _mm_set1_epi16(tl as i16);
        // SAFETY: `top` is 8 bytes.
        let tv = unsafe { _mm_loadl_epi64(top.as_ptr() as *const __m128i) };
        let base = _mm_sub_epi16(_mm_unpacklo_epi8(tv, zero), tl_v);
        for (y, &l) in left.iter().enumerate() {
            let lv = _mm_set1_epi16(l as i16);
            let row = _mm_packus_epi16(_mm_add_epi16(base, lv), zero);
            // SAFETY: `y * 8 + 8 <= 64`.
            unsafe { _mm_storel_epi64(out.as_mut_ptr().add(y * 8) as *mut __m128i, row) };
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn sse_chunk16(a: *const u8, b: *const u8, acc: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        // SAFETY: caller ensures 16 bytes readable at `a` and `b`.
        let va = unsafe { _mm_loadu_si128(a as *const __m128i) };
        let vb = unsafe { _mm_loadu_si128(b as *const __m128i) };
        let diff = _mm_or_si128(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
        let lo = _mm_unpacklo_epi8(diff, zero);
        let hi = _mm_unpackhi_epi8(diff, zero);
        let acc = _mm_add_epi32(acc, _mm_madd_epi16(lo, lo));
        _mm_add_epi32(acc, _mm_madd_epi16(hi, hi))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum_epi32(v: __m128i) -> u32 {
        let s1 = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
        let s2 = _mm_add_epi32(s1, _mm_srli_si128::<4>(s1));
        _mm_cvtsi128_si32(s2) as u32
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sse4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
        unsafe { hsum_epi32(sse_chunk16(a.as_ptr(), b.as_ptr(), _mm_setzero_si128())) }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sse8x8(a: &[u8; 64], b: &[u8; 64]) -> u32 {
        let mut acc = _mm_setzero_si128();
        for i in 0..4 {
            acc = unsafe { sse_chunk16(a.as_ptr().add(i * 16), b.as_ptr().add(i * 16), acc) };
        }
        unsafe { hsum_epi32(acc) }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
        let mut acc = _mm_setzero_si128();
        for i in 0..16 {
            acc = unsafe { sse_chunk16(a.as_ptr().add(i * 16), b.as_ptr().add(i * 16), acc) };
        }
        unsafe { hsum_epi32(acc) }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn ac_sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
        let zero = _mm_setzero_si128();
        let mut acc = zero;
        let mut sum_a = zero;
        let mut sum_b = zero;
        for i in 0..16 {
            // SAFETY: `i * 16 + 16 <= 256`.
            let (va, vb) = unsafe {
                (
                    _mm_loadu_si128(a.as_ptr().add(i * 16) as *const __m128i),
                    _mm_loadu_si128(b.as_ptr().add(i * 16) as *const __m128i),
                )
            };
            sum_a = _mm_add_epi32(sum_a, _mm_sad_epu8(va, zero));
            sum_b = _mm_add_epi32(sum_b, _mm_sad_epu8(vb, zero));
            let diff = _mm_or_si128(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
            let lo = _mm_unpacklo_epi8(diff, zero);
            let hi = _mm_unpackhi_epi8(diff, zero);
            acc = _mm_add_epi32(acc, _mm_madd_epi16(lo, lo));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(hi, hi));
        }
        let sse = unsafe { hsum_epi32(acc) };
        let sa = unsafe { hsum_epi32(sum_a) } as i64;
        let sb = unsafe { hsum_epi32(sum_b) } as i64;
        let sum = sa - sb;
        let dc = ((sum * sum) >> 8) as u32;
        sse.saturating_sub(dc)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn satd4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
        let zero = _mm_setzero_si128();
        // SAFETY: `a` and `b` are 16 bytes each.
        let (va, vb) = unsafe {
            (
                _mm_loadu_si128(a.as_ptr() as *const __m128i),
                _mm_loadu_si128(b.as_ptr() as *const __m128i),
            )
        };
        let d01 = _mm_sub_epi16(_mm_unpacklo_epi8(va, zero), _mm_unpacklo_epi8(vb, zero));
        let d23 = _mm_sub_epi16(_mm_unpackhi_epi8(va, zero), _mm_unpackhi_epi8(vb, zero));
        // Pack rows into 64-bit halves: r0 = lo64(d01), r1 = hi64(d01), r2 = lo64(d23), r3 = hi64(d23).
        let r0 = d01;
        let r1 = _mm_srli_si128::<8>(d01);
        let r2 = d23;
        let r3 = _mm_srli_si128::<8>(d23);

        let a0 = _mm_add_epi16(r0, r2);
        let a1 = _mm_add_epi16(r1, r3);
        let a2 = _mm_sub_epi16(r1, r3);
        let a3 = _mm_sub_epi16(r0, r2);
        let t0 = _mm_add_epi16(a0, a1);
        let t1 = _mm_add_epi16(a3, a2);
        let t2 = _mm_sub_epi16(a3, a2);
        let t3 = _mm_sub_epi16(a0, a1);

        // Transpose 4x4 in low 64 bits.
        let p01 = _mm_unpacklo_epi16(t0, t1);
        let p23 = _mm_unpacklo_epi16(t2, t3);
        let c01 = _mm_unpacklo_epi32(p01, p23);
        let c23 = _mm_unpackhi_epi32(p01, p23);
        let c0 = c01;
        let c1 = _mm_srli_si128::<8>(c01);
        let c2 = c23;
        let c3 = _mm_srli_si128::<8>(c23);

        let b0 = _mm_add_epi16(c0, c2);
        let b1 = _mm_add_epi16(c1, c3);
        let b2 = _mm_sub_epi16(c1, c3);
        let b3 = _mm_sub_epi16(c0, c2);

        let v0 = _mm_unpacklo_epi64(_mm_add_epi16(b0, b1), _mm_add_epi16(b3, b2));
        let v1 = _mm_unpacklo_epi64(_mm_sub_epi16(b3, b2), _mm_sub_epi16(b0, b1));
        let abs0 = _mm_max_epi16(v0, _mm_sub_epi16(zero, v0));
        let abs1 = _mm_max_epi16(v1, _mm_sub_epi16(zero, v1));
        let sum16 = _mm_add_epi16(abs0, abs1);
        let sum32 = _mm_madd_epi16(sum16, _mm_set1_epi16(1));
        let sum = unsafe { hsum_epi32(sum32) };
        (sum + 1) >> 1
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn satd4x4_all10(src: &[u8; 16], preds: &[[u8; 16]; 10]) -> [u32; 10] {
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(1);
        // SAFETY: `src` is 16 bytes.
        let va = unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) };
        let s01 = _mm_unpacklo_epi8(va, zero);
        let s23 = _mm_unpackhi_epi8(va, zero);
        let mut out = [0u32; 10];
        for (m, pred) in preds.iter().enumerate() {
            // SAFETY: `pred` is 16 bytes.
            let vb = unsafe { _mm_loadu_si128(pred.as_ptr() as *const __m128i) };
            let d01 = _mm_sub_epi16(s01, _mm_unpacklo_epi8(vb, zero));
            let d23 = _mm_sub_epi16(s23, _mm_unpackhi_epi8(vb, zero));
            let r0 = d01;
            let r1 = _mm_srli_si128::<8>(d01);
            let r2 = d23;
            let r3 = _mm_srli_si128::<8>(d23);

            let a0 = _mm_add_epi16(r0, r2);
            let a1 = _mm_add_epi16(r1, r3);
            let a2 = _mm_sub_epi16(r1, r3);
            let a3 = _mm_sub_epi16(r0, r2);
            let t0 = _mm_add_epi16(a0, a1);
            let t1 = _mm_add_epi16(a3, a2);
            let t2 = _mm_sub_epi16(a3, a2);
            let t3 = _mm_sub_epi16(a0, a1);

            let p01 = _mm_unpacklo_epi16(t0, t1);
            let p23 = _mm_unpacklo_epi16(t2, t3);
            let c01 = _mm_unpacklo_epi32(p01, p23);
            let c23 = _mm_unpackhi_epi32(p01, p23);
            let c0 = c01;
            let c1 = _mm_srli_si128::<8>(c01);
            let c2 = c23;
            let c3 = _mm_srli_si128::<8>(c23);

            let b0 = _mm_add_epi16(c0, c2);
            let b1 = _mm_add_epi16(c1, c3);
            let b2 = _mm_sub_epi16(c1, c3);
            let b3 = _mm_sub_epi16(c0, c2);

            let v0 = _mm_unpacklo_epi64(_mm_add_epi16(b0, b1), _mm_add_epi16(b3, b2));
            let v1 = _mm_unpacklo_epi64(_mm_sub_epi16(b3, b2), _mm_sub_epi16(b0, b1));
            let abs0 = _mm_max_epi16(v0, _mm_sub_epi16(zero, v0));
            let abs1 = _mm_max_epi16(v1, _mm_sub_epi16(zero, v1));
            let sum32 = _mm_madd_epi16(_mm_add_epi16(abs0, abs1), ones);
            out[m] = (unsafe { hsum_epi32(sum32) } + 1) >> 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_kernels_match_scalar_bit_exact() {
        let mut rng = 0x51D0_EB80_CAFE_BABEu64;
        let mut next_u8 = || -> u8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 24) as u8
        };

        // 1. BGRA -> YUV420 across odd & even widths.
        for width in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 64, 127, 257] {
            let row0: Vec<u8> = (0..width * 4).map(|_| next_u8()).collect();
            let row1: Vec<u8> = (0..width * 4).map(|_| next_u8()).collect();
            let uv_w = (width + 1) >> 1;
            let (mut y0_s, mut y1_s, mut u_s, mut v_s) = (vec![0; width], vec![0; width], vec![0; uv_w], vec![0; uv_w]);
            let (mut y0_v, mut y1_v, mut u_v, mut v_v) = (vec![0; width], vec![0; width], vec![0; uv_w], vec![0; uv_w]);
            bgra_to_yuv420_row_pair_scalar(&row0, &row1, width, &mut y0_s, &mut y1_s, &mut u_s, &mut v_s);
            bgra_to_yuv420_row_pair(&row0, &row1, width, &mut y0_v, &mut y1_v, &mut u_v, &mut v_v);
            assert_eq!(y0_v, y0_s, "y0 mismatch width={width}");
            assert_eq!(y1_v, y1_s, "y1 mismatch width={width}");
            assert_eq!(u_v, u_s, "u mismatch width={width}");
            assert_eq!(v_v, v_s, "v mismatch width={width}");
        }

        // 2. Forward 4x4 DCT across extreme & random inputs.
        for case in 0..200 {
            let mut src = [0u8; 64];
            let mut pred = [0u8; 64];
            for i in 0..64 {
                src[i] = match case {
                    0 => 255,
                    1 => 0,
                    _ => next_u8(),
                };
                pred[i] = match case {
                    0 => 0,
                    1 => 255,
                    _ => next_u8(),
                };
            }
            let mut out_s = [0i16; 16];
            let mut out_v = [0i16; 16];
            forward_dct4x4_scalar(&src, 4, 16, &pred, 0, 8, &mut out_s);
            forward_dct4x4(&src, 4, 16, &pred, 0, 8, &mut out_v);
            assert_eq!(out_v, out_s, "fdct mismatch case={case}");
        }

        // 3. SSE & SATD.
        for _ in 0..100 {
            let a4 = core::array::from_fn(|_| next_u8());
            let b4 = core::array::from_fn(|_| next_u8());
            assert_eq!(sse4x4(&a4, &b4), sse4x4_scalar(&a4, &b4));
            assert_eq!(satd4x4(&a4, &b4), satd4x4_scalar(&a4, &b4));

            let a8 = core::array::from_fn(|_| next_u8());
            let b8 = core::array::from_fn(|_| next_u8());
            assert_eq!(sse8x8(&a8, &b8), sse8x8_scalar(&a8, &b8));

            let a16 = core::array::from_fn(|_| next_u8());
            let b16 = core::array::from_fn(|_| next_u8());
            assert_eq!(sse16x16(&a16, &b16), sse16x16_scalar(&a16, &b16));
            assert_eq!(ac_sse16x16(&a16, &b16), ac_sse16x16_scalar(&a16, &b16));

            let preds10: [[u8; 16]; 10] = core::array::from_fn(|_| core::array::from_fn(|_| next_u8()));
            assert_eq!(satd4x4_all10(&a4, &preds10), satd4x4_all10_scalar(&a4, &preds10));

            let mut out_ts = [0i16; 16];
            let mut out_tv = [0i16; 16];
            forward_dct4x4_scalar(&a4, 0, 4, &b4, 0, 4, &mut out_ts);
            forward_dct4x4_tight(&a4, &b4, &mut out_tv);
            assert_eq!(out_tv, out_ts);

            let dcs: [i16; 16] = core::array::from_fn(|k| ((next_u8() as i16) - 128) * 16 + (k as i16));
            let (mut wht_s, mut wht_v) = ([0i16; 16], [0i16; 16]);
            forward_wht4x4_scalar(&dcs, &mut wht_s);
            forward_wht4x4(&dcs, &mut wht_v);
            assert_eq!(wht_v, wht_s);

            let top16: [u8; 16] = core::array::from_fn(|_| next_u8());
            let left16: [u8; 16] = core::array::from_fn(|_| next_u8());
            let tl = next_u8();
            let (mut tm16_s, mut tm16_v) = ([0u8; 256], [0u8; 256]);
            predict_16x16_tm_scalar(&top16, &left16, tl, &mut tm16_s);
            predict_16x16_tm(&top16, &left16, tl, &mut tm16_v);
            assert_eq!(tm16_v, tm16_s);

            let top8: [u8; 8] = core::array::from_fn(|_| next_u8());
            let left8: [u8; 8] = core::array::from_fn(|_| next_u8());
            let (mut tm8_s, mut tm8_v) = ([0u8; 64], [0u8; 64]);
            predict_8x8_tm_scalar(&top8, &left8, tl, &mut tm8_s);
            predict_8x8_tm(&top8, &left8, tl, &mut tm8_v);
            assert_eq!(tm8_v, tm8_s);
        }
    }
}
