//! SIMD kernels (aarch64 NEON + x86_64 SSE2) for VP8 in-loop deblocking filters (RFC 6386 §15).
//!
//! Processes 16 luma pixels or 8 U + 8 V chroma pixels simultaneously in one 128-bit
//! vector register, with all-zero mask early-out and exact scalar references kept in
//! `vp8_loopfilter.rs`.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8_loopfilter::{filter_loop_mb_scalar, filter_loop_simple_scalar, filter_loop_sub_scalar};

/// Horizontal simple edge filter (16 pixels along a row; `step = stride`, `advance = 1`).
#[inline]
pub fn hfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::hfilter16_simple(plane, pos, stride, thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16_simple(plane, pos, stride, thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_simple_scalar(plane, pos, stride, 1, 16, thresh);
}

/// Vertical simple edge filter (16 rows along a column; `step = 1`, `advance = stride`).
#[inline]
pub fn vfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::vfilter16_simple(plane, pos, stride, thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16_simple(plane, pos, stride, thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_simple_scalar(plane, pos, 1, stride, 16, thresh);
}

/// Horizontal macroblock-edge normal filter (16 luma pixels).
#[inline]
pub fn hfilter16_mb(plane: &mut [u8], pos: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::hfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, true) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, true) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_mb_scalar(plane, pos, stride, 1, 16, thresh, ithresh, hev_thresh);
}

/// Horizontal subblock-edge normal filter (16 luma pixels).
#[inline]
pub fn hfilter16_sub(plane: &mut [u8], pos: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::hfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, false) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, false) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_sub_scalar(plane, pos, stride, 1, 16, thresh, ithresh, hev_thresh);
}

/// Vertical macroblock-edge normal filter (16 luma rows).
#[inline]
pub fn vfilter16_mb(plane: &mut [u8], pos: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::vfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, true) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, true) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_mb_scalar(plane, pos, 1, stride, 16, thresh, ithresh, hev_thresh);
}

/// Vertical subblock-edge normal filter (16 luma rows).
#[inline]
pub fn vfilter16_sub(plane: &mut [u8], pos: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::vfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, false) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16_normal(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8, false) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_sub_scalar(plane, pos, 1, stride, 16, thresh, ithresh, hev_thresh);
}

/// Paired horizontal normal filter for 8 U + 8 V chroma pixels simultaneously.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn hfilter8uv(
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    pos: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
    is_mb: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            neon::hfilter8uv_normal(
                u_plane,
                v_plane,
                pos,
                stride,
                thresh as u8,
                ithresh as u8,
                hev_thresh as u8,
                is_mb,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            sse2::hfilter8uv_normal(
                u_plane,
                v_plane,
                pos,
                stride,
                thresh as u8,
                ithresh as u8,
                hev_thresh as u8,
                is_mb,
            )
        };
        return;
    }
    #[allow(unreachable_code)]
    if is_mb {
        filter_loop_mb_scalar(u_plane, pos, stride, 1, 8, thresh, ithresh, hev_thresh);
        filter_loop_mb_scalar(v_plane, pos, stride, 1, 8, thresh, ithresh, hev_thresh);
    } else {
        filter_loop_sub_scalar(u_plane, pos, stride, 1, 8, thresh, ithresh, hev_thresh);
        filter_loop_sub_scalar(v_plane, pos, stride, 1, 8, thresh, ithresh, hev_thresh);
    }
}

/// Paired vertical normal filter for 8 U + 8 V chroma rows simultaneously.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn vfilter8uv(
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    pos: usize,
    stride: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
    is_mb: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            neon::vfilter8uv_normal(
                u_plane,
                v_plane,
                pos,
                stride,
                thresh as u8,
                ithresh as u8,
                hev_thresh as u8,
                is_mb,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            sse2::vfilter8uv_normal(
                u_plane,
                v_plane,
                pos,
                stride,
                thresh as u8,
                ithresh as u8,
                hev_thresh as u8,
                is_mb,
            )
        };
        return;
    }
    #[allow(unreachable_code)]
    if is_mb {
        filter_loop_mb_scalar(u_plane, pos, 1, stride, 8, thresh, ithresh, hev_thresh);
        filter_loop_mb_scalar(v_plane, pos, 1, stride, 8, thresh, ithresh, hev_thresh);
    } else {
        filter_loop_sub_scalar(u_plane, pos, 1, stride, 8, thresh, ithresh, hev_thresh);
        filter_loop_sub_scalar(v_plane, pos, 1, stride, 8, thresh, ithresh, hev_thresh);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn load16(slice: &[u8]) -> uint8x16_t {
        assert!(slice.len() >= 16);
        // SAFETY: asserted `slice.len() >= 16`.
        unsafe { vld1q_u8(slice.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store16(slice: &mut [u8], v: uint8x16_t) {
        assert!(slice.len() >= 16);
        // SAFETY: asserted `slice.len() >= 16`.
        unsafe { vst1q_u8(slice.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load8(slice: &[u8]) -> uint8x8_t {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { vld1_u8(slice.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store8(slice: &mut [u8], v: uint8x8_t) {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { vst1_u8(slice.as_mut_ptr(), v) }
    }

    /// 8x8 byte matrix transpose in NEON registers (3 stages: 8-bit, 16-bit, 32-bit).
    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_8x8(r: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
        // Stage 1: 8-bit interleave pairs
        let t0 = vtrn1_u8(r[0], r[1]);
        let t1 = vtrn2_u8(r[0], r[1]);
        let t2 = vtrn1_u8(r[2], r[3]);
        let t3 = vtrn2_u8(r[2], r[3]);
        let t4 = vtrn1_u8(r[4], r[5]);
        let t5 = vtrn2_u8(r[4], r[5]);
        let t6 = vtrn1_u8(r[6], r[7]);
        let t7 = vtrn2_u8(r[6], r[7]);

        // Stage 2: 16-bit interleave pairs
        let u0 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2)));
        let u2 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2)));
        let u1 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3)));
        let u3 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3)));
        let u4 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6)));
        let u6 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6)));
        let u5 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7)));
        let u7 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7)));

        // Stage 3: 32-bit interleave pairs
        [
            vreinterpret_u8_u32(vtrn1_u32(u0, u4)),
            vreinterpret_u8_u32(vtrn1_u32(u1, u5)),
            vreinterpret_u8_u32(vtrn1_u32(u2, u6)),
            vreinterpret_u8_u32(vtrn1_u32(u3, u7)),
            vreinterpret_u8_u32(vtrn2_u32(u0, u4)),
            vreinterpret_u8_u32(vtrn2_u32(u1, u5)),
            vreinterpret_u8_u32(vtrn2_u32(u2, u6)),
            vreinterpret_u8_u32(vtrn2_u32(u3, u7)),
        ]
    }

    /// Core 16-wide simple filter (`p1, p0, q0, q1` -> updated `(p0, q0)` if any lane active).
    #[inline]
    #[target_feature(enable = "neon")]
    fn simple_core(
        p1: uint8x16_t,
        p0: uint8x16_t,
        q0: uint8x16_t,
        q1: uint8x16_t,
        thresh: u8,
    ) -> Option<(uint8x16_t, uint8x16_t)> {
        let d0 = vabdq_u8(p0, q0);
        let d1 = vabdq_u8(p1, q1);
        let lhs = vqaddq_u8(vqaddq_u8(d0, d0), vshrq_n_u8::<1>(d1));
        let mask = vcleq_u8(lhs, vdupq_n_u8(thresh));
        if vmaxvq_u8(mask) == 0 {
            return None;
        }
        let sign = vdupq_n_u8(0x80);
        let sp1 = vreinterpretq_s8_u8(veorq_u8(p1, sign));
        let sp0 = vreinterpretq_s8_u8(veorq_u8(p0, sign));
        let sq0 = vreinterpretq_s8_u8(veorq_u8(q0, sign));
        let sq1 = vreinterpretq_s8_u8(veorq_u8(q1, sign));

        let t = vqsubq_s8(sq0, sp0);
        let a = vqaddq_s8(vqaddq_s8(vqaddq_s8(vqsubq_s8(sp1, sq1), t), t), t);
        let a = vandq_s8(a, vreinterpretq_s8_u8(mask));
        let a1 = vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(4)));
        let a2 = vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(3)));

        let np0 = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp0, a2)), sign);
        let nq0 = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq0, a1)), sign);
        Some((np0, nq0))
    }

    /// Core 16-wide normal filter (both `is_mb = true` 6-tap/2-tap and `is_mb = false` 4-tap/2-tap).
    /// Returns `true` if any lane passed the filter mask and modified `v`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn normal_core(
        v: &mut [uint8x16_t; 8], // [p3, p2, p1, p0, q0, q1, q2, q3]
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) -> bool {
        let p3 = v[0];
        let p2 = v[1];
        let p1 = v[2];
        let p0 = v[3];
        let q0 = v[4];
        let q1 = v[5];
        let q2 = v[6];
        let q3 = v[7];

        let d0 = vabdq_u8(p0, q0);
        let d1 = vabdq_u8(p1, q1);
        let outer = vcleq_u8(vqaddq_u8(vqaddq_u8(d0, d0), vshrq_n_u8::<1>(d1)), vdupq_n_u8(thresh));
        let dp1p0 = vabdq_u8(p1, p0);
        let dq1q0 = vabdq_u8(q1, q0);
        let hev_max = vmaxq_u8(dp1p0, dq1q0);
        let flat = vmaxq_u8(
            vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(p2, p1)),
            vmaxq_u8(vmaxq_u8(vabdq_u8(q3, q2), vabdq_u8(q2, q1)), hev_max),
        );
        let mask = vandq_u8(outer, vcleq_u8(flat, vdupq_n_u8(ithresh)));
        if vmaxvq_u8(mask) == 0 {
            return false;
        }
        let hev = vcgtq_u8(hev_max, vdupq_n_u8(hev_thresh));
        let mask_s = vreinterpretq_s8_u8(mask);
        let hev_s = vreinterpretq_s8_u8(hev);
        let sign = vdupq_n_u8(0x80);

        let sp1 = vreinterpretq_s8_u8(veorq_u8(p1, sign));
        let sp0 = vreinterpretq_s8_u8(veorq_u8(p0, sign));
        let sq0 = vreinterpretq_s8_u8(veorq_u8(q0, sign));
        let sq1 = vreinterpretq_s8_u8(veorq_u8(q1, sign));

        let t = vqsubq_s8(sq0, sp0);
        if !is_mb {
            // Subblock filter: HEV lanes run `do_filter2` (with `p1 - q1`), non-HEV lanes run `do_filter4` (without `p1 - q1`).
            let dp1q1 = vandq_s8(vqsubq_s8(sp1, sq1), hev_s);
            let a = vandq_s8(vqaddq_s8(vqaddq_s8(vqaddq_s8(dp1q1, t), t), t), mask_s);
            let a1 = vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(4)));
            let a2 = vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(3)));
            let a3 = vbicq_s8(vrshrq_n_s8::<1>(a1), hev_s);

            v[2] = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp1, a3)), sign);
            v[3] = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp0, a2)), sign);
            v[4] = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq0, a1)), sign);
            v[5] = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq1, a3)), sign);
        } else {
            // Macroblock filter: HEV lanes run `do_filter2`, non-HEV lanes run `do_filter6`.
            let sp2 = vreinterpretq_s8_u8(veorq_u8(p2, sign));
            let sq2 = vreinterpretq_s8_u8(veorq_u8(q2, sign));
            let a = vandq_s8(vqaddq_s8(vqaddq_s8(vqaddq_s8(vqsubq_s8(sp1, sq1), t), t), t), mask_s);
            let a_hev = vandq_s8(a, hev_s);
            let f2_a1 = vshrq_n_s8::<3>(vqaddq_s8(a_hev, vdupq_n_s8(4)));
            let f2_a2 = vshrq_n_s8::<3>(vqaddq_s8(a_hev, vdupq_n_s8(3)));

            let a_mb = vbicq_s8(a, hev_s);
            let nine = vdup_n_s8(9);
            let c63 = vdupq_n_s16(63);

            let lo9 = vmull_s8(vget_low_s8(a_mb), nine);
            let hi9 = vmull_s8(vget_high_s8(a_mb), nine);
            let lo18 = vaddq_s16(lo9, lo9);
            let hi18 = vaddq_s16(hi9, hi9);
            let lo27 = vaddq_s16(lo18, lo9);
            let hi27 = vaddq_s16(hi18, hi9);

            let a3 = vcombine_s8(
                vshrn_n_s16::<7>(vaddq_s16(lo9, c63)),
                vshrn_n_s16::<7>(vaddq_s16(hi9, c63)),
            );
            let a2 = vcombine_s8(
                vshrn_n_s16::<7>(vaddq_s16(lo18, c63)),
                vshrn_n_s16::<7>(vaddq_s16(hi18, c63)),
            );
            let a1 = vcombine_s8(
                vshrn_n_s16::<7>(vaddq_s16(lo27, c63)),
                vshrn_n_s16::<7>(vaddq_s16(hi27, c63)),
            );

            // Disjoint lanes: `a1`/`a2`/`a3` are 0 on HEV lanes; `f2_*` are 0 on non-HEV lanes.
            let d_p0 = vorrq_s8(a1, f2_a2);
            let d_q0 = vorrq_s8(a1, f2_a1);

            v[1] = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp2, a3)), sign);
            v[2] = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp1, a2)), sign);
            v[3] = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(sp0, d_p0)), sign);
            v[4] = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq0, d_q0)), sign);
            v[5] = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq1, a2)), sign);
            v[6] = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(sq2, a3)), sign);
        }
        true
    }

    #[target_feature(enable = "neon")]
    pub fn hfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        let p1 = load16(&plane[pos - 2 * stride..]);
        let p0 = load16(&plane[pos - stride..]);
        let q0 = load16(&plane[pos..]);
        let q1 = load16(&plane[pos + stride..]);
        if let Some((np0, nq0)) = simple_core(p1, p0, q0, q1, thresh) {
            store16(&mut plane[pos - stride..], np0);
            store16(&mut plane[pos..], nq0);
        }
    }

    #[target_feature(enable = "neon")]
    pub fn vfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        // Load 16 rows x 4 cols `[p1, p0, q0, q1]` cleanly into 4 u8x16 vectors.
        let mut p1_a = [0u8; 16];
        let mut p0_a = [0u8; 16];
        let mut q0_a = [0u8; 16];
        let mut q1_a = [0u8; 16];
        for r in 0..16 {
            let base = pos + r * stride - 2;
            p1_a[r] = plane[base];
            p0_a[r] = plane[base + 1];
            q0_a[r] = plane[base + 2];
            q1_a[r] = plane[base + 3];
        }
        if let Some((np0, nq0)) = simple_core(load16(&p1_a), load16(&p0_a), load16(&q0_a), load16(&q1_a), thresh) {
            store16(&mut p0_a, np0);
            store16(&mut q0_a, nq0);
            for r in 0..16 {
                let base = pos + r * stride;
                plane[base - 1] = p0_a[r];
                plane[base] = q0_a[r];
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn hfilter16_normal(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let mut v = [
            load16(&plane[pos - 4 * stride..]),
            load16(&plane[pos - 3 * stride..]),
            load16(&plane[pos - 2 * stride..]),
            load16(&plane[pos - stride..]),
            load16(&plane[pos..]),
            load16(&plane[pos + stride..]),
            load16(&plane[pos + 2 * stride..]),
            load16(&plane[pos + 3 * stride..]),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            if is_mb {
                store16(&mut plane[pos - 3 * stride..], v[1]);
                store16(&mut plane[pos + 2 * stride..], v[6]);
            }
            store16(&mut plane[pos - 2 * stride..], v[2]);
            store16(&mut plane[pos - stride..], v[3]);
            store16(&mut plane[pos..], v[4]);
            store16(&mut plane[pos + stride..], v[5]);
        }
    }

    #[target_feature(enable = "neon")]
    pub fn vfilter16_normal(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let top_rows = [
            load8(&plane[pos - 4..]),
            load8(&plane[pos + stride - 4..]),
            load8(&plane[pos + 2 * stride - 4..]),
            load8(&plane[pos + 3 * stride - 4..]),
            load8(&plane[pos + 4 * stride - 4..]),
            load8(&plane[pos + 5 * stride - 4..]),
            load8(&plane[pos + 6 * stride - 4..]),
            load8(&plane[pos + 7 * stride - 4..]),
        ];
        let bot_rows = [
            load8(&plane[pos + 8 * stride - 4..]),
            load8(&plane[pos + 9 * stride - 4..]),
            load8(&plane[pos + 10 * stride - 4..]),
            load8(&plane[pos + 11 * stride - 4..]),
            load8(&plane[pos + 12 * stride - 4..]),
            load8(&plane[pos + 13 * stride - 4..]),
            load8(&plane[pos + 14 * stride - 4..]),
            load8(&plane[pos + 15 * stride - 4..]),
        ];
        let top_t = transpose_8x8(top_rows);
        let bot_t = transpose_8x8(bot_rows);
        let mut v = [
            vcombine_u8(top_t[0], bot_t[0]),
            vcombine_u8(top_t[1], bot_t[1]),
            vcombine_u8(top_t[2], bot_t[2]),
            vcombine_u8(top_t[3], bot_t[3]),
            vcombine_u8(top_t[4], bot_t[4]),
            vcombine_u8(top_t[5], bot_t[5]),
            vcombine_u8(top_t[6], bot_t[6]),
            vcombine_u8(top_t[7], bot_t[7]),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            let out_top = transpose_8x8([
                vget_low_u8(v[0]),
                vget_low_u8(v[1]),
                vget_low_u8(v[2]),
                vget_low_u8(v[3]),
                vget_low_u8(v[4]),
                vget_low_u8(v[5]),
                vget_low_u8(v[6]),
                vget_low_u8(v[7]),
            ]);
            let out_bot = transpose_8x8([
                vget_high_u8(v[0]),
                vget_high_u8(v[1]),
                vget_high_u8(v[2]),
                vget_high_u8(v[3]),
                vget_high_u8(v[4]),
                vget_high_u8(v[5]),
                vget_high_u8(v[6]),
                vget_high_u8(v[7]),
            ]);
            for (r, &row) in out_top.iter().enumerate() {
                store8(&mut plane[pos + r * stride - 4..], row);
            }
            for (r, &row) in out_bot.iter().enumerate() {
                store8(&mut plane[pos + (r + 8) * stride - 4..], row);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn hfilter8uv_normal(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let mut v = [
            vcombine_u8(load8(&u_plane[pos - 4 * stride..]), load8(&v_plane[pos - 4 * stride..])),
            vcombine_u8(load8(&u_plane[pos - 3 * stride..]), load8(&v_plane[pos - 3 * stride..])),
            vcombine_u8(load8(&u_plane[pos - 2 * stride..]), load8(&v_plane[pos - 2 * stride..])),
            vcombine_u8(load8(&u_plane[pos - stride..]), load8(&v_plane[pos - stride..])),
            vcombine_u8(load8(&u_plane[pos..]), load8(&v_plane[pos..])),
            vcombine_u8(load8(&u_plane[pos + stride..]), load8(&v_plane[pos + stride..])),
            vcombine_u8(load8(&u_plane[pos + 2 * stride..]), load8(&v_plane[pos + 2 * stride..])),
            vcombine_u8(load8(&u_plane[pos + 3 * stride..]), load8(&v_plane[pos + 3 * stride..])),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            if is_mb {
                store8(&mut u_plane[pos - 3 * stride..], vget_low_u8(v[1]));
                store8(&mut v_plane[pos - 3 * stride..], vget_high_u8(v[1]));
                store8(&mut u_plane[pos + 2 * stride..], vget_low_u8(v[6]));
                store8(&mut v_plane[pos + 2 * stride..], vget_high_u8(v[6]));
            }
            store8(&mut u_plane[pos - 2 * stride..], vget_low_u8(v[2]));
            store8(&mut v_plane[pos - 2 * stride..], vget_high_u8(v[2]));
            store8(&mut u_plane[pos - stride..], vget_low_u8(v[3]));
            store8(&mut v_plane[pos - stride..], vget_high_u8(v[3]));
            store8(&mut u_plane[pos..], vget_low_u8(v[4]));
            store8(&mut v_plane[pos..], vget_high_u8(v[4]));
            store8(&mut u_plane[pos + stride..], vget_low_u8(v[5]));
            store8(&mut v_plane[pos + stride..], vget_high_u8(v[5]));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn vfilter8uv_normal(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let u_rows = [
            load8(&u_plane[pos - 4..]),
            load8(&u_plane[pos + stride - 4..]),
            load8(&u_plane[pos + 2 * stride - 4..]),
            load8(&u_plane[pos + 3 * stride - 4..]),
            load8(&u_plane[pos + 4 * stride - 4..]),
            load8(&u_plane[pos + 5 * stride - 4..]),
            load8(&u_plane[pos + 6 * stride - 4..]),
            load8(&u_plane[pos + 7 * stride - 4..]),
        ];
        let v_rows = [
            load8(&v_plane[pos - 4..]),
            load8(&v_plane[pos + stride - 4..]),
            load8(&v_plane[pos + 2 * stride - 4..]),
            load8(&v_plane[pos + 3 * stride - 4..]),
            load8(&v_plane[pos + 4 * stride - 4..]),
            load8(&v_plane[pos + 5 * stride - 4..]),
            load8(&v_plane[pos + 6 * stride - 4..]),
            load8(&v_plane[pos + 7 * stride - 4..]),
        ];
        let ut = transpose_8x8(u_rows);
        let vt = transpose_8x8(v_rows);
        let mut v = [
            vcombine_u8(ut[0], vt[0]),
            vcombine_u8(ut[1], vt[1]),
            vcombine_u8(ut[2], vt[2]),
            vcombine_u8(ut[3], vt[3]),
            vcombine_u8(ut[4], vt[4]),
            vcombine_u8(ut[5], vt[5]),
            vcombine_u8(ut[6], vt[6]),
            vcombine_u8(ut[7], vt[7]),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            let out_u = transpose_8x8([
                vget_low_u8(v[0]),
                vget_low_u8(v[1]),
                vget_low_u8(v[2]),
                vget_low_u8(v[3]),
                vget_low_u8(v[4]),
                vget_low_u8(v[5]),
                vget_low_u8(v[6]),
                vget_low_u8(v[7]),
            ]);
            let out_v = transpose_8x8([
                vget_high_u8(v[0]),
                vget_high_u8(v[1]),
                vget_high_u8(v[2]),
                vget_high_u8(v[3]),
                vget_high_u8(v[4]),
                vget_high_u8(v[5]),
                vget_high_u8(v[6]),
                vget_high_u8(v[7]),
            ]);
            for (r, &row) in out_u.iter().enumerate() {
                store8(&mut u_plane[pos + r * stride - 4..], row);
            }
            for (r, &row) in out_v.iter().enumerate() {
                store8(&mut v_plane[pos + r * stride - 4..], row);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load16(slice: &[u8]) -> __m128i {
        assert!(slice.len() >= 16);
        // SAFETY: asserted `slice.len() >= 16`.
        unsafe { _mm_loadu_si128(slice.as_ptr() as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn store16(slice: &mut [u8], v: __m128i) {
        assert!(slice.len() >= 16);
        // SAFETY: asserted `slice.len() >= 16`.
        unsafe { _mm_storeu_si128(slice.as_mut_ptr() as *mut __m128i, v) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load8(slice: &[u8]) -> __m128i {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { _mm_loadl_epi64(slice.as_ptr() as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn store8(slice: &mut [u8], v: __m128i) {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { _mm_storel_epi64(slice.as_mut_ptr() as *mut __m128i, v) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn abs_diff_u8(a: __m128i, b: __m128i) -> __m128i {
        _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn le_u8(a: __m128i, b: __m128i) -> __m128i {
        _mm_cmpeq_epi8(_mm_subs_epu8(a, b), _mm_setzero_si128())
    }

    /// Exact signed 8-bit arithmetic right shift by `N` (`1..=7`) via 16-bit unpack.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn sra_s8<const N: i32>(x: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let lo = _mm_srai_epi16::<N>(_mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, x)));
        let hi = _mm_srai_epi16::<N>(_mm_srai_epi16::<8>(_mm_unpackhi_epi8(zero, x)));
        _mm_packs_epi16(lo, hi)
    }

    /// Transposes two 8x8 byte blocks stacked in `top` (lanes 0..8) and `bot` (lanes 8..16).
    #[inline]
    #[target_feature(enable = "sse2")]
    fn transpose_two_8x8(top: [__m128i; 8], bot: [__m128i; 8]) -> [__m128i; 8] {
        // Pack row i: low 8 bytes = top[i], high 8 bytes = bot[i]
        let r0 = _mm_unpacklo_epi64(top[0], bot[0]);
        let r1 = _mm_unpacklo_epi64(top[1], bot[1]);
        let r2 = _mm_unpacklo_epi64(top[2], bot[2]);
        let r3 = _mm_unpacklo_epi64(top[3], bot[3]);
        let r4 = _mm_unpacklo_epi64(top[4], bot[4]);
        let r5 = _mm_unpacklo_epi64(top[5], bot[5]);
        let r6 = _mm_unpacklo_epi64(top[6], bot[6]);
        let r7 = _mm_unpacklo_epi64(top[7], bot[7]);

        // Transpose top (low halves) and bot (high halves) independently then combine.
        let t01l = _mm_unpacklo_epi8(r0, r1);
        let t23l = _mm_unpacklo_epi8(r2, r3);
        let t45l = _mm_unpacklo_epi8(r4, r5);
        let t67l = _mm_unpacklo_epi8(r6, r7);
        let t01h = _mm_unpackhi_epi8(r0, r1);
        let t23h = _mm_unpackhi_epi8(r2, r3);
        let t45h = _mm_unpackhi_epi8(r4, r5);
        let t67h = _mm_unpackhi_epi8(r6, r7);

        let u0l = _mm_unpacklo_epi16(t01l, t23l);
        let u1l = _mm_unpackhi_epi16(t01l, t23l);
        let u2l = _mm_unpacklo_epi16(t45l, t67l);
        let u3l = _mm_unpackhi_epi16(t45l, t67l);

        let u0h = _mm_unpacklo_epi16(t01h, t23h);
        let u1h = _mm_unpackhi_epi16(t01h, t23h);
        let u2h = _mm_unpacklo_epi16(t45h, t67h);
        let u3h = _mm_unpackhi_epi16(t45h, t67h);

        let c01l = _mm_unpacklo_epi32(u0l, u2l);
        let c23l = _mm_unpackhi_epi32(u0l, u2l);
        let c45l = _mm_unpacklo_epi32(u1l, u3l);
        let c67l = _mm_unpackhi_epi32(u1l, u3l);

        let c01h = _mm_unpacklo_epi32(u0h, u2h);
        let c23h = _mm_unpackhi_epi32(u0h, u2h);
        let c45h = _mm_unpacklo_epi32(u1h, u3h);
        let c67h = _mm_unpackhi_epi32(u1h, u3h);

        [
            _mm_unpacklo_epi64(c01l, c01h),
            _mm_unpackhi_epi64(c01l, c01h),
            _mm_unpacklo_epi64(c23l, c23h),
            _mm_unpackhi_epi64(c23l, c23h),
            _mm_unpacklo_epi64(c45l, c45h),
            _mm_unpackhi_epi64(c45l, c45h),
            _mm_unpacklo_epi64(c67l, c67h),
            _mm_unpackhi_epi64(c67l, c67h),
        ]
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn simple_core(p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, thresh: u8) -> Option<(__m128i, __m128i)> {
        let d0 = abs_diff_u8(p0, q0);
        let d1 = abs_diff_u8(p1, q1);
        let half_d1 = _mm_and_si128(_mm_srli_epi16::<1>(d1), _mm_set1_epi8(0x7F));
        let lhs = _mm_adds_epu8(_mm_adds_epu8(d0, d0), half_d1);
        let mask = le_u8(lhs, _mm_set1_epi8(thresh as i8));
        if _mm_movemask_epi8(mask) == 0 {
            return None;
        }
        let sign = _mm_set1_epi8(-128i8);
        let sp1 = _mm_xor_si128(p1, sign);
        let sp0 = _mm_xor_si128(p0, sign);
        let sq0 = _mm_xor_si128(q0, sign);
        let sq1 = _mm_xor_si128(q1, sign);

        let t = _mm_subs_epi8(sq0, sp0);
        let a = _mm_adds_epi8(_mm_adds_epi8(_mm_adds_epi8(_mm_subs_epi8(sp1, sq1), t), t), t);
        let a = _mm_and_si128(a, mask);
        let a1 = sra_s8::<3>(_mm_adds_epi8(a, _mm_set1_epi8(4)));
        let a2 = sra_s8::<3>(_mm_adds_epi8(a, _mm_set1_epi8(3)));

        let np0 = _mm_xor_si128(_mm_adds_epi8(sp0, a2), sign);
        let nq0 = _mm_xor_si128(_mm_subs_epi8(sq0, a1), sign);
        Some((np0, nq0))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn normal_core(v: &mut [__m128i; 8], thresh: u8, ithresh: u8, hev_thresh: u8, is_mb: bool) -> bool {
        let p3 = v[0];
        let p2 = v[1];
        let p1 = v[2];
        let p0 = v[3];
        let q0 = v[4];
        let q1 = v[5];
        let q2 = v[6];
        let q3 = v[7];

        let d0 = abs_diff_u8(p0, q0);
        let d1 = abs_diff_u8(p1, q1);
        let half_d1 = _mm_and_si128(_mm_srli_epi16::<1>(d1), _mm_set1_epi8(0x7F));
        let outer = le_u8(
            _mm_adds_epu8(_mm_adds_epu8(d0, d0), half_d1),
            _mm_set1_epi8(thresh as i8),
        );
        let dp1p0 = abs_diff_u8(p1, p0);
        let dq1q0 = abs_diff_u8(q1, q0);
        let hev_max = _mm_max_epu8(dp1p0, dq1q0);
        let flat = _mm_max_epu8(
            _mm_max_epu8(abs_diff_u8(p3, p2), abs_diff_u8(p2, p1)),
            _mm_max_epu8(_mm_max_epu8(abs_diff_u8(q3, q2), abs_diff_u8(q2, q1)), hev_max),
        );
        let mask = _mm_and_si128(outer, le_u8(flat, _mm_set1_epi8(ithresh as i8)));
        if _mm_movemask_epi8(mask) == 0 {
            return false;
        }
        let not_hev = le_u8(hev_max, _mm_set1_epi8(hev_thresh as i8));
        let hev = _mm_andnot_si128(not_hev, _mm_set1_epi8(-1));

        let sign = _mm_set1_epi8(-128i8);
        let sp1 = _mm_xor_si128(p1, sign);
        let sp0 = _mm_xor_si128(p0, sign);
        let sq0 = _mm_xor_si128(q0, sign);
        let sq1 = _mm_xor_si128(q1, sign);
        let t = _mm_subs_epi8(sq0, sp0);

        if !is_mb {
            let dp1q1 = _mm_and_si128(_mm_subs_epi8(sp1, sq1), hev);
            let a = _mm_and_si128(_mm_adds_epi8(_mm_adds_epi8(_mm_adds_epi8(dp1q1, t), t), t), mask);
            let a1 = sra_s8::<3>(_mm_adds_epi8(a, _mm_set1_epi8(4)));
            let a2 = sra_s8::<3>(_mm_adds_epi8(a, _mm_set1_epi8(3)));
            let a3 = _mm_and_si128(sra_s8::<1>(_mm_adds_epi8(a1, _mm_set1_epi8(1))), not_hev);

            v[2] = _mm_xor_si128(_mm_adds_epi8(sp1, a3), sign);
            v[3] = _mm_xor_si128(_mm_adds_epi8(sp0, a2), sign);
            v[4] = _mm_xor_si128(_mm_subs_epi8(sq0, a1), sign);
            v[5] = _mm_xor_si128(_mm_subs_epi8(sq1, a3), sign);
        } else {
            let sp2 = _mm_xor_si128(p2, sign);
            let sq2 = _mm_xor_si128(q2, sign);
            let a = _mm_and_si128(
                _mm_adds_epi8(_mm_adds_epi8(_mm_adds_epi8(_mm_subs_epi8(sp1, sq1), t), t), t),
                mask,
            );
            let a_hev = _mm_and_si128(a, hev);
            let f2_a1 = sra_s8::<3>(_mm_adds_epi8(a_hev, _mm_set1_epi8(4)));
            let f2_a2 = sra_s8::<3>(_mm_adds_epi8(a_hev, _mm_set1_epi8(3)));

            let a_mb = _mm_and_si128(a, not_hev);
            let zero = _mm_setzero_si128();
            let lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, a_mb));
            let hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(zero, a_mb));
            let nine = _mm_set1_epi16(9);
            let c63 = _mm_set1_epi16(63);

            let lo9 = _mm_mullo_epi16(lo, nine);
            let hi9 = _mm_mullo_epi16(hi, nine);
            let lo18 = _mm_add_epi16(lo9, lo9);
            let hi18 = _mm_add_epi16(hi9, hi9);
            let lo27 = _mm_add_epi16(lo18, lo9);
            let hi27 = _mm_add_epi16(hi18, hi9);

            let a3 = _mm_packs_epi16(
                _mm_srai_epi16::<7>(_mm_add_epi16(lo9, c63)),
                _mm_srai_epi16::<7>(_mm_add_epi16(hi9, c63)),
            );
            let a2 = _mm_packs_epi16(
                _mm_srai_epi16::<7>(_mm_add_epi16(lo18, c63)),
                _mm_srai_epi16::<7>(_mm_add_epi16(hi18, c63)),
            );
            let a1 = _mm_packs_epi16(
                _mm_srai_epi16::<7>(_mm_add_epi16(lo27, c63)),
                _mm_srai_epi16::<7>(_mm_add_epi16(hi27, c63)),
            );

            let d_p0 = _mm_or_si128(a1, f2_a2);
            let d_q0 = _mm_or_si128(a1, f2_a1);

            v[1] = _mm_xor_si128(_mm_adds_epi8(sp2, a3), sign);
            v[2] = _mm_xor_si128(_mm_adds_epi8(sp1, a2), sign);
            v[3] = _mm_xor_si128(_mm_adds_epi8(sp0, d_p0), sign);
            v[4] = _mm_xor_si128(_mm_subs_epi8(sq0, d_q0), sign);
            v[5] = _mm_xor_si128(_mm_subs_epi8(sq1, a2), sign);
            v[6] = _mm_xor_si128(_mm_subs_epi8(sq2, a3), sign);
        }
        true
    }

    #[target_feature(enable = "sse2")]
    pub fn hfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        let p1 = load16(&plane[pos - 2 * stride..]);
        let p0 = load16(&plane[pos - stride..]);
        let q0 = load16(&plane[pos..]);
        let q1 = load16(&plane[pos + stride..]);
        if let Some((np0, nq0)) = simple_core(p1, p0, q0, q1, thresh) {
            store16(&mut plane[pos - stride..], np0);
            store16(&mut plane[pos..], nq0);
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn vfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        let mut p1_a = [0u8; 16];
        let mut p0_a = [0u8; 16];
        let mut q0_a = [0u8; 16];
        let mut q1_a = [0u8; 16];
        for r in 0..16 {
            let base = pos + r * stride - 2;
            p1_a[r] = plane[base];
            p0_a[r] = plane[base + 1];
            q0_a[r] = plane[base + 2];
            q1_a[r] = plane[base + 3];
        }
        if let Some((np0, nq0)) = simple_core(load16(&p1_a), load16(&p0_a), load16(&q0_a), load16(&q1_a), thresh) {
            store16(&mut p0_a, np0);
            store16(&mut q0_a, nq0);
            for r in 0..16 {
                let base = pos + r * stride;
                plane[base - 1] = p0_a[r];
                plane[base] = q0_a[r];
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn hfilter16_normal(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let mut v = [
            load16(&plane[pos - 4 * stride..]),
            load16(&plane[pos - 3 * stride..]),
            load16(&plane[pos - 2 * stride..]),
            load16(&plane[pos - stride..]),
            load16(&plane[pos..]),
            load16(&plane[pos + stride..]),
            load16(&plane[pos + 2 * stride..]),
            load16(&plane[pos + 3 * stride..]),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            if is_mb {
                store16(&mut plane[pos - 3 * stride..], v[1]);
                store16(&mut plane[pos + 2 * stride..], v[6]);
            }
            store16(&mut plane[pos - 2 * stride..], v[2]);
            store16(&mut plane[pos - stride..], v[3]);
            store16(&mut plane[pos..], v[4]);
            store16(&mut plane[pos + stride..], v[5]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn vfilter16_normal(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let top = [
            load8(&plane[pos - 4..]),
            load8(&plane[pos + stride - 4..]),
            load8(&plane[pos + 2 * stride - 4..]),
            load8(&plane[pos + 3 * stride - 4..]),
            load8(&plane[pos + 4 * stride - 4..]),
            load8(&plane[pos + 5 * stride - 4..]),
            load8(&plane[pos + 6 * stride - 4..]),
            load8(&plane[pos + 7 * stride - 4..]),
        ];
        let bot = [
            load8(&plane[pos + 8 * stride - 4..]),
            load8(&plane[pos + 9 * stride - 4..]),
            load8(&plane[pos + 10 * stride - 4..]),
            load8(&plane[pos + 11 * stride - 4..]),
            load8(&plane[pos + 12 * stride - 4..]),
            load8(&plane[pos + 13 * stride - 4..]),
            load8(&plane[pos + 14 * stride - 4..]),
            load8(&plane[pos + 15 * stride - 4..]),
        ];
        let mut v = transpose_two_8x8(top, bot);
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            let out_top = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
            let out_bot = [
                _mm_srli_si128::<8>(v[0]),
                _mm_srli_si128::<8>(v[1]),
                _mm_srli_si128::<8>(v[2]),
                _mm_srli_si128::<8>(v[3]),
                _mm_srli_si128::<8>(v[4]),
                _mm_srli_si128::<8>(v[5]),
                _mm_srli_si128::<8>(v[6]),
                _mm_srli_si128::<8>(v[7]),
            ];
            let rows = transpose_two_8x8(out_top, out_bot);
            for (r, &row) in rows.iter().enumerate() {
                store8(&mut plane[pos + r * stride - 4..], row);
                store8(&mut plane[pos + (r + 8) * stride - 4..], _mm_srli_si128::<8>(row));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub fn hfilter8uv_normal(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let mut v = [
            _mm_unpacklo_epi64(load8(&u_plane[pos - 4 * stride..]), load8(&v_plane[pos - 4 * stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos - 3 * stride..]), load8(&v_plane[pos - 3 * stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos - 2 * stride..]), load8(&v_plane[pos - 2 * stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos - stride..]), load8(&v_plane[pos - stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos..]), load8(&v_plane[pos..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos + stride..]), load8(&v_plane[pos + stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos + 2 * stride..]), load8(&v_plane[pos + 2 * stride..])),
            _mm_unpacklo_epi64(load8(&u_plane[pos + 3 * stride..]), load8(&v_plane[pos + 3 * stride..])),
        ];
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            if is_mb {
                store8(&mut u_plane[pos - 3 * stride..], v[1]);
                store8(&mut v_plane[pos - 3 * stride..], _mm_srli_si128::<8>(v[1]));
                store8(&mut u_plane[pos + 2 * stride..], v[6]);
                store8(&mut v_plane[pos + 2 * stride..], _mm_srli_si128::<8>(v[6]));
            }
            store8(&mut u_plane[pos - 2 * stride..], v[2]);
            store8(&mut v_plane[pos - 2 * stride..], _mm_srli_si128::<8>(v[2]));
            store8(&mut u_plane[pos - stride..], v[3]);
            store8(&mut v_plane[pos - stride..], _mm_srli_si128::<8>(v[3]));
            store8(&mut u_plane[pos..], v[4]);
            store8(&mut v_plane[pos..], _mm_srli_si128::<8>(v[4]));
            store8(&mut u_plane[pos + stride..], v[5]);
            store8(&mut v_plane[pos + stride..], _mm_srli_si128::<8>(v[5]));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub fn vfilter8uv_normal(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
        is_mb: bool,
    ) {
        let u_rows = [
            load8(&u_plane[pos - 4..]),
            load8(&u_plane[pos + stride - 4..]),
            load8(&u_plane[pos + 2 * stride - 4..]),
            load8(&u_plane[pos + 3 * stride - 4..]),
            load8(&u_plane[pos + 4 * stride - 4..]),
            load8(&u_plane[pos + 5 * stride - 4..]),
            load8(&u_plane[pos + 6 * stride - 4..]),
            load8(&u_plane[pos + 7 * stride - 4..]),
        ];
        let v_rows = [
            load8(&v_plane[pos - 4..]),
            load8(&v_plane[pos + stride - 4..]),
            load8(&v_plane[pos + 2 * stride - 4..]),
            load8(&v_plane[pos + 3 * stride - 4..]),
            load8(&v_plane[pos + 4 * stride - 4..]),
            load8(&v_plane[pos + 5 * stride - 4..]),
            load8(&v_plane[pos + 6 * stride - 4..]),
            load8(&v_plane[pos + 7 * stride - 4..]),
        ];
        let mut v = transpose_two_8x8(u_rows, v_rows);
        if normal_core(&mut v, thresh, ithresh, hev_thresh, is_mb) {
            let out_u = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
            let out_v = [
                _mm_srli_si128::<8>(v[0]),
                _mm_srli_si128::<8>(v[1]),
                _mm_srli_si128::<8>(v[2]),
                _mm_srli_si128::<8>(v[3]),
                _mm_srli_si128::<8>(v[4]),
                _mm_srli_si128::<8>(v[5]),
                _mm_srli_si128::<8>(v[6]),
                _mm_srli_si128::<8>(v[7]),
            ];
            let rows = transpose_two_8x8(out_u, out_v);
            for (r, &row) in rows.iter().enumerate() {
                store8(&mut u_plane[pos + r * stride - 4..], row);
                store8(&mut v_plane[pos + r * stride - 4..], _mm_srli_si128::<8>(row));
            }
        }
    }
}
