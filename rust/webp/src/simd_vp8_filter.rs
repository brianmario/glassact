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
        unsafe { neon::hfilter16_normal::<true>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16_normal::<true>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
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
        unsafe { neon::hfilter16_normal::<false>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16_normal::<false>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_sub_scalar(plane, pos, stride, 1, 16, thresh, ithresh, hev_thresh);
}

/// Fused horizontal subblock-edge normal filter across all 3 interior edges of a 16x16
/// luma macroblock (`y_base + 4*stride`, `+ 8*stride`, `+ 12*stride`), keeping overlapping
/// rows in SIMD registers between edges.
#[inline]
pub fn hfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::hfilter16i_sub(plane, y_base, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::hfilter16i_sub(plane, y_base, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    for k in 1..=3 {
        filter_loop_sub_scalar(
            plane,
            y_base + k * 4 * stride,
            stride,
            1,
            16,
            thresh,
            ithresh,
            hev_thresh,
        );
    }
}

/// Vertical macroblock-edge normal filter (16 luma rows).
#[inline]
pub fn vfilter16_mb(plane: &mut [u8], pos: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::vfilter16_normal::<true>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16_normal::<true>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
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
        unsafe { neon::vfilter16_normal::<false>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16_normal::<false>(plane, pos, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    filter_loop_sub_scalar(plane, pos, 1, stride, 16, thresh, ithresh, hev_thresh);
}

/// Fused vertical subblock-edge normal filter across all 3 interior edges of a 16x16
/// luma macroblock (`y_base + 4`, `+ 8`, `+ 12`), transposing each 8-column half at most
/// once in and once out with zero inter-edge reloads.
#[inline]
pub fn vfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::vfilter16i_sub(plane, y_base, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::vfilter16i_sub(plane, y_base, stride, thresh as u8, ithresh as u8, hev_thresh as u8) };
        return;
    }
    #[allow(unreachable_code)]
    for k in 1..=3 {
        filter_loop_sub_scalar(plane, y_base + k * 4, 1, stride, 16, thresh, ithresh, hev_thresh);
    }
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
        if is_mb {
            unsafe {
                neon::hfilter8uv_normal::<true>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        } else {
            unsafe {
                neon::hfilter8uv_normal::<false>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        if is_mb {
            unsafe {
                sse2::hfilter8uv_normal::<true>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        } else {
            unsafe {
                sse2::hfilter8uv_normal::<false>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        }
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
        if is_mb {
            unsafe {
                neon::vfilter8uv_normal::<true>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        } else {
            unsafe {
                neon::vfilter8uv_normal::<false>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        if is_mb {
            unsafe {
                sse2::vfilter8uv_normal::<true>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        } else {
            unsafe {
                sse2::vfilter8uv_normal::<false>(
                    u_plane,
                    v_plane,
                    pos,
                    stride,
                    thresh as u8,
                    ithresh as u8,
                    hev_thresh as u8,
                )
            };
        }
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
    unsafe fn load16_ptr(ptr: *const u8) -> uint8x16_t {
        // SAFETY: caller guarantees at least 16 readable bytes at `ptr`.
        unsafe { vld1q_u8(ptr) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store16_ptr(ptr: *mut u8, v: uint8x16_t) {
        // SAFETY: caller guarantees at least 16 writable bytes at `ptr`.
        unsafe { vst1q_u8(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load8_ptr(ptr: *const u8) -> uint8x8_t {
        // SAFETY: caller guarantees at least 8 readable bytes at `ptr`.
        unsafe { vld1_u8(ptr) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store8_ptr(ptr: *mut u8, v: uint8x8_t) {
        // SAFETY: caller guarantees at least 8 writable bytes at `ptr`.
        unsafe { vst1_u8(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_group4_ptr(ptr: *const u8, stride: usize) -> uint8x16_t {
        // SAFETY: caller guarantees 4 rows at `ptr + (0..4) * stride`, each with >= 4 readable bytes.
        unsafe {
            let w0 = core::ptr::read_unaligned(ptr as *const u32);
            let w1 = core::ptr::read_unaligned(ptr.add(stride) as *const u32);
            let w2 = core::ptr::read_unaligned(ptr.add(2 * stride) as *const u32);
            let w3 = core::ptr::read_unaligned(ptr.add(3 * stride) as *const u32);
            let v = vsetq_lane_u32::<0>(w0, vdupq_n_u32(0));
            let v = vsetq_lane_u32::<1>(w1, v);
            let v = vsetq_lane_u32::<2>(w2, v);
            vreinterpretq_u8_u32(vsetq_lane_u32::<3>(w3, v))
        }
    }

    /// Loads two 8x8 blocks (`top_base + r*stride`, `bot_base + r*stride`) into the low and
    /// high 64-bit halves of 8 128-bit NEON registers.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_two_8x8(top_base: *const u8, bot_base: *const u8, stride: usize) -> [uint8x16_t; 8] {
        // SAFETY: caller guarantees 8 rows at `top_base` and `bot_base` with >= 8 readable bytes each.
        unsafe {
            [
                vcombine_u8(load8_ptr(top_base), load8_ptr(bot_base)),
                vcombine_u8(load8_ptr(top_base.add(stride)), load8_ptr(bot_base.add(stride))),
                vcombine_u8(load8_ptr(top_base.add(2 * stride)), load8_ptr(bot_base.add(2 * stride))),
                vcombine_u8(load8_ptr(top_base.add(3 * stride)), load8_ptr(bot_base.add(3 * stride))),
                vcombine_u8(load8_ptr(top_base.add(4 * stride)), load8_ptr(bot_base.add(4 * stride))),
                vcombine_u8(load8_ptr(top_base.add(5 * stride)), load8_ptr(bot_base.add(5 * stride))),
                vcombine_u8(load8_ptr(top_base.add(6 * stride)), load8_ptr(bot_base.add(6 * stride))),
                vcombine_u8(load8_ptr(top_base.add(7 * stride)), load8_ptr(bot_base.add(7 * stride))),
            ]
        }
    }

    /// Stores two 8x8 blocks from the low and high 64-bit halves of 8 128-bit NEON registers.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_two_8x8(top_base: *mut u8, bot_base: *mut u8, stride: usize, rows: [uint8x16_t; 8]) {
        // SAFETY: caller guarantees 8 rows at `top_base` and `bot_base` with >= 8 writable bytes each.
        unsafe {
            for (r, &row) in rows.iter().enumerate() {
                store8_ptr(top_base.add(r * stride), vget_low_u8(row));
                store8_ptr(bot_base.add(r * stride), vget_high_u8(row));
            }
        }
    }

    /// Transposes two independent 8x8 byte matrices packed in the low 64 bits (block A)
    /// and high 64 bits (block B) of 8 128-bit NEON registers (24 Q-reg `trn` ops total).
    /// Because transpose is an involution, applying it again restores the row layout.
    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_two_8x8(r: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
        // Stage 1: 8-bit interleave (stays strictly within each 64-bit half).
        let t0 = vtrn1q_u8(r[0], r[1]);
        let t1 = vtrn2q_u8(r[0], r[1]);
        let t2 = vtrn1q_u8(r[2], r[3]);
        let t3 = vtrn2q_u8(r[2], r[3]);
        let t4 = vtrn1q_u8(r[4], r[5]);
        let t5 = vtrn2q_u8(r[4], r[5]);
        let t6 = vtrn1q_u8(r[6], r[7]);
        let t7 = vtrn2q_u8(r[6], r[7]);

        // Stage 2: 16-bit interleave (stays strictly within each 64-bit half).
        let u0 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2)));
        let u2 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2)));
        let u1 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3)));
        let u3 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3)));
        let u4 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t4), vreinterpretq_u16_u8(t6)));
        let u6 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t4), vreinterpretq_u16_u8(t6)));
        let u5 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(t5), vreinterpretq_u16_u8(t7)));
        let u7 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(t5), vreinterpretq_u16_u8(t7)));

        // Stage 3: 32-bit interleave (stays strictly within each 64-bit half).
        [
            vreinterpretq_u8_u32(vtrn1q_u32(u0, u4)),
            vreinterpretq_u8_u32(vtrn1q_u32(u1, u5)),
            vreinterpretq_u8_u32(vtrn1q_u32(u2, u6)),
            vreinterpretq_u8_u32(vtrn1q_u32(u3, u7)),
            vreinterpretq_u8_u32(vtrn2q_u32(u0, u4)),
            vreinterpretq_u8_u32(vtrn2q_u32(u1, u5)),
            vreinterpretq_u8_u32(vtrn2q_u32(u2, u6)),
            vreinterpretq_u8_u32(vtrn2q_u32(u3, u7)),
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

    /// Core 16-wide normal filter (both `IS_MB = true` 6-tap/2-tap and `IS_MB = false` 4-tap/2-tap).
    /// Returns `true` if any lane passed the filter mask and modified `v`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn normal_core<const IS_MB: bool>(
        v: &mut [uint8x16_t; 8], // [p3, p2, p1, p0, q0, q1, q2, q3]
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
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
        if !IS_MB {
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
        let two_s = stride.checked_mul(2).expect("stride overflow");
        let end = pos
            .checked_add(stride)
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(pos >= two_s && end <= plane.len());
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 2 * stride` and `pos + stride + 16 <= plane.len()`.
        unsafe {
            let p1 = load16_ptr(ptr.add(pos - two_s));
            let p0 = load16_ptr(ptr.add(pos - stride));
            let q0 = load16_ptr(ptr.add(pos));
            let q1 = load16_ptr(ptr.add(pos + stride));
            if let Some((np0, nq0)) = simple_core(p1, p0, q0, q1, thresh) {
                store16_ptr(ptr.add(pos - stride), np0);
                store16_ptr(ptr.add(pos), nq0);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn vfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        let end = pos
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(2))
            .expect("bounds overflow");
        assert!(pos >= 2 && end <= plane.len());
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 2` and `pos + 15 * stride + 2 <= plane.len()`.
        unsafe {
            let p0_base = ptr.add(pos - 2);
            let g0 = load_group4_ptr(p0_base, stride);
            let g1 = load_group4_ptr(p0_base.add(4 * stride), stride);
            let g2 = load_group4_ptr(p0_base.add(8 * stride), stride);
            let g3 = load_group4_ptr(p0_base.add(12 * stride), stride);

            let e01 = vuzp1q_u8(g0, g1);
            let o01 = vuzp2q_u8(g0, g1);
            let e23 = vuzp1q_u8(g2, g3);
            let o23 = vuzp2q_u8(g2, g3);
            let p1 = vuzp1q_u8(e01, e23);
            let q0 = vuzp2q_u8(e01, e23);
            let p0 = vuzp1q_u8(o01, o23);
            let q1 = vuzp2q_u8(o01, o23);

            if let Some((np0, nq0)) = simple_core(p1, p0, q0, q1, thresh) {
                let lo = vreinterpretq_u16_u8(vzip1q_u8(np0, nq0));
                let hi = vreinterpretq_u16_u8(vzip2q_u8(np0, nq0));
                let lo_vals = [
                    vgetq_lane_u16::<0>(lo),
                    vgetq_lane_u16::<1>(lo),
                    vgetq_lane_u16::<2>(lo),
                    vgetq_lane_u16::<3>(lo),
                    vgetq_lane_u16::<4>(lo),
                    vgetq_lane_u16::<5>(lo),
                    vgetq_lane_u16::<6>(lo),
                    vgetq_lane_u16::<7>(lo),
                ];
                let hi_vals = [
                    vgetq_lane_u16::<0>(hi),
                    vgetq_lane_u16::<1>(hi),
                    vgetq_lane_u16::<2>(hi),
                    vgetq_lane_u16::<3>(hi),
                    vgetq_lane_u16::<4>(hi),
                    vgetq_lane_u16::<5>(hi),
                    vgetq_lane_u16::<6>(hi),
                    vgetq_lane_u16::<7>(hi),
                ];
                let dst0 = ptr.add(pos - 1);
                let dst8 = dst0.add(8 * stride);
                for r in 0..8 {
                    core::ptr::write_unaligned(dst0.add(r * stride) as *mut u16, lo_vals[r]);
                    core::ptr::write_unaligned(dst8.add(r * stride) as *mut u16, hi_vals[r]);
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn hfilter16_normal<const IS_MB: bool>(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let four_s = stride.checked_mul(4).expect("stride overflow");
        let end = pos
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(pos >= four_s && end <= plane.len());
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 4 * stride` and `pos + 3 * stride + 16 <= plane.len()`.
        unsafe {
            let mut v = [
                load16_ptr(ptr.add(pos - four_s)),
                load16_ptr(ptr.add(pos - 3 * stride)),
                load16_ptr(ptr.add(pos - 2 * stride)),
                load16_ptr(ptr.add(pos - stride)),
                load16_ptr(ptr.add(pos)),
                load16_ptr(ptr.add(pos + stride)),
                load16_ptr(ptr.add(pos + 2 * stride)),
                load16_ptr(ptr.add(pos + 3 * stride)),
            ];
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                if IS_MB {
                    store16_ptr(ptr.add(pos - 3 * stride), v[1]);
                    store16_ptr(ptr.add(pos + 2 * stride), v[6]);
                }
                store16_ptr(ptr.add(pos - 2 * stride), v[2]);
                store16_ptr(ptr.add(pos - stride), v[3]);
                store16_ptr(ptr.add(pos), v[4]);
                store16_ptr(ptr.add(pos + stride), v[5]);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn hfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) {
        let end = y_base
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(end <= plane.len());
        // SAFETY: asserted `y_base + 15 * stride + 16 <= plane.len()`.
        unsafe {
            let base = plane.as_mut_ptr().add(y_base);
            let mut v = [
                load16_ptr(base),
                load16_ptr(base.add(stride)),
                load16_ptr(base.add(2 * stride)),
                load16_ptr(base.add(3 * stride)),
                load16_ptr(base.add(4 * stride)),
                load16_ptr(base.add(5 * stride)),
                load16_ptr(base.add(6 * stride)),
                load16_ptr(base.add(7 * stride)),
            ];
            // Edge 1 (row 4): modifies rows 2, 3, 4, 5. Rows 4..8 carry directly into edge 2.
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(2 * stride), v[2]);
                store16_ptr(base.add(3 * stride), v[3]);
                store16_ptr(base.add(4 * stride), v[4]);
                store16_ptr(base.add(5 * stride), v[5]);
            }
            // Edge 2 (row 8): modifies rows 6, 7, 8, 9. Rows 8..12 carry directly into edge 3.
            v = [
                v[4],
                v[5],
                v[6],
                v[7],
                load16_ptr(base.add(8 * stride)),
                load16_ptr(base.add(9 * stride)),
                load16_ptr(base.add(10 * stride)),
                load16_ptr(base.add(11 * stride)),
            ];
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(6 * stride), v[2]);
                store16_ptr(base.add(7 * stride), v[3]);
                store16_ptr(base.add(8 * stride), v[4]);
                store16_ptr(base.add(9 * stride), v[5]);
            }
            // Edge 3 (row 12): modifies rows 10, 11, 12, 13.
            v = [
                v[4],
                v[5],
                v[6],
                v[7],
                load16_ptr(base.add(12 * stride)),
                load16_ptr(base.add(13 * stride)),
                load16_ptr(base.add(14 * stride)),
                load16_ptr(base.add(15 * stride)),
            ];
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(10 * stride), v[2]);
                store16_ptr(base.add(11 * stride), v[3]);
                store16_ptr(base.add(12 * stride), v[4]);
                store16_ptr(base.add(13 * stride), v[5]);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn vfilter16_normal<const IS_MB: bool>(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let end = pos
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(pos >= 4 && end <= plane.len());
        // SAFETY: asserted `pos >= 4` and `pos + 15 * stride + 4 <= plane.len()`.
        unsafe {
            let top = plane.as_mut_ptr().add(pos - 4);
            let bot = top.add(8 * stride);
            let mut v = transpose_two_8x8(load_two_8x8(top, bot, stride));
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                let rows = transpose_two_8x8(v);
                store_two_8x8(top, bot, stride, rows);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub fn vfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) {
        let end = y_base
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(end <= plane.len());
        // SAFETY: asserted `y_base + 15 * stride + 16 <= plane.len()`.
        unsafe {
            let top_l = plane.as_mut_ptr().add(y_base);
            let bot_l = top_l.add(8 * stride);
            let top_r = top_l.add(8);
            let bot_r = bot_l.add(8);

            // Edge 1 (col 4): load cols 0..8 once, transpose, filter cols 2..6.
            let mut left = transpose_two_8x8(load_two_8x8(top_l, bot_l, stride));
            let m1 = normal_core::<false>(&mut left, thresh, ithresh, hev_thresh);

            // Load cols 8..16 once, transpose.
            let right_in = transpose_two_8x8(load_two_8x8(top_r, bot_r, stride));

            // Edge 2 (col 8): combine post-edge-1 cols 4..8 with cols 8..12, filter cols 6..10.
            let mut mid = [
                left[4],
                left[5],
                left[6],
                left[7],
                right_in[0],
                right_in[1],
                right_in[2],
                right_in[3],
            ];
            let m2 = normal_core::<false>(&mut mid, thresh, ithresh, hev_thresh);

            // Cols 0..8 are final (`mid[0], mid[1]` = cols 4..6 are untouched by edge 2).
            if m1 || m2 {
                let left_out = transpose_two_8x8([left[0], left[1], left[2], left[3], mid[0], mid[1], mid[2], mid[3]]);
                store_two_8x8(top_l, bot_l, stride, left_out);
            }

            // Edge 3 (col 12): combine post-edge-2 cols 8..12 with cols 12..16, filter cols 10..14.
            let mut right = [
                mid[4],
                mid[5],
                mid[6],
                mid[7],
                right_in[4],
                right_in[5],
                right_in[6],
                right_in[7],
            ];
            let m3 = normal_core::<false>(&mut right, thresh, ithresh, hev_thresh);

            // Cols 8..16 are final (`right[0], right[1]` = cols 8..10 are untouched by edge 3).
            if m2 || m3 {
                let right_out = transpose_two_8x8(right);
                store_two_8x8(top_r, bot_r, stride, right_out);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn hfilter8uv_normal<const IS_MB: bool>(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let four_s = stride.checked_mul(4).expect("stride overflow");
        let end = pos
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(8))
            .expect("bounds overflow");
        assert!(pos >= four_s && end <= u_plane.len() && end <= v_plane.len());
        let up = u_plane.as_mut_ptr();
        let vp = v_plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 4 * stride` and `pos + 3 * stride + 8 <= {u,v}_plane.len()`.
        unsafe {
            let mut v = [
                vcombine_u8(load8_ptr(up.add(pos - four_s)), load8_ptr(vp.add(pos - four_s))),
                vcombine_u8(load8_ptr(up.add(pos - 3 * stride)), load8_ptr(vp.add(pos - 3 * stride))),
                vcombine_u8(load8_ptr(up.add(pos - 2 * stride)), load8_ptr(vp.add(pos - 2 * stride))),
                vcombine_u8(load8_ptr(up.add(pos - stride)), load8_ptr(vp.add(pos - stride))),
                vcombine_u8(load8_ptr(up.add(pos)), load8_ptr(vp.add(pos))),
                vcombine_u8(load8_ptr(up.add(pos + stride)), load8_ptr(vp.add(pos + stride))),
                vcombine_u8(load8_ptr(up.add(pos + 2 * stride)), load8_ptr(vp.add(pos + 2 * stride))),
                vcombine_u8(load8_ptr(up.add(pos + 3 * stride)), load8_ptr(vp.add(pos + 3 * stride))),
            ];
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                if IS_MB {
                    store8_ptr(up.add(pos - 3 * stride), vget_low_u8(v[1]));
                    store8_ptr(vp.add(pos - 3 * stride), vget_high_u8(v[1]));
                    store8_ptr(up.add(pos + 2 * stride), vget_low_u8(v[6]));
                    store8_ptr(vp.add(pos + 2 * stride), vget_high_u8(v[6]));
                }
                store8_ptr(up.add(pos - 2 * stride), vget_low_u8(v[2]));
                store8_ptr(vp.add(pos - 2 * stride), vget_high_u8(v[2]));
                store8_ptr(up.add(pos - stride), vget_low_u8(v[3]));
                store8_ptr(vp.add(pos - stride), vget_high_u8(v[3]));
                store8_ptr(up.add(pos), vget_low_u8(v[4]));
                store8_ptr(vp.add(pos), vget_high_u8(v[4]));
                store8_ptr(up.add(pos + stride), vget_low_u8(v[5]));
                store8_ptr(vp.add(pos + stride), vget_high_u8(v[5]));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn vfilter8uv_normal<const IS_MB: bool>(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let end = pos
            .checked_add(stride.checked_mul(7).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(pos >= 4 && end <= u_plane.len() && end <= v_plane.len());
        // SAFETY: asserted `pos >= 4` and `pos + 7 * stride + 4 <= {u,v}_plane.len()`.
        unsafe {
            let up = u_plane.as_mut_ptr().add(pos - 4);
            let vp = v_plane.as_mut_ptr().add(pos - 4);
            let mut v = transpose_two_8x8(load_two_8x8(up, vp, stride));
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                let rows = transpose_two_8x8(v);
                store_two_8x8(up, vp, stride, rows);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load16_ptr(ptr: *const u8) -> __m128i {
        // SAFETY: caller guarantees at least 16 readable bytes at `ptr`.
        unsafe { _mm_loadu_si128(ptr as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn store16_ptr(ptr: *mut u8, v: __m128i) {
        // SAFETY: caller guarantees at least 16 writable bytes at `ptr`.
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, v) };
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load8_ptr(ptr: *const u8) -> __m128i {
        // SAFETY: caller guarantees at least 8 readable bytes at `ptr`.
        unsafe { _mm_loadl_epi64(ptr as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn store8_ptr(ptr: *mut u8, v: __m128i) {
        // SAFETY: caller guarantees at least 8 writable bytes at `ptr`.
        unsafe { _mm_storel_epi64(ptr as *mut __m128i, v) };
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load_two_8x8(top_base: *const u8, bot_base: *const u8, stride: usize) -> [__m128i; 8] {
        // SAFETY: caller guarantees 8 rows at `top_base` and `bot_base` with >= 8 readable bytes each.
        unsafe {
            [
                _mm_unpacklo_epi64(load8_ptr(top_base), load8_ptr(bot_base)),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(stride)), load8_ptr(bot_base.add(stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(2 * stride)), load8_ptr(bot_base.add(2 * stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(3 * stride)), load8_ptr(bot_base.add(3 * stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(4 * stride)), load8_ptr(bot_base.add(4 * stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(5 * stride)), load8_ptr(bot_base.add(5 * stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(6 * stride)), load8_ptr(bot_base.add(6 * stride))),
                _mm_unpacklo_epi64(load8_ptr(top_base.add(7 * stride)), load8_ptr(bot_base.add(7 * stride))),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn store_two_8x8(top_base: *mut u8, bot_base: *mut u8, stride: usize, rows: [__m128i; 8]) {
        // SAFETY: caller guarantees 8 rows at `top_base` and `bot_base` with >= 8 writable bytes each.
        unsafe {
            for (r, &row) in rows.iter().enumerate() {
                store8_ptr(top_base.add(r * stride), row);
                store8_ptr(bot_base.add(r * stride), _mm_srli_si128::<8>(row));
            }
        }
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

    /// Transposes two independent 8x8 byte blocks packed in the low 64 bits and high 64 bits
    /// of `r[0..8]`. Because transpose is an involution, applying it again restores the rows.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn transpose_two_8x8_packed(r: [__m128i; 8]) -> [__m128i; 8] {
        let t01l = _mm_unpacklo_epi8(r[0], r[1]);
        let t23l = _mm_unpacklo_epi8(r[2], r[3]);
        let t45l = _mm_unpacklo_epi8(r[4], r[5]);
        let t67l = _mm_unpacklo_epi8(r[6], r[7]);
        let t01h = _mm_unpackhi_epi8(r[0], r[1]);
        let t23h = _mm_unpackhi_epi8(r[2], r[3]);
        let t45h = _mm_unpackhi_epi8(r[4], r[5]);
        let t67h = _mm_unpackhi_epi8(r[6], r[7]);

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
    fn normal_core<const IS_MB: bool>(v: &mut [__m128i; 8], thresh: u8, ithresh: u8, hev_thresh: u8) -> bool {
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

        if !IS_MB {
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
        let two_s = stride.checked_mul(2).expect("stride overflow");
        let end = pos
            .checked_add(stride)
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(pos >= two_s && end <= plane.len());
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 2 * stride` and `pos + stride + 16 <= plane.len()`.
        unsafe {
            let p1 = load16_ptr(ptr.add(pos - two_s));
            let p0 = load16_ptr(ptr.add(pos - stride));
            let q0 = load16_ptr(ptr.add(pos));
            let q1 = load16_ptr(ptr.add(pos + stride));
            if let Some((np0, nq0)) = simple_core(p1, p0, q0, q1, thresh) {
                store16_ptr(ptr.add(pos - stride), np0);
                store16_ptr(ptr.add(pos), nq0);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn vfilter16_simple(plane: &mut [u8], pos: usize, stride: usize, thresh: u8) {
        let end = pos
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(2))
            .expect("bounds overflow");
        assert!(pos >= 2 && end <= plane.len());
        let mut p1_a = [0u8; 16];
        let mut p0_a = [0u8; 16];
        let mut q0_a = [0u8; 16];
        let mut q1_a = [0u8; 16];
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 2` and `pos + 15 * stride + 2 <= plane.len()`.
        unsafe {
            for r in 0..16 {
                let p = ptr.add(pos + r * stride - 2);
                p1_a[r] = *p;
                p0_a[r] = *p.add(1);
                q0_a[r] = *p.add(2);
                q1_a[r] = *p.add(3);
            }
            if let Some((np0, nq0)) = simple_core(
                load16_ptr(p1_a.as_ptr()),
                load16_ptr(p0_a.as_ptr()),
                load16_ptr(q0_a.as_ptr()),
                load16_ptr(q1_a.as_ptr()),
                thresh,
            ) {
                store16_ptr(p0_a.as_mut_ptr(), np0);
                store16_ptr(q0_a.as_mut_ptr(), nq0);
                for r in 0..16 {
                    let p = ptr.add(pos + r * stride - 1);
                    *p = p0_a[r];
                    *p.add(1) = q0_a[r];
                }
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn hfilter16_normal<const IS_MB: bool>(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let four_s = stride.checked_mul(4).expect("stride overflow");
        let end = pos
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(pos >= four_s && end <= plane.len());
        let ptr = plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 4 * stride` and `pos + 3 * stride + 16 <= plane.len()`.
        unsafe {
            let mut v = [
                load16_ptr(ptr.add(pos - four_s)),
                load16_ptr(ptr.add(pos - 3 * stride)),
                load16_ptr(ptr.add(pos - 2 * stride)),
                load16_ptr(ptr.add(pos - stride)),
                load16_ptr(ptr.add(pos)),
                load16_ptr(ptr.add(pos + stride)),
                load16_ptr(ptr.add(pos + 2 * stride)),
                load16_ptr(ptr.add(pos + 3 * stride)),
            ];
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                if IS_MB {
                    store16_ptr(ptr.add(pos - 3 * stride), v[1]);
                    store16_ptr(ptr.add(pos + 2 * stride), v[6]);
                }
                store16_ptr(ptr.add(pos - 2 * stride), v[2]);
                store16_ptr(ptr.add(pos - stride), v[3]);
                store16_ptr(ptr.add(pos), v[4]);
                store16_ptr(ptr.add(pos + stride), v[5]);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn hfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) {
        let end = y_base
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(end <= plane.len());
        // SAFETY: asserted `y_base + 15 * stride + 16 <= plane.len()`.
        unsafe {
            let base = plane.as_mut_ptr().add(y_base);
            let mut v = [
                load16_ptr(base),
                load16_ptr(base.add(stride)),
                load16_ptr(base.add(2 * stride)),
                load16_ptr(base.add(3 * stride)),
                load16_ptr(base.add(4 * stride)),
                load16_ptr(base.add(5 * stride)),
                load16_ptr(base.add(6 * stride)),
                load16_ptr(base.add(7 * stride)),
            ];
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(2 * stride), v[2]);
                store16_ptr(base.add(3 * stride), v[3]);
                store16_ptr(base.add(4 * stride), v[4]);
                store16_ptr(base.add(5 * stride), v[5]);
            }
            v = [
                v[4],
                v[5],
                v[6],
                v[7],
                load16_ptr(base.add(8 * stride)),
                load16_ptr(base.add(9 * stride)),
                load16_ptr(base.add(10 * stride)),
                load16_ptr(base.add(11 * stride)),
            ];
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(6 * stride), v[2]);
                store16_ptr(base.add(7 * stride), v[3]);
                store16_ptr(base.add(8 * stride), v[4]);
                store16_ptr(base.add(9 * stride), v[5]);
            }
            v = [
                v[4],
                v[5],
                v[6],
                v[7],
                load16_ptr(base.add(12 * stride)),
                load16_ptr(base.add(13 * stride)),
                load16_ptr(base.add(14 * stride)),
                load16_ptr(base.add(15 * stride)),
            ];
            if normal_core::<false>(&mut v, thresh, ithresh, hev_thresh) {
                store16_ptr(base.add(10 * stride), v[2]);
                store16_ptr(base.add(11 * stride), v[3]);
                store16_ptr(base.add(12 * stride), v[4]);
                store16_ptr(base.add(13 * stride), v[5]);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn vfilter16_normal<const IS_MB: bool>(
        plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let end = pos
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(pos >= 4 && end <= plane.len());
        // SAFETY: asserted `pos >= 4` and `pos + 15 * stride + 4 <= plane.len()`.
        unsafe {
            let top = plane.as_mut_ptr().add(pos - 4);
            let bot = top.add(8 * stride);
            let mut v = transpose_two_8x8_packed(load_two_8x8(top, bot, stride));
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                let rows = transpose_two_8x8_packed(v);
                store_two_8x8(top, bot, stride, rows);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn vfilter16i_sub(plane: &mut [u8], y_base: usize, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) {
        let end = y_base
            .checked_add(stride.checked_mul(15).expect("stride overflow"))
            .and_then(|v| v.checked_add(16))
            .expect("bounds overflow");
        assert!(end <= plane.len());
        // SAFETY: asserted `y_base + 15 * stride + 16 <= plane.len()`.
        unsafe {
            let top_l = plane.as_mut_ptr().add(y_base);
            let bot_l = top_l.add(8 * stride);
            let top_r = top_l.add(8);
            let bot_r = bot_l.add(8);

            let mut left = transpose_two_8x8_packed(load_two_8x8(top_l, bot_l, stride));
            let m1 = normal_core::<false>(&mut left, thresh, ithresh, hev_thresh);

            let right_in = transpose_two_8x8_packed(load_two_8x8(top_r, bot_r, stride));

            let mut mid = [
                left[4],
                left[5],
                left[6],
                left[7],
                right_in[0],
                right_in[1],
                right_in[2],
                right_in[3],
            ];
            let m2 = normal_core::<false>(&mut mid, thresh, ithresh, hev_thresh);

            if m1 || m2 {
                let left_out =
                    transpose_two_8x8_packed([left[0], left[1], left[2], left[3], mid[0], mid[1], mid[2], mid[3]]);
                store_two_8x8(top_l, bot_l, stride, left_out);
            }

            let mut right = [
                mid[4],
                mid[5],
                mid[6],
                mid[7],
                right_in[4],
                right_in[5],
                right_in[6],
                right_in[7],
            ];
            let m3 = normal_core::<false>(&mut right, thresh, ithresh, hev_thresh);

            if m2 || m3 {
                let right_out = transpose_two_8x8_packed(right);
                store_two_8x8(top_r, bot_r, stride, right_out);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub fn hfilter8uv_normal<const IS_MB: bool>(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let four_s = stride.checked_mul(4).expect("stride overflow");
        let end = pos
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(8))
            .expect("bounds overflow");
        assert!(pos >= four_s && end <= u_plane.len() && end <= v_plane.len());
        let up = u_plane.as_mut_ptr();
        let vp = v_plane.as_mut_ptr();
        // SAFETY: asserted `pos >= 4 * stride` and `pos + 3 * stride + 8 <= {u,v}_plane.len()`.
        unsafe {
            let mut v = [
                _mm_unpacklo_epi64(load8_ptr(up.add(pos - four_s)), load8_ptr(vp.add(pos - four_s))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos - 3 * stride)), load8_ptr(vp.add(pos - 3 * stride))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos - 2 * stride)), load8_ptr(vp.add(pos - 2 * stride))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos - stride)), load8_ptr(vp.add(pos - stride))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos)), load8_ptr(vp.add(pos))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos + stride)), load8_ptr(vp.add(pos + stride))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos + 2 * stride)), load8_ptr(vp.add(pos + 2 * stride))),
                _mm_unpacklo_epi64(load8_ptr(up.add(pos + 3 * stride)), load8_ptr(vp.add(pos + 3 * stride))),
            ];
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                if IS_MB {
                    store8_ptr(up.add(pos - 3 * stride), v[1]);
                    store8_ptr(vp.add(pos - 3 * stride), _mm_srli_si128::<8>(v[1]));
                    store8_ptr(up.add(pos + 2 * stride), v[6]);
                    store8_ptr(vp.add(pos + 2 * stride), _mm_srli_si128::<8>(v[6]));
                }
                store8_ptr(up.add(pos - 2 * stride), v[2]);
                store8_ptr(vp.add(pos - 2 * stride), _mm_srli_si128::<8>(v[2]));
                store8_ptr(up.add(pos - stride), v[3]);
                store8_ptr(vp.add(pos - stride), _mm_srli_si128::<8>(v[3]));
                store8_ptr(up.add(pos), v[4]);
                store8_ptr(vp.add(pos), _mm_srli_si128::<8>(v[4]));
                store8_ptr(up.add(pos + stride), v[5]);
                store8_ptr(vp.add(pos + stride), _mm_srli_si128::<8>(v[5]));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub fn vfilter8uv_normal<const IS_MB: bool>(
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        pos: usize,
        stride: usize,
        thresh: u8,
        ithresh: u8,
        hev_thresh: u8,
    ) {
        let end = pos
            .checked_add(stride.checked_mul(7).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(pos >= 4 && end <= u_plane.len() && end <= v_plane.len());
        // SAFETY: asserted `pos >= 4` and `pos + 7 * stride + 4 <= {u,v}_plane.len()`.
        unsafe {
            let up = u_plane.as_mut_ptr().add(pos - 4);
            let vp = v_plane.as_mut_ptr().add(pos - 4);
            let mut v = transpose_two_8x8_packed(load_two_8x8(up, vp, stride));
            if normal_core::<IS_MB>(&mut v, thresh, ithresh, hev_thresh) {
                let rows = transpose_two_8x8_packed(v);
                store_two_8x8(up, vp, stride, rows);
            }
        }
    }
}
