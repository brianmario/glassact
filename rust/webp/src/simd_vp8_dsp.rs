//! Baseline SIMD kernels for VP8 inverse DCT and 16x16 / 8x8 intra prediction.
//!
//! - `aarch64`: baseline NEON (`core::arch::aarch64`)
//! - `x86_64`: baseline SSE2 (`core::arch::x86_64`)
//! - All outputs are mathematically bit-exact with `vp8_dsp`'s scalar reference
//!   even on arbitrary hostile `i16::MIN..=i16::MAX` inputs.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8_dsp::{
    inverse_dct4x4_add_scalar, inverse_dct4x4_dc_add_scalar, predict_8x8_scalar, predict_16x16_scalar,
};

#[inline]
pub fn inverse_dct4x4_add(input: &[i16; 16], dst: &mut [u8], offset: usize, stride: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::inverse_dct4x4_add(input, dst, offset, stride) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::inverse_dct4x4_add(input, dst, offset, stride) };
        return;
    }
    #[allow(unreachable_code)]
    inverse_dct4x4_add_scalar(input, dst, offset, stride);
}

#[inline]
pub fn inverse_dct4x4_dc_add(dc_val: i16, dst: &mut [u8], offset: usize, stride: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::inverse_dct4x4_dc_add(dc_val, dst, offset, stride) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::inverse_dct4x4_dc_add(dc_val, dst, offset, stride) };
        return;
    }
    #[allow(unreachable_code)]
    inverse_dct4x4_dc_add_scalar(dc_val, dst, offset, stride);
}

#[inline]
pub fn predict_16x16(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::predict_16x16(mode, has_top, has_left, buf, offset, stride) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::predict_16x16(mode, has_top, has_left, buf, offset, stride) };
        return;
    }
    #[allow(unreachable_code)]
    predict_16x16_scalar(mode, has_top, has_left, buf, offset, stride);
}

#[inline]
pub fn predict_8x8(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::predict_8x8(mode, has_top, has_left, buf, offset, stride) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::predict_8x8(mode, has_top, has_left, buf, offset, stride) };
        return;
    }
    #[allow(unreachable_code)]
    predict_8x8_scalar(mode, has_top, has_left, buf, offset, stride);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use crate::vp8_tables::{DC_PRED, H_PRED, TM_PRED, V_PRED};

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
        unsafe { vst1_u8(slice.as_mut_ptr(), v) };
    }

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
        unsafe { vst1q_u8(slice.as_mut_ptr(), v) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_s16x4(slice: &[i16]) -> int32x4_t {
        assert!(slice.len() >= 4);
        // SAFETY: asserted `slice.len() >= 4`.
        let v = unsafe { vld1_s16(slice.as_ptr()) };
        vmovl_s16(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul1(a: int32x4_t) -> int32x4_t {
        vaddq_s32(a, vshrq_n_s32::<16>(vmulq_n_s32(a, 20091)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul2(a: int32x4_t) -> int32x4_t {
        vshrq_n_s32::<16>(vmulq_n_s32(a, 35468))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose4x4_s32(r0: int32x4_t, r1: int32x4_t, r2: int32x4_t, r3: int32x4_t) -> [int32x4_t; 4] {
        let p0 = vtrn1q_s32(r0, r1);
        let p1 = vtrn2q_s32(r0, r1);
        let p2 = vtrn1q_s32(r2, r3);
        let p3 = vtrn2q_s32(r2, r3);
        [
            vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(p0), vreinterpretq_s64_s32(p2))),
            vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(p1), vreinterpretq_s64_s32(p3))),
            vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(p0), vreinterpretq_s64_s32(p2))),
            vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(p1), vreinterpretq_s64_s32(p3))),
        ]
    }

    #[target_feature(enable = "neon")]
    pub fn inverse_dct4x4_add(input: &[i16; 16], dst: &mut [u8], offset: usize, stride: usize) {
        let end = offset
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(end <= dst.len());
        // Pass 1 (vertical across 4 columns in parallel).
        let i0 = load_s16x4(&input[0..4]);
        let i4 = load_s16x4(&input[4..8]);
        let i8 = load_s16x4(&input[8..12]);
        let i12 = load_s16x4(&input[12..16]);

        let a = vaddq_s32(i0, i8);
        let b = vsubq_s32(i0, i8);
        let c = vsubq_s32(mul2(i4), mul1(i12));
        let d = vaddq_s32(mul1(i4), mul2(i12));

        let [t0, t1, t2, t3] = transpose4x4_s32(vaddq_s32(a, d), vaddq_s32(b, c), vsubq_s32(b, c), vsubq_s32(a, d));

        // Pass 2 (horizontal across all 4 rows in parallel).
        let dc = vaddq_s32(t0, vdupq_n_s32(4));
        let a2 = vaddq_s32(dc, t2);
        let b2 = vsubq_s32(dc, t2);
        let c2 = vsubq_s32(mul2(t1), mul1(t3));
        let d2 = vaddq_s32(mul1(t1), mul2(t3));

        let rows = transpose4x4_s32(
            vshrq_n_s32::<3>(vaddq_s32(a2, d2)),
            vshrq_n_s32::<3>(vaddq_s32(b2, c2)),
            vshrq_n_s32::<3>(vsubq_s32(b2, c2)),
            vshrq_n_s32::<3>(vsubq_s32(a2, d2)),
        );

        // Narrowing `res` to saturating `i16` before `vqaddq_s16(cur, res)` + `vqmovun_s16`
        // is bit-exact with `clamp(cur + res, 0, 255)` for all `cur in 0..=255` and all `res`
        // (since `res` is shifted right by 3 and cannot wrap `i32` when added to `cur`).
        let res01 = vcombine_s16(vqmovn_s32(rows[0]), vqmovn_s32(rows[1]));
        let res23 = vcombine_s16(vqmovn_s32(rows[2]), vqmovn_s32(rows[3]));
        // SAFETY: asserted `offset + 3 * stride + 4 <= dst.len()`.
        unsafe {
            let p = dst.as_mut_ptr().add(offset);
            let r0 = core::ptr::read_unaligned(p as *const u32);
            let r1 = core::ptr::read_unaligned(p.add(stride) as *const u32);
            let r2 = core::ptr::read_unaligned(p.add(2 * stride) as *const u32);
            let r3 = core::ptr::read_unaligned(p.add(3 * stride) as *const u32);
            let zero = vdup_n_u32(0);
            let cur01 = vreinterpret_u8_u32(vset_lane_u32::<1>(r1, vset_lane_u32::<0>(r0, zero)));
            let cur23 = vreinterpret_u8_u32(vset_lane_u32::<1>(r3, vset_lane_u32::<0>(r2, zero)));
            let out01 = vreinterpret_u32_u8(vqmovun_s16(vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(cur01)), res01)));
            let out23 = vreinterpret_u32_u8(vqmovun_s16(vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(cur23)), res23)));
            core::ptr::write_unaligned(p as *mut u32, vget_lane_u32::<0>(out01));
            core::ptr::write_unaligned(p.add(stride) as *mut u32, vget_lane_u32::<1>(out01));
            core::ptr::write_unaligned(p.add(2 * stride) as *mut u32, vget_lane_u32::<0>(out23));
            core::ptr::write_unaligned(p.add(3 * stride) as *mut u32, vget_lane_u32::<1>(out23));
        }
    }

    #[target_feature(enable = "neon")]
    pub fn inverse_dct4x4_dc_add(dc_val: i16, dst: &mut [u8], offset: usize, stride: usize) {
        let end = offset
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(end <= dst.len());
        let delta = ((dc_val as i32 + 4) >> 3).clamp(-255, 255) as i16;
        let vdelta = vdupq_n_s16(delta);
        // SAFETY: asserted `offset + 3 * stride + 4 <= dst.len()`.
        unsafe {
            let p = dst.as_mut_ptr().add(offset);
            let r0 = core::ptr::read_unaligned(p as *const u32);
            let r1 = core::ptr::read_unaligned(p.add(stride) as *const u32);
            let r2 = core::ptr::read_unaligned(p.add(2 * stride) as *const u32);
            let r3 = core::ptr::read_unaligned(p.add(3 * stride) as *const u32);
            let zero = vdup_n_u32(0);
            let cur01 = vreinterpret_u8_u32(vset_lane_u32::<1>(r1, vset_lane_u32::<0>(r0, zero)));
            let cur23 = vreinterpret_u8_u32(vset_lane_u32::<1>(r3, vset_lane_u32::<0>(r2, zero)));
            let out01 = vreinterpret_u32_u8(vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(cur01)), vdelta)));
            let out23 = vreinterpret_u32_u8(vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(cur23)), vdelta)));
            core::ptr::write_unaligned(p as *mut u32, vget_lane_u32::<0>(out01));
            core::ptr::write_unaligned(p.add(stride) as *mut u32, vget_lane_u32::<1>(out01));
            core::ptr::write_unaligned(p.add(2 * stride) as *mut u32, vget_lane_u32::<0>(out23));
            core::ptr::write_unaligned(p.add(3 * stride) as *mut u32, vget_lane_u32::<1>(out23));
        }
    }

    #[target_feature(enable = "neon")]
    pub fn predict_16x16(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
        assert!(offset > stride && offset + 15 * stride + 16 <= buf.len());
        match mode {
            DC_PRED => {
                let val = match (has_top, has_left) {
                    (true, true) => {
                        let mut sum = 16u32 + vaddlvq_u8(load16(&buf[offset - stride..])) as u32;
                        for i in 0..16 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 5) as u8
                    }
                    (true, false) => ((8u32 + vaddlvq_u8(load16(&buf[offset - stride..])) as u32) >> 4) as u8,
                    (false, true) => {
                        let mut sum = 8u32;
                        for i in 0..16 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 4) as u8
                    }
                    (false, false) => 128,
                };
                let v = vdupq_n_u8(val);
                for y in 0..16 {
                    store16(&mut buf[offset + y * stride..], v);
                }
            }
            V_PRED => {
                let top = load16(&buf[offset - stride..]);
                for y in 0..16 {
                    store16(&mut buf[offset + y * stride..], top);
                }
            }
            H_PRED => {
                for y in 0..16 {
                    let row = offset + y * stride;
                    let v = vdupq_n_u8(buf[row - 1]);
                    store16(&mut buf[row..], v);
                }
            }
            TM_PRED => {
                let tl = vdup_n_u8(buf[offset - stride - 1]);
                let top = load16(&buf[offset - stride..]);
                // Precompute `top - tl` in 16-bit once for all 16 columns.
                let diff_lo = vsubl_u8(vget_low_u8(top), tl);
                let diff_hi = vsubl_u8(vget_high_u8(top), tl);
                for y in 0..16 {
                    let row = offset + y * stride;
                    let l = vdup_n_u8(buf[row - 1]);
                    let lo = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(diff_lo, l)));
                    let hi = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(diff_hi, l)));
                    store16(&mut buf[row..], vcombine_u8(lo, hi));
                }
            }
            _ => {}
        }
    }

    #[target_feature(enable = "neon")]
    pub fn predict_8x8(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
        assert!(offset > stride && offset + 7 * stride + 8 <= buf.len());
        match mode {
            DC_PRED => {
                let val = match (has_top, has_left) {
                    (true, true) => {
                        let mut sum = 8u32 + vaddlv_u8(load8(&buf[offset - stride..])) as u32;
                        for i in 0..8 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 4) as u8
                    }
                    (true, false) => ((4u32 + vaddlv_u8(load8(&buf[offset - stride..])) as u32) >> 3) as u8,
                    (false, true) => {
                        let mut sum = 4u32;
                        for i in 0..8 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 3) as u8
                    }
                    (false, false) => 128,
                };
                let v = vdup_n_u8(val);
                for y in 0..8 {
                    store8(&mut buf[offset + y * stride..], v);
                }
            }
            V_PRED => {
                let top = load8(&buf[offset - stride..]);
                for y in 0..8 {
                    store8(&mut buf[offset + y * stride..], top);
                }
            }
            H_PRED => {
                for y in 0..8 {
                    let row = offset + y * stride;
                    let v = vdup_n_u8(buf[row - 1]);
                    store8(&mut buf[row..], v);
                }
            }
            TM_PRED => {
                let tl = vdup_n_u8(buf[offset - stride - 1]);
                let top = load8(&buf[offset - stride..]);
                let diff = vsubl_u8(top, tl);
                for y in 0..8 {
                    let row = offset + y * stride;
                    let l = vdup_n_u8(buf[row - 1]);
                    let out = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(diff, l)));
                    store8(&mut buf[row..], out);
                }
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    use crate::vp8_tables::{DC_PRED, H_PRED, TM_PRED, V_PRED};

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
        unsafe { _mm_storel_epi64(slice.as_mut_ptr() as *mut __m128i, v) };
    }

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
        unsafe { _mm_storeu_si128(slice.as_mut_ptr() as *mut __m128i, v) };
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load_s16x4(slice: &[i16]) -> __m128i {
        assert!(slice.len() >= 4);
        // SAFETY: asserted `slice.len() >= 4` (8 readable bytes).
        let v = unsafe { _mm_loadl_epi64(slice.as_ptr() as *const __m128i) };
        let sign = _mm_srai_epi16::<15>(v);
        _mm_unpacklo_epi16(v, sign)
    }

    /// Exact wrapping 32-bit multiply by constant `c` across 4 `i32` lanes using SSE2 `_mm_mul_epu32`.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn mul_i32(a: __m128i, c: __m128i) -> __m128i {
        let even = _mm_mul_epu32(a, c);
        let odd = _mm_mul_epu32(_mm_srli_epi64::<32>(a), c);
        let e = _mm_shuffle_epi32::<0x08>(even); // [e0, e2, ...]
        let o = _mm_shuffle_epi32::<0x08>(odd); // [o1, o3, ...]
        _mm_unpacklo_epi32(e, o)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn transpose4x4_i32(r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[target_feature(enable = "sse2")]
    pub fn inverse_dct4x4_add(input: &[i16; 16], dst: &mut [u8], offset: usize, stride: usize) {
        let end = offset
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(end <= dst.len());
        let c1 = _mm_set1_epi32(20091);
        let c2 = _mm_set1_epi32(35468);
        let zero = _mm_setzero_si128();

        let i0 = load_s16x4(&input[0..4]);
        let i4 = load_s16x4(&input[4..8]);
        let i8 = load_s16x4(&input[8..12]);
        let i12 = load_s16x4(&input[12..16]);

        let a = _mm_add_epi32(i0, i8);
        let b = _mm_sub_epi32(i0, i8);
        let m2_i4 = _mm_srai_epi32::<16>(mul_i32(i4, c2));
        let m1_i12 = _mm_add_epi32(i12, _mm_srai_epi32::<16>(mul_i32(i12, c1)));
        let m1_i4 = _mm_add_epi32(i4, _mm_srai_epi32::<16>(mul_i32(i4, c1)));
        let m2_i12 = _mm_srai_epi32::<16>(mul_i32(i12, c2));
        let c = _mm_sub_epi32(m2_i4, m1_i12);
        let d = _mm_add_epi32(m1_i4, m2_i12);

        let [t0, t1, t2, t3] = transpose4x4_i32(
            _mm_add_epi32(a, d),
            _mm_add_epi32(b, c),
            _mm_sub_epi32(b, c),
            _mm_sub_epi32(a, d),
        );

        let dc = _mm_add_epi32(t0, _mm_set1_epi32(4));
        let a2 = _mm_add_epi32(dc, t2);
        let b2 = _mm_sub_epi32(dc, t2);
        let m2_t1 = _mm_srai_epi32::<16>(mul_i32(t1, c2));
        let m1_t3 = _mm_add_epi32(t3, _mm_srai_epi32::<16>(mul_i32(t3, c1)));
        let m1_t1 = _mm_add_epi32(t1, _mm_srai_epi32::<16>(mul_i32(t1, c1)));
        let m2_t3 = _mm_srai_epi32::<16>(mul_i32(t3, c2));
        let cc2 = _mm_sub_epi32(m2_t1, m1_t3);
        let dd2 = _mm_add_epi32(m1_t1, m2_t3);

        let rows = transpose4x4_i32(
            _mm_srai_epi32::<3>(_mm_add_epi32(a2, dd2)),
            _mm_srai_epi32::<3>(_mm_add_epi32(b2, cc2)),
            _mm_srai_epi32::<3>(_mm_sub_epi32(b2, cc2)),
            _mm_srai_epi32::<3>(_mm_sub_epi32(a2, dd2)),
        );

        let res01 = _mm_packs_epi32(rows[0], rows[1]);
        let res23 = _mm_packs_epi32(rows[2], rows[3]);
        // SAFETY: asserted `offset + 3 * stride + 4 <= dst.len()`.
        unsafe {
            let p = dst.as_mut_ptr().add(offset);
            let r0 = core::ptr::read_unaligned(p as *const i32);
            let r1 = core::ptr::read_unaligned(p.add(stride) as *const i32);
            let r2 = core::ptr::read_unaligned(p.add(2 * stride) as *const i32);
            let r3 = core::ptr::read_unaligned(p.add(3 * stride) as *const i32);
            let cur01 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, r1, r0), zero);
            let cur23 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, r3, r2), zero);
            let out01 = _mm_packus_epi16(_mm_adds_epi16(cur01, res01), zero);
            let out23 = _mm_packus_epi16(_mm_adds_epi16(cur23, res23), zero);
            core::ptr::write_unaligned(p as *mut i32, _mm_cvtsi128_si32(out01));
            core::ptr::write_unaligned(
                p.add(stride) as *mut i32,
                _mm_cvtsi128_si32(_mm_srli_epi64::<32>(out01)),
            );
            core::ptr::write_unaligned(p.add(2 * stride) as *mut i32, _mm_cvtsi128_si32(out23));
            core::ptr::write_unaligned(
                p.add(3 * stride) as *mut i32,
                _mm_cvtsi128_si32(_mm_srli_epi64::<32>(out23)),
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn inverse_dct4x4_dc_add(dc_val: i16, dst: &mut [u8], offset: usize, stride: usize) {
        let end = offset
            .checked_add(stride.checked_mul(3).expect("stride overflow"))
            .and_then(|v| v.checked_add(4))
            .expect("bounds overflow");
        assert!(end <= dst.len());
        let delta = ((dc_val as i32 + 4) >> 3).clamp(-255, 255) as i16;
        let vdelta = _mm_set1_epi16(delta);
        let zero = _mm_setzero_si128();
        // SAFETY: asserted `offset + 3 * stride + 4 <= dst.len()`.
        unsafe {
            let p = dst.as_mut_ptr().add(offset);
            let r0 = core::ptr::read_unaligned(p as *const i32);
            let r1 = core::ptr::read_unaligned(p.add(stride) as *const i32);
            let r2 = core::ptr::read_unaligned(p.add(2 * stride) as *const i32);
            let r3 = core::ptr::read_unaligned(p.add(3 * stride) as *const i32);
            let cur01 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, r1, r0), zero);
            let cur23 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, r3, r2), zero);
            let out01 = _mm_packus_epi16(_mm_add_epi16(cur01, vdelta), zero);
            let out23 = _mm_packus_epi16(_mm_add_epi16(cur23, vdelta), zero);
            core::ptr::write_unaligned(p as *mut i32, _mm_cvtsi128_si32(out01));
            core::ptr::write_unaligned(
                p.add(stride) as *mut i32,
                _mm_cvtsi128_si32(_mm_srli_epi64::<32>(out01)),
            );
            core::ptr::write_unaligned(p.add(2 * stride) as *mut i32, _mm_cvtsi128_si32(out23));
            core::ptr::write_unaligned(
                p.add(3 * stride) as *mut i32,
                _mm_cvtsi128_si32(_mm_srli_epi64::<32>(out23)),
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn predict_16x16(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
        assert!(offset > stride && offset + 15 * stride + 16 <= buf.len());
        let zero = _mm_setzero_si128();
        match mode {
            DC_PRED => {
                let top_sum = || -> u32 {
                    let s = _mm_sad_epu8(load16(&buf[offset - stride..]), zero);
                    (_mm_cvtsi128_si32(s) + _mm_cvtsi128_si32(_mm_srli_si128::<8>(s))) as u32
                };
                let val = match (has_top, has_left) {
                    (true, true) => {
                        let mut sum = 16u32 + top_sum();
                        for i in 0..16 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 5) as u8
                    }
                    (true, false) => ((8u32 + top_sum()) >> 4) as u8,
                    (false, true) => {
                        let mut sum = 8u32;
                        for i in 0..16 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 4) as u8
                    }
                    (false, false) => 128,
                };
                let v = _mm_set1_epi8(val as i8);
                for y in 0..16 {
                    store16(&mut buf[offset + y * stride..], v);
                }
            }
            V_PRED => {
                let top = load16(&buf[offset - stride..]);
                for y in 0..16 {
                    store16(&mut buf[offset + y * stride..], top);
                }
            }
            H_PRED => {
                for y in 0..16 {
                    let row = offset + y * stride;
                    let v = _mm_set1_epi8(buf[row - 1] as i8);
                    store16(&mut buf[row..], v);
                }
            }
            TM_PRED => {
                let tl = _mm_set1_epi16(buf[offset - stride - 1] as i16);
                let top = load16(&buf[offset - stride..]);
                let diff_lo = _mm_sub_epi16(_mm_unpacklo_epi8(top, zero), tl);
                let diff_hi = _mm_sub_epi16(_mm_unpackhi_epi8(top, zero), tl);
                for y in 0..16 {
                    let row = offset + y * stride;
                    let l = _mm_set1_epi16(buf[row - 1] as i16);
                    let lo = _mm_add_epi16(diff_lo, l);
                    let hi = _mm_add_epi16(diff_hi, l);
                    store16(&mut buf[row..], _mm_packus_epi16(lo, hi));
                }
            }
            _ => {}
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn predict_8x8(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
        assert!(offset > stride && offset + 7 * stride + 8 <= buf.len());
        let zero = _mm_setzero_si128();
        match mode {
            DC_PRED => {
                let top_sum =
                    || -> u32 { _mm_cvtsi128_si32(_mm_sad_epu8(load8(&buf[offset - stride..]), zero)) as u32 };
                let val = match (has_top, has_left) {
                    (true, true) => {
                        let mut sum = 8u32 + top_sum();
                        for i in 0..8 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 4) as u8
                    }
                    (true, false) => ((4u32 + top_sum()) >> 3) as u8,
                    (false, true) => {
                        let mut sum = 4u32;
                        for i in 0..8 {
                            sum += buf[offset + i * stride - 1] as u32;
                        }
                        (sum >> 3) as u8
                    }
                    (false, false) => 128,
                };
                let v = _mm_set1_epi8(val as i8);
                for y in 0..8 {
                    store8(&mut buf[offset + y * stride..], v);
                }
            }
            V_PRED => {
                let top = load8(&buf[offset - stride..]);
                for y in 0..8 {
                    store8(&mut buf[offset + y * stride..], top);
                }
            }
            H_PRED => {
                for y in 0..8 {
                    let row = offset + y * stride;
                    let v = _mm_set1_epi8(buf[row - 1] as i8);
                    store8(&mut buf[row..], v);
                }
            }
            TM_PRED => {
                let tl = _mm_set1_epi16(buf[offset - stride - 1] as i16);
                let top = load8(&buf[offset - stride..]);
                let diff = _mm_sub_epi16(_mm_unpacklo_epi8(top, zero), tl);
                for y in 0..8 {
                    let row = offset + y * stride;
                    let l = _mm_set1_epi16(buf[row - 1] as i16);
                    let out = _mm_add_epi16(diff, l);
                    store8(&mut buf[row..], _mm_packus_epi16(out, out));
                }
            }
            _ => {}
        }
    }
}
