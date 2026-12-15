//! NEON dequantization (spec 7.12.3 step 1), as dsp.rs's `dequant`.
use core::arch::aarch64::*;

/// Every coefficient with the AC quantizer (the caller redoes the DC), 8 at a time; n = quant.len()
/// is a multiple of 16; k = log2(dqDenom). q * level fits 32 bits (q <= 14567 with a matrix), and the
/// 16-bit clamp is a saturating narrow.
pub(super) fn dequant(quant: &[i16], out: &mut [i32], ac_q: i32, qm: Option<&[u8]>, k: u32) {
    // SAFETY: NEON is part of the aarch64 baseline; every load / store is of a whole 8-element chunk.
    unsafe {
        let mask = vdupq_n_s32(0xFFFFFF);
        let sh = vdupq_n_s32(-(k as i32));
        let half = |x: int32x4_t| {
            let a = vshlq_s32(vandq_s32(vabsq_s32(x), mask), sh);
            vbslq_s32(vcltzq_s32(x), vnegq_s32(a), a)
        };
        let n = quant.len();
        let (quant, out) = (quant.as_chunks::<8>().0, out[..n].as_chunks_mut::<8>().0);
        let qv = vdupq_n_s16(ac_q as i16);
        for (c, (q, o)) in quant.iter().zip(out.iter_mut()).enumerate() {
            let q = vld1q_s16(q.as_ptr());
            let step = match qm {
                None => qv,
                Some(m) => {
                    let m: &[u8; 8] = m[c * 8..c * 8 + 8].try_into().unwrap();
                    let w = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m.as_ptr())));
                    let lo = vrshrq_n_s32::<5>(vmull_n_s16(vget_low_s16(w), ac_q as i16));
                    let hi = vrshrq_n_s32::<5>(vmull_high_n_s16(w, ac_q as i16));
                    vcombine_s16(vmovn_s32(lo), vmovn_s32(hi))
                }
            };
            let lo = half(vmull_s16(vget_low_s16(q), vget_low_s16(step)));
            let hi = half(vmull_high_s16(q, step));
            vst1q_s32(o.as_mut_ptr(), vmovl_s16(vqmovn_s32(lo)));
            vst1q_s32(o.as_mut_ptr().add(4), vmovl_s16(vqmovn_s32(hi)));
        }
    }
}

/// 10-bit NEON dequantization (`[-131072, 131071]` clamp; `step` stays in `i32` because 10-bit
/// `ac_q * qm / 32` can reach 55,297 > `i16::MAX`).
pub(super) fn dequant_10(quant: &[i16], out: &mut [i32], ac_q: i32, qm: Option<&[u8]>, k: u32) {
    // SAFETY: NEON is part of the aarch64 baseline; every load / store is of a whole 8-element chunk.
    unsafe {
        let mask = vdupq_n_s32(0xFFFFFF);
        let sh = vdupq_n_s32(-(k as i32));
        let lo_lim = vdupq_n_s32(-(1 << 17));
        let hi_lim = vdupq_n_s32((1 << 17) - 1);
        let half = |x: int32x4_t| {
            let a = vshlq_s32(vandq_s32(vabsq_s32(x), mask), sh);
            let s = vbslq_s32(vcltzq_s32(x), vnegq_s32(a), a);
            vminq_s32(vmaxq_s32(s, lo_lim), hi_lim)
        };
        let n = quant.len();
        let (quant, out) = (quant.as_chunks::<8>().0, out[..n].as_chunks_mut::<8>().0);
        let qv = vdupq_n_s32(ac_q);
        for (c, (q, o)) in quant.iter().zip(out.iter_mut()).enumerate() {
            let q = vld1q_s16(q.as_ptr());
            let (ql, qh) = (vmovl_s16(vget_low_s16(q)), vmovl_high_s16(q));
            let (sl, shv) = match qm {
                None => (qv, qv),
                Some(m) => {
                    let m: &[u8; 8] = m[c * 8..c * 8 + 8].try_into().unwrap();
                    let w = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m.as_ptr())));
                    let wl = vmovl_s16(vget_low_s16(w));
                    let wh = vmovl_high_s16(w);
                    (
                        vrshrq_n_s32::<5>(vmulq_s32(wl, qv)),
                        vrshrq_n_s32::<5>(vmulq_s32(wh, qv)),
                    )
                }
            };
            vst1q_s32(o.as_mut_ptr(), half(vmulq_s32(ql, sl)));
            vst1q_s32(o.as_mut_ptr().add(4), half(vmulq_s32(qh, shv)));
        }
    }
}

/// NEON dequantization from `i32` levels (decoder path, both 8-bit and 10-bit).
/// Returns `true` when every input level fit in `[-32767, 32767]` (so `q * step` cannot overflow
/// `i32`, even at 10-bit max `ac_q * qm / 32 = 58268`); returns `false` when any level exceeded
/// that bound so the caller falls back to the exact `i64` scalar loop.
pub(super) fn dequant_i32(quant: &[i32], out: &mut [i32], ac_q: i32, qm: Option<&[u8]>, k: u32, bd: i32) -> bool {
    // SAFETY: NEON is part of the aarch64 baseline; every load / store is of a whole 8-element chunk.
    unsafe {
        let mask = vdupq_n_s32(0xFFFFFF);
        let sh = vdupq_n_s32(-(k as i32));
        let lim = 1i32 << (bd + 7);
        let lo_lim = vdupq_n_s32(-lim);
        let hi_lim = vdupq_n_s32(lim - 1);
        let off = vdupq_n_s32(32767);
        let mut max_u = vdupq_n_u32(0);
        let half = |x: int32x4_t| {
            let a = vshlq_s32(vandq_s32(vabsq_s32(x), mask), sh);
            let s = vbslq_s32(vcltzq_s32(x), vnegq_s32(a), a);
            vminq_s32(vmaxq_s32(s, lo_lim), hi_lim)
        };
        let n = quant.len();
        let (quant, out) = (quant.as_chunks::<8>().0, out[..n].as_chunks_mut::<8>().0);
        let qv = vdupq_n_s32(ac_q);
        for (c, (q, o)) in quant.iter().zip(out.iter_mut()).enumerate() {
            let ql = vld1q_s32(q.as_ptr());
            let qh = vld1q_s32(q.as_ptr().add(4));
            // Unsigned `(q + 32767) <= 65534` holds iff `-32767 <= q <= 32767` (also catches i32::MIN).
            max_u = vmaxq_u32(
                max_u,
                vmaxq_u32(
                    vreinterpretq_u32_s32(vaddq_s32(ql, off)),
                    vreinterpretq_u32_s32(vaddq_s32(qh, off)),
                ),
            );
            let (sl, shv) = match qm {
                None => (qv, qv),
                Some(m) => {
                    let m: &[u8; 8] = m[c * 8..c * 8 + 8].try_into().unwrap();
                    let w = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m.as_ptr())));
                    let wl = vmovl_s16(vget_low_s16(w));
                    let wh = vmovl_high_s16(w);
                    (
                        vrshrq_n_s32::<5>(vmulq_s32(wl, qv)),
                        vrshrq_n_s32::<5>(vmulq_s32(wh, qv)),
                    )
                }
            };
            vst1q_s32(o.as_mut_ptr(), half(vmulq_s32(ql, sl)));
            vst1q_s32(o.as_mut_ptr().add(4), half(vmulq_s32(qh, shv)));
        }
        vmaxvq_u32(max_u) <= 65534
    }
}
