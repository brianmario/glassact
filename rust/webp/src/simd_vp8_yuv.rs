//! SIMD kernels (aarch64 NEON + x86_64 SSE2) for bit-exact BT.601 YUV420 -> BGRA
//! fancy upsampling matching `libwebp` v1.6.0 (`dsp/upsampling.c` + `dsp/yuv.h`).

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8_yuv::{yuv_to_bgra_scalar, yuv420_to_bgra_fancy_scalar};

/// Converts 8 Y/U/V/A samples into 32 tight BGRA bytes (exposed for exhaustive 2^24 test).
#[inline]
pub fn yuv_to_bgra_8(y: &[u8; 8], u: &[u8; 8], v: &[u8; 8], a: &[u8; 8], dst: &mut [u8; 32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::yuv_to_bgra_8(y, u, v, a, dst) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::yuv_to_bgra_8(y, u, v, a, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..8 {
        let mut px = yuv_to_bgra_scalar(y[i], u[i] as u32, v[i] as u32);
        px[3] = a[i];
        dst[i * 4..i * 4 + 4].copy_from_slice(&px);
    }
}

/// Upsamples one interior row pair (`top_y`, `bot_y`) using `top_u/v` and `cur_u/v`
/// with optional per-row alpha slices (`None` writes `0xFF`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn upsample_pair_bgra(
    top_y: &[u8],
    bot_y: &[u8],
    top_u: &[u8],
    top_v: &[u8],
    cur_u: &[u8],
    cur_v: &[u8],
    top_a: Option<&[u8]>,
    bot_a: Option<&[u8]>,
    top_dst: &mut [u8],
    bot_dst: &mut [u8],
    width: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            neon::upsample_pair_bgra(
                top_y, bot_y, top_u, top_v, cur_u, cur_v, top_a, bot_a, top_dst, bot_dst, width,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            sse2::upsample_pair_bgra(
                top_y, bot_y, top_u, top_v, cur_u, cur_v, top_a, bot_a, top_dst, bot_dst, width,
            )
        };
        return;
    }
    #[allow(unreachable_code)]
    {
        let _ = (
            top_y, bot_y, top_u, top_v, cur_u, cur_v, top_a, bot_a, top_dst, bot_dst, width,
        );
        let _ = yuv420_to_bgra_fancy_scalar;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use crate::vp8_yuv::{load_uv, yuv_to_bgra_scalar};

    #[inline]
    #[target_feature(enable = "neon")]
    fn load8(slice: &[u8]) -> uint8x8_t {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { vld1_u8(slice.as_ptr()) }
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
    fn convert_8_store(y: uint8x8_t, u: uint8x8_t, v: uint8x8_t, a: uint8x8_t, dst: &mut [u8]) {
        assert!(dst.len() >= 32);
        let y7 = vreinterpretq_s16_u16(vshll_n_u8::<7>(y));
        let u7 = vreinterpretq_s16_u16(vshll_n_u8::<7>(u));
        let v7 = vreinterpretq_s16_u16(vshll_n_u8::<7>(v));

        let y_term = vqdmulhq_s16(y7, vdupq_n_s16(19077));
        let v_r = vqdmulhq_s16(v7, vdupq_n_s16(26149));
        let u_g = vqdmulhq_s16(u7, vdupq_n_s16(6419));
        let v_g = vqdmulhq_s16(v7, vdupq_n_s16(13320));
        // `(u * 33050) >> 8 = (u << 7) + ((u * 282) >> 8)` — exact for all u in 0..=255.
        let u_b_rem = vqdmulhq_s16(u7, vdupq_n_s16(282));
        let b_off = vaddq_s16(vsubq_s16(u7, vdupq_n_s16(17685)), u_b_rem);

        let b16 = vqaddq_s16(y_term, b_off);
        let g16 = vaddq_s16(vsubq_s16(vsubq_s16(y_term, u_g), v_g), vdupq_n_s16(8708));
        let r16 = vaddq_s16(y_term, vsubq_s16(v_r, vdupq_n_s16(14234)));

        let b8 = vqshrun_n_s16::<6>(b16);
        let g8 = vqshrun_n_s16::<6>(g16);
        let r8 = vqshrun_n_s16::<6>(r16);

        let bgra = uint8x8x4_t(b8, g8, r8, a);
        // SAFETY: asserted `dst.len() >= 32`.
        unsafe { vst4_u8(dst.as_mut_ptr(), bgra) };
    }

    #[target_feature(enable = "neon")]
    pub fn yuv_to_bgra_8(y: &[u8; 8], u: &[u8; 8], v: &[u8; 8], a: &[u8; 8], dst: &mut [u8; 32]) {
        convert_8_store(load8(y), load8(u), load8(v), load8(a), dst);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn upsample_8_pairs(tl: uint8x8_t, t: uint8x8_t, l: uint8x8_t, c: uint8x8_t) -> (uint8x16_t, uint8x16_t) {
        let sum_tl_c = vaddl_u8(tl, c);
        let sum_t_l = vaddl_u8(t, l);
        let sum_all = vaddq_u16(sum_tl_c, sum_t_l);
        // `((S + 8) >> 3 + x) >> 1 == vrhadd_u8(x, (S >> 3) as u8)` exactly.
        let d12 = vshrn_n_u16::<3>(vaddq_u16(sum_all, vshlq_n_u16::<1>(sum_t_l)));
        let d03 = vshrn_n_u16::<3>(vaddq_u16(sum_all, vshlq_n_u16::<1>(sum_tl_c)));

        let top0 = vrhadd_u8(d12, tl);
        let top1 = vrhadd_u8(d03, t);
        let bot0 = vrhadd_u8(d03, l);
        let bot1 = vrhadd_u8(d12, c);

        let top16 = vcombine_u8(vzip1_u8(top0, top1), vzip2_u8(top0, top1));
        let bot16 = vcombine_u8(vzip1_u8(bot0, bot1), vzip2_u8(bot0, bot1));
        (top16, bot16)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn upsample_pair_bgra(
        top_y: &[u8],
        bot_y: &[u8],
        top_u: &[u8],
        top_v: &[u8],
        cur_u: &[u8],
        cur_v: &[u8],
        top_a: Option<&[u8]>,
        bot_a: Option<&[u8]>,
        top_dst: &mut [u8],
        bot_dst: &mut [u8],
        width: usize,
    ) {
        let last_pair = (width - 1) >> 1;
        let opaque = vdup_n_u8(0xFF);

        // Column 0
        {
            let tl_uv = load_uv(top_u[0], top_v[0]);
            let l_uv = load_uv(cur_u[0], cur_v[0]);
            let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
            let mut p = yuv_to_bgra_scalar(top_y[0], uv0 & 0xFF, uv0 >> 16);
            if let Some(a) = top_a {
                p[3] = a[0];
            }
            top_dst[0..4].copy_from_slice(&p);

            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            let mut bp = yuv_to_bgra_scalar(bot_y[0], buv0 & 0xFF, buv0 >> 16);
            if let Some(a) = bot_a {
                bp[3] = a[0];
            }
            bot_dst[0..4].copy_from_slice(&bp);
        }

        // Vectorized interior: 8 chroma intervals -> 16 pixels per iteration (`px = 2*x - 1 .. +16`).
        // Hoist the opaque-alpha check outside the loop so the common opaque VP8 path has zero per-step branches.
        let mut x = 1usize;
        if top_a.is_none() && bot_a.is_none() {
            while x + 7 <= last_pair {
                let (tu16, bu16) = upsample_8_pairs(
                    load8(&top_u[x - 1..]),
                    load8(&top_u[x..]),
                    load8(&cur_u[x - 1..]),
                    load8(&cur_u[x..]),
                );
                let (tv16, bv16) = upsample_8_pairs(
                    load8(&top_v[x - 1..]),
                    load8(&top_v[x..]),
                    load8(&cur_v[x - 1..]),
                    load8(&cur_v[x..]),
                );
                let px_off = 2 * x - 1;
                let ty16 = load16(&top_y[px_off..]);
                let by16 = load16(&bot_y[px_off..]);
                let d_off = px_off * 4;
                convert_8_store(
                    vget_low_u8(ty16),
                    vget_low_u8(tu16),
                    vget_low_u8(tv16),
                    opaque,
                    &mut top_dst[d_off..],
                );
                convert_8_store(
                    vget_high_u8(ty16),
                    vget_high_u8(tu16),
                    vget_high_u8(tv16),
                    opaque,
                    &mut top_dst[d_off + 32..],
                );
                convert_8_store(
                    vget_low_u8(by16),
                    vget_low_u8(bu16),
                    vget_low_u8(bv16),
                    opaque,
                    &mut bot_dst[d_off..],
                );
                convert_8_store(
                    vget_high_u8(by16),
                    vget_high_u8(bu16),
                    vget_high_u8(bv16),
                    opaque,
                    &mut bot_dst[d_off + 32..],
                );
                x += 8;
            }
        } else {
            while x + 7 <= last_pair {
                let (tu16, bu16) = upsample_8_pairs(
                    load8(&top_u[x - 1..]),
                    load8(&top_u[x..]),
                    load8(&cur_u[x - 1..]),
                    load8(&cur_u[x..]),
                );
                let (tv16, bv16) = upsample_8_pairs(
                    load8(&top_v[x - 1..]),
                    load8(&top_v[x..]),
                    load8(&cur_v[x - 1..]),
                    load8(&cur_v[x..]),
                );
                let px_off = 2 * x - 1;
                let ty16 = load16(&top_y[px_off..]);
                let by16 = load16(&bot_y[px_off..]);
                let (ta_lo, ta_hi) = match top_a {
                    Some(a) => {
                        let v = load16(&a[px_off..]);
                        (vget_low_u8(v), vget_high_u8(v))
                    }
                    None => (opaque, opaque),
                };
                let (ba_lo, ba_hi) = match bot_a {
                    Some(a) => {
                        let v = load16(&a[px_off..]);
                        (vget_low_u8(v), vget_high_u8(v))
                    }
                    None => (opaque, opaque),
                };
                let d_off = px_off * 4;
                convert_8_store(
                    vget_low_u8(ty16),
                    vget_low_u8(tu16),
                    vget_low_u8(tv16),
                    ta_lo,
                    &mut top_dst[d_off..],
                );
                convert_8_store(
                    vget_high_u8(ty16),
                    vget_high_u8(tu16),
                    vget_high_u8(tv16),
                    ta_hi,
                    &mut top_dst[d_off + 32..],
                );
                convert_8_store(
                    vget_low_u8(by16),
                    vget_low_u8(bu16),
                    vget_low_u8(bv16),
                    ba_lo,
                    &mut bot_dst[d_off..],
                );
                convert_8_store(
                    vget_high_u8(by16),
                    vget_high_u8(bu16),
                    vget_high_u8(bv16),
                    ba_hi,
                    &mut bot_dst[d_off + 32..],
                );
                x += 8;
            }
        }

        // Scalar tail for remaining interior pairs.
        let top_px = top_dst.as_chunks_mut::<4>().0;
        let bot_px = bot_dst.as_chunks_mut::<4>().0;
        let mut tl_uv = load_uv(top_u[x - 1], top_v[x - 1]);
        let mut l_uv = load_uv(cur_u[x - 1], cur_v[x - 1]);
        while x <= last_pair {
            let t_uv = load_uv(top_u[x], top_v[x]);
            let uv = load_uv(cur_u[x], cur_v[x]);
            let avg = tl_uv + t_uv + l_uv + uv + 0x0008_0008;
            let diag_12 = (avg + 2 * (t_uv + l_uv)) >> 3;
            let diag_03 = (avg + 2 * (tl_uv + uv)) >> 3;

            let uv0 = (diag_12 + tl_uv) >> 1;
            let uv1 = (diag_03 + t_uv) >> 1;
            let buv0 = (diag_03 + l_uv) >> 1;
            let buv1 = (diag_12 + uv) >> 1;
            let px0 = 2 * x - 1;
            let px1 = 2 * x;
            let mut p0 = yuv_to_bgra_scalar(top_y[px0], uv0 & 0xFF, uv0 >> 16);
            let mut p1 = yuv_to_bgra_scalar(top_y[px1], uv1 & 0xFF, uv1 >> 16);
            let mut bp0 = yuv_to_bgra_scalar(bot_y[px0], buv0 & 0xFF, buv0 >> 16);
            let mut bp1 = yuv_to_bgra_scalar(bot_y[px1], buv1 & 0xFF, buv1 >> 16);
            if let Some(a) = top_a {
                p0[3] = a[px0];
                p1[3] = a[px1];
            }
            if let Some(a) = bot_a {
                bp0[3] = a[px0];
                bp1[3] = a[px1];
            }
            top_px[px0] = p0;
            top_px[px1] = p1;
            bot_px[px0] = bp0;
            bot_px[px1] = bp1;

            tl_uv = t_uv;
            l_uv = uv;
            x += 1;
        }

        if (width & 1) == 0 {
            let last = width - 1;
            let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
            let mut p = yuv_to_bgra_scalar(top_y[last], uv0 & 0xFF, uv0 >> 16);
            if let Some(a) = top_a {
                p[3] = a[last];
            }
            top_px[last] = p;

            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            let mut bp = yuv_to_bgra_scalar(bot_y[last], buv0 & 0xFF, buv0 >> 16);
            if let Some(a) = bot_a {
                bp[3] = a[last];
            }
            bot_px[last] = bp;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    use crate::vp8_yuv::{load_uv, yuv_to_bgra_scalar};

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load8(slice: &[u8]) -> __m128i {
        assert!(slice.len() >= 8);
        // SAFETY: asserted `slice.len() >= 8`.
        unsafe { _mm_loadl_epi64(slice.as_ptr() as *const __m128i) }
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
        unsafe { _mm_storeu_si128(slice.as_mut_ptr() as *mut __m128i, v) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn convert_8_store(y: __m128i, u: __m128i, v: __m128i, a: __m128i, dst: &mut [u8]) {
        assert!(dst.len() >= 32);
        let zero = _mm_setzero_si128();
        // Put each u8 in the high byte of u16 (`x << 8`) so `_mm_mulhi_epu16(x<<8, c) == (x*c)>>8`.
        let y_hi = _mm_unpacklo_epi8(zero, y);
        let u_hi = _mm_unpacklo_epi8(zero, u);
        let v_hi = _mm_unpacklo_epi8(zero, v);

        let y_term = _mm_mulhi_epu16(y_hi, _mm_set1_epi16(19077));
        let v_r = _mm_mulhi_epu16(v_hi, _mm_set1_epi16(26149));
        let u_g = _mm_mulhi_epu16(u_hi, _mm_set1_epi16(6419));
        let v_g = _mm_mulhi_epu16(v_hi, _mm_set1_epi16(13320));
        let u_b = _mm_mulhi_epu16(u_hi, _mm_set1_epi16(33050u16 as i16));

        let b_off = _mm_sub_epi16(u_b, _mm_set1_epi16(17685));
        let b16 = _mm_adds_epi16(y_term, b_off);
        let g16 = _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(y_term, u_g), v_g), _mm_set1_epi16(8708));
        let r16 = _mm_add_epi16(y_term, _mm_sub_epi16(v_r, _mm_set1_epi16(14234)));

        let b8 = _mm_packus_epi16(_mm_srai_epi16::<6>(b16), zero);
        let g8 = _mm_packus_epi16(_mm_srai_epi16::<6>(g16), zero);
        let r8 = _mm_packus_epi16(_mm_srai_epi16::<6>(r16), zero);

        let bg = _mm_unpacklo_epi8(b8, g8);
        let ra = _mm_unpacklo_epi8(r8, a);
        store16(dst, _mm_unpacklo_epi16(bg, ra));
        store16(&mut dst[16..], _mm_unpackhi_epi16(bg, ra));
    }

    #[target_feature(enable = "sse2")]
    pub fn yuv_to_bgra_8(y: &[u8; 8], u: &[u8; 8], v: &[u8; 8], a: &[u8; 8], dst: &mut [u8; 32]) {
        convert_8_store(load8(y), load8(u), load8(v), load8(a), dst);
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn upsample_8_pairs(tl: __m128i, t: __m128i, l: __m128i, c: __m128i) -> (__m128i, __m128i) {
        let zero = _mm_setzero_si128();
        let tl16 = _mm_unpacklo_epi8(tl, zero);
        let t16 = _mm_unpacklo_epi8(t, zero);
        let l16 = _mm_unpacklo_epi8(l, zero);
        let c16 = _mm_unpacklo_epi8(c, zero);

        let sum_tl_c = _mm_add_epi16(tl16, c16);
        let sum_t_l = _mm_add_epi16(t16, l16);
        let sum_all = _mm_add_epi16(sum_tl_c, sum_t_l);

        let d12 = _mm_packus_epi16(
            _mm_srli_epi16::<3>(_mm_add_epi16(sum_all, _mm_slli_epi16::<1>(sum_t_l))),
            zero,
        );
        let d03 = _mm_packus_epi16(
            _mm_srli_epi16::<3>(_mm_add_epi16(sum_all, _mm_slli_epi16::<1>(sum_tl_c))),
            zero,
        );

        let top0 = _mm_avg_epu8(d12, tl);
        let top1 = _mm_avg_epu8(d03, t);
        let bot0 = _mm_avg_epu8(d03, l);
        let bot1 = _mm_avg_epu8(d12, c);

        (_mm_unpacklo_epi8(top0, top1), _mm_unpacklo_epi8(bot0, bot1))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub fn upsample_pair_bgra(
        top_y: &[u8],
        bot_y: &[u8],
        top_u: &[u8],
        top_v: &[u8],
        cur_u: &[u8],
        cur_v: &[u8],
        top_a: Option<&[u8]>,
        bot_a: Option<&[u8]>,
        top_dst: &mut [u8],
        bot_dst: &mut [u8],
        width: usize,
    ) {
        let last_pair = (width - 1) >> 1;
        let opaque = _mm_set1_epi8(-1);

        {
            let tl_uv = load_uv(top_u[0], top_v[0]);
            let l_uv = load_uv(cur_u[0], cur_v[0]);
            let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
            let mut p = yuv_to_bgra_scalar(top_y[0], uv0 & 0xFF, uv0 >> 16);
            if let Some(a) = top_a {
                p[3] = a[0];
            }
            top_dst[0..4].copy_from_slice(&p);

            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            let mut bp = yuv_to_bgra_scalar(bot_y[0], buv0 & 0xFF, buv0 >> 16);
            if let Some(a) = bot_a {
                bp[3] = a[0];
            }
            bot_dst[0..4].copy_from_slice(&bp);
        }

        let mut x = 1usize;
        if top_a.is_none() && bot_a.is_none() {
            while x + 7 <= last_pair {
                let (tu16, bu16) = upsample_8_pairs(
                    load8(&top_u[x - 1..]),
                    load8(&top_u[x..]),
                    load8(&cur_u[x - 1..]),
                    load8(&cur_u[x..]),
                );
                let (tv16, bv16) = upsample_8_pairs(
                    load8(&top_v[x - 1..]),
                    load8(&top_v[x..]),
                    load8(&cur_v[x - 1..]),
                    load8(&cur_v[x..]),
                );
                let px_off = 2 * x - 1;
                let ty16 = load16(&top_y[px_off..]);
                let by16 = load16(&bot_y[px_off..]);
                let d_off = px_off * 4;
                convert_8_store(ty16, tu16, tv16, opaque, &mut top_dst[d_off..]);
                convert_8_store(
                    _mm_srli_si128::<8>(ty16),
                    _mm_srli_si128::<8>(tu16),
                    _mm_srli_si128::<8>(tv16),
                    opaque,
                    &mut top_dst[d_off + 32..],
                );
                convert_8_store(by16, bu16, bv16, opaque, &mut bot_dst[d_off..]);
                convert_8_store(
                    _mm_srli_si128::<8>(by16),
                    _mm_srli_si128::<8>(bu16),
                    _mm_srli_si128::<8>(bv16),
                    opaque,
                    &mut bot_dst[d_off + 32..],
                );
                x += 8;
            }
        } else {
            while x + 7 <= last_pair {
                let (tu16, bu16) = upsample_8_pairs(
                    load8(&top_u[x - 1..]),
                    load8(&top_u[x..]),
                    load8(&cur_u[x - 1..]),
                    load8(&cur_u[x..]),
                );
                let (tv16, bv16) = upsample_8_pairs(
                    load8(&top_v[x - 1..]),
                    load8(&top_v[x..]),
                    load8(&cur_v[x - 1..]),
                    load8(&cur_v[x..]),
                );
                let px_off = 2 * x - 1;
                let ty16 = load16(&top_y[px_off..]);
                let by16 = load16(&bot_y[px_off..]);
                let (ta_lo, ta_hi) = match top_a {
                    Some(a) => {
                        let v = load16(&a[px_off..]);
                        (v, _mm_srli_si128::<8>(v))
                    }
                    None => (opaque, opaque),
                };
                let (ba_lo, ba_hi) = match bot_a {
                    Some(a) => {
                        let v = load16(&a[px_off..]);
                        (v, _mm_srli_si128::<8>(v))
                    }
                    None => (opaque, opaque),
                };
                let d_off = px_off * 4;
                convert_8_store(ty16, tu16, tv16, ta_lo, &mut top_dst[d_off..]);
                convert_8_store(
                    _mm_srli_si128::<8>(ty16),
                    _mm_srli_si128::<8>(tu16),
                    _mm_srli_si128::<8>(tv16),
                    ta_hi,
                    &mut top_dst[d_off + 32..],
                );
                convert_8_store(by16, bu16, bv16, ba_lo, &mut bot_dst[d_off..]);
                convert_8_store(
                    _mm_srli_si128::<8>(by16),
                    _mm_srli_si128::<8>(bu16),
                    _mm_srli_si128::<8>(bv16),
                    ba_hi,
                    &mut bot_dst[d_off + 32..],
                );
                x += 8;
            }
        }

        let top_px = top_dst.as_chunks_mut::<4>().0;
        let bot_px = bot_dst.as_chunks_mut::<4>().0;
        let mut tl_uv = load_uv(top_u[x - 1], top_v[x - 1]);
        let mut l_uv = load_uv(cur_u[x - 1], cur_v[x - 1]);
        while x <= last_pair {
            let t_uv = load_uv(top_u[x], top_v[x]);
            let uv = load_uv(cur_u[x], cur_v[x]);
            let avg = tl_uv + t_uv + l_uv + uv + 0x0008_0008;
            let diag_12 = (avg + 2 * (t_uv + l_uv)) >> 3;
            let diag_03 = (avg + 2 * (tl_uv + uv)) >> 3;

            let uv0 = (diag_12 + tl_uv) >> 1;
            let uv1 = (diag_03 + t_uv) >> 1;
            let buv0 = (diag_03 + l_uv) >> 1;
            let buv1 = (diag_12 + uv) >> 1;
            let px0 = 2 * x - 1;
            let px1 = 2 * x;
            let mut p0 = yuv_to_bgra_scalar(top_y[px0], uv0 & 0xFF, uv0 >> 16);
            let mut p1 = yuv_to_bgra_scalar(top_y[px1], uv1 & 0xFF, uv1 >> 16);
            let mut bp0 = yuv_to_bgra_scalar(bot_y[px0], buv0 & 0xFF, buv0 >> 16);
            let mut bp1 = yuv_to_bgra_scalar(bot_y[px1], buv1 & 0xFF, buv1 >> 16);
            if let Some(a) = top_a {
                p0[3] = a[px0];
                p1[3] = a[px1];
            }
            if let Some(a) = bot_a {
                bp0[3] = a[px0];
                bp1[3] = a[px1];
            }
            top_px[px0] = p0;
            top_px[px1] = p1;
            bot_px[px0] = bp0;
            bot_px[px1] = bp1;

            tl_uv = t_uv;
            l_uv = uv;
            x += 1;
        }

        if (width & 1) == 0 {
            let last = width - 1;
            let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
            let mut p = yuv_to_bgra_scalar(top_y[last], uv0 & 0xFF, uv0 >> 16);
            if let Some(a) = top_a {
                p[3] = a[last];
            }
            top_px[last] = p;

            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            let mut bp = yuv_to_bgra_scalar(bot_y[last], buv0 & 0xFF, buv0 >> 16);
            if let Some(a) = bot_a {
                bp[3] = a[last];
            }
            bot_px[last] = bp;
        }
    }
}
