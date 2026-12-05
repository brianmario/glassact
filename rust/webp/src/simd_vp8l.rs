//! SIMD kernels (aarch64 NEON + x86_64 SSE2) for VP8L inverse transforms.
//!
//! All functions accept safe slices and keep scalar fallbacks in `vp8l_transforms.rs`
//! as the bit-exact reference (tested in `tests/decoder.rs`).

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::vp8l_transforms::{
    ARGB_BLACK, add_pixels, average2, average3, average4, clamped_add_subtract_full, clamped_add_subtract_half,
    select_predictor,
};

/// Row 0 predictor (Left across `1..width`): `row[x] += row[x - 1]`.
#[inline]
pub fn predictor_row0(row: &mut [u32]) {
    if row.is_empty() {
        return;
    }
    row[0] = add_pixels(row[0], ARGB_BLACK);
    if row.len() > 1 {
        let prev = row[0];
        predictor_mode1(&mut row[1..], prev);
    }
}

/// Mode 0 (`ARGB_BLACK`): `cur[i] += 0xFF00_0000`.
#[inline]
pub fn predictor_mode0(cur: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::mode0(cur) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::mode0(cur) };
        return;
    }
    #[allow(unreachable_code)]
    predictor_mode0_scalar(cur);
}

pub fn predictor_mode0_scalar(cur: &mut [u32]) {
    for p in cur {
        *p = add_pixels(*p, ARGB_BLACK);
    }
}

/// Mode 1 (`Left`): running byte-wise prefix sum starting from `left`.
#[inline]
pub fn predictor_mode1(cur: &mut [u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode1(cur, left) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { sse2::mode1(cur, left) };
    }
    #[allow(unreachable_code)]
    predictor_mode1_scalar(cur, left)
}

pub fn predictor_mode1_scalar(cur: &mut [u32], mut left: u32) -> u32 {
    for p in cur {
        left = add_pixels(*p, left);
        *p = left;
    }
    left
}

/// Modes 2/3/4 (`Top`, `TopRight`, `TopLeft`): `cur[i] += src[i]`.
#[inline]
pub fn predictor_add_slice(cur: &mut [u32], src: &[u32]) {
    debug_assert!(src.len() >= cur.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::add_slice(cur, &src[..cur.len()]) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::add_slice(cur, &src[..cur.len()]) };
        return;
    }
    #[allow(unreachable_code)]
    predictor_add_slice_scalar(cur, &src[..cur.len()]);
}

pub fn predictor_add_slice_scalar(cur: &mut [u32], src: &[u32]) {
    for (dst, &s) in cur.iter_mut().zip(src.iter()) {
        *dst = add_pixels(*dst, s);
    }
}

/// Modes 8/9 (`average2(a, b)`): `cur[i] += average2(a[i], b[i])`.
#[inline]
pub fn predictor_add_avg2(cur: &mut [u32], a: &[u32], b: &[u32]) {
    let n = cur.len();
    debug_assert!(a.len() >= n && b.len() >= n);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::add_avg2(cur, &a[..n], &b[..n]) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::add_avg2(cur, &a[..n], &b[..n]) };
        return;
    }
    #[allow(unreachable_code)]
    predictor_add_avg2_scalar(cur, &a[..n], &b[..n]);
}

pub fn predictor_add_avg2_scalar(cur: &mut [u32], a: &[u32], b: &[u32]) {
    for i in 0..cur.len() {
        cur[i] = add_pixels(cur[i], average2(a[i], b[i]));
    }
}

/// Mode 5 (`average3(left, top, tr)`): serial across `x`, hoisted mode loop.
#[inline]
pub fn predictor_mode5(cur: &mut [u32], top: &[u32], tr: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode5(cur, &top[..cur.len()], &tr[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode5_scalar(cur, top, tr, left)
}

#[inline]
pub fn predictor_mode5_scalar(cur: &mut [u32], top: &[u32], tr: &[u32], mut left: u32) -> u32 {
    let n = cur.len();
    let top = &top[..n];
    let tr = &tr[..n];
    for i in 0..n {
        left = add_pixels(cur[i], average3(left, top[i], tr[i]));
        cur[i] = left;
    }
    left
}

/// Mode 6 (`average2(left, tl)`): serial across `x`.
#[inline]
pub fn predictor_mode6(cur: &mut [u32], tl: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode6(cur, &tl[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode6_scalar(cur, tl, left)
}

#[inline]
pub fn predictor_mode6_scalar(cur: &mut [u32], tl: &[u32], mut left: u32) -> u32 {
    for (dst, &tl_px) in cur.iter_mut().zip(tl.iter()) {
        left = add_pixels(*dst, average2(left, tl_px));
        *dst = left;
    }
    left
}

/// Mode 7 (`average2(left, top)`): serial across `x`.
#[inline]
pub fn predictor_mode7(cur: &mut [u32], top: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode7(cur, &top[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode7_scalar(cur, top, left)
}

#[inline]
pub fn predictor_mode7_scalar(cur: &mut [u32], top: &[u32], mut left: u32) -> u32 {
    for (dst, &t_px) in cur.iter_mut().zip(top.iter()) {
        left = add_pixels(*dst, average2(left, t_px));
        *dst = left;
    }
    left
}

/// Mode 10 (`average4(left, tl, top, tr)`): serial across `x`.
#[inline]
pub fn predictor_mode10(cur: &mut [u32], tl: &[u32], top: &[u32], tr: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode10(cur, &tl[..cur.len()], &top[..cur.len()], &tr[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode10_scalar(cur, tl, top, tr, left)
}

#[inline]
pub fn predictor_mode10_scalar(cur: &mut [u32], tl: &[u32], top: &[u32], tr: &[u32], mut left: u32) -> u32 {
    let n = cur.len();
    let tl = &tl[..n];
    let top = &top[..n];
    let tr = &tr[..n];
    for i in 0..n {
        left = add_pixels(cur[i], average4(left, tl[i], top[i], tr[i]));
        cur[i] = left;
    }
    left
}

/// Mode 11 (`select_predictor(top, left, tl)`): serial across `x`.
#[inline]
pub fn predictor_mode11(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode11(cur, &tl[..cur.len()], &top[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode11_scalar(cur, &tl[..cur.len()], &top[..cur.len()], left)
}

pub fn predictor_mode11_scalar(cur: &mut [u32], tl: &[u32], top: &[u32], mut left: u32) -> u32 {
    for i in 0..cur.len() {
        left = add_pixels(cur[i], select_predictor(top[i], left, tl[i]));
        cur[i] = left;
    }
    left
}

/// Mode 12 (`clamped_add_subtract_full(left, top, tl)`): serial across `x`.
#[inline]
pub fn predictor_mode12(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode12(cur, &tl[..cur.len()], &top[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode12_scalar(cur, &tl[..cur.len()], &top[..cur.len()], left)
}

pub fn predictor_mode12_scalar(cur: &mut [u32], tl: &[u32], top: &[u32], mut left: u32) -> u32 {
    for i in 0..cur.len() {
        left = add_pixels(cur[i], clamped_add_subtract_full(left, top[i], tl[i]));
        cur[i] = left;
    }
    left
}

/// Mode 13 (`clamped_add_subtract_half(left, top, tl)`): serial across `x`.
#[inline]
pub fn predictor_mode13(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::mode13(cur, &tl[..cur.len()], &top[..cur.len()], left) };
    }
    #[allow(unreachable_code)]
    predictor_mode13_scalar(cur, &tl[..cur.len()], &top[..cur.len()], left)
}

pub fn predictor_mode13_scalar(cur: &mut [u32], tl: &[u32], top: &[u32], mut left: u32) -> u32 {
    for i in 0..cur.len() {
        left = add_pixels(cur[i], clamped_add_subtract_half(left, top[i], tl[i]));
        cur[i] = left;
    }
    left
}

/// Applies inverse subtract-green transform in place across `pixels`.
#[inline]
pub fn subtract_green(pixels: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::subtract_green(pixels) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::subtract_green(pixels) };
        return;
    }
    #[allow(unreachable_code)]
    subtract_green_scalar(pixels);
}

#[inline]
pub fn subtract_green_scalar(pixels: &mut [u32]) {
    for px in pixels.iter_mut() {
        let argb = *px;
        let green = (argb >> 8) & 0xFF;
        let rb = (argb & 0x00FF_00FF).wrapping_add((green << 16) | green) & 0x00FF_00FF;
        *px = (argb & 0xFF00_FF00) | rb;
    }
}

/// Applies inverse cross-color transform to one contiguous pixel span.
#[inline]
pub fn cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::cross_color_span(pixels, g2r, g2b, r2b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::cross_color_span(pixels, g2r, g2b, r2b) };
        return;
    }
    #[allow(unreachable_code)]
    cross_color_span_scalar(pixels, g2r, g2b, r2b);
}

#[inline]
pub fn cross_color_span_scalar(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
    for px in pixels {
        let argb = *px;
        let green = ((argb >> 8) & 0xFF) as u8 as i8;
        let mut red = ((argb >> 16) & 0xFF) as i32;
        let mut blue = (argb & 0xFF) as i32;

        red = (red + (((g2r as i32) * (green as i32)) >> 5)) & 0xFF;
        blue += ((g2b as i32) * (green as i32)) >> 5;
        blue += ((r2b as i32) * ((red as u8 as i8) as i32)) >> 5;
        blue &= 0xFF;

        *px = (argb & 0xFF00_FF00) | ((red as u32) << 16) | (blue as u32);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::{
        ARGB_BLACK, add_pixels, average2, cross_color_span_scalar, predictor_mode11_scalar, predictor_mode12_scalar,
        predictor_mode13_scalar, subtract_green_scalar,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u8x16(src: &[u32; 4]) -> uint8x16_t {
        // SAFETY: `src` is a valid 4-element `u32` array (16 readable bytes).
        unsafe { vreinterpretq_u8_u32(vld1q_u32(src.as_ptr())) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_u8x16(dst: &mut [u32; 4], v: uint8x16_t) {
        // SAFETY: `dst` is a valid mutable 4-element `u32` array (16 writable bytes).
        unsafe { vst1q_u32(dst.as_mut_ptr(), vreinterpretq_u32_u8(v)) }
    }

    #[target_feature(enable = "neon")]
    pub fn mode0(cur: &mut [u32]) {
        let black = vreinterpretq_u8_u32(vdupq_n_u32(ARGB_BLACK));
        let (chunks, tail) = cur.as_chunks_mut::<4>();
        for c in chunks.iter_mut() {
            let v = load_u8x16(c);
            store_u8x16(c, vaddq_u8(v, black));
        }
        for p in tail {
            *p = add_pixels(*p, ARGB_BLACK);
        }
    }

    #[target_feature(enable = "neon")]
    pub fn mode1(cur: &mut [u32], mut left: u32) -> u32 {
        let zero = vdupq_n_u8(0);
        let mut prev = vreinterpretq_u8_u32(vdupq_n_u32(left));
        let (chunks, tail) = cur.as_chunks_mut::<4>();
        for c in chunks.iter_mut() {
            let mut x = load_u8x16(c);
            x = vaddq_u8(x, vextq_u8::<12>(zero, x));
            x = vaddq_u8(x, vextq_u8::<8>(zero, x));
            x = vaddq_u8(x, prev);
            store_u8x16(c, x);
            let x32 = vreinterpretq_u32_u8(x);
            prev = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(x32));
        }
        if !chunks.is_empty() {
            left = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(prev));
        }
        for p in tail {
            left = add_pixels(*p, left);
            *p = left;
        }
        left
    }

    #[target_feature(enable = "neon")]
    pub fn add_slice(cur: &mut [u32], src: &[u32]) {
        let (dst_chunks, dst_tail) = cur.as_chunks_mut::<4>();
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let vd = load_u8x16(d);
            let vs = load_u8x16(s);
            store_u8x16(d, vaddq_u8(vd, vs));
        }
        for (d, &s) in dst_tail.iter_mut().zip(src_tail.iter()) {
            *d = add_pixels(*d, s);
        }
    }

    #[target_feature(enable = "neon")]
    pub fn add_avg2(cur: &mut [u32], a: &[u32], b: &[u32]) {
        let (dst_chunks, dst_tail) = cur.as_chunks_mut::<4>();
        let (a_chunks, a_tail) = a.as_chunks::<4>();
        let (b_chunks, b_tail) = b.as_chunks::<4>();
        for ((d, sa), sb) in dst_chunks.iter_mut().zip(a_chunks.iter()).zip(b_chunks.iter()) {
            let vd = load_u8x16(d);
            let va = load_u8x16(sa);
            let vb = load_u8x16(sb);
            // `vhaddq_u8` computes exact floor average `(a + b) >> 1`.
            store_u8x16(d, vaddq_u8(vd, vhaddq_u8(va, vb)));
        }
        for i in 0..dst_tail.len() {
            dst_tail[i] = add_pixels(dst_tail[i], average2(a_tail[i], b_tail[i]));
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn px_lo(px: u32) -> uint8x8_t {
        // Low 4 bytes hold `px`, high 4 bytes are guaranteed zero (enables direct `vaddlv_u8`).
        vreinterpret_u8_u32(vset_lane_u32::<0>(px, vdup_n_u32(0)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_px(dst: &mut u32, v: uint8x8_t) {
        // SAFETY: `dst` is a valid mutable `u32` (4 writable bytes).
        unsafe { vst1_lane_u32::<0>(dst as *mut u32, vreinterpret_u32_u8(v)) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pack2(a: uint8x8_t, b: uint8x8_t) -> uint8x8_t {
        vreinterpret_u8_u32(vzip1_u32(vreinterpret_u32_u8(a), vreinterpret_u32_u8(b)))
    }

    #[target_feature(enable = "neon")]
    pub fn mode5(cur: &mut [u32], top: &[u32], tr: &[u32], left: u32) -> u32 {
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (top_chunks, top_tail) = top.as_chunks::<4>();
        let (tr_chunks, tr_tail) = tr.as_chunks::<4>();
        for ((cc, tc), trc) in cur_chunks.iter_mut().zip(top_chunks.iter()).zip(tr_chunks.iter()) {
            let t16 = load_u8x16(tc);
            let tr16 = load_u8x16(trc);
            let c16 = load_u8x16(cc);
            let t01 = vget_low_u8(t16);
            let t23 = vget_high_u8(t16);
            let tr01 = vget_low_u8(tr16);
            let tr23 = vget_high_u8(tr16);
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);

            let o0 = vadd_u8(c01, vhadd_u8(vhadd_u8(l_vec, tr01), t01));
            let o1 = vadd_u8(
                vext_u8::<4>(c01, c01),
                vhadd_u8(vhadd_u8(o0, vext_u8::<4>(tr01, tr01)), vext_u8::<4>(t01, t01)),
            );
            let o2 = vadd_u8(c23, vhadd_u8(vhadd_u8(o1, tr23), t23));
            let o3 = vadd_u8(
                vext_u8::<4>(c23, c23),
                vhadd_u8(vhadd_u8(o2, vext_u8::<4>(tr23, tr23)), vext_u8::<4>(t23, t23)),
            );
            l_vec = o3;
            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            let pred = vhadd_u8(vhadd_u8(l_vec, px_lo(tr_tail[i])), px_lo(top_tail[i]));
            l_vec = vadd_u8(px_lo(cur_tail[i]), pred);
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[target_feature(enable = "neon")]
    pub fn mode6(cur: &mut [u32], tl: &[u32], left: u32) -> u32 {
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (tl_chunks, tl_tail) = tl.as_chunks::<4>();
        for (cc, tlc) in cur_chunks.iter_mut().zip(tl_chunks.iter()) {
            let tl16 = load_u8x16(tlc);
            let c16 = load_u8x16(cc);
            let tl01 = vget_low_u8(tl16);
            let tl23 = vget_high_u8(tl16);
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);

            let o0 = vadd_u8(c01, vhadd_u8(l_vec, tl01));
            let o1 = vadd_u8(vext_u8::<4>(c01, c01), vhadd_u8(o0, vext_u8::<4>(tl01, tl01)));
            let o2 = vadd_u8(c23, vhadd_u8(o1, tl23));
            let o3 = vadd_u8(vext_u8::<4>(c23, c23), vhadd_u8(o2, vext_u8::<4>(tl23, tl23)));
            l_vec = o3;
            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            let pred = vhadd_u8(l_vec, px_lo(tl_tail[i]));
            l_vec = vadd_u8(px_lo(cur_tail[i]), pred);
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[target_feature(enable = "neon")]
    pub fn mode7(cur: &mut [u32], top: &[u32], left: u32) -> u32 {
        mode6(cur, top, left)
    }

    #[target_feature(enable = "neon")]
    pub fn mode10(cur: &mut [u32], tl: &[u32], top: &[u32], tr: &[u32], left: u32) -> u32 {
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (tl_chunks, tl_tail) = tl.as_chunks::<4>();
        let (top_chunks, top_tail) = top.as_chunks::<4>();
        let (tr_chunks, tr_tail) = tr.as_chunks::<4>();
        for (((cc, tlc), tc), trc) in cur_chunks
            .iter_mut()
            .zip(tl_chunks.iter())
            .zip(top_chunks.iter())
            .zip(tr_chunks.iter())
        {
            let tl16 = load_u8x16(tlc);
            let t_tr16 = vhaddq_u8(load_u8x16(tc), load_u8x16(trc));
            let c16 = load_u8x16(cc);
            let tl01 = vget_low_u8(tl16);
            let tl23 = vget_high_u8(tl16);
            let tt01 = vget_low_u8(t_tr16);
            let tt23 = vget_high_u8(t_tr16);
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);

            let o0 = vadd_u8(c01, vhadd_u8(vhadd_u8(l_vec, tl01), tt01));
            let o1 = vadd_u8(
                vext_u8::<4>(c01, c01),
                vhadd_u8(vhadd_u8(o0, vext_u8::<4>(tl01, tl01)), vext_u8::<4>(tt01, tt01)),
            );
            let o2 = vadd_u8(c23, vhadd_u8(vhadd_u8(o1, tl23), tt23));
            let o3 = vadd_u8(
                vext_u8::<4>(c23, c23),
                vhadd_u8(vhadd_u8(o2, vext_u8::<4>(tl23, tl23)), vext_u8::<4>(tt23, tt23)),
            );
            l_vec = o3;
            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            let t_tr = vhadd_u8(px_lo(top_tail[i]), px_lo(tr_tail[i]));
            let l_tl = vhadd_u8(l_vec, px_lo(tl_tail[i]));
            l_vec = vadd_u8(px_lo(cur_tail[i]), vhadd_u8(l_tl, t_tr));
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mode11_step(l: uint8x8_t, tl: uint8x8_t, c: uint8x8_t, sum_t: uint8x8_t, pb: uint32x2_t) -> uint8x8_t {
        // Compute `l + residual` in parallel with `|l - tl|` Manhattan sum; `vbsl_u8`
        // chooses the already-added pixel directly with zero post-select add or rotate.
        let sum_l = vadd_u8(l, c);
        let pa = vpaddl_u16(vpaddl_u8(vabd_u8(l, tl)));
        let mask = vreinterpret_u8_u32(vcle_u32(pa, pb));
        vbsl_u8(mask, sum_t, sum_l)
    }

    #[target_feature(enable = "neon")]
    pub fn mode11(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
        if cur.len() < 4 {
            return predictor_mode11_scalar(cur, tl, top, left);
        }
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (top_chunks, top_tail) = top.as_chunks::<4>();
        let (tl_chunks, tl_tail) = tl.as_chunks::<4>();
        for ((cc, tc), tlc) in cur_chunks.iter_mut().zip(top_chunks.iter()).zip(tl_chunks.iter()) {
            let t16 = load_u8x16(tc);
            let tl16 = load_u8x16(tlc);
            let c16 = load_u8x16(cc);
            // Precompute all 4 pixels' `|T - TL|` Manhattan norms and `T + residual` off the critical path.
            let pb4 = vpaddlq_u16(vpaddlq_u8(vabdq_u8(t16, tl16)));
            let st16 = vaddq_u8(t16, c16);

            let tl01 = vget_low_u8(tl16);
            let tl23 = vget_high_u8(tl16);
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);
            let st01 = vget_low_u8(st16);
            let st23 = vget_high_u8(st16);
            let pb01 = vget_low_u32(pb4);
            let pb23 = vget_high_u32(pb4);

            let o0 = mode11_step(l_vec, tl01, c01, st01, pb01);
            let o1 = mode11_step(
                o0,
                vext_u8::<4>(tl01, tl01),
                vext_u8::<4>(c01, c01),
                vext_u8::<4>(st01, st01),
                vext_u32::<1>(pb01, pb01),
            );
            let o2 = mode11_step(o1, tl23, c23, st23, pb23);
            let o3 = mode11_step(
                o2,
                vext_u8::<4>(tl23, tl23),
                vext_u8::<4>(c23, c23),
                vext_u8::<4>(st23, st23),
                vext_u32::<1>(pb23, pb23),
            );
            l_vec = o3;
            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            let t_vec = px_lo(top_tail[i]);
            let tl_vec = px_lo(tl_tail[i]);
            let c_vec = px_lo(cur_tail[i]);
            let pb = vpaddl_u16(vpaddl_u8(vabd_u8(t_vec, tl_vec)));
            l_vec = mode11_step(l_vec, tl_vec, c_vec, vadd_u8(t_vec, c_vec), pb);
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[target_feature(enable = "neon")]
    pub fn mode12(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
        if cur.len() < 4 {
            return predictor_mode12_scalar(cur, tl, top, left);
        }
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (top_chunks, top_tail) = top.as_chunks::<4>();
        let (tl_chunks, tl_tail) = tl.as_chunks::<4>();
        for ((cc, tc), tlc) in cur_chunks.iter_mut().zip(top_chunks.iter()).zip(tl_chunks.iter()) {
            let t16 = load_u8x16(tc);
            let tl16 = load_u8x16(tlc);
            let c16 = load_u8x16(cc);
            // Precompute `top - tl` in 16-bit for all 4 pixels in parallel (`-255..=+255`).
            let d01 = vsubl_u8(vget_low_u8(t16), vget_low_u8(tl16));
            let d23 = vsubl_u8(vget_high_u8(t16), vget_high_u8(tl16));
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);

            let p0 = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(d01, l_vec)));
            let o0 = vadd_u8(c01, p0);

            let d1 = vextq_u16::<4>(d01, d01);
            let c1 = vext_u8::<4>(c01, c01);
            let p1 = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(d1, o0)));
            let o1 = vadd_u8(c1, p1);

            let p2 = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(d23, o1)));
            let o2 = vadd_u8(c23, p2);

            let d3 = vextq_u16::<4>(d23, d23);
            let c3 = vext_u8::<4>(c23, c23);
            let p3 = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(d3, o2)));
            let o3 = vadd_u8(c3, p3);
            l_vec = o3;

            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            let d = vsubl_u8(px_lo(top_tail[i]), px_lo(tl_tail[i]));
            let pred = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(d, l_vec)));
            l_vec = vadd_u8(px_lo(cur_tail[i]), pred);
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mode13_step(l: uint8x8_t, t: uint8x8_t, tl: uint8x8_t, c: uint8x8_t) -> uint8x8_t {
        let ave = vhadd_u8(l, t);
        let diff = vreinterpretq_s16_u16(vsubl_u8(ave, tl));
        let neg_bit = vreinterpretq_s16_u16(vshrq_n_u16::<15>(vreinterpretq_u16_s16(diff)));
        let half = vhaddq_s16(diff, neg_bit);
        let pred = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(half), ave)));
        vadd_u8(c, pred)
    }

    #[target_feature(enable = "neon")]
    pub fn mode13(cur: &mut [u32], tl: &[u32], top: &[u32], left: u32) -> u32 {
        if cur.len() < 4 {
            return predictor_mode13_scalar(cur, tl, top, left);
        }
        let mut l_vec = px_lo(left);
        let (cur_chunks, cur_tail) = cur.as_chunks_mut::<4>();
        let (top_chunks, top_tail) = top.as_chunks::<4>();
        let (tl_chunks, tl_tail) = tl.as_chunks::<4>();
        for ((cc, tc), tlc) in cur_chunks.iter_mut().zip(top_chunks.iter()).zip(tl_chunks.iter()) {
            let t16 = load_u8x16(tc);
            let tl16 = load_u8x16(tlc);
            let c16 = load_u8x16(cc);
            let t01 = vget_low_u8(t16);
            let t23 = vget_high_u8(t16);
            let tl01 = vget_low_u8(tl16);
            let tl23 = vget_high_u8(tl16);
            let c01 = vget_low_u8(c16);
            let c23 = vget_high_u8(c16);

            let o0 = mode13_step(l_vec, t01, tl01, c01);
            let o1 = mode13_step(
                o0,
                vext_u8::<4>(t01, t01),
                vext_u8::<4>(tl01, tl01),
                vext_u8::<4>(c01, c01),
            );
            let o2 = mode13_step(o1, t23, tl23, c23);
            let o3 = mode13_step(
                o2,
                vext_u8::<4>(t23, t23),
                vext_u8::<4>(tl23, tl23),
                vext_u8::<4>(c23, c23),
            );
            l_vec = o3;
            store_u8x16(cc, vcombine_u8(pack2(o0, o1), pack2(o2, o3)));
        }
        for i in 0..cur_tail.len() {
            l_vec = mode13_step(l_vec, px_lo(top_tail[i]), px_lo(tl_tail[i]), px_lo(cur_tail[i]));
            store_px(&mut cur_tail[i], l_vec);
        }
        vget_lane_u32::<0>(vreinterpret_u32_u8(l_vec))
    }

    #[target_feature(enable = "neon")]
    pub fn subtract_green(pixels: &mut [u32]) {
        // Each pixel is little-endian `[B, G, R, A]`; `vqtbl1q_u8` duplicates `G` into
        // `B` and `R` lanes while writing `0` (index 255) into `G` and `A` lanes.
        const GREEN_SHUFFLE: [u8; 16] = [1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255];
        // SAFETY: `GREEN_SHUFFLE` is a 16-byte static array.
        let shuffle = unsafe { vld1q_u8(GREEN_SHUFFLE.as_ptr()) };
        let (chunks8, rest) = pixels.as_chunks_mut::<8>();
        for c in chunks8 {
            let ptr = c.as_mut_ptr() as *mut u8;
            // SAFETY: `c` is 8 `u32` pixels = 32 contiguous readable/writable bytes.
            unsafe {
                let v0 = vld1q_u8(ptr);
                let v1 = vld1q_u8(ptr.add(16));
                let g0 = vqtbl1q_u8(v0, shuffle);
                let g1 = vqtbl1q_u8(v1, shuffle);
                vst1q_u8(ptr, vaddq_u8(v0, g0));
                vst1q_u8(ptr.add(16), vaddq_u8(v1, g1));
            }
        }
        let (chunks4, tail) = rest.as_chunks_mut::<4>();
        for c in chunks4 {
            let v = load_u8x16(c);
            store_u8x16(c, vaddq_u8(v, vqtbl1q_u8(v, shuffle)));
        }
        if !tail.is_empty() {
            subtract_green_scalar(tail);
        }
    }

    #[target_feature(enable = "neon")]
    pub fn cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
        let vg2r = vdup_n_s8(g2r);
        let vg2b = vdup_n_s8(g2b);
        let vr2b = vdup_n_s8(r2b);
        let (chunks, tail) = pixels.as_chunks_mut::<8>();
        for chunk in chunks {
            let ptr = chunk.as_mut_ptr() as *mut u8;
            // SAFETY: `chunk` is 8 `u32` pixels = 32 valid contiguous readable/writable bytes.
            let mut bgra = unsafe { vld4_u8(ptr) };
            let g = vreinterpret_s8_u8(bgra.1);
            let dr = vshrn_n_s16::<5>(vmull_s8(g, vg2r));
            let new_r = vadd_u8(bgra.2, vreinterpret_u8_s8(dr));
            let db1 = vshrn_n_s16::<5>(vmull_s8(g, vg2b));
            let db2 = vshrn_n_s16::<5>(vmull_s8(vreinterpret_s8_u8(new_r), vr2b));
            bgra.0 = vadd_u8(vadd_u8(bgra.0, vreinterpret_u8_s8(db1)), vreinterpret_u8_s8(db2));
            bgra.2 = new_r;
            // SAFETY: same 32 writable bytes of `chunk`.
            unsafe { vst4_u8(ptr, bgra) };
        }
        if !tail.is_empty() {
            cross_color_span_scalar(tail, g2r, g2b, r2b);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;

    use super::{ARGB_BLACK, add_pixels, average2, cross_color_span_scalar, subtract_green_scalar};

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load_m128(src: &[u32; 4]) -> __m128i {
        // SAFETY: `src` is a valid 16-byte `[u32; 4]`.
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn store_m128(dst: &mut [u32; 4], v: __m128i) {
        // SAFETY: `dst` is a valid mutable 16-byte `[u32; 4]`.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, v) }
    }

    #[target_feature(enable = "sse2")]
    pub fn mode0(cur: &mut [u32]) {
        let black = _mm_set1_epi32(ARGB_BLACK as i32);
        let (chunks, tail) = cur.as_chunks_mut::<4>();
        for c in chunks.iter_mut() {
            let v = load_m128(c);
            store_m128(c, _mm_add_epi8(v, black));
        }
        for p in tail {
            *p = add_pixels(*p, ARGB_BLACK);
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn mode1(cur: &mut [u32], mut left: u32) -> u32 {
        let mut prev = _mm_set1_epi32(left as i32);
        let (chunks, tail) = cur.as_chunks_mut::<4>();
        for c in chunks.iter_mut() {
            let mut x = load_m128(c);
            x = _mm_add_epi8(x, _mm_slli_si128::<4>(x));
            x = _mm_add_epi8(x, _mm_slli_si128::<8>(x));
            x = _mm_add_epi8(x, prev);
            store_m128(c, x);
            prev = _mm_shuffle_epi32::<0xFF>(x);
        }
        if !chunks.is_empty() {
            left = _mm_cvtsi128_si32(prev) as u32;
        }
        for p in tail {
            left = add_pixels(*p, left);
            *p = left;
        }
        left
    }

    #[target_feature(enable = "sse2")]
    pub fn add_slice(cur: &mut [u32], src: &[u32]) {
        let (dst_chunks, dst_tail) = cur.as_chunks_mut::<4>();
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let vd = load_m128(d);
            let vs = load_m128(s);
            store_m128(d, _mm_add_epi8(vd, vs));
        }
        for (d, &s) in dst_tail.iter_mut().zip(src_tail.iter()) {
            *d = add_pixels(*d, s);
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn add_avg2(cur: &mut [u32], a: &[u32], b: &[u32]) {
        let ones = _mm_set1_epi8(1);
        let (dst_chunks, dst_tail) = cur.as_chunks_mut::<4>();
        let (a_chunks, a_tail) = a.as_chunks::<4>();
        let (b_chunks, b_tail) = b.as_chunks::<4>();
        for ((d, sa), sb) in dst_chunks.iter_mut().zip(a_chunks.iter()).zip(b_chunks.iter()) {
            let vd = load_m128(d);
            let va = load_m128(sa);
            let vb = load_m128(sb);
            // `_mm_avg_epu8` rounds up `(a + b + 1) >> 1`; subtract `(a ^ b) & 1` for exact floor average.
            let avg = _mm_sub_epi8(_mm_avg_epu8(va, vb), _mm_and_si128(_mm_xor_si128(va, vb), ones));
            store_m128(d, _mm_add_epi8(vd, avg));
        }
        for i in 0..dst_tail.len() {
            dst_tail[i] = add_pixels(dst_tail[i], average2(a_tail[i], b_tail[i]));
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn subtract_green(pixels: &mut [u32]) {
        let g_mask = _mm_set1_epi32(0x0000_FF00);
        let (chunks, tail) = pixels.as_chunks_mut::<4>();
        for chunk in chunks {
            let v = load_m128(chunk);
            let g = _mm_and_si128(v, g_mask);
            let g_rb = _mm_or_si128(_mm_srli_epi32::<8>(g), _mm_slli_epi32::<8>(g));
            store_m128(chunk, _mm_add_epi8(v, g_rb));
        }
        if !tail.is_empty() {
            subtract_green_scalar(tail);
        }
    }

    #[target_feature(enable = "sse2")]
    pub fn cross_color_span(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
        // Each u32 is [B, G, R, A] in little-endian bytes.
        // As i16 lanes: even lanes = (G << 8) | B, odd lanes = (A << 8) | R.
        let vg2r = _mm_set1_epi16(g2r as i16);
        let vg2b = _mm_set1_epi16(g2b as i16);
        let vr2b = _mm_set1_epi16(r2b as i16);
        let mask_b = _mm_set1_epi32(0x0000_00FF);
        let (chunks, tail) = pixels.as_chunks_mut::<4>();
        for chunk in chunks {
            let v = load_m128(chunk);
            // Green sign-extended in even i16 lanes (`[B, G] >> 8` arithmetic).
            let g_in_lo = _mm_srai_epi16::<8>(v);
            let dr_lo = _mm_srai_epi16::<5>(_mm_mullo_epi16(g_in_lo, vg2r));
            let dr_in_r = _mm_slli_epi32::<16>(_mm_and_si128(dr_lo, mask_b));
            let red_new_v = _mm_add_epi8(v, dr_in_r);
            // Sign-extend updated red byte (byte 2 of each u32) into even i16 lanes.
            let r_s16 = _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(_mm_srli_epi32::<16>(red_new_v)));
            let db1 = _mm_srai_epi16::<5>(_mm_mullo_epi16(g_in_lo, vg2b));
            let db2 = _mm_srai_epi16::<5>(_mm_mullo_epi16(r_s16, vr2b));
            let db = _mm_and_si128(_mm_add_epi16(db1, db2), mask_b);
            store_m128(chunk, _mm_add_epi8(red_new_v, db));
        }
        if !tail.is_empty() {
            cross_color_span_scalar(tail, g2r, g2b, r2b);
        }
    }
}
