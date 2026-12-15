//! Bit-exact BT.601 YUV420 -> BGRA fancy upsampler matching `libwebp` (`dsp/upsampling.c` + `dsp/yuv.h`).
//!
//! Dispatches interior row pairs to 16-pixel-wide NEON/SSE2 kernels in `simd_vp8_yuv.rs`
//! and keeps the scalar reference for boundary rows and verification tests.

#![forbid(unsafe_code)]

use crate::simd_vp8_yuv;

const YUV_FIX2: i32 = 6;
const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;

#[inline(always)]
fn mult_hi(v: i32, coeff: i32) -> i32 {
    (v * coeff) >> 8
}

#[inline(always)]
fn vp8_clip8(v: i32) -> u8 {
    if (v & !YUV_MASK2) == 0 {
        (v >> YUV_FIX2) as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

#[inline(always)]
pub fn yuv_to_bgra_scalar(y: u8, u: u32, v: u32) -> [u8; 4] {
    let yi = y as i32;
    let ui = u as i32;
    let vi = v as i32;
    let y_term = mult_hi(yi, 19077);
    [
        vp8_clip8(y_term + mult_hi(ui, 33050) - 17685),                    // B
        vp8_clip8(y_term - mult_hi(ui, 6419) - mult_hi(vi, 13320) + 8708), // G
        vp8_clip8(y_term + mult_hi(vi, 26149) - 14234),                    // R
        0xFF,                                                              // A
    ]
}

#[inline(always)]
pub(crate) fn load_uv(u: u8, v: u8) -> u32 {
    (u as u32) | ((v as u32) << 16)
}

/// Upsamples a single boundary luma row (row 0 or even-height final row) where
/// `top_u/v == cur_u/v`.
fn upsample_single_row_bgra(
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
    a_row: Option<&[u8]>,
    dst: &mut [u8],
    width: usize,
) {
    let px_dst = dst.as_chunks_mut::<4>().0;
    let last_pair = (width - 1) >> 1;
    let mut tl_uv = load_uv(u_row[0], v_row[0]);

    let mut p0 = yuv_to_bgra_scalar(y_row[0], tl_uv & 0xFF, tl_uv >> 16);
    if let Some(a) = a_row {
        p0[3] = a[0];
    }
    px_dst[0] = p0;

    for x in 1..=last_pair {
        let t_uv = load_uv(u_row[x], v_row[x]);
        let avg = 2 * (tl_uv + t_uv) + 0x0008_0008;
        let diag = (avg + 2 * (t_uv + tl_uv)) >> 3;
        let uv0 = (diag + tl_uv) >> 1;
        let uv1 = (diag + t_uv) >> 1;
        let px0 = 2 * x - 1;
        let px1 = 2 * x;
        let mut q0 = yuv_to_bgra_scalar(y_row[px0], uv0 & 0xFF, uv0 >> 16);
        let mut q1 = yuv_to_bgra_scalar(y_row[px1], uv1 & 0xFF, uv1 >> 16);
        if let Some(a) = a_row {
            q0[3] = a[px0];
            q1[3] = a[px1];
        }
        px_dst[px0] = q0;
        px_dst[px1] = q1;
        tl_uv = t_uv;
    }

    if (width & 1) == 0 {
        let last = width - 1;
        let mut pl = yuv_to_bgra_scalar(y_row[last], tl_uv & 0xFF, tl_uv >> 16);
        if let Some(a) = a_row {
            pl[3] = a[last];
        }
        px_dst[last] = pl;
    }
}

/// Pure scalar reference for `yuv420_to_bgra_fancy` (kept for bit-exact SIMD tests).
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_bgra_fancy_scalar(
    width: usize,
    height: usize,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    uv_stride: usize,
    alpha: Option<&[u8]>,
    dst: &mut [u8],
) {
    if width == 0 || height == 0 {
        return;
    }
    let row_bytes = width * 4;
    upsample_single_row_bgra(
        &y_plane[0..width],
        &u_plane[0..uv_stride],
        &v_plane[0..uv_stride],
        alpha.map(|a| &a[0..width]),
        &mut dst[0..row_bytes],
        width,
    );

    let mut y = 1usize;
    let mut uv_y = 0usize;
    while y + 1 < height {
        let top_u = &u_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let top_v = &v_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let cur_u = &u_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let cur_v = &v_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let top_y = &y_plane[y * y_stride..y * y_stride + width];
        let bot_y = &y_plane[(y + 1) * y_stride..(y + 1) * y_stride + width];
        let top_a = alpha.map(|a| &a[y * width..(y + 1) * width]);
        let bot_a = alpha.map(|a| &a[(y + 1) * width..(y + 2) * width]);
        let (first, rest) = dst[y * row_bytes..(y + 2) * row_bytes].split_at_mut(row_bytes);
        let top_px = first.as_chunks_mut::<4>().0;
        let bot_px = rest.as_chunks_mut::<4>().0;
        let last_pair = (width - 1) >> 1;
        let mut tl_uv = load_uv(top_u[0], top_v[0]);
        let mut l_uv = load_uv(cur_u[0], cur_v[0]);
        {
            let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
            let mut p = yuv_to_bgra_scalar(top_y[0], uv0 & 0xFF, uv0 >> 16);
            if let Some(a) = top_a {
                p[3] = a[0];
            }
            top_px[0] = p;
            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            let mut bp = yuv_to_bgra_scalar(bot_y[0], buv0 & 0xFF, buv0 >> 16);
            if let Some(a) = bot_a {
                bp[3] = a[0];
            }
            bot_px[0] = bp;
        }
        for x in 1..=last_pair {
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
        y += 2;
        uv_y += 1;
    }

    if y < height {
        let last_uv = (height - 1) >> 1;
        let u_row = &u_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let v_row = &v_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let last_y = &y_plane[y * y_stride..y * y_stride + width];
        upsample_single_row_bgra(
            last_y,
            u_row,
            v_row,
            alpha.map(|a| &a[y * width..(y + 1) * width]),
            &mut dst[y * row_bytes..(y + 1) * row_bytes],
            width,
        );
    }
}

/// Converts planar YUV 4:2:0 (`y_plane`, `u_plane`, `v_plane`) of `width x height`
/// with optional `alpha` plane into tight BGRA (`dst[0..width*height*4]`) using
/// `libwebp`'s exact fancy upsampler (NEON / SSE2 accelerated).
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_bgra_fancy(
    width: usize,
    height: usize,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    uv_stride: usize,
    alpha: Option<&[u8]>,
    dst: &mut [u8],
) {
    yuv420_to_bgra_fancy_band(
        width, height, 0, height, y_plane, y_stride, u_plane, v_plane, uv_stride, alpha, dst,
    );
}

/// Converts a finalized horizontal band `[start_y..end_y)` of planar YUV 4:2:0 into
/// `dst[start_y * width * 4 .. end_y * width * 4]` (row-pipelined with VP8 decoding
/// and loop filtering so active rows stay hot in L1/L2 cache).
///
/// Preconditions: `start_y == 0` or `start_y` is odd; `end_y <= height` and either
/// `end_y == height` or `end_y` is odd.
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_bgra_fancy_band(
    width: usize,
    height: usize,
    start_y: usize,
    end_y: usize,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    uv_stride: usize,
    alpha: Option<&[u8]>,
    dst: &mut [u8],
) {
    if width == 0 || height == 0 || start_y >= end_y || start_y >= height {
        return;
    }
    let end_y = end_y.min(height);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        if start_y == 0 && end_y == height {
            yuv420_to_bgra_fancy_scalar(
                width, height, y_plane, y_stride, u_plane, v_plane, uv_stride, alpha, dst,
            );
            return;
        }
    }
    let row_bytes = width * 4;
    let mut y = start_y;

    // Row 0 uses chroma row 0 for both top and bottom references.
    if y == 0 {
        upsample_single_row_bgra(
            &y_plane[0..width],
            &u_plane[0..uv_stride],
            &v_plane[0..uv_stride],
            alpha.map(|a| &a[0..width]),
            &mut dst[0..row_bytes],
            width,
        );
        y = 1;
    }

    // Interior pairs: luma rows (2*k - 1, 2*k) interpolated between chroma rows (k - 1, k).
    while y + 1 < end_y {
        let uv_y = y >> 1;
        let top_u = &u_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let top_v = &v_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let cur_u = &u_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let cur_v = &v_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let top_y = &y_plane[y * y_stride..y * y_stride + width];
        let bot_y = &y_plane[(y + 1) * y_stride..(y + 1) * y_stride + width];
        let top_a = alpha.map(|a| &a[y * width..(y + 1) * width]);
        let bot_a = alpha.map(|a| &a[(y + 1) * width..(y + 2) * width]);
        let (first, rest) = dst[y * row_bytes..(y + 2) * row_bytes].split_at_mut(row_bytes);
        simd_vp8_yuv::upsample_pair_bgra(
            top_y, bot_y, top_u, top_v, cur_u, cur_v, top_a, bot_a, first, rest, width,
        );
        y += 2;
    }

    // Final row when height is even (row height - 1 uses last chroma row for both refs).
    if end_y == height && y < height {
        let last_uv = (height - 1) >> 1;
        let u_row = &u_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let v_row = &v_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let last_y = &y_plane[y * y_stride..y * y_stride + width];
        upsample_single_row_bgra(
            last_y,
            u_row,
            v_row,
            alpha.map(|a| &a[y * width..(y + 1) * width]),
            &mut dst[y * row_bytes..(y + 1) * row_bytes],
            width,
        );
    }
}
