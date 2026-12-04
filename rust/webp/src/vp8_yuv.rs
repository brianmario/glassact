//! Bit-exact BT.601 YUV420 -> BGRA fancy upsampler matching `libwebp` (`dsp/upsampling.c` + `dsp/yuv.h`).

#![forbid(unsafe_code)]

const YUV_FIX2: i32 = 6;
const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;

#[inline]
fn mult_hi(v: i32, coeff: i32) -> i32 {
    (v * coeff) >> 8
}

#[inline]
fn vp8_clip8(v: i32) -> u8 {
    if (v & !YUV_MASK2) == 0 {
        (v >> YUV_FIX2) as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

#[inline]
fn yuv_to_bgra(y: u8, u: u32, v: u32, dst: &mut [u8]) {
    let yi = y as i32;
    let ui = u as i32;
    let vi = v as i32;
    let y_term = mult_hi(yi, 19077);
    dst[0] = vp8_clip8(y_term + mult_hi(ui, 33050) - 17685); // B
    dst[1] = vp8_clip8(y_term - mult_hi(ui, 6419) - mult_hi(vi, 13320) + 8708); // G
    dst[2] = vp8_clip8(y_term + mult_hi(vi, 26149) - 14234); // R
    dst[3] = 0xFF; // A
}

#[inline]
fn load_uv(u: u8, v: u8) -> u32 {
    (u as u32) | ((v as u32) << 16)
}

/// Upsamples one pair of luma rows (`top_y` + optional `bottom_y`) using `top_u/v`
/// and `cur_u/v` chroma rows (exact integer formula of `libwebp`'s `UpsampleBgraLinePair_C`).
#[allow(clippy::too_many_arguments)]
fn upsample_line_pair_bgra(
    top_y: &[u8],
    bottom_y: Option<&[u8]>,
    top_u: &[u8],
    top_v: &[u8],
    cur_u: &[u8],
    cur_v: &[u8],
    top_dst: &mut [u8],
    mut bottom_dst: Option<&mut [u8]>,
    width: usize,
) {
    let last_pair = (width - 1) >> 1;
    let mut tl_uv = load_uv(top_u[0], top_v[0]);
    let mut l_uv = load_uv(cur_u[0], cur_v[0]);

    {
        let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
        yuv_to_bgra(top_y[0], uv0 & 0xFF, uv0 >> 16, &mut top_dst[0..4]);
    }
    if let (Some(by), Some(bdst)) = (bottom_y, bottom_dst.as_deref_mut()) {
        let uv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
        yuv_to_bgra(by[0], uv0 & 0xFF, uv0 >> 16, &mut bdst[0..4]);
    }

    for x in 1..=last_pair {
        let t_uv = load_uv(top_u[x], top_v[x]);
        let uv = load_uv(cur_u[x], cur_v[x]);
        let avg = tl_uv + t_uv + l_uv + uv + 0x0008_0008;
        let diag_12 = (avg + 2 * (t_uv + l_uv)) >> 3;
        let diag_03 = (avg + 2 * (tl_uv + uv)) >> 3;

        let uv0 = (diag_12 + tl_uv) >> 1;
        let uv1 = (diag_03 + t_uv) >> 1;
        let px0 = 2 * x - 1;
        let px1 = 2 * x;
        yuv_to_bgra(top_y[px0], uv0 & 0xFF, uv0 >> 16, &mut top_dst[px0 * 4..px0 * 4 + 4]);
        yuv_to_bgra(top_y[px1], uv1 & 0xFF, uv1 >> 16, &mut top_dst[px1 * 4..px1 * 4 + 4]);

        if let (Some(by), Some(bdst)) = (bottom_y, bottom_dst.as_deref_mut()) {
            let buv0 = (diag_03 + l_uv) >> 1;
            let buv1 = (diag_12 + uv) >> 1;
            yuv_to_bgra(by[px0], buv0 & 0xFF, buv0 >> 16, &mut bdst[px0 * 4..px0 * 4 + 4]);
            yuv_to_bgra(by[px1], buv1 & 0xFF, buv1 >> 16, &mut bdst[px1 * 4..px1 * 4 + 4]);
        }

        tl_uv = t_uv;
        l_uv = uv;
    }

    if (width & 1) == 0 {
        let last = width - 1;
        let uv0 = (3 * tl_uv + l_uv + 0x0002_0002) >> 2;
        yuv_to_bgra(top_y[last], uv0 & 0xFF, uv0 >> 16, &mut top_dst[last * 4..last * 4 + 4]);
        if let (Some(by), Some(bdst)) = (bottom_y, bottom_dst) {
            let buv0 = (3 * l_uv + tl_uv + 0x0002_0002) >> 2;
            yuv_to_bgra(by[last], buv0 & 0xFF, buv0 >> 16, &mut bdst[last * 4..last * 4 + 4]);
        }
    }
}

/// Converts planar YUV 4:2:0 (`y_plane`, `u_plane`, `v_plane`) of `width x height`
/// into tight BGRA (`dst[0..width*height*4]`) using `libwebp`'s fancy upsampler.
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_bgra_fancy(
    width: usize,
    height: usize,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    uv_stride: usize,
    dst: &mut [u8],
) {
    if width == 0 || height == 0 {
        return;
    }
    let row_bytes = width * 4;

    // Row 0 uses chroma row 0 for both top and bottom references.
    upsample_line_pair_bgra(
        &y_plane[0..width],
        None,
        &u_plane[0..uv_stride],
        &v_plane[0..uv_stride],
        &u_plane[0..uv_stride],
        &v_plane[0..uv_stride],
        &mut dst[0..row_bytes],
        None,
        width,
    );

    // Interior pairs: luma rows (2*k - 1, 2*k) interpolated between chroma rows (k - 1, k).
    let mut y = 1usize;
    let mut uv_y = 0usize;
    while y + 1 < height {
        let top_u = &u_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let top_v = &v_plane[uv_y * uv_stride..(uv_y + 1) * uv_stride];
        let cur_u = &u_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let cur_v = &v_plane[(uv_y + 1) * uv_stride..(uv_y + 2) * uv_stride];
        let top_y = &y_plane[y * y_stride..y * y_stride + width];
        let bot_y = &y_plane[(y + 1) * y_stride..(y + 1) * y_stride + width];
        let (first, rest) = dst[y * row_bytes..(y + 2) * row_bytes].split_at_mut(row_bytes);
        upsample_line_pair_bgra(top_y, Some(bot_y), top_u, top_v, cur_u, cur_v, first, Some(rest), width);
        y += 2;
        uv_y += 1;
    }

    // Final row when height is even (row height - 1 uses last chroma row for both refs).
    if y < height {
        let last_uv = (height - 1) >> 1;
        let u_row = &u_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let v_row = &v_plane[last_uv * uv_stride..(last_uv + 1) * uv_stride];
        let last_y = &y_plane[y * y_stride..y * y_stride + width];
        upsample_line_pair_bgra(
            last_y,
            None,
            u_row,
            v_row,
            u_row,
            v_row,
            &mut dst[y * row_bytes..(y + 1) * row_bytes],
            None,
            width,
        );
    }
}
