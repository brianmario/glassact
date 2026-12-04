//! VP8 in-loop deblocking filters — normal and simple (RFC 6386 §15).

#![forbid(unsafe_code)]

#[derive(Clone, Copy, Default)]
pub struct FilterParams {
    pub limit: i32,
    pub ilevel: i32,
    pub hev_thresh: i32,
    pub inner: bool,
}

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn clip_s8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[inline]
fn clip_s4(v: i32) -> i32 {
    v.clamp(-16, 15)
}

#[inline]
fn do_filter2(plane: &mut [u8], pos: usize, step: usize) {
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    let a = 3 * (q0 - p0) + clip_s8(p1 - q1);
    let a1 = clip_s4((a + 4) >> 3);
    let a2 = clip_s4((a + 3) >> 3);
    plane[pos - step] = clip_u8(p0 + a2);
    plane[pos] = clip_u8(q0 - a1);
}

#[inline]
fn do_filter4(plane: &mut [u8], pos: usize, step: usize) {
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    let a = 3 * (q0 - p0);
    let a1 = clip_s4((a + 4) >> 3);
    let a2 = clip_s4((a + 3) >> 3);
    let a3 = (a1 + 1) >> 1;
    plane[pos - 2 * step] = clip_u8(p1 + a3);
    plane[pos - step] = clip_u8(p0 + a2);
    plane[pos] = clip_u8(q0 - a1);
    plane[pos + step] = clip_u8(q1 - a3);
}

#[inline]
fn do_filter6(plane: &mut [u8], pos: usize, step: usize) {
    let p2 = plane[pos - 3 * step] as i32;
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    let q2 = plane[pos + 2 * step] as i32;
    let a = clip_s8(3 * (q0 - p0) + clip_s8(p1 - q1));
    let a1 = (27 * a + 63) >> 7;
    let a2 = (18 * a + 63) >> 7;
    let a3 = (9 * a + 63) >> 7;
    plane[pos - 3 * step] = clip_u8(p2 + a3);
    plane[pos - 2 * step] = clip_u8(p1 + a2);
    plane[pos - step] = clip_u8(p0 + a1);
    plane[pos] = clip_u8(q0 - a1);
    plane[pos + step] = clip_u8(q1 - a2);
    plane[pos + 2 * step] = clip_u8(q2 - a3);
}

#[inline]
fn hev(plane: &[u8], pos: usize, step: usize, thresh: i32) -> bool {
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh
}

#[inline]
fn needs_filter_simple(plane: &[u8], pos: usize, step: usize, thresh2: i32) -> bool {
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    4 * (p0 - q0).abs() + (p1 - q1).abs() <= thresh2
}

#[inline]
fn needs_filter_normal(plane: &[u8], pos: usize, step: usize, thresh2: i32, ithresh: i32) -> bool {
    let p3 = plane[pos - 4 * step] as i32;
    let p2 = plane[pos - 3 * step] as i32;
    let p1 = plane[pos - 2 * step] as i32;
    let p0 = plane[pos - step] as i32;
    let q0 = plane[pos] as i32;
    let q1 = plane[pos + step] as i32;
    let q2 = plane[pos + 2 * step] as i32;
    let q3 = plane[pos + 3 * step] as i32;
    if 4 * (p0 - q0).abs() + (p1 - q1).abs() > thresh2 {
        return false;
    }
    (p3 - p2).abs() <= ithresh
        && (p2 - p1).abs() <= ithresh
        && (p1 - p0).abs() <= ithresh
        && (q3 - q2).abs() <= ithresh
        && (q2 - q1).abs() <= ithresh
        && (q1 - q0).abs() <= ithresh
}

fn filter_loop_simple(plane: &mut [u8], mut pos: usize, step: usize, advance: usize, count: usize, thresh: i32) {
    let thresh2 = 2 * thresh + 1;
    for _ in 0..count {
        if needs_filter_simple(plane, pos, step, thresh2) {
            do_filter2(plane, pos, step);
        }
        pos += advance;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_loop_mb(
    plane: &mut [u8],
    mut pos: usize,
    step: usize,
    advance: usize,
    count: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let thresh2 = 2 * thresh + 1;
    for _ in 0..count {
        if needs_filter_normal(plane, pos, step, thresh2, ithresh) {
            if hev(plane, pos, step, hev_thresh) {
                do_filter2(plane, pos, step);
            } else {
                do_filter6(plane, pos, step);
            }
        }
        pos += advance;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_loop_sub(
    plane: &mut [u8],
    mut pos: usize,
    step: usize,
    advance: usize,
    count: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
) {
    let thresh2 = 2 * thresh + 1;
    for _ in 0..count {
        if needs_filter_normal(plane, pos, step, thresh2, ithresh) {
            if hev(plane, pos, step, hev_thresh) {
                do_filter2(plane, pos, step);
            } else {
                do_filter4(plane, pos, step);
            }
        }
        pos += advance;
    }
}

/// Applies the VP8 in-loop filter to one macroblock `(mb_x, mb_y)` in raster order.
/// `filter_type`: `0` = none, `1` = simple (luma only), `2` = normal (luma + chroma).
#[allow(clippy::too_many_arguments)]
pub fn filter_macroblock(
    filter_type: u8,
    params: FilterParams,
    mb_x: usize,
    mb_y: usize,
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    uv_stride: usize,
) {
    if filter_type == 0 || params.limit == 0 {
        return;
    }
    let y_base = mb_y * 16 * y_stride + mb_x * 16;
    let limit = params.limit;

    if filter_type == 1 {
        // Simple filter (luma only)
        if mb_x > 0 {
            filter_loop_simple(y_plane, y_base, 1, y_stride, 16, limit + 4);
        }
        if params.inner {
            for k in 1..=3 {
                filter_loop_simple(y_plane, y_base + k * 4, 1, y_stride, 16, limit);
            }
        }
        if mb_y > 0 {
            filter_loop_simple(y_plane, y_base, y_stride, 1, 16, limit + 4);
        }
        if params.inner {
            for k in 1..=3 {
                filter_loop_simple(y_plane, y_base + k * 4 * y_stride, y_stride, 1, 16, limit);
            }
        }
    } else {
        // Normal (complex) filter (luma + chroma)
        let uv_base = mb_y * 8 * uv_stride + mb_x * 8;
        let ilevel = params.ilevel;
        let hev_t = params.hev_thresh;

        if mb_x > 0 {
            filter_loop_mb(y_plane, y_base, 1, y_stride, 16, limit + 4, ilevel, hev_t);
            filter_loop_mb(u_plane, uv_base, 1, uv_stride, 8, limit + 4, ilevel, hev_t);
            filter_loop_mb(v_plane, uv_base, 1, uv_stride, 8, limit + 4, ilevel, hev_t);
        }
        if params.inner {
            for k in 1..=3 {
                filter_loop_sub(y_plane, y_base + k * 4, 1, y_stride, 16, limit, ilevel, hev_t);
            }
            filter_loop_sub(u_plane, uv_base + 4, 1, uv_stride, 8, limit, ilevel, hev_t);
            filter_loop_sub(v_plane, uv_base + 4, 1, uv_stride, 8, limit, ilevel, hev_t);
        }
        if mb_y > 0 {
            filter_loop_mb(y_plane, y_base, y_stride, 1, 16, limit + 4, ilevel, hev_t);
            filter_loop_mb(u_plane, uv_base, uv_stride, 1, 8, limit + 4, ilevel, hev_t);
            filter_loop_mb(v_plane, uv_base, uv_stride, 1, 8, limit + 4, ilevel, hev_t);
        }
        if params.inner {
            for k in 1..=3 {
                filter_loop_sub(
                    y_plane,
                    y_base + k * 4 * y_stride,
                    y_stride,
                    1,
                    16,
                    limit,
                    ilevel,
                    hev_t,
                );
            }
            filter_loop_sub(u_plane, uv_base + 4 * uv_stride, uv_stride, 1, 8, limit, ilevel, hev_t);
            filter_loop_sub(v_plane, uv_base + 4 * uv_stride, uv_stride, 1, 8, limit, ilevel, hev_t);
        }
    }
}
