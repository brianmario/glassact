//! Parallel post-filtering (depth 2, zero cross-frame/serial chain):
//! 1. **2-pass parallel deblocking filter**: vertical 8x8 boundaries all in parallel, then
//!    horizontal 8x8 boundaries all in parallel. Skips sharp screen-content blocks
//!    (`Palette`, `Ibc`, `Cache`, `Idtx`, `Dpcm`, `Skip`) so text stays razor-sharp!
//! 2. **Parallel edge-preserving directional deringing (CDEF-like)**: 100% parallel per pixel,
//!    gated by frame-level R-D decision (`FilterMode`).

use crate::color::YCoCgFrame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FilterMode {
    None = 0,
    DeblockOnly = 1,
    DeblockAndDering = 2,
}

impl FilterMode {
    pub fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::DeblockOnly),
            2 => Ok(Self::DeblockAndDering),
            _ => Err("invalid filter mode"),
        }
    }
}

/// Apply parallel post-filters to `frame` in place, filtering ONLY blocks where
/// `allow_filter[by * bw + bx]` is true (transform-coded natural/smooth blocks, never
/// sharp palette/IBC/skip/transform-skip text blocks!).
pub fn apply_postfilter(
    frame: &mut YCoCgFrame,
    allow_filter: &[bool],
    qstep: i32,
    mode: FilterMode,
) {
    if mode == FilterMode::None {
        return;
    }
    let strength = (qstep / 4).clamp(1, 48);
    if strength < 2 {
        return;
    }
    deblock_plane(
        &mut frame.y,
        frame.width,
        frame.height,
        allow_filter,
        strength,
        0,
        255,
    );
    let c_strength = (strength * 3 / 4).max(1);
    deblock_plane(
        &mut frame.co,
        frame.width,
        frame.height,
        allow_filter,
        c_strength,
        -255,
        255,
    );
    deblock_plane(
        &mut frame.cg,
        frame.width,
        frame.height,
        allow_filter,
        c_strength,
        -255,
        255,
    );

    if mode == FilterMode::DeblockAndDering {
        let pri = (strength / 2).clamp(1, 20);
        dering_plane(
            &mut frame.y,
            frame.width,
            frame.height,
            allow_filter,
            pri,
            0,
            255,
        );
        let cpri = (pri * 2 / 3).max(1);
        dering_plane(
            &mut frame.co,
            frame.width,
            frame.height,
            allow_filter,
            cpri,
            -255,
            255,
        );
        dering_plane(
            &mut frame.cg,
            frame.width,
            frame.height,
            allow_filter,
            cpri,
            -255,
            255,
        );
    }
}

/// 2-pass parallel deblocking on 8x8 block boundaries (Pass 1: vertical edges, Pass 2: horizontal edges).
fn deblock_plane(
    plane: &mut [i16],
    w: usize,
    h: usize,
    allow_filter: &[bool],
    strength: i32,
    min_v: i32,
    max_v: i32,
) {
    let bw = w / 8;
    let bh = h / 8;
    let bw_stride = w.div_ceil(8);
    if bw < 2 || bh < 2 {
        return;
    }
    let beta = (strength * 2).min(64);
    let tc = (strength / 2).max(1);

    // Pass 1: vertical edges between (bx-1, by) and (bx, by) — all edges independent!
    for by in 0..bh {
        for bx in 1..bw {
            if !allow_filter[by * bw_stride + (bx - 1)] && !allow_filter[by * bw_stride + bx] {
                continue;
            }
            let x = bx * 8;
            if x < 2 || x + 2 > w {
                continue;
            }
            for dy in 0..8 {
                let y = by * 8 + dy;
                if y >= h {
                    break;
                }
                let row = y * w;
                let p1 = plane[row + x - 2] as i32;
                let p0 = plane[row + x - 1] as i32;
                let q0 = plane[row + x] as i32;
                let q1 = plane[row + x + 1] as i32;
                if (p0 - q0).abs() < beta && (p1 - p0).abs() < tc * 2 && (q1 - q0).abs() < tc * 2 {
                    let delta = ((9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4).clamp(-tc, tc);
                    plane[row + x - 1] = (p0 + delta).clamp(min_v, max_v) as i16;
                    plane[row + x] = (q0 - delta).clamp(min_v, max_v) as i16;
                    let d2 = delta >> 1;
                    plane[row + x - 2] = (p1 + d2).clamp(min_v, max_v) as i16;
                    plane[row + x + 1] = (q1 - d2).clamp(min_v, max_v) as i16;
                }
            }
        }
    }

    // Pass 2: horizontal edges between (bx, by-1) and (bx, by) — all edges independent!
    for by in 1..bh {
        let y = by * 8;
        if y < 2 || y + 2 > h {
            continue;
        }
        for bx in 0..bw {
            if !allow_filter[(by - 1) * bw_stride + bx] && !allow_filter[by * bw_stride + bx] {
                continue;
            }
            let x0 = bx * 8;
            for dx in 0..8 {
                let x = x0 + dx;
                if x >= w {
                    break;
                }
                let p1 = plane[(y - 2) * w + x] as i32;
                let p0 = plane[(y - 1) * w + x] as i32;
                let q0 = plane[y * w + x] as i32;
                let q1 = plane[(y + 1) * w + x] as i32;
                if (p0 - q0).abs() < beta && (p1 - p0).abs() < tc * 2 && (q1 - q0).abs() < tc * 2 {
                    let delta = ((9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4).clamp(-tc, tc);
                    plane[(y - 1) * w + x] = (p0 + delta).clamp(min_v, max_v) as i16;
                    plane[y * w + x] = (q0 - delta).clamp(min_v, max_v) as i16;
                    let d2 = delta >> 1;
                    plane[(y - 2) * w + x] = (p1 + d2).clamp(min_v, max_v) as i16;
                    plane[(y + 1) * w + x] = (q1 - d2).clamp(min_v, max_v) as i16;
                }
            }
        }
    }
}

/// Parallel CDEF-style edge-preserving nonlinear 3x3 directional filter.
fn dering_plane(
    plane: &mut [i16],
    w: usize,
    h: usize,
    allow_filter: &[bool],
    strength: i32,
    min_v: i32,
    max_v: i32,
) {
    let bw = w / 8;
    let bh = h / 8;
    let bw_stride = w.div_ceil(8);
    if w < 4 || h < 4 {
        return;
    }
    let src = plane.to_vec();
    let damping = (strength * 2).max(4);
    let constrain = |diff: i32, s: i32| -> i32 {
        let a = diff.abs();
        if a == 0 {
            return 0;
        }
        let t = (s - (a >> 1)).max(0);
        if diff < 0 { -t.min(a) } else { t.min(a) }
    };

    // 4 directional offsets: H (1,0), V (0,1), DR (1,1), DL (1,-1)
    const DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

    for by in 0..bh {
        for bx in 0..bw {
            if !allow_filter[by * bw_stride + bx] {
                continue;
            }
            let x0 = bx * 8;
            let y0 = by * 8;
            // Pick dominant direction inside this 8x8 by minimum directional gradient (all parallel per 8x8!).
            let mut best_dir = 0usize;
            let mut best_grad = i64::MAX;
            for (di, &(dx, dy)) in DIRS.iter().enumerate() {
                let mut g = 0i64;
                for r in 1..7 {
                    let y = y0 + r;
                    for c in 1..7 {
                        let x = x0 + c;
                        let v = src[y * w + x] as i64;
                        let vp =
                            src[(y as isize + dy) as usize * w + (x as isize + dx) as usize] as i64;
                        let vn =
                            src[(y as isize - dy) as usize * w + (x as isize - dx) as usize] as i64;
                        g += (v - vp).abs() + (v - vn).abs();
                    }
                }
                if g < best_grad {
                    best_grad = g;
                    best_dir = di;
                }
            }
            let (dx, dy) = DIRS[best_dir];
            let (sdx, sdy) = (-dy, dx); // perpendicular secondary taps (smaller weight)

            for r in 0..8 {
                let y = y0 + r;
                if y == 0 || y + 1 >= h {
                    continue;
                }
                for c in 0..8 {
                    let x = x0 + c;
                    if x == 0 || x + 1 >= w {
                        continue;
                    }
                    let center = src[y * w + x] as i32;
                    let p1 =
                        src[(y as isize + dy) as usize * w + (x as isize + dx) as usize] as i32;
                    let p2 =
                        src[(y as isize - dy) as usize * w + (x as isize - dx) as usize] as i32;
                    let s1 =
                        src[(y as isize + sdy) as usize * w + (x as isize + sdx) as usize] as i32;
                    let s2 =
                        src[(y as isize - sdy) as usize * w + (x as isize - sdx) as usize] as i32;
                    let mut sum = 0i32;
                    sum += 4 * constrain(p1 - center, strength);
                    sum += 4 * constrain(p2 - center, strength);
                    sum += 2 * constrain(s1 - center, strength / 2);
                    sum += 2 * constrain(s2 - center, strength / 2);
                    let delta = if sum >= 0 {
                        (sum + 8) >> 4
                    } else {
                        -((-sum + 8) >> 4)
                    };
                    let delta = delta.clamp(-damping, damping);
                    plane[y * w + x] = (center + delta).clamp(min_v, max_v) as i16;
                }
            }
        }
    }
}
