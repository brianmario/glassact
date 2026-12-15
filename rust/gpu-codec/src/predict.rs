//! Zero-chain parallel prediction:
//! 1. **Coarse 1/8-scale DC layer** coded in parallel per 64x64 superblock (8x8 DCT of block DCs).
//! 2. **Coarse-to-Fine intra prediction** from all 8 surrounding coarse neighbors (depth 1).
//! 3. **Checkerboard 4-sided boundary prediction** for Odd blocks `(bx + by) & 1 == 1` reading
//!    the finished Even blocks on all 4 sides (Top, Bottom, Left, Right — depth 2, 100% parallel).
//! 4. **Quarter-pel 8-tap motion compensation** for inter frames (depth 0, reads previous frame).

use crate::color::YCoCgFrame;

/// Intra prediction modes for an 8x8 or 16x16 block.
/// Modes 0..=5 use ONLY the decoded coarse 1/8-scale layer (valid for both Even and Odd blocks).
/// Modes 6..=11 use the 4-sided decoded Even boundaries (valid for Odd blocks only; depth 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IntraPred {
    /// Constant coarse DC value (zero blur across sharp UI borders).
    CoarseFlat = 0,
    /// Smooth bilinear interpolation across the 3x3 coarse neighborhood.
    CoarseSmooth = 1,
    /// Horizontal slope from left/center/right coarse cells.
    CoarseHoriz = 2,
    /// Vertical slope from top/center/bottom coarse cells.
    CoarseVert = 3,
    /// Diagonal down-right slope from TL/C/BR coarse cells.
    CoarseDiagDR = 4,
    /// Diagonal down-left slope from TR/C/BL coarse cells.
    CoarseDiagDL = 5,
    /// 4-sided planar blend from decoded Top, Bottom, Left, Right Even boundaries.
    CheckerPlanar = 6,
    /// Horizontal linear blend from Left -> Right Even boundaries.
    CheckerHoriz = 7,
    /// Vertical linear blend from Top -> Bottom Even boundaries.
    CheckerVert = 8,
    /// Copy Left boundary (or Right if Left unavailable).
    CheckerLeft = 9,
    /// Copy Top boundary (or Bottom if Top unavailable).
    CheckerTop = 10,
    /// 4-sided boundary average DC.
    CheckerDc = 11,
}

impl IntraPred {
    pub const COARSE_COUNT: usize = 6;
    pub const ALL_COUNT: usize = 12;

    pub const COARSE_MODES: [IntraPred; 6] = [
        Self::CoarseFlat,
        Self::CoarseSmooth,
        Self::CoarseHoriz,
        Self::CoarseVert,
        Self::CoarseDiagDR,
        Self::CoarseDiagDL,
    ];

    pub const CHECKER_MODES: [IntraPred; 6] = [
        Self::CheckerPlanar,
        Self::CheckerHoriz,
        Self::CheckerVert,
        Self::CheckerLeft,
        Self::CheckerTop,
        Self::CheckerDc,
    ];

    pub fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::CoarseFlat),
            1 => Ok(Self::CoarseSmooth),
            2 => Ok(Self::CoarseHoriz),
            3 => Ok(Self::CoarseVert),
            4 => Ok(Self::CoarseDiagDR),
            5 => Ok(Self::CoarseDiagDL),
            6 => Ok(Self::CheckerPlanar),
            7 => Ok(Self::CheckerHoriz),
            8 => Ok(Self::CheckerVert),
            9 => Ok(Self::CheckerLeft),
            10 => Ok(Self::CheckerTop),
            11 => Ok(Self::CheckerDc),
            _ => Err("invalid intra pred mode"),
        }
    }

    #[inline]
    pub fn is_checker(self) -> bool {
        (self as u8) >= 6
    }
}

/// 1/8-scale coarse image (one sample per 8x8 block per plane).
#[derive(Clone, Debug)]
pub struct CoarseLayer {
    pub cw: usize,
    pub ch: usize,
    pub y: Vec<i16>,
    pub co: Vec<i16>,
    pub cg: Vec<i16>,
}

impl CoarseLayer {
    pub fn new(width: usize, height: usize) -> Self {
        let cw = width.div_ceil(8);
        let ch = height.div_ceil(8);
        let n = cw * ch;
        Self {
            cw,
            ch,
            y: vec![128; n],
            co: vec![0; n],
            cg: vec![0; n],
        }
    }

    /// Compute exact rounded 8x8 block means from source frame.
    pub fn from_frame(frame: &YCoCgFrame) -> Self {
        let cw = frame.width.div_ceil(8);
        let ch = frame.height.div_ceil(8);
        let mut out = Self::new(frame.width, frame.height);
        for by in 0..ch {
            let y0 = by * 8;
            let y1 = (y0 + 8).min(frame.height);
            for bx in 0..cw {
                let x0 = bx * 8;
                let x1 = (x0 + 8).min(frame.width);
                let mut sy = 0i32;
                let mut sco = 0i32;
                let mut scg = 0i32;
                let mut cnt = 0i32;
                for yy in y0..y1 {
                    let row = yy * frame.width;
                    for xx in x0..x1 {
                        let idx = row + xx;
                        sy += frame.y[idx] as i32;
                        sco += frame.co[idx] as i32;
                        scg += frame.cg[idx] as i32;
                        cnt += 1;
                    }
                }
                let ci = by * cw + bx;
                out.y[ci] = ((sy + cnt / 2) / cnt).clamp(0, 255) as i16;
                out.co[ci] = div_round_signed(sco, cnt).clamp(-255, 255) as i16;
                out.cg[ci] = div_round_signed(scg, cnt).clamp(-255, 255) as i16;
            }
        }
        out
    }

    #[inline]
    pub fn sample_plane(&self, plane: usize, bx: isize, by: isize) -> i16 {
        let cx = bx.clamp(0, self.cw as isize - 1) as usize;
        let cy = by.clamp(0, self.ch as isize - 1) as usize;
        let idx = cy * self.cw + cx;
        match plane {
            0 => self.y[idx],
            1 => self.co[idx],
            _ => self.cg[idx],
        }
    }
}

#[inline]
fn div_round_signed(num: i32, den: i32) -> i32 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// Predict an `n x n` (`n` = 8, 16, or 32) block for one plane from the coarse layer (`mode < 6`).
pub fn predict_coarse_block(
    coarse: &CoarseLayer,
    plane: usize,
    x0: usize,
    y0: usize,
    n: usize,
    mode: IntraPred,
    pred: &mut [i16],
) {
    debug_assert_eq!(pred.len(), n * n);
    let min_v = if plane == 0 { 0i32 } else { -255i32 };
    let max_v = 255i32;

    if n > 8 {
        // For 16x16 / 32x32 blocks, compose from the (n/8)x(n/8) coarse sub-blocks
        // so larger intra blocks get FULL 1/8-scale coarse resolution across every 8x8 cell!
        let k = n / 8;
        let mut sub = [0i16; 64];
        for qy in 0..k {
            for qx in 0..k {
                predict_coarse_block(coarse, plane, x0 + qx * 8, y0 + qy * 8, 8, mode, &mut sub);
                for yy in 0..8 {
                    let dst_row = (qy * 8 + yy) * n + qx * 8;
                    pred[dst_row..dst_row + 8].copy_from_slice(&sub[yy * 8..yy * 8 + 8]);
                }
            }
        }
        return;
    }

    // n == 8: block sits on coarse cell (bx, by).
    let bx = (x0 / 8) as isize;
    let by = (y0 / 8) as isize;
    let c = |dx: isize, dy: isize| coarse.sample_plane(plane, bx + dx, by + dy) as i32;
    let cc = c(0, 0);

    match mode {
        IntraPred::CoarseFlat => {
            pred.fill(cc as i16);
        }
        IntraPred::CoarseSmooth => {
            // Exact bilinear interpolation between the 3x3 coarse cell centers.
            // Cell center of (0,0) is at local coordinate 3.5; neighbor centers at -4.5 and 11.5.
            // Using fixed-point weights in 1/16ths: coordinate `px` in 0..7 has offset `(px*2 + 1) - 8`:
            // - For px in 0..4: blends between left (-1) and center (0) with weight_left = 7 - 2*px (out of 16)
            // - For px in 4..8: blends between center (0) and right (+1) with weight_right = 2*px - 7 (out of 16)
            let g = [
                [c(-1, -1), c(0, -1), c(1, -1)],
                [c(-1, 0), cc, c(1, 0)],
                [c(-1, 1), c(0, 1), c(1, 1)],
            ];
            for py in 0..8 {
                let (iy0, iy1, wy1) = if py < 4 {
                    (0usize, 1usize, 9 + 2 * py as i32) // center weight = (9,11,13,15)/16
                } else {
                    (1usize, 2usize, 2 * py as i32 - 7) // bottom weight = (1,3,5,7)/16
                };
                let wy0 = 16 - wy1;
                for px in 0..8 {
                    let (ix0, ix1, wx1) = if px < 4 {
                        (0usize, 1usize, 9 + 2 * px as i32)
                    } else {
                        (1usize, 2usize, 2 * px as i32 - 7)
                    };
                    let wx0 = 16 - wx1;
                    let top = g[iy0][ix0] * wx0 + g[iy0][ix1] * wx1;
                    let bot = g[iy1][ix0] * wx0 + g[iy1][ix1] * wx1;
                    let v = (top * wy0 + bot * wy1 + 128) >> 8;
                    pred[py * 8 + px] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        IntraPred::CoarseHoriz => {
            let cl = c(-1, 0);
            let cr = c(1, 0);
            let mut row = [0i16; 8];
            for (px, slot) in row.iter_mut().enumerate() {
                let v = if px < 4 {
                    let w = 9 + 2 * px as i32;
                    (cl * (16 - w) + cc * w + 8) >> 4
                } else {
                    let w = 2 * px as i32 - 7;
                    (cc * (16 - w) + cr * w + 8) >> 4
                };
                *slot = v.clamp(min_v, max_v) as i16;
            }
            for py in 0..8 {
                pred[py * 8..py * 8 + 8].copy_from_slice(&row);
            }
        }
        IntraPred::CoarseVert => {
            let ct = c(0, -1);
            let cb = c(0, 1);
            for py in 0..8 {
                let v = if py < 4 {
                    let w = 9 + 2 * py as i32;
                    (ct * (16 - w) + cc * w + 8) >> 4
                } else {
                    let w = 2 * py as i32 - 7;
                    (cc * (16 - w) + cb * w + 8) >> 4
                }
                .clamp(min_v, max_v) as i16;
                pred[py * 8..py * 8 + 8].fill(v);
            }
        }
        IntraPred::CoarseDiagDR => {
            let ctl = c(-1, -1);
            let cbr = c(1, 1);
            // Project onto (px + py - 7) in [-7..+7] across [-16..+16]
            for py in 0..8 {
                for px in 0..8 {
                    let d = (px + py) as i32 - 7; // -7..+7
                    let v = if d < 0 {
                        let w = -d; // 1..7 out of 16
                        (cc * (16 - w) + ctl * w + 8) >> 4
                    } else {
                        let w = d; // 0..7 out of 16
                        (cc * (16 - w) + cbr * w + 8) >> 4
                    };
                    pred[py * 8 + px] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        IntraPred::CoarseDiagDL => {
            let ctr = c(1, -1);
            let cbl = c(-1, 1);
            for py in 0..8 {
                for px in 0..8 {
                    let d = px as i32 - py as i32; // -7..+7
                    let v = if d > 0 {
                        let w = d;
                        (cc * (16 - w) + ctr * w + 8) >> 4
                    } else {
                        let w = -d;
                        (cc * (16 - w) + cbl * w + 8) >> 4
                    };
                    pred[py * 8 + px] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        _ => unreachable!("checker mode passed to predict_coarse_block"),
    }
}

/// 4-sided boundary pixels gathered from already-decoded Pass 2 / Pass 3A neighbors around
/// an `n x n` (`n = 8, 16, or 32`) block at `(x0, y0)`.
#[derive(Clone, Copy)]
pub struct CheckerBorders {
    pub n: usize,
    pub has_top: bool,
    pub has_bot: bool,
    pub has_left: bool,
    pub has_right: bool,
    pub top: [i16; 32],
    pub bot: [i16; 32],
    pub left: [i16; 32],
    pub right: [i16; 32],
    pub coarse_dc: i16,
}

impl CheckerBorders {
    /// Gather 4-sided borders from `recon` for an `8x8` block given which neighboring 8x8 blocks are decoded (`ready`).
    #[allow(clippy::too_many_arguments)]
    pub fn gather(
        recon: &[i16],
        width: usize,
        height: usize,
        ready: &[bool],
        bw: usize,
        bh: usize,
        bx: usize,
        by: usize,
        coarse_dc: i16,
    ) -> Self {
        Self::gather_nxn(recon, width, height, ready, bw, bh, bx, by, 8, coarse_dc)
    }

    /// Gather 4-sided borders from `recon` for an `n x n` (`n = 8` or `16`) block at block-grid `(bx, by)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_nxn(
        recon: &[i16],
        width: usize,
        height: usize,
        ready: &[bool],
        bw: usize,
        bh: usize,
        bx: usize,
        by: usize,
        n: usize,
        coarse_dc: i16,
    ) -> Self {
        let nb = n / 8;
        let x0 = bx * 8;
        let y0 = by * 8;
        let has_top = by > 0 && (0..nb).all(|d| bx + d < bw && ready[(by - 1) * bw + (bx + d)]);
        let has_bot = by + nb < bh
            && (y0 + n < height)
            && (0..nb).all(|d| bx + d < bw && ready[(by + nb) * bw + (bx + d)]);
        let has_left = bx > 0 && (0..nb).all(|d| by + d < bh && ready[(by + d) * bw + (bx - 1)]);
        let has_right = bx + nb < bw
            && (x0 + n < width)
            && (0..nb).all(|d| by + d < bh && ready[(by + d) * bw + (bx + nb)]);

        let mut top = [coarse_dc; 32];
        let mut bot = [coarse_dc; 32];
        let mut left = [coarse_dc; 32];
        let mut right = [coarse_dc; 32];

        if has_top {
            let yy = y0 - 1;
            for (i, slot) in top.iter_mut().enumerate().take(n) {
                let xx = (x0 + i).min(width - 1);
                *slot = recon[yy * width + xx];
            }
        }
        if has_bot {
            let yy = (y0 + n).min(height - 1);
            for (i, slot) in bot.iter_mut().enumerate().take(n) {
                let xx = (x0 + i).min(width - 1);
                *slot = recon[yy * width + xx];
            }
        }
        if has_left {
            let xx = x0 - 1;
            for (i, slot) in left.iter_mut().enumerate().take(n) {
                let yy = (y0 + i).min(height - 1);
                *slot = recon[yy * width + xx];
            }
        }
        if has_right {
            let xx = (x0 + n).min(width - 1);
            for (i, slot) in right.iter_mut().enumerate().take(n) {
                let yy = (y0 + i).min(height - 1);
                *slot = recon[yy * width + xx];
            }
        }

        // Fill missing opposite edges cleanly so every mode stays well-defined.
        if !has_top && has_bot {
            top = bot;
        } else if !has_bot && has_top {
            bot = top;
        }
        if !has_left && has_right {
            left = right;
        } else if !has_right && has_left {
            right = left;
        }

        Self {
            n,
            has_top,
            has_bot,
            has_left,
            has_right,
            top,
            bot,
            left,
            right,
            coarse_dc,
        }
    }

    #[inline]
    pub fn any_available(&self) -> bool {
        self.has_top || self.has_bot || self.has_left || self.has_right
    }
}

/// Predict an `8x8` block from its 4-sided decoded neighbors (`mode >= 6`, depth 1/2).
pub fn predict_checker_8x8(
    borders: &CheckerBorders,
    plane: usize,
    mode: IntraPred,
    pred: &mut [i16; 64],
) {
    predict_checker_nxn(borders, plane, mode, pred);
}

/// Predict an `n x n` (`n = 8` or `16`) block from its 4-sided decoded neighbors (`mode >= 6`).
pub fn predict_checker_nxn(
    borders: &CheckerBorders,
    plane: usize,
    mode: IntraPred,
    pred: &mut [i16],
) {
    let n = borders.n;
    debug_assert_eq!(pred.len(), n * n);
    let min_v = if plane == 0 { 0i32 } else { -255i32 };
    let max_v = 255i32;
    let den = (n + 1) as i32;

    match mode {
        IntraPred::CheckerPlanar => {
            let has_h = borders.has_left || borders.has_right;
            let has_v = borders.has_top || borders.has_bot;
            for y in 0..n {
                let wt = (n - y) as i32;
                let wb = (y + 1) as i32;
                let lv = borders.left[y] as i32;
                let rv = borders.right[y] as i32;
                for x in 0..n {
                    let wl = (n - x) as i32;
                    let wr = (x + 1) as i32;
                    let tv = borders.top[x] as i32;
                    let bv = borders.bot[x] as i32;
                    let v = match (has_h, has_v) {
                        (true, true) => {
                            let h = lv * wl + rv * wr;
                            let v = tv * wt + bv * wb;
                            div_round_signed(h + v, den * 2)
                        }
                        (true, false) => div_round_signed(lv * wl + rv * wr, den),
                        (false, true) => div_round_signed(tv * wt + bv * wb, den),
                        (false, false) => borders.coarse_dc as i32,
                    };
                    pred[y * n + x] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        IntraPred::CheckerHoriz => {
            for y in 0..n {
                let lv = borders.left[y] as i32;
                let rv = borders.right[y] as i32;
                for x in 0..n {
                    let wl = (n - x) as i32;
                    let wr = (x + 1) as i32;
                    let v = div_round_signed(lv * wl + rv * wr, den);
                    pred[y * n + x] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        IntraPred::CheckerVert => {
            for y in 0..n {
                let wt = (n - y) as i32;
                let wb = (y + 1) as i32;
                for x in 0..n {
                    let tv = borders.top[x] as i32;
                    let bv = borders.bot[x] as i32;
                    let v = div_round_signed(tv * wt + bv * wb, den);
                    pred[y * n + x] = v.clamp(min_v, max_v) as i16;
                }
            }
        }
        IntraPred::CheckerLeft => {
            for y in 0..n {
                pred[y * n..y * n + n].fill(borders.left[y]);
            }
        }
        IntraPred::CheckerTop => {
            for y in 0..n {
                pred[y * n..y * n + n].copy_from_slice(&borders.top[..n]);
            }
        }
        IntraPred::CheckerDc => {
            let mut sum = 0i32;
            let mut cnt = 0i32;
            if borders.has_top {
                sum += borders.top[..n].iter().map(|&v| v as i32).sum::<i32>();
                cnt += n as i32;
            }
            if borders.has_bot {
                sum += borders.bot[..n].iter().map(|&v| v as i32).sum::<i32>();
                cnt += n as i32;
            }
            if borders.has_left {
                sum += borders.left[..n].iter().map(|&v| v as i32).sum::<i32>();
                cnt += n as i32;
            }
            if borders.has_right {
                sum += borders.right[..n].iter().map(|&v| v as i32).sum::<i32>();
                cnt += n as i32;
            }
            let dc = if cnt > 0 {
                div_round_signed(sum, cnt).clamp(min_v, max_v) as i16
            } else {
                borders.coarse_dc
            };
            pred.fill(dc);
        }
        _ => unreachable!("coarse mode passed to predict_checker_nxn"),
    }
}

/// 8-tap separable sharp quarter-pel interpolation filter (exact integer sum = 64,
/// exact linear phase 0.00, 0.25, 0.50, 0.75 matching HEVC/AV1 8-tap luma sharpness).
const QPEL_TAPS: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 57, 18, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 18, 57, -10, 4, -1],
];

/// Motion-compensate an `n x n` (`n <= 32`) block from reference plane `ref_plane` at
/// quarter-pel displacement `(mvx_q, mvy_q)` (in 1/4-pixel units!).
#[allow(clippy::too_many_arguments)]
pub fn mc_block_qpel(
    ref_plane: &[i16],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    n: usize,
    mvx_q: i16,
    mvy_q: i16,
    plane: usize,
    out: &mut [i16],
) {
    debug_assert_eq!(out.len(), n * n);
    let min_v = if plane == 0 { 0i32 } else { -255i32 };
    let max_v = 255i32;

    let ix = x0 as isize + (mvx_q as isize >> 2);
    let iy = y0 as isize + (mvy_q as isize >> 2);
    let fx = (mvx_q & 3) as usize;
    let fy = (mvy_q & 3) as usize;
    let w = width as isize;
    let h = height as isize;

    if fx == 0 && fy == 0 {
        // Fast integer copy path (handles exact copies, scrolls, window drags).
        if ix >= 0 && iy >= 0 && ix + (n as isize) <= w && iy + (n as isize) <= h {
            let ux = ix as usize;
            let uy = iy as usize;
            for r in 0..n {
                let src = (uy + r) * width + ux;
                out[r * n..r * n + n].copy_from_slice(&ref_plane[src..src + n]);
            }
        } else {
            for r in 0..n {
                let sy = (iy + r as isize).clamp(0, h - 1) as usize * width;
                for c in 0..n {
                    let sx = (ix + c as isize).clamp(0, w - 1) as usize;
                    out[r * n + c] = ref_plane[sy + sx];
                }
            }
        }
        return;
    }

    let sample = |sx: isize, sy: isize| -> i32 {
        let cx = sx.clamp(0, w - 1) as usize;
        let cy = sy.clamp(0, h - 1) as usize;
        ref_plane[cy * width + cx] as i32
    };

    if fy == 0 {
        let taps = QPEL_TAPS[fx];
        for r in 0..n {
            let sy = iy + r as isize;
            for c in 0..n {
                let sx = ix + c as isize;
                let mut acc = 0i32;
                for (t, &tap) in taps.iter().enumerate() {
                    acc += tap * sample(sx + t as isize - 3, sy);
                }
                out[r * n + c] = ((acc + 32) >> 6).clamp(min_v, max_v) as i16;
            }
        }
    } else if fx == 0 {
        let taps = QPEL_TAPS[fy];
        for r in 0..n {
            let sy = iy + r as isize;
            for c in 0..n {
                let sx = ix + c as isize;
                let mut acc = 0i32;
                for (t, &tap) in taps.iter().enumerate() {
                    acc += tap * sample(sx, sy + t as isize - 3);
                }
                out[r * n + c] = ((acc + 32) >> 6).clamp(min_v, max_v) as i16;
            }
        }
    } else {
        // Separable 2D 8-tap: horizontal into temp (n + 7 rows), then vertical.
        let htaps = QPEL_TAPS[fx];
        let vtaps = QPEL_TAPS[fy];
        let tmp_h = n + 7;
        let mut tmp = [0i32; 39 * 32]; // supports n <= 32
        for r in 0..tmp_h {
            let sy = iy + r as isize - 3;
            for c in 0..n {
                let sx = ix + c as isize;
                let mut acc = 0i32;
                for (t, &tap) in htaps.iter().enumerate() {
                    acc += tap * sample(sx + t as isize - 3, sy);
                }
                tmp[r * n + c] = acc;
            }
        }
        for r in 0..n {
            for c in 0..n {
                let mut acc = 0i32;
                for (t, &tap) in vtaps.iter().enumerate() {
                    acc += tap * tmp[(r + t) * n + c];
                }
                out[r * n + c] = ((acc + 2048) >> 12).clamp(min_v, max_v) as i16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qpel_integer_and_subpel_constant_field_exact() {
        let w = 32;
        let h = 32;
        let plane = vec![123i16; w * h];
        let mut out = [0i16; 64];
        for fx in 0..4 {
            for fy in 0..4 {
                mc_block_qpel(&plane, w, h, 8, 8, 8, fx, fy, 0, &mut out);
                assert!(out.iter().all(|&v| v == 123), "fx={fx} fy={fy}");
            }
        }
    }
}
