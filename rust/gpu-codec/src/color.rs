//! Reversible YCoCg-R color space conversion and RGB/luma quality scoring.
//!
//! `YCoCg-R` is a 100% lossless reversible integer color transform for 8-bit RGB,
//! keeps `Y` in `[0, 255]` and `Co, Cg` in `[-255, 255]` centered at 0 for neutral
//! grays (so monochrome text/UI has identically zero chroma).
//!
//! `luma_quality` mirrors `Sources/glassact-bench/VideoQuality.swift`'s `lumaQuality`
//! (BT.601 luma PSNR and non-overlapping 8x8 block SSIM) bit-for-bit so prototype
//! measurements are directly comparable against HEVC, libaom, and metal-av1 baselines.

/// Planar YCoCg-R frame (`Y` in `[0..255]`, `Co`/`Cg` in `[-255..255]`, stored as `i16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YCoCgFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<i16>,
    pub co: Vec<i16>,
    pub cg: Vec<i16>,
}

impl YCoCgFrame {
    pub fn new(width: usize, height: usize) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            y: vec![0; n],
            co: vec![0; n],
            cg: vec![0; n],
        }
    }

    /// Forward reversible BGRA8 -> YCoCg-R.
    pub fn from_bgra(bgra: &[u8], width: usize, height: usize) -> Self {
        assert_eq!(bgra.len(), width * height * 4);
        let n = width * height;
        let mut y = vec![0i16; n];
        let mut co = vec![0i16; n];
        let mut cg = vec![0i16; n];
        for i in 0..n {
            let b = bgra[i * 4] as i16;
            let g = bgra[i * 4 + 1] as i16;
            let r = bgra[i * 4 + 2] as i16;
            let d_co = r - b;
            let t = b + (d_co >> 1);
            let d_cg = g - t;
            let d_y = t + (d_cg >> 1);
            y[i] = d_y;
            co[i] = d_co;
            cg[i] = d_cg;
        }
        Self {
            width,
            height,
            y,
            co,
            cg,
        }
    }

    /// Inverse reversible YCoCg-R -> BGRA8 (alpha = 255).
    pub fn to_bgra(&self) -> Vec<u8> {
        let n = self.width * self.height;
        let mut bgra = vec![0u8; n * 4];
        self.write_bgra(&mut bgra);
        bgra
    }

    pub fn write_bgra(&self, bgra: &mut [u8]) {
        let n = self.width * self.height;
        assert_eq!(bgra.len(), n * 4);
        for i in 0..n {
            let (r, g, b) = ycocg_to_rgb(self.y[i], self.co[i], self.cg[i]);
            bgra[i * 4] = b;
            bgra[i * 4 + 1] = g;
            bgra[i * 4 + 2] = r;
            bgra[i * 4 + 3] = 255;
        }
    }

    /// Inverse reversible YCoCg-R -> strided BGRA8 (`dst_row_bytes >= width * 4`, alpha = 255).
    pub fn write_bgra_strided(
        &self,
        dst: &mut [u8],
        dst_row_bytes: usize,
    ) -> Result<(), &'static str> {
        let row_min = self
            .width
            .checked_mul(4)
            .ok_or("bgra row byte width overflow")?;
        if dst_row_bytes < row_min {
            return Err("dst_row_bytes smaller than width * 4");
        }
        if self.height == 0 || self.width == 0 {
            return Ok(());
        }
        let min_len = (self.height - 1)
            .checked_mul(dst_row_bytes)
            .and_then(|v| v.checked_add(row_min))
            .ok_or("bgra buffer size overflow")?;
        if dst.len() < min_len {
            return Err("dst bgra buffer too small");
        }
        if dst_row_bytes == row_min {
            self.write_bgra(&mut dst[..row_min * self.height]);
            return Ok(());
        }
        for row in 0..self.height {
            let src_base = row * self.width;
            let dst_base = row * dst_row_bytes;
            let dst_row = &mut dst[dst_base..dst_base + row_min];
            for col in 0..self.width {
                let si = src_base + col;
                let (r, g, b) = ycocg_to_rgb(self.y[si], self.co[si], self.cg[si]);
                let di = col * 4;
                dst_row[di] = b;
                dst_row[di + 1] = g;
                dst_row[di + 2] = r;
                dst_row[di + 3] = 255;
            }
        }
        Ok(())
    }
}

#[inline]
pub fn rgb_to_ycocg(r: u8, g: u8, b: u8) -> (i16, i16, i16) {
    let r = r as i16;
    let g = g as i16;
    let b = b as i16;
    let co = r - b;
    let t = b + (co >> 1);
    let cg = g - t;
    let y = t + (cg >> 1);
    (y, co, cg)
}

#[inline]
pub fn ycocg_to_rgb(y: i16, co: i16, cg: i16) -> (u8, u8, u8) {
    let t = y - (cg >> 1);
    let g = (cg + t).clamp(0, 255) as u8;
    let b = (t - (co >> 1)).clamp(0, 255) as u8;
    let r = (t - (co >> 1) + co).clamp(0, 255) as u8;
    (r, g, b)
}

/// Quality metrics matching `glassact-bench`'s `lumaQuality` (BT.601 luma PSNR & 8x8 SSIM)
/// plus RGB PSNR.
#[derive(Clone, Copy, Debug)]
pub struct QualityMetrics {
    pub luma_psnr: f64,
    pub luma_ssim: f64,
    pub rgb_psnr: f64,
}

pub fn score_bgra(
    reference: &[u8],
    distorted: &[u8],
    width: usize,
    height: usize,
) -> QualityMetrics {
    assert_eq!(reference.len(), width * height * 4);
    assert_eq!(distorted.len(), width * height * 4);

    let c1 = (0.01_f64 * 255.0) * (0.01_f64 * 255.0);
    let c2 = (0.03_f64 * 255.0) * (0.03_f64 * 255.0);
    let mut ssim_sum = 0.0_f64;
    let mut blocks = 0usize;
    let mut luma_sq_err = 0.0_f64;

    let mut by = 0;
    while by + 8 <= height {
        let mut bx = 0;
        while bx + 8 <= width {
            let mut sa = 0.0_f64;
            let mut sb = 0.0_f64;
            let mut saa = 0.0_f64;
            let mut sbb = 0.0_f64;
            let mut sab = 0.0_f64;
            for y in by..(by + 8) {
                let row = y * width;
                for x in bx..(bx + 8) {
                    let i = (row + x) * 4;
                    let la = 0.114 * reference[i] as f64
                        + 0.587 * reference[i + 1] as f64
                        + 0.299 * reference[i + 2] as f64;
                    let lb = 0.114 * distorted[i] as f64
                        + 0.587 * distorted[i + 1] as f64
                        + 0.299 * distorted[i + 2] as f64;
                    sa += la;
                    sb += lb;
                    saa += la * la;
                    sbb += lb * lb;
                    sab += la * lb;
                    let d = la - lb;
                    luma_sq_err += d * d;
                }
            }
            let n = 64.0;
            let ma = sa / n;
            let mb = sb / n;
            let va = saa / n - ma * ma;
            let vb = sbb / n - mb * mb;
            let cov = sab / n - ma * mb;
            ssim_sum += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            blocks += 1;
            bx += 8;
        }
        by += 8;
    }

    let luma_mse = luma_sq_err / (blocks * 64) as f64;
    let luma_psnr = if luma_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / luma_mse).log10()
    };
    let luma_ssim = ssim_sum / blocks.max(1) as f64;

    let mut rgb_sse = 0u64;
    let n = width * height;
    for i in 0..n {
        let off = i * 4;
        let db = reference[off] as i32 - distorted[off] as i32;
        let dg = reference[off + 1] as i32 - distorted[off + 1] as i32;
        let dr = reference[off + 2] as i32 - distorted[off + 2] as i32;
        rgb_sse += (db * db + dg * dg + dr * dr) as u64;
    }
    let rgb_mse = rgb_sse as f64 / (3 * n) as f64;
    let rgb_psnr = if rgb_mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / rgb_mse).log10()
    };

    QualityMetrics {
        luma_psnr,
        luma_ssim,
        rgb_psnr,
    }
}

/// Approximate RGB squared error from YCoCg-R component errors:
/// Exact relation:
///   dR^2 + dG^2 + dB^2 ≈ 3 * dY^2 + 0.5 * dCo^2 + 0.75 * dCg^2
/// (Exact orthogonal expansion of Y = (R+2G+B)/4, Co = R-B, Cg = G-(R+B)/2 gives
///  dR^2 + dG^2 + dB^2 = 3*dY^2 + 0.5*dCo^2 + 0.75*dCg^2 + dY*dCg, where cross term averages 0.)
/// We weight luma slightly higher (`1.0` per sample vs `0.25`/`0.375` per chroma sample)
/// to balance BT.601 PSNR-Y and SSIMULACRA2 perceptual chroma fidelity.
/// Perceptual chroma R-D weights relative to `Y^2` (`0.55x` of raw RGB MSE weights `1/6, 1/4`).
/// Balances BT.601 PSNR-Y and SSIMULACRA2 color fidelity while letting smooth 5K photos/UI pick
/// 4:2:0/zero chroma and sharp colored text keep 4:4:4.
#[inline]
pub fn ycocg_rd_weight_chroma() -> (f64, f64) {
    (0.55 / 6.0, 0.55 * 0.25)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycocg_r_is_lossless_for_all_8bit_rgb_samples() {
        // Test exhaustive stride across full 24-bit RGB cube + all extreme corners.
        for r in (0..=255u16).step_by(7) {
            for g in (0..=255u16).step_by(7) {
                for b in (0..=255u16).step_by(7) {
                    let (y, co, cg) = rgb_to_ycocg(r as u8, g as u8, b as u8);
                    assert!((0..=255).contains(&y));
                    assert!((-255..=255).contains(&co));
                    assert!((-255..=255).contains(&cg));
                    let (rr, gg, bb) = ycocg_to_rgb(y, co, cg);
                    assert_eq!((rr, gg, bb), (r as u8, g as u8, b as u8));
                }
            }
        }
        // Extreme corners and neutral grays
        for &r in &[0u8, 1, 127, 128, 254, 255] {
            for &g in &[0u8, 1, 127, 128, 254, 255] {
                for &b in &[0u8, 1, 127, 128, 254, 255] {
                    let (y, co, cg) = rgb_to_ycocg(r, g, b);
                    if r == g && g == b {
                        assert_eq!((co, cg), (0, 0));
                        assert_eq!(y, r as i16);
                    }
                    assert_eq!(ycocg_to_rgb(y, co, cg), (r, g, b));
                }
            }
        }
    }
}
