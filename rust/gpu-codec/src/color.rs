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

/// Glass Act tile grid dimension (`64x64` pixels) used by post-dissolve perceptual scoring.
pub const TILE64_SIZE: usize = 64;

/// Default Tier 2 -> Tier 1 perceptual JND threshold on `Tile64Stats::score` (`0` = bit-exact;
/// `1..=PERCEPTUAL_TIER2_MAX_SCORE` = Tier 2 perceptually transparent on the `GSC4` overlay;
/// `> PERCEPTUAL_TIER2_MAX_SCORE` = Tier 1 visibly degraded, prioritized immediately on dissolve).
pub const PERCEPTUAL_TIER2_MAX_SCORE: u16 = 24;
/// Moderate Tier 1B threshold (`> PERCEPTUAL_TIER1B_MIN_SCORE` = Tier 1B; `<=` = Tier 1C mild).
pub const PERCEPTUAL_TIER1B_MIN_SCORE: u16 = 48;
/// Severe Tier 1A threshold (`> PERCEPTUAL_TIER1A_MIN_SCORE` = Tier 1A top-priority repair).
pub const PERCEPTUAL_TIER1A_MIN_SCORE: u16 = 96;

/// Exact integer floor(`sqrt(n)`) matching MSL 3.1 `isqrt_u64` bit-for-bit across all `u64`.
#[inline]
pub const fn isqrt_u64(n: u64) -> u32 {
    if n < 2 {
        return n as u32;
    }
    let shift = (63 - n.leading_zeros()) & !1;
    let mut bit = 1u64 << shift;
    let mut rem = n;
    let mut res = 0u64;
    while bit != 0 {
        let cand = res + bit;
        res >>= 1;
        if rem >= cand {
            rem -= cand;
            res += bit;
        }
        bit >>= 2;
    }
    res as u32
}

/// Per-`64x64`-tile HVS perceptual distortion metrics comparing source `BGRA8` against `GSC4`
/// `YCoCg-R` reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile64Stats {
    /// Linear perceptual distortion score (`0` iff 100% bit-exact RGB; `1..=65535` otherwise).
    /// Bit-identical between `score_tiles_64_cpu` and Metal `k_enc_score_tiles_64`.
    pub score: u16,
    /// Maximum single-channel 8-bit RGB absolute error (`max(|dR|, |dG|, |dB|)`) in the tile.
    pub max_rgb_err: u8,
    /// Sum of squared 8-bit RGB errors (`dR^2 + dG^2 + dB^2`) across all pixels in the tile.
    pub rgb_sse: u64,
}

/// Score a single `(x0, y0, tw, th)` (`tw, th <= 64`) tile using exact integer HVS contrast-masked
/// opponent (`YCoCg-R`) + `8x8` peak + smooth-block DC-drift arithmetic.
///
/// Matches Metal `k_enc_score_tiles_64` bit-for-bit (`0` ULP drift).
pub fn score_single_tile_64(
    src_bgra: &[u8],
    src_row_bytes: usize,
    recon: &YCoCgFrame,
    x0: usize,
    y0: usize,
) -> Tile64Stats {
    let w = recon.width;
    let h = recon.height;
    let tw = TILE64_SIZE.min(w.saturating_sub(x0));
    let th = TILE64_SIZE.min(h.saturating_sub(y0));
    if tw == 0 || th == 0 {
        return Tile64Stats::default();
    }

    let mut tile_max_rgb_err = 0u32;
    let mut tile_rgb_sse = 0u64;
    let mut max_b8_masked = 0u32;
    let mut sum_b8_masked = 0u64;
    let mut num_b8 = 0u32;

    let sub_rows = th.div_ceil(8);
    let sub_cols = tw.div_ceil(8);

    for by in 0..sub_rows {
        let py0 = y0 + by * 8;
        let bh = 8.min((y0 + th) - py0);
        for bx in 0..sub_cols {
            let px0 = x0 + bx * 8;
            let bw = 8.min((x0 + tw) - px0);

            let mut b8_err_sum = 0u32;
            let mut b8_max_pe = 0u32;
            let mut sum_dy = 0i32;
            let mut sum_dco = 0i32;
            let mut sum_dcg = 0i32;
            let mut flat_pairs = 0u32;
            let mut active_pairs = 0u32;
            let mut tex_grad_sum = 0u32;
            let mut prev_row_sy = [0i32; 8];

            for ly in 0..bh {
                let y = py0 + ly;
                let src_row = y * src_row_bytes;
                let rec_row = y * w;
                let mut prev_sy = 0i32;
                for (lx, prev_y_slot) in prev_row_sy.iter_mut().enumerate().take(bw) {
                    let x = px0 + lx;
                    let si = src_row + x * 4;
                    let sb = src_bgra[si];
                    let sg = src_bgra[si + 1];
                    let sr = src_bgra[si + 2];
                    let (sy_i16, sco_i16, scg_i16) = rgb_to_ycocg(sr, sg, sb);
                    let sy = sy_i16 as i32;
                    let sco = sco_i16 as i32;
                    let scg = scg_i16 as i32;

                    let ri = rec_row + x;
                    let ry_i16 = recon.y[ri];
                    let rco_i16 = recon.co[ri];
                    let rcg_i16 = recon.cg[ri];
                    let (rr, rg, rb) = ycocg_to_rgb(ry_i16, rco_i16, rcg_i16);

                    let dr = (sr as i32 - rr as i32).unsigned_abs();
                    let dg = (sg as i32 - rg as i32).unsigned_abs();
                    let db = (sb as i32 - rb as i32).unsigned_abs();
                    let px_rgb_max = dr.max(dg).max(db);
                    if px_rgb_max > tile_max_rgb_err {
                        tile_max_rgb_err = px_rgb_max;
                    }
                    tile_rgb_sse += (dr * dr + dg * dg + db * db) as u64;

                    let dy = sy - ry_i16 as i32;
                    let dco = sco - rco_i16 as i32;
                    let dcg = scg - rcg_i16 as i32;
                    sum_dy += dy;
                    sum_dco += dco;
                    sum_dcg += dcg;

                    let neutral_src = (sco.unsigned_abs() + scg.unsigned_abs()) <= 12;
                    let w_co = if neutral_src { 3u32 } else { 1u32 };
                    let w_cg = if neutral_src { 4u32 } else { 2u32 };
                    let pe = 4u32 * (dy * dy) as u32
                        + w_co * (dco * dco) as u32
                        + w_cg * (dcg * dcg) as u32;
                    b8_err_sum += pe;
                    if pe > b8_max_pe {
                        b8_max_pe = pe;
                    }

                    if lx > 0 {
                        let gh = (sy - prev_sy).unsigned_abs();
                        if gh <= 2 {
                            flat_pairs += 1;
                        } else if gh >= 8 {
                            active_pairs += 1;
                        }
                        tex_grad_sum += gh.min(64);
                    }
                    if ly > 0 {
                        let gv = (sy - *prev_y_slot).unsigned_abs();
                        if gv <= 2 {
                            flat_pairs += 1;
                        } else if gv >= 8 {
                            active_pairs += 1;
                        }
                        tex_grad_sum += gv.min(64);
                    }
                    prev_sy = sy;
                    *prev_y_slot = sy;
                }
            }

            let npix = (bw * bh) as u32;
            let npairs = (bw * bh.saturating_sub(1) + bw.saturating_sub(1) * bh) as u32;
            let mask_q8 = if npairs == 0 || flat_pairs * 4 >= npairs {
                if npairs > 0 && flat_pairs * 2 >= npairs && active_pairs >= 4 {
                    320u32
                } else {
                    256u32
                }
            } else {
                let mean_grad = tex_grad_sum / npairs;
                (256u32 * 12u32) / (12u32 + mean_grad)
            };

            let mse_x16 = ((b8_err_sum as u64 * 4) / npix as u64) as u32;
            let dc_x16 = if npairs == 0 || flat_pairs * 2 >= npairs {
                let dy64 = sum_dy as i64;
                let dco64 = sum_dco as i64;
                let dcg64 = sum_dcg as i64;
                let dc_num = (dy64 * dy64) as u64 * 4
                    + (dco64 * dco64) as u64 * 6
                    + (dcg64 * dcg64) as u64 * 6;
                let denom = (npix as u64) * (npix as u64);
                (dc_num / denom) as u32
            } else {
                0u32
            };
            let peak_x16 = b8_max_pe >> 1;
            let raw_b8 = mse_x16.saturating_add(dc_x16).saturating_add(peak_x16 >> 2);
            let masked_b8 = ((raw_b8 as u64 * mask_q8 as u64) >> 8) as u32;

            if masked_b8 > max_b8_masked {
                max_b8_masked = masked_b8;
            }
            sum_b8_masked += masked_b8 as u64;
            num_b8 += 1;
        }
    }

    let score = if tile_max_rgb_err == 0 {
        0u16
    } else {
        let mean_b8 = if num_b8 > 0 {
            (sum_b8_masked / num_b8 as u64) as u32
        } else {
            0
        };
        let tile_energy = (max_b8_masked as u64 + mean_b8 as u64) * 16;
        isqrt_u64(tile_energy).clamp(1, u16::MAX as u32) as u16
    };

    Tile64Stats {
        score,
        max_rgb_err: tile_max_rgb_err.min(255) as u8,
        rgb_sse: tile_rgb_sse,
    }
}

/// Compute bit-exact per-`64x64`-tile perceptual distortion scores across the entire frame
/// (`tile_cols = width.div_ceil(64)`, `tile_rows = height.div_ceil(64)`).
pub fn score_tiles_64_cpu(
    src_bgra: &[u8],
    src_row_bytes: usize,
    recon: &YCoCgFrame,
    out_scores: &mut [u16],
) -> Result<(), &'static str> {
    let w = recon.width;
    let h = recon.height;
    if w == 0 || h == 0 {
        return Err("empty frame dimensions");
    }
    let min_row = w.checked_mul(4).ok_or("row bytes overflow")?;
    if src_row_bytes < min_row {
        return Err("src_row_bytes smaller than width * 4");
    }
    let min_len = (h - 1)
        .checked_mul(src_row_bytes)
        .and_then(|v| v.checked_add(min_row))
        .ok_or("src_bgra size overflow")?;
    if src_bgra.len() < min_len {
        return Err("src_bgra buffer too small");
    }
    let tcols = w.div_ceil(TILE64_SIZE);
    let trows = h.div_ceil(TILE64_SIZE);
    let ntiles = tcols.checked_mul(trows).ok_or("tile count overflow")?;
    if out_scores.len() < ntiles {
        return Err("out_scores buffer too small");
    }
    for ty in 0..trows {
        for tx in 0..tcols {
            let st = score_single_tile_64(
                src_bgra,
                src_row_bytes,
                recon,
                tx * TILE64_SIZE,
                ty * TILE64_SIZE,
            );
            out_scores[ty * tcols + tx] = st.score;
        }
    }
    Ok(())
}

/// Detailed per-`64x64`-tile statistics (`score`, `max_rgb_err`, `rgb_sse`) for benchmark analysis
/// and visual error heatmaps (`gpu-codec-bench --compare-vp8l` / `--dump-modes`).
pub fn score_tiles_64_detailed_cpu(
    src_bgra: &[u8],
    src_row_bytes: usize,
    recon: &YCoCgFrame,
) -> Vec<Tile64Stats> {
    let tcols = recon.width.div_ceil(TILE64_SIZE);
    let trows = recon.height.div_ceil(TILE64_SIZE);
    let mut out = Vec::with_capacity(tcols * trows);
    for ty in 0..trows {
        for tx in 0..tcols {
            out.push(score_single_tile_64(
                src_bgra,
                src_row_bytes,
                recon,
                tx * TILE64_SIZE,
                ty * TILE64_SIZE,
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isqrt_u64_is_exact_at_boundaries() {
        for &v in &[0u64, 1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 65535, 65536] {
            assert_eq!(isqrt_u64(v) as u64, v.isqrt());
        }
        for k in [100u64, 1_000, 65_535, 1_000_000, (1u64 << 31) - 1] {
            let sq = k * k;
            assert_eq!(isqrt_u64(sq - 1) as u64, k - 1);
            assert_eq!(isqrt_u64(sq) as u64, k);
            assert_eq!(isqrt_u64(sq + 1) as u64, k);
        }
    }

    #[test]
    fn perceptual_tile64_scorer_separates_exact_ui_and_masked_texture() {
        let (w, h) = (64, 64);
        // 1. Exact round-trip scores 0.
        let mut ui_src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let v = if (24..40).contains(&x) && (24..40).contains(&y) && (x % 4 == 0) {
                    235u8
                } else {
                    28u8
                };
                ui_src[i] = v;
                ui_src[i + 1] = v;
                ui_src[i + 2] = v;
                ui_src[i + 3] = 255;
            }
        }
        let exact_ycc = YCoCgFrame::from_bgra(&ui_src, w, h);
        let exact_st = score_single_tile_64(&ui_src, w * 4, &exact_ycc, 0, 0);
        assert_eq!(exact_st.score, 0);
        assert_eq!(exact_st.max_rgb_err, 0);

        // 2. Single 1-LSB pixel difference scores >= 1 (never conflated with exact 0).
        let mut one_lsb = exact_ycc.clone();
        one_lsb.y[0] += 1;
        let lsb_st = score_single_tile_64(&ui_src, w * 4, &one_lsb, 0, 0);
        assert!(lsb_st.score >= 1);
        assert_eq!(lsb_st.max_rgb_err, 1);

        // 3. Equal total luma squared error: localized glyph ringing on bimodal UI tile scores
        //    substantially higher than uniform +-2 grain across a high-frequency texture tile.
        let mut ui_ring = exact_ycc.clone();
        // Inject 64 pixels of +-16 luma ringing in one 8x8 glyph sub-block (total dy^2 = 64 * 256 = 16,384).
        for y in 24..32 {
            for x in 24..32 {
                let sign = if (x + y) & 1 == 0 { 16 } else { -16 };
                ui_ring.y[y * w + x] = (ui_ring.y[y * w + x] + sign).clamp(0, 255);
            }
        }
        let ui_st = score_single_tile_64(&ui_src, w * 4, &ui_ring, 0, 0);

        let mut tex_src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                // Deterministic high-frequency texture in [64..192]
                let hash = ((x as u32 * 73 + y as u32 * 151) ^ ((x * y) as u32 * 19)) & 127;
                let v = 64 + hash as u8;
                tex_src[i] = v;
                tex_src[i + 1] = v;
                tex_src[i + 2] = v;
                tex_src[i + 3] = 255;
            }
        }
        let mut tex_dist = YCoCgFrame::from_bgra(&tex_src, w, h);
        // Inject +-2 zero-mean error across all 4,096 pixels (exact same total dy^2 = 4096 * 4 = 16,384!).
        for y in 0..h {
            for x in 0..w {
                let sign = if (x + y) & 1 == 0 { 2 } else { -2 };
                tex_dist.y[y * w + x] += sign;
            }
        }
        let tex_st = score_single_tile_64(&tex_src, w * 4, &tex_dist, 0, 0);
        assert!(
            ui_st.score >= tex_st.score * 4,
            "expected UI glyph ringing ({}) >> masked +-2 texture grain ({})",
            ui_st.score,
            tex_st.score
        );
        assert!(ui_st.score > PERCEPTUAL_TIER1A_MIN_SCORE);
        assert!(tex_st.score <= PERCEPTUAL_TIER2_MAX_SCORE);

        // 4. 4:2:0 subsampled colored syntax text on a dark UI background produces chroma
        //    fringe that scores > PERCEPTUAL_TIER2_MAX_SCORE (24), promoting it to Tier 1!
        let mut code_src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                // 1-px colored glyph strokes inside one 8x8 sub-block on a dark editor background
                let is_glyph = (16..24).contains(&y)
                    && (16..24).contains(&x)
                    && ((x & 1 == 0 && y % 3 != 0) || (y == 19 && (17..23).contains(&x)));
                let (r, g, b) = if is_glyph {
                    (235u8, 82u8, 120u8)
                } else {
                    (24u8, 26u8, 31u8)
                };
                code_src[i] = b;
                code_src[i + 1] = g;
                code_src[i + 2] = r;
                code_src[i + 3] = 255;
            }
        }
        let code_ycc = YCoCgFrame::from_bgra(&code_src, w, h);
        let mut code_420 = code_ycc.clone();
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                let i00 = y * w + x;
                let i01 = y * w + x + 1;
                let i10 = (y + 1) * w + x;
                let i11 = (y + 1) * w + x + 1;
                let avg_co = ((code_ycc.co[i00] as i32
                    + code_ycc.co[i01] as i32
                    + code_ycc.co[i10] as i32
                    + code_ycc.co[i11] as i32
                    + 2)
                    >> 2) as i16;
                let avg_cg = ((code_ycc.cg[i00] as i32
                    + code_ycc.cg[i01] as i32
                    + code_ycc.cg[i10] as i32
                    + code_ycc.cg[i11] as i32
                    + 2)
                    >> 2) as i16;
                for idx in [i00, i01, i10, i11] {
                    code_420.co[idx] = avg_co;
                    code_420.cg[idx] = avg_cg;
                }
            }
        }
        let code_420_st = score_single_tile_64(&code_src, w * 4, &code_420, 0, 0);
        assert!(
            code_420_st.score > PERCEPTUAL_TIER2_MAX_SCORE,
            "expected 4:2:0 colored-text chroma fringe ({}) > PERCEPTUAL_TIER2_MAX_SCORE ({})",
            code_420_st.score,
            PERCEPTUAL_TIER2_MAX_SCORE
        );
    }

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
