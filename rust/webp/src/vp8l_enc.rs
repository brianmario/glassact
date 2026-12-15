//! RFC 9649 VP8L lossless encoder (`exact = 1`) in `std`-only safe Rust.
//!
//! Specialized for Glass Act's 64x64 screen tiles, `DELTA` sub-rects, and 5K
//! striped keyframes with reusable scratch buffers (`INV-7`), zero per-tile heap
//! churn, fast solid/palette paths, NEON/SSE2 transform kernels, 2-pass cost-modeled
//! DP for small tiles, and lightweight meta-Huffman clustering for large stripes.
//!
//! DUAL-IMPLEMENTATION SYNC NOTICE:
//! On Apple-silicon macOS Hosts, large 64x64 tile batches (`>= 768` full tiles)
//! are encoded by the MSL 3.1 Metal counterpart in
//! `Sources/GlassActCodec/MetalVP8LShaderSource.swift` and `MetalVP8LTileEncoder.swift`.
//! Keep any RFC 9649 container framing, `exact = 1`, or VP8L transform changes
//! synchronized across both implementations (see `AGENTS.md` and `docs/DESIGN.md`).

#![forbid(unsafe_code)]

use crate::bitwriter::{BitWriter, RIFF_VP8L_HEADER_LEN};
use crate::simd_vp8l_enc;
use crate::vp8l_enc_transforms::{
    PaletteDetector, TransformSearchScratch, choose_and_apply_cross_color, choose_and_apply_predictor,
    delta_encode_palette,
};
use crate::vp8l_huffman::MAX_ALLOWED_CODE_LENGTH;
use crate::vp8l_huffman_enc::{
    HuffEncCode, HuffEncScratch, histogram_bit_cost, histogram_bit_cost_pair, histogram_entropy_bits,
};
use crate::vp8l_lz77::{
    Lz77Scratch, MAX_WINDOW_DIST, MatchConfig, NUM_DISTANCE_CODES, NUM_LENGTH_CODES, NUM_LITERAL_CODES,
    PlaneCodeMapper, cache_idx, copy_dist, copy_len, estimate_literal_bits, estimate_literal_bits_mode, is_cache,
    is_literal, prefix_encode,
};
use crate::vp8l_transforms::subsample_size;
use crate::{Error, MAX_DIMENSION, MAX_PIXELS, Result};

const VP8L_MAGIC: u8 = 0x2F;
const MAX_META_GROUPS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TransformStrategy {
    Palette(usize),
    SpatialSubGreen,
    Spatial,
    SubGreen,
    Direct,
}

/// One 5-tree Huffman group for encoding.
struct EncGroup {
    green: HuffEncCode,
    red: HuffEncCode,
    blue: HuffEncCode,
    alpha: HuffEncCode,
    dist: HuffEncCode,
    hist_g: Vec<u32>,
    hist_r: [u32; 256],
    hist_b: [u32; 256],
    hist_a: [u32; 256],
    hist_d: [u32; NUM_DISTANCE_CODES],
}

impl Default for EncGroup {
    fn default() -> Self {
        Self {
            green: HuffEncCode::default(),
            red: HuffEncCode::default(),
            blue: HuffEncCode::default(),
            alpha: HuffEncCode::default(),
            dist: HuffEncCode::default(),
            hist_g: Vec::new(),
            hist_r: [0; 256],
            hist_b: [0; 256],
            hist_a: [0; 256],
            hist_d: [0; NUM_DISTANCE_CODES],
        }
    }
}

impl EncGroup {
    fn reset_hists_mode(&mut self, green_alpha: usize, green_only: bool, has_alpha: bool) {
        self.hist_g.clear();
        self.hist_g.resize(green_alpha, 0);
        if !green_only {
            self.hist_r.fill(0);
            self.hist_b.fill(0);
            if has_alpha {
                self.hist_a.fill(0);
            }
        }
        self.hist_d.fill(0);
    }

    #[inline(always)]
    fn add_token_green_only(&mut self, tok: u64, mapper: &PlaneCodeMapper) {
        if is_literal(tok) {
            let p = tok as u32;
            self.hist_g[((p >> 8) & 0xFF) as usize] += 1;
        } else if is_cache(tok) {
            self.hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok)] += 1;
        } else {
            let l = copy_len(tok);
            let d = copy_dist(tok);
            let pcode = mapper.map(d);
            let (lcode, _, _) = prefix_encode(l);
            let (dcode, _, _) = prefix_encode(pcode);
            self.hist_g[NUM_LITERAL_CODES + lcode] += 1;
            self.hist_d[dcode] += 1;
        }
    }

    fn build_codes_green_only(&mut self, scratch: &mut HuffEncScratch) {
        let mb = MAX_ALLOWED_CODE_LENGTH as u32;
        self.green.build(&self.hist_g, mb, scratch);
        self.red.build_single(0);
        self.blue.build_single(0);
        self.alpha.build_single(0);
        self.dist.build(&self.hist_d, mb, scratch);
    }

    fn build_codes_opaque(&mut self, scratch: &mut HuffEncScratch, alpha_sym: u16) {
        let mb = MAX_ALLOWED_CODE_LENGTH as u32;
        self.green.build(&self.hist_g, mb, scratch);
        self.red.build(&self.hist_r, mb, scratch);
        self.blue.build(&self.hist_b, mb, scratch);
        self.alpha.build_single(alpha_sym);
        self.dist.build(&self.hist_d, mb, scratch);
    }

    #[inline(always)]
    fn write_token_green_only(&self, bw: &mut BitWriter, tok: u64, mapper: &PlaneCodeMapper) {
        if is_literal(tok) {
            let g = (((tok as u32) >> 8) & 0xFF) as usize;
            bw.put_bits(self.green.codes[g] as u32, self.green.lengths[g] as u32);
        } else if is_cache(tok) {
            let sym = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok);
            bw.put_bits(self.green.codes[sym] as u32, self.green.lengths[sym] as u32);
        } else {
            let l = copy_len(tok);
            let d = copy_dist(tok);
            let pcode = mapper.map(d);
            let (lcode, lextra_bits, lextra_val) = prefix_encode(l);
            let (dcode, dextra_bits, dextra_val) = prefix_encode(pcode);
            let lsym = NUM_LITERAL_CODES + lcode;
            let ll = self.green.lengths[lsym] as u32;
            let dl = self.dist.lengths[dcode] as u32;
            let total = ll + lextra_bits + dl + dextra_bits;
            if total <= 56 {
                let packed = (self.green.codes[lsym] as u64)
                    | ((lextra_val as u64) << ll)
                    | ((self.dist.codes[dcode] as u64) << (ll + lextra_bits))
                    | ((dextra_val as u64) << (ll + lextra_bits + dl));
                bw.put_bits64(packed, total);
            } else {
                bw.put_bits(self.green.codes[lsym] as u32, ll);
                if lextra_bits > 0 {
                    bw.put_bits(lextra_val, lextra_bits);
                }
                bw.put_bits(self.dist.codes[dcode] as u32, dl);
                if dextra_bits > 0 {
                    bw.put_bits(dextra_val, dextra_bits);
                }
            }
        }
    }

    fn reset_hists(&mut self, green_alpha: usize) {
        self.hist_g.clear();
        self.hist_g.resize(green_alpha, 0);
        self.hist_r.fill(0);
        self.hist_b.fill(0);
        self.hist_a.fill(0);
        self.hist_d.fill(0);
    }

    #[inline(always)]
    fn add_token(&mut self, tok: u64, mapper: &PlaneCodeMapper) {
        if is_literal(tok) {
            let p = tok as u32;
            self.hist_g[((p >> 8) & 0xFF) as usize] += 1;
            self.hist_r[((p >> 16) & 0xFF) as usize] += 1;
            self.hist_b[(p & 0xFF) as usize] += 1;
            self.hist_a[((p >> 24) & 0xFF) as usize] += 1;
        } else if is_cache(tok) {
            self.hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok)] += 1;
        } else {
            let l = copy_len(tok);
            let d = copy_dist(tok);
            let pcode = mapper.map(d);
            let (lcode, _, _) = prefix_encode(l);
            let (dcode, _, _) = prefix_encode(pcode);
            self.hist_g[NUM_LITERAL_CODES + lcode] += 1;
            self.hist_d[dcode] += 1;
        }
    }

    fn merge_from(&mut self, other: &EncGroup) {
        for (a, &b) in self.hist_g.iter_mut().zip(other.hist_g.iter()) {
            *a += b;
        }
        for i in 0..256 {
            self.hist_r[i] += other.hist_r[i];
            self.hist_b[i] += other.hist_b[i];
            self.hist_a[i] += other.hist_a[i];
        }
        for i in 0..NUM_DISTANCE_CODES {
            self.hist_d[i] += other.hist_d[i];
        }
    }

    fn est_bit_cost(&self, has_alpha: bool) -> f64 {
        let mut c = histogram_bit_cost(&self.hist_g)
            + histogram_bit_cost(&self.hist_r)
            + histogram_bit_cost(&self.hist_b)
            + histogram_bit_cost(&self.hist_d);
        if has_alpha {
            c += histogram_bit_cost(&self.hist_a);
        }
        c
    }

    fn est_merged_bit_cost(&self, other: &EncGroup, has_alpha: bool) -> f64 {
        let mut c = histogram_bit_cost_pair(&self.hist_g, &other.hist_g)
            + histogram_bit_cost_pair(&self.hist_r, &other.hist_r)
            + histogram_bit_cost_pair(&self.hist_b, &other.hist_b)
            + histogram_bit_cost_pair(&self.hist_d, &other.hist_d);
        if has_alpha {
            c += histogram_bit_cost_pair(&self.hist_a, &other.hist_a);
        }
        c
    }

    fn build_codes(&mut self, scratch: &mut HuffEncScratch) {
        let mb = MAX_ALLOWED_CODE_LENGTH as u32;
        self.green.build(&self.hist_g, mb, scratch);
        self.red.build(&self.hist_r, mb, scratch);
        self.blue.build(&self.hist_b, mb, scratch);
        self.alpha.build(&self.hist_a, mb, scratch);
        self.dist.build(&self.hist_d, mb, scratch);
    }

    fn write_headers(&self, bw: &mut BitWriter, scratch: &mut HuffEncScratch) {
        self.green.write_header(bw, scratch);
        self.red.write_header(bw, scratch);
        self.blue.write_header(bw, scratch);
        self.alpha.write_header(bw, scratch);
        self.dist.write_header(bw, scratch);
    }

    #[inline(always)]
    fn write_token<const HAS_ALPHA_TREE: bool>(&self, bw: &mut BitWriter, tok: u64, mapper: &PlaneCodeMapper) {
        if is_literal(tok) {
            let p = tok as u32;
            let g = ((p >> 8) & 0xFF) as usize;
            let r = ((p >> 16) & 0xFF) as usize;
            let b = (p & 0xFF) as usize;
            let lg = self.green.lengths[g] as u32;
            let lr = self.red.lengths[r] as u32;
            let lb = self.blue.lengths[b] as u32;
            if !HAS_ALPHA_TREE {
                // Opaque / 1-symbol alpha tree: `la == 0` always and `lg + lr + lb <= 45 <= 56`.
                let packed = (self.green.codes[g] as u64)
                    | ((self.red.codes[r] as u64) << lg)
                    | ((self.blue.codes[b] as u64) << (lg + lr));
                bw.put_bits64(packed, lg + lr + lb);
            } else {
                let a = ((p >> 24) & 0xFF) as usize;
                let la = self.alpha.lengths[a] as u32;
                let total_bits = lg + lr + lb + la;
                if total_bits <= 56 {
                    let packed = (self.green.codes[g] as u64)
                        | ((self.red.codes[r] as u64) << lg)
                        | ((self.blue.codes[b] as u64) << (lg + lr))
                        | ((self.alpha.codes[a] as u64) << (lg + lr + lb));
                    bw.put_bits64(packed, total_bits);
                } else {
                    bw.put_bits(self.green.codes[g] as u32, lg);
                    bw.put_bits(self.red.codes[r] as u32, lr);
                    bw.put_bits(self.blue.codes[b] as u32, lb);
                    bw.put_bits(self.alpha.codes[a] as u32, la);
                }
            }
        } else if is_cache(tok) {
            let sym = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok);
            bw.put_bits(self.green.codes[sym] as u32, self.green.lengths[sym] as u32);
        } else {
            let l = copy_len(tok);
            let d = copy_dist(tok);
            let pcode = mapper.map(d);
            let (lcode, lextra_bits, lextra_val) = prefix_encode(l);
            let (dcode, dextra_bits, dextra_val) = prefix_encode(pcode);
            let lsym = NUM_LITERAL_CODES + lcode;
            let ll = self.green.lengths[lsym] as u32;
            let dl = self.dist.lengths[dcode] as u32;
            let total = ll + lextra_bits + dl + dextra_bits;
            if total <= 56 {
                let packed = (self.green.codes[lsym] as u64)
                    | ((lextra_val as u64) << ll)
                    | ((self.dist.codes[dcode] as u64) << (ll + lextra_bits))
                    | ((dextra_val as u64) << (ll + lextra_bits + dl));
                bw.put_bits64(packed, total);
            } else {
                bw.put_bits(self.green.codes[lsym] as u32, ll);
                if lextra_bits > 0 {
                    bw.put_bits(lextra_val, lextra_bits);
                }
                bw.put_bits(self.dist.codes[dcode] as u32, dl);
                if dextra_bits > 0 {
                    bw.put_bits(dextra_val, dextra_bits);
                }
            }
        }
    }
}

/// Reusable VP8L lossless encoder holding all scratch buffers across tiles/frames (`INV-7`).
pub struct Vp8lEncoder {
    /// Original input ARGB pixels.
    orig_pixels: Vec<u32>,
    /// Working buffer for SubtractGreen / Predictor / CrossColor / ColorIndexing.
    work_pixels: Vec<u32>,
    /// Secondary working buffer for Predictor output.
    pred_pixels: Vec<u32>,
    /// Transform sub-image buffers.
    palette_buf: Vec<u32>,
    palette_delta: Vec<u32>,
    pred_modes: Vec<u32>,
    cc_codes: Vec<u32>,
    /// LZ77 token buffers.
    raw_tokens: Vec<u64>,
    final_tokens: Vec<u64>,
    sub_raw_tokens: Vec<u64>,
    /// Candidate bitstreams (primary + secondary for best-of transform comparison).
    bw_primary: BitWriter,
    bw_alt: BitWriter,
    /// Scratch engines.
    palette_det: PaletteDetector,
    tf_scratch: TransformSearchScratch,
    lz77: Lz77Scratch,
    huff_scratch: HuffEncScratch,
    plane_mapper: PlaneCodeMapper,
    sub_plane_mapper: PlaneCodeMapper,
    /// Main single-group + meta-Huffman groups.
    sub_group: EncGroup,
    groups: Vec<EncGroup>,
    /// Meta-Huffman per-block summary and entropy sub-image.
    blk_stats: Vec<[u32; 5]>,
    blk_bucket: Vec<u8>,
    row_group_costs: Vec<u32>,
    row_blk_has_tok: Vec<bool>,
    huff_image: Vec<u32>,
    merge_scratch_g: Vec<u32>,
    merge_scratch_r: [u32; 256],
    merge_scratch_b: [u32; 256],
    merge_scratch_a: [u32; 256],
    merge_scratch_d: [u32; NUM_DISTANCE_CODES],
    /// Reusable histograms for fast non-RLE transform strategy analysis (`INV-7`).
    analyze_hists: [[u32; 256]; 13],
}

impl Default for Vp8lEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8lEncoder {
    pub fn new() -> Self {
        let mut groups = Vec::with_capacity(MAX_META_GROUPS);
        for _ in 0..MAX_META_GROUPS {
            groups.push(EncGroup::default());
        }
        Self {
            orig_pixels: Vec::new(),
            work_pixels: Vec::new(),
            pred_pixels: Vec::new(),
            palette_buf: Vec::new(),
            palette_delta: Vec::new(),
            pred_modes: Vec::new(),
            cc_codes: Vec::new(),
            raw_tokens: Vec::new(),
            final_tokens: Vec::new(),
            sub_raw_tokens: Vec::new(),
            bw_primary: BitWriter::new(),
            bw_alt: BitWriter::new(),
            palette_det: PaletteDetector::default(),
            tf_scratch: TransformSearchScratch::default(),
            lz77: Lz77Scratch::default(),
            huff_scratch: HuffEncScratch::default(),
            plane_mapper: PlaneCodeMapper::default(),
            sub_plane_mapper: PlaneCodeMapper::default(),
            sub_group: EncGroup::default(),
            groups,
            blk_stats: Vec::new(),
            blk_bucket: Vec::new(),
            row_group_costs: Vec::new(),
            row_blk_has_tok: Vec::new(),
            huff_image: Vec::new(),
            merge_scratch_g: Vec::new(),
            merge_scratch_r: [0; 256],
            merge_scratch_b: [0; 256],
            merge_scratch_a: [0; 256],
            merge_scratch_d: [0; NUM_DISTANCE_CODES],
            analyze_hists: [[0; 256]; 13],
        }
    }

    /// Encodes tight BGRA pixels (`width * height * 4` bytes) as a complete RIFF/`WEBP`/`VP8L`
    /// lossless image (`exact = 1`, preserving all RGBA channels identically even when `alpha == 0`).
    ///
    /// `effort` (`0..=9`):
    /// - `0`: fastest (keyframe fast path on fast links)
    /// - `1..=2`: balanced fast (burst tiles & slow-link keyframes)
    /// - `3..=4`: default high compression (small-tick tiles; 2-pass cost-modeled DP on <= 8192 px)
    /// - `5..=9`: extra search (deeper chains, multi-candidate transform trials)
    pub fn encode_bgra(&mut self, bgra: &[u8], width: u32, height: u32, effort: u8, dst: &mut [u8]) -> Result<usize> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::DimensionMismatch);
        }
        let w = width as usize;
        let h = height as usize;
        let total = w.checked_mul(h).ok_or(Error::DimensionMismatch)?;
        if total > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let src_bytes = total.checked_mul(4).ok_or(Error::BufferTooSmall)?;
        if bgra.len() < src_bytes {
            return Err(Error::Truncated);
        }

        // Tight BGRA bytes `[B, G, R, A]` map directly to packed `0xAA_RR_GG_BB` (`u32::from_le_bytes`).
        self.orig_pixels.clear();
        self.orig_pixels.resize(total, 0);
        for (px, chunk) in self.orig_pixels.iter_mut().zip(bgra[..src_bytes].as_chunks::<4>().0) {
            *px = u32::from_le_bytes(*chunk);
        }
        self.encode_orig_pixels(w, h, effort, dst)
    }

    /// Splits tight `'l10r'` `RGB10A2` pixels directly into `self.orig_pixels` (MSB8 + `A8 = 0xFC | a2`)
    /// and packed 6-bit LSBs (`lsb_dst`), then encodes the MSB8 plane as an RFC 9649 `RIFF/WEBP/VP8L`.
    pub fn encode_rgb10a2_msb(
        &mut self,
        rgb10a2: &[u8],
        width: u32,
        height: u32,
        effort: u8,
        msb_dst: &mut [u8],
        lsb_dst: &mut [u8],
    ) -> Result<(usize, crate::rgb10a2::Lsb6Kind)> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::DimensionMismatch);
        }
        let w = width as usize;
        let h = height as usize;
        let total = w.checked_mul(h).ok_or(Error::DimensionMismatch)?;
        if total > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let src_bytes = total.checked_mul(4).ok_or(Error::BufferTooSmall)?;
        if rgb10a2.len() < src_bytes {
            return Err(Error::Truncated);
        }

        self.orig_pixels.clear();
        self.orig_pixels.resize(total, 0);
        let lsb_kind =
            crate::rgb10a2::split_rgb10a2_to_argb_and_lsb6(&rgb10a2[..src_bytes], &mut self.orig_pixels, lsb_dst)?;
        let msb_len = self.encode_orig_pixels(w, h, effort, msb_dst)?;
        Ok((msb_len, lsb_kind))
    }

    fn encode_orig_pixels(&mut self, w: usize, h: usize, effort: u8, dst: &mut [u8]) -> Result<usize> {
        let total = w * h;
        let has_alpha = simd_vp8l_enc::has_non_opaque_alpha(&self.orig_pixels);
        let effort = effort.min(9);

        // Fast unique-color palette scan (aborts in < 1 us on photo tiles).
        let num_colors = self.palette_det.scan(&self.orig_pixels, 256);

        // Special case: solid-color image (`num_colors == 1`) -> minimal 32-byte RIFF/VP8L.
        if num_colors == Some(1) {
            let color = self.palette_det.colors[0];
            self.encode_solid(w, h, has_alpha, color);
            let out = self.bw_primary.finish_riff_vp8l()?;
            if out.len() > dst.len() {
                return Err(Error::BufferTooSmall);
            }
            dst[..out.len()].copy_from_slice(out);
            return Ok(out.len());
        }

        // Strategy selection based on unique colors, dimensions, and effort.
        let out_slice: &[u8] = if let Some(n) = num_colors.filter(|&n| n <= 16) {
            // <= 16 unique colors: 1/2/4-bit packed ColorIndexing is strictly dominant.
            self.encode_palette_candidate(w, h, has_alpha, n, effort, true)?;
            self.bw_primary.finish_riff_vp8l()?
        } else if effort == 0 {
            if let Some(n) = num_colors.filter(|&n| n <= 64) {
                self.encode_palette_candidate(w, h, has_alpha, n, effort, true)?;
            } else {
                self.encode_spatial_candidate(w, h, has_alpha, true, effort, true)?;
            }
            self.bw_primary.finish_riff_vp8l()?
        } else {
            let (first, second) = self.analyze_transform_choice(w, h, has_alpha, num_colors, effort);
            self.encode_strategy(first, w, h, has_alpha, effort, true)?;
            let first_len = self.bw_primary.finish_riff_vp8l()?.len();

            // At effort >= 4 on small tiles (`<= 8192` px), also try the runner-up strategy
            // and keep whichever bitstream is strictly smaller.
            if effort >= 4 && total <= 8192 {
                if let Some(alt) = second {
                    self.encode_strategy(alt, w, h, has_alpha, effort, false)?;
                    let alt_len = self.bw_alt.finish_riff_vp8l()?.len();
                    if alt_len < first_len {
                        self.bw_alt.finish_riff_vp8l()?
                    } else {
                        self.bw_primary.finish_riff_vp8l()?
                    }
                } else {
                    self.bw_primary.finish_riff_vp8l()?
                }
            } else {
                self.bw_primary.finish_riff_vp8l()?
            }
        };

        if out_slice.len() > dst.len() {
            return Err(Error::BufferTooSmall);
        }
        dst[..out_slice.len()].copy_from_slice(out_slice);
        Ok(out_slice.len())
    }

    /// Writes the 5-byte VP8L header (signature, width-1, height-1, alpha_is_used, version=0).
    #[inline]
    fn write_vp8l_header(bw: &mut BitWriter, width: usize, height: usize, has_alpha: bool) {
        bw.put_bits(VP8L_MAGIC as u32, 8);
        bw.put_bits((width - 1) as u32, 14);
        bw.put_bits((height - 1) as u32, 14);
        bw.put_bits(u32::from(has_alpha), 1);
        bw.put_bits(0, 3); // version = 0
    }

    /// Emits a minimal 1-color VP8L bitstream (0 pixel bits, 5 simple single-symbol codes).
    fn encode_solid(&mut self, width: usize, height: usize, has_alpha: bool, color: u32) {
        let bw = &mut self.bw_primary;
        bw.reset_riff_vp8l();
        Self::write_vp8l_header(bw, width, height, has_alpha);
        bw.put_bits(0, 1); // no transforms
        bw.put_bits(0, 1); // no color cache
        bw.put_bits(0, 1); // no meta-Huffman

        let write_single = |bw: &mut BitWriter, sym: u32| {
            bw.put_bits(1, 1); // is_simple
            bw.put_bits(0, 1); // 1 symbol
            if sym <= 1 {
                bw.put_bits(0, 1);
                bw.put_bits(sym, 1);
            } else {
                bw.put_bits(1, 1);
                bw.put_bits(sym, 8);
            }
        };
        write_single(bw, (color >> 8) & 0xFF); // green
        write_single(bw, (color >> 16) & 0xFF); // red
        write_single(bw, color & 0xFF); // blue
        write_single(bw, (color >> 24) & 0xFF); // alpha
        write_single(bw, 0); // dist (unused)
    }

    /// Encodes `orig_pixels` via `ColorIndexing` (`2..=256` colors, with 1/2/4-bit packing for `<= 16`).
    fn encode_palette_candidate(
        &mut self,
        width: usize,
        height: usize,
        has_alpha: bool,
        num_colors: usize,
        effort: u8,
        into_primary: bool,
    ) -> Result<()> {
        self.palette_det
            .sort_and_remap(num_colors, effort >= 1, &mut self.palette_buf);
        let (packed_w, width_bits) = self.palette_det.apply_color_indexing(
            &self.orig_pixels,
            width,
            height,
            num_colors,
            &self.palette_buf,
            &mut self.work_pixels,
        );
        delta_encode_palette(&self.palette_buf, &mut self.palette_delta);

        let bw = if into_primary {
            &mut self.bw_primary
        } else {
            &mut self.bw_alt
        };
        bw.reset_riff_vp8l();
        Self::write_vp8l_header(bw, width, height, has_alpha);

        // Emit ColorIndexing transform (type 3).
        bw.put_bits(1, 1); // has_transform = 1
        bw.put_bits(3, 2); // ColorIndexing
        bw.put_bits((num_colors - 1) as u32, 8);

        // Write palette sub-image (`num_colors x 1`).
        Self::write_sub_image_stream(
            bw,
            &self.palette_delta,
            num_colors,
            1,
            &mut self.lz77,
            &mut self.sub_raw_tokens,
            &mut self.sub_group,
            &mut self.huff_scratch,
            &mut self.sub_plane_mapper,
        );

        // End of transforms.
        bw.put_bits(0, 1);

        // Main packed/indexed image (only green channel varies; R=B=A=0).
        let is_packed = width_bits > 0;
        let cache_candidates: &[u32] = if is_packed || num_colors <= 16 {
            &[0]
        } else if effort >= 4 {
            &[0, 3, 4, 5, 6]
        } else {
            &[0, 4]
        };

        let lit_est = estimate_literal_bits_mode(&self.work_pixels, false, true);
        let mcfg = match_config_for(packed_w * height, effort, lit_est);
        self.lz77
            .find_matches(&self.work_pixels, packed_w, mcfg, &mut self.raw_tokens);
        let cache_bits = self.lz77.apply_best_color_cache(
            &self.work_pixels,
            packed_w,
            true,
            false,
            cache_candidates,
            &self.raw_tokens,
            &mut self.final_tokens,
        );

        // 2-pass cost-modeled optimal DP on small tiles at effort >= 4.
        if effort >= 4 && self.work_pixels.len() <= 8192 && self.final_tokens.len() > 16 {
            self.plane_mapper.prepare(packed_w);
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1 << cache_bits } else { 0 };
            self.groups[0].reset_hists_mode(green_alpha, true, false);
            for &tok in &self.final_tokens {
                self.groups[0].add_token_green_only(tok, &self.plane_mapper);
            }
            self.groups[0].build_codes_green_only(&mut self.huff_scratch);
            let dp_chain = if effort >= 6 {
                32
            } else if effort >= 5 {
                16
            } else {
                8
            };
            self.lz77.optimal_dp_small(
                &self.work_pixels,
                packed_w,
                true,
                cache_bits,
                &self.groups[0].green,
                &self.groups[0].red,
                &self.groups[0].blue,
                &self.groups[0].alpha,
                &self.groups[0].dist,
                dp_chain,
                &mut self.final_tokens,
            );
        }

        self.write_main_image_stream(into_primary, packed_w, height, false, true, cache_bits, effort);
        Ok(())
    }

    /// Fast single-pass non-RLE / non-vertical pixel entropy analyzer selecting the top-2
    /// transform strategies among `{Palette, SpatialSubGreen, Spatial, SubGreen, Direct}`.
    /// Skipping `pix == left || pix == top` keeps the scan `< 2 us` on UI/text tiles while
    /// accurately pricing true non-copy literal entropy (avoiding predictor overhead on crisp
    /// anti-aliased text and small DELTA sub-rects).
    fn analyze_transform_choice(
        &mut self,
        width: usize,
        height: usize,
        has_alpha: bool,
        num_colors: Option<usize>,
        effort: u8,
    ) -> (TransformStrategy, Option<TransformStrategy>) {
        for idx in [0usize, 1, 2, 4, 5, 6, 7, 8, 10, 11] {
            self.analyze_hists[idx].fill(0);
        }
        if has_alpha {
            self.analyze_hists[3].fill(0);
            self.analyze_hists[9].fill(0);
        }
        if num_colors.is_some() {
            self.analyze_hists[12].fill(0);
        }
        let y_step = if width * height > 16_384 {
            (height / 64).max(1)
        } else {
            1
        };
        let mut sampled_rows = 0usize;
        let mut non_trivial = 0usize;
        let mut y = 0usize;
        while y < height {
            sampled_rows += 1;
            let row = &self.orig_pixels[y * width..(y + 1) * width];
            let prev_row = if y > 0 {
                Some(&self.orig_pixels[(y - 1) * width..y * width])
            } else {
                None
            };
            let mut prev = row[0];
            for (x, &pix) in row.iter().enumerate() {
                let left = prev;
                prev = pix;
                if (x > 0 && pix == left) || (x == 0 && y == 0) || prev_row.is_some_and(|pr| pix == pr[x]) {
                    continue;
                }
                non_trivial += 1;
                let ref_px = if x > 0 {
                    if let Some(pr) = prev_row {
                        let top = pr[x];
                        // Per-byte Avg(Left, Top): captures 2D/vertical gradients on photos
                        // while still keeping `SubGreen` dominant on crisp Retina text edges.
                        (left & top).wrapping_add(((left ^ top) & 0xFEFE_FEFE) >> 1)
                    } else {
                        left
                    }
                } else {
                    prev_row.map_or(0, |pr| pr[0])
                };
                let b = pix as u8;
                let g = (pix >> 8) as u8;
                let r = (pix >> 16) as u8;
                let db = b.wrapping_sub(ref_px as u8);
                let dg = g.wrapping_sub((ref_px >> 8) as u8);
                let dr = r.wrapping_sub((ref_px >> 16) as u8);

                self.analyze_hists[0][g as usize] += 1;
                self.analyze_hists[1][r as usize] += 1;
                self.analyze_hists[2][b as usize] += 1;
                self.analyze_hists[4][r.wrapping_sub(g) as usize] += 1;
                self.analyze_hists[5][b.wrapping_sub(g) as usize] += 1;

                self.analyze_hists[6][dg as usize] += 1;
                self.analyze_hists[7][dr as usize] += 1;
                self.analyze_hists[8][db as usize] += 1;
                self.analyze_hists[10][dr.wrapping_sub(dg) as usize] += 1;
                self.analyze_hists[11][db.wrapping_sub(dg) as usize] += 1;

                if has_alpha {
                    let a = (pix >> 24) as u8;
                    let da = a.wrapping_sub((ref_px >> 24) as u8);
                    self.analyze_hists[3][a as usize] += 1;
                    self.analyze_hists[9][da as usize] += 1;
                }
                if num_colors.is_some() {
                    let h = (pix.wrapping_mul(0x1e35_a7bd) >> 24) as usize;
                    self.analyze_hists[12][h] += 1;
                }
            }
            y += y_step;
        }

        if non_trivial == 0 {
            return if let Some(n) = num_colors {
                (TransformStrategy::Palette(n), Some(TransformStrategy::SubGreen))
            } else {
                (TransformStrategy::SpatialSubGreen, None)
            };
        }

        // Add one zero to diff histograms since `pix == left` zero residuals were skipped.
        for idx in [6usize, 7, 8, 9, 10, 11] {
            self.analyze_hists[idx][0] += 1;
        }

        let scale = (height as f64) / (sampled_rows as f64);
        let h_g = histogram_entropy_bits(&self.analyze_hists[0]) * scale;
        let h_r = histogram_entropy_bits(&self.analyze_hists[1]) * scale;
        let h_b = histogram_entropy_bits(&self.analyze_hists[2]) * scale;
        let h_a = if has_alpha {
            histogram_entropy_bits(&self.analyze_hists[3]) * scale
        } else {
            0.0
        };
        let h_rg = histogram_entropy_bits(&self.analyze_hists[4]) * scale;
        let h_bg = histogram_entropy_bits(&self.analyze_hists[5]) * scale;

        let h_dg = histogram_entropy_bits(&self.analyze_hists[6]) * scale;
        let h_dr = histogram_entropy_bits(&self.analyze_hists[7]) * scale;
        let h_db = histogram_entropy_bits(&self.analyze_hists[8]) * scale;
        let h_da = if has_alpha {
            histogram_entropy_bits(&self.analyze_hists[9]) * scale
        } else {
            0.0
        };
        let h_drg = histogram_entropy_bits(&self.analyze_hists[10]) * scale;
        let h_dbg = histogram_entropy_bits(&self.analyze_hists[11]) * scale;

        let total = width * height;
        let pred_bits: u32 = if total <= 4096 {
            if effort <= 2 { 5 } else { 4 }
        } else {
            4
        };
        let pred_blocks = subsample_size(width, pred_bits) * subsample_size(height, pred_bits);
        let pred_overhead = 48.0 + (pred_blocks as f64) * 3.8;

        let mut cands: [(f64, TransformStrategy); 5] = [
            (h_g + h_r + h_b + h_a, TransformStrategy::Direct),
            (h_g + h_rg + h_bg + h_a + 3.0, TransformStrategy::SubGreen),
            (h_dg + h_dr + h_db + h_da + pred_overhead, TransformStrategy::Spatial),
            (
                h_dg + h_drg + h_dbg + h_da + pred_overhead + 3.0,
                TransformStrategy::SpatialSubGreen,
            ),
            (f64::INFINITY, TransformStrategy::Direct),
        ];
        let mut n_cands = 4usize;
        if let Some(n) = num_colors {
            let h_pal = histogram_entropy_bits(&self.analyze_hists[12]) * scale;
            // Palette stores a `n x 1` delta-coded sub-image (~9 bits/entry + header).
            cands[4] = (h_pal + (n as f64) * 9.0 + 48.0, TransformStrategy::Palette(n));
            n_cands = 5;
        }
        cands[..n_cands].sort_by(|a, b| a.0.total_cmp(&b.0));

        let first = cands[0].1;
        // Pick a genuinely distinct runner-up only when close enough to justify a second encode
        // (tight at effort 4 to keep small-tick p50/p95 brisk; wider at effort >= 5).
        let (rel_tol, abs_tol) = if effort >= 5 { (1.35, 256.0) } else { (1.10, 112.0) };
        let second = cands[1..n_cands]
            .iter()
            .find(|&&(cost, strat)| {
                let distinct = !matches!(
                    (first, strat),
                    (TransformStrategy::Spatial, TransformStrategy::SpatialSubGreen)
                        | (TransformStrategy::SpatialSubGreen, TransformStrategy::Spatial)
                );
                distinct && cost <= cands[0].0 * rel_tol + abs_tol
            })
            .map(|&(_, s)| s)
            .or_else(|| (effort >= 5 && cands[1].0 <= cands[0].0 * 1.15 + 128.0).then_some(cands[1].1));

        (first, second)
    }

    fn encode_strategy(
        &mut self,
        strategy: TransformStrategy,
        width: usize,
        height: usize,
        has_alpha: bool,
        effort: u8,
        into_primary: bool,
    ) -> Result<()> {
        match strategy {
            TransformStrategy::Palette(n) => {
                self.encode_palette_candidate(width, height, has_alpha, n, effort, into_primary)
            }
            TransformStrategy::SpatialSubGreen => {
                self.encode_spatial_candidate(width, height, has_alpha, true, effort, into_primary)
            }
            TransformStrategy::Spatial => {
                self.encode_spatial_candidate(width, height, has_alpha, false, effort, into_primary)
            }
            TransformStrategy::SubGreen => {
                self.encode_direct_candidate(width, height, has_alpha, true, effort, into_primary)
            }
            TransformStrategy::Direct => {
                self.encode_direct_candidate(width, height, has_alpha, false, effort, into_primary)
            }
        }
    }

    /// Encodes `orig_pixels` via optional `SubtractGreen` + `Predictor` + optional `CrossColor`.
    fn encode_spatial_candidate(
        &mut self,
        width: usize,
        height: usize,
        has_alpha: bool,
        use_subtract_green: bool,
        effort: u8,
        into_primary: bool,
    ) -> Result<()> {
        let total = width * height;
        self.work_pixels.clear();
        self.work_pixels.extend_from_slice(&self.orig_pixels);

        // 1. Optional forward SubtractGreen in place (NEON / SSE2).
        if use_subtract_green {
            simd_vp8l_enc::forward_subtract_green(&mut self.work_pixels);
        }

        // 2. Choose predictor block size and mode map.
        let size_bits: u32 = if total <= 4096 {
            if effort == 0 {
                6 // single 64x64 block -> 1x1 predictor map (minimal header & fastest)
            } else if effort <= 2 {
                5 // 32x32 blocks (2x2 map)
            } else {
                4 // 16x16 blocks (4x4 map)
            }
        } else if effort == 0 {
            5 // 32x32 blocks on 5K keyframes at effort 0
        } else {
            4 // 16x16 blocks on keyframes at effort >= 1
        };

        let (top_k, fast_subset) = match effort {
            0 => (0usize, true),
            1 => (2, false),
            2..=4 => (3, false),
            5 => (5, false),
            _ => (14, false),
        };

        let size_bits = choose_and_apply_predictor(
            &self.work_pixels,
            width,
            height,
            size_bits,
            has_alpha,
            top_k,
            fast_subset,
            &mut self.tf_scratch,
            &mut self.pred_modes,
            &mut self.pred_pixels,
        );

        // 3. Optional CrossColor transform on predictor residuals (`effort >= 1`).
        let cc_bits: u32 = if total <= 4096 { 5 } else { 4 };
        let use_cc = if effort >= 1 {
            choose_and_apply_cross_color(&mut self.pred_pixels, width, height, cc_bits, &mut self.cc_codes)
        } else {
            false
        };

        // Write header + transforms in forward order (`SubtractGreen` -> `Predictor` -> optional `CrossColor`).
        {
            let bw = if into_primary {
                &mut self.bw_primary
            } else {
                &mut self.bw_alt
            };
            bw.reset_riff_vp8l();
            Self::write_vp8l_header(bw, width, height, has_alpha);

            // Transform 0 (optional): SubtractGreen (type 2, 0 payload bits).
            if use_subtract_green {
                bw.put_bits(1, 1);
                bw.put_bits(2, 2);
            }

            // Transform 1: Predictor (type 0).
            bw.put_bits(1, 1);
            bw.put_bits(0, 2);
            bw.put_bits(size_bits - 2, 3);
            let pw = subsample_size(width, size_bits);
            let ph = subsample_size(height, size_bits);
            Self::write_sub_image_stream(
                bw,
                &self.pred_modes,
                pw,
                ph,
                &mut self.lz77,
                &mut self.sub_raw_tokens,
                &mut self.sub_group,
                &mut self.huff_scratch,
                &mut self.sub_plane_mapper,
            );

            // Transform 2 (optional): CrossColor (type 1).
            if use_cc {
                bw.put_bits(1, 1);
                bw.put_bits(1, 2);
                bw.put_bits(cc_bits - 2, 3);
                let cw = subsample_size(width, cc_bits);
                let ch = subsample_size(height, cc_bits);
                Self::write_sub_image_stream(
                    bw,
                    &self.cc_codes,
                    cw,
                    ch,
                    &mut self.lz77,
                    &mut self.sub_raw_tokens,
                    &mut self.sub_group,
                    &mut self.huff_scratch,
                    &mut self.sub_plane_mapper,
                );
            }

            // End of transforms.
            bw.put_bits(0, 1);
        }

        // LZ77 + automatic color-cache sizing using actual pixel literal-bit estimate.
        let lit_est = estimate_literal_bits(&self.pred_pixels, has_alpha);
        let mcfg = match_config_for(total, effort, lit_est);
        self.lz77
            .find_matches(&self.pred_pixels, width, mcfg, &mut self.raw_tokens);
        let cache_candidates: &[u32] = if effort == 0 {
            &[0, 6]
        } else if total <= 8192 {
            if effort >= 5 {
                &[0, 4, 5, 6, 7, 8]
            } else if effort >= 4 {
                &[0, 4, 6, 8]
            } else {
                &[0, 5, 7]
            }
        } else if effort >= 4 {
            &[0, 5, 6, 7, 8, 9, 10]
        } else {
            &[0, 6, 8, 9]
        };

        let cache_bits = self.lz77.apply_best_color_cache(
            &self.pred_pixels,
            width,
            true,
            has_alpha,
            cache_candidates,
            &self.raw_tokens,
            &mut self.final_tokens,
        );

        // 2-pass cost-modeled optimal DP on small tiles at effort >= 4.
        if effort >= 4 && total <= 8192 && self.final_tokens.len() > 16 {
            self.plane_mapper.prepare(width);
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1 << cache_bits } else { 0 };
            self.groups[0].reset_hists(green_alpha);
            for &tok in &self.final_tokens {
                self.groups[0].add_token(tok, &self.plane_mapper);
            }
            self.groups[0].build_codes(&mut self.huff_scratch);
            let dp_chain = if effort >= 6 {
                32
            } else if effort >= 5 {
                16
            } else {
                8
            };
            self.lz77.optimal_dp_small(
                &self.pred_pixels,
                width,
                true,
                cache_bits,
                &self.groups[0].green,
                &self.groups[0].red,
                &self.groups[0].blue,
                &self.groups[0].alpha,
                &self.groups[0].dist,
                dp_chain,
                &mut self.final_tokens,
            );
        }

        self.write_main_image_stream(into_primary, width, height, has_alpha, false, cache_bits, effort);
        Ok(())
    }

    /// Encodes `orig_pixels` without Predictor (either raw `Direct` or `SubtractGreen`-only),
    /// excelling on crisp anti-aliased Retina text tiles and small `DELTA` glyph sub-rects where
    /// Predictor doubles edge-residual ranges and adds transform-map header overhead.
    fn encode_direct_candidate(
        &mut self,
        width: usize,
        height: usize,
        has_alpha: bool,
        use_subtract_green: bool,
        effort: u8,
        into_primary: bool,
    ) -> Result<()> {
        let total = width * height;
        self.work_pixels.clear();
        self.work_pixels.extend_from_slice(&self.orig_pixels);
        if use_subtract_green {
            simd_vp8l_enc::forward_subtract_green(&mut self.work_pixels);
        }

        {
            let bw = if into_primary {
                &mut self.bw_primary
            } else {
                &mut self.bw_alt
            };
            bw.reset_riff_vp8l();
            Self::write_vp8l_header(bw, width, height, has_alpha);
            if use_subtract_green {
                bw.put_bits(1, 1);
                bw.put_bits(2, 2); // SubtractGreen (0 payload bits)
            }
            bw.put_bits(0, 1); // end of transforms
        }

        let lit_est = estimate_literal_bits(&self.work_pixels, has_alpha);
        let mcfg = match_config_for(total, effort, lit_est);
        self.lz77
            .find_matches(&self.work_pixels, width, mcfg, &mut self.raw_tokens);
        let cache_candidates: &[u32] = if total <= 8192 {
            if effort >= 5 {
                &[0, 4, 5, 6, 7, 8]
            } else if effort >= 4 {
                &[0, 4, 6, 8]
            } else {
                &[0, 5, 7]
            }
        } else if effort >= 4 {
            &[0, 5, 6, 7, 8, 9, 10]
        } else {
            &[0, 6, 8, 9]
        };
        let cache_bits = self.lz77.apply_best_color_cache(
            &self.work_pixels,
            width,
            true,
            has_alpha,
            cache_candidates,
            &self.raw_tokens,
            &mut self.final_tokens,
        );

        if effort >= 4 && total <= 8192 && self.final_tokens.len() > 16 {
            self.plane_mapper.prepare(width);
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1 << cache_bits } else { 0 };
            self.groups[0].reset_hists(green_alpha);
            for &tok in &self.final_tokens {
                self.groups[0].add_token(tok, &self.plane_mapper);
            }
            self.groups[0].build_codes(&mut self.huff_scratch);
            let dp_chain = if effort >= 6 {
                32
            } else if effort >= 5 {
                16
            } else {
                8
            };
            self.lz77.optimal_dp_small(
                &self.work_pixels,
                width,
                true,
                cache_bits,
                &self.groups[0].green,
                &self.groups[0].red,
                &self.groups[0].blue,
                &self.groups[0].alpha,
                &self.groups[0].dist,
                dp_chain,
                &mut self.final_tokens,
            );
        }

        self.write_main_image_stream(into_primary, width, height, has_alpha, false, cache_bits, effort);
        Ok(())
    }

    /// Writes a non-top-level sub-image (transform or meta-Huffman entropy image):
    /// `use_color_cache = 0`, 5 Huffman tables, and encoded tokens (`allow_2d = true`).
    #[allow(clippy::too_many_arguments)]
    fn write_sub_image_stream(
        bw: &mut BitWriter,
        pixels: &[u32],
        width: usize,
        height: usize,
        lz77: &mut Lz77Scratch,
        sub_tokens: &mut Vec<u64>,
        sub_group: &mut EncGroup,
        huff_scratch: &mut HuffEncScratch,
        mapper: &mut PlaneCodeMapper,
    ) {
        bw.put_bits(0, 1); // no color cache on small sub-images

        if pixels.len() >= 16 {
            let mcfg = MatchConfig {
                chain_limit: 8,
                max_window: 4096,
                lazy: false,
                allow_2d: true,
                lit_bits_est: 10,
            };
            lz77.find_matches(pixels, width, mcfg, sub_tokens);
        } else {
            sub_tokens.clear();
            for &p in pixels {
                sub_tokens.push(p as u64);
            }
        }

        mapper.prepare(width);
        sub_group.reset_hists(NUM_LITERAL_CODES + NUM_LENGTH_CODES);
        for &tok in sub_tokens.iter() {
            sub_group.add_token(tok, mapper);
        }
        sub_group.build_codes(huff_scratch);
        sub_group.write_headers(bw, huff_scratch);
        if sub_group.alpha.active_count > 1 {
            for &tok in sub_tokens.iter() {
                sub_group.write_token::<true>(bw, tok, mapper);
            }
        } else {
            for &tok in sub_tokens.iter() {
                sub_group.write_token::<false>(bw, tok, mapper);
            }
        }
        let _ = height;
    }

    /// Writes the top-level image stream (`color_cache`, optional `meta-Huffman`, Huffman
    /// tables, and all tokens from `self.final_tokens`).
    #[allow(clippy::too_many_arguments)]
    fn write_main_image_stream(
        &mut self,
        into_primary: bool,
        width: usize,
        height: usize,
        has_alpha: bool,
        green_only: bool,
        cache_bits: u32,
        effort: u8,
    ) {
        let total = width * height;
        let cache_size = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
        let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
        self.plane_mapper.prepare(width);

        // Try lightweight spatial meta-Huffman on large images / keyframe stripes.
        let use_meta = (effort >= 1 && total > 8192 && width >= 64 && height >= 32)
            || (effort == 0 && total >= 65_536 && width >= 128 && height >= 64);
        if use_meta {
            let huff_bits: u32 = if effort == 0 {
                6
            } else if effort >= 4 && total <= 524_288 {
                4
            } else {
                5
            };
            let kmeans_iters = if effort >= 4 && total <= 2_000_000 {
                2usize
            } else if effort >= 1 {
                1usize
            } else {
                0usize
            };
            if let Some(num_groups) =
                self.try_build_meta_huffman(width, height, huff_bits, green_alpha, has_alpha, kmeans_iters)
            {
                let hw = subsample_size(width, huff_bits);
                let hh = subsample_size(height, huff_bits);
                let bw = if into_primary {
                    &mut self.bw_primary
                } else {
                    &mut self.bw_alt
                };
                if cache_bits > 0 {
                    bw.put_bits(1, 1);
                    bw.put_bits(cache_bits, 4);
                } else {
                    bw.put_bits(0, 1);
                }
                bw.put_bits(1, 1); // use_meta_prefix = 1
                bw.put_bits(huff_bits - 2, 3);
                Self::write_sub_image_stream(
                    bw,
                    &self.huff_image[..hw * hh],
                    hw,
                    hh,
                    &mut self.lz77,
                    &mut self.sub_raw_tokens,
                    &mut self.sub_group,
                    &mut self.huff_scratch,
                    &mut self.sub_plane_mapper,
                );
                let mut any_alpha_tree = false;
                for g in 0..num_groups {
                    self.groups[g].build_codes(&mut self.huff_scratch);
                    self.groups[g].write_headers(bw, &mut self.huff_scratch);
                    if self.groups[g].alpha.active_count > 1 {
                        any_alpha_tree = true;
                    }
                }
                let mut x = 0usize;
                let mut y = 0usize;
                if any_alpha_tree {
                    for &tok in &self.final_tokens {
                        let gidx = ((self.huff_image[(y >> huff_bits) * hw + (x >> huff_bits)] >> 8) & 0xFFFF) as usize;
                        self.groups[gidx].write_token::<true>(bw, tok, &self.plane_mapper);
                        let adv = if is_literal(tok) || is_cache(tok) {
                            1
                        } else {
                            copy_len(tok)
                        };
                        x += adv;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                    }
                } else {
                    for &tok in &self.final_tokens {
                        let gidx = ((self.huff_image[(y >> huff_bits) * hw + (x >> huff_bits)] >> 8) & 0xFFFF) as usize;
                        self.groups[gidx].write_token::<false>(bw, tok, &self.plane_mapper);
                        let adv = if is_literal(tok) || is_cache(tok) {
                            1
                        } else {
                            copy_len(tok)
                        };
                        x += adv;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                    }
                }
                return;
            }
        }

        // Single-group main stream.
        if green_only {
            self.groups[0].reset_hists_mode(green_alpha, true, false);
            for &tok in &self.final_tokens {
                self.groups[0].add_token_green_only(tok, &self.plane_mapper);
            }
            self.groups[0].build_codes_green_only(&mut self.huff_scratch);
        } else if !has_alpha {
            self.groups[0].reset_hists_mode(green_alpha, false, false);
            let mut alpha_sym = 0xFFu16;
            for &tok in &self.final_tokens {
                if is_literal(tok) {
                    let p = tok as u32;
                    alpha_sym = ((p >> 24) & 0xFF) as u16;
                    self.groups[0].hist_g[((p >> 8) & 0xFF) as usize] += 1;
                    self.groups[0].hist_r[((p >> 16) & 0xFF) as usize] += 1;
                    self.groups[0].hist_b[(p & 0xFF) as usize] += 1;
                } else if is_cache(tok) {
                    self.groups[0].hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok)] += 1;
                } else {
                    let l = copy_len(tok);
                    let d = copy_dist(tok);
                    let pcode = self.plane_mapper.map(d);
                    let (lcode, _, _) = prefix_encode(l);
                    let (dcode, _, _) = prefix_encode(pcode);
                    self.groups[0].hist_g[NUM_LITERAL_CODES + lcode] += 1;
                    self.groups[0].hist_d[dcode] += 1;
                }
            }
            // Note: Predictor residuals of opaque images have `alpha == 0` except pixel (0,0) which
            // has `alpha = 0xFF - 0xFF = 0`! Only non-Predictor opaque images have `alpha == 0xFF`.
            // Wait: if pixel (0,0) in Direct/SubGreen is 0xFF and all others are 0xFF, `alpha_sym`
            // is exact; if Predictor had `0x00` everywhere, `alpha_sym` is `0`! Verify via fallback
            // only if `has_alpha` was false — wait: Predictor row 0 / col 0 opaque residuals are ALWAYS 0:
            // (0,0): 0xFF - ARGB_BLACK(0xFF) = 0; row 0: 0xFF - 0xFF = 0; col 0: 0xFF - 0xFF = 0;
            // all 14 predictors of 0xFF neighbors give 0xFF (except mode 0 = ARGB_BLACK = 0xFF) -> 0!
            self.groups[0].build_codes_opaque(&mut self.huff_scratch, alpha_sym);
        } else {
            self.groups[0].reset_hists(green_alpha);
            for &tok in &self.final_tokens {
                self.groups[0].add_token(tok, &self.plane_mapper);
            }
            self.groups[0].build_codes(&mut self.huff_scratch);
        }

        let bw = if into_primary {
            &mut self.bw_primary
        } else {
            &mut self.bw_alt
        };
        if cache_bits > 0 {
            bw.put_bits(1, 1);
            bw.put_bits(cache_bits, 4);
        } else {
            bw.put_bits(0, 1);
        }
        bw.put_bits(0, 1); // use_meta_prefix = 0
        self.groups[0].write_headers(bw, &mut self.huff_scratch);
        if green_only {
            for &tok in &self.final_tokens {
                self.groups[0].write_token_green_only(bw, tok, &self.plane_mapper);
            }
        } else if self.groups[0].alpha.active_count > 1 {
            for &tok in &self.final_tokens {
                self.groups[0].write_token::<true>(bw, tok, &self.plane_mapper);
            }
        } else {
            for &tok in &self.final_tokens {
                self.groups[0].write_token::<false>(bw, tok, &self.plane_mapper);
            }
        }
    }

    /// Fast O(N) spatial meta-Huffman clustering for large keyframe stripes:
    /// 1. Summarizes each `(1 << huff_bits)^2` block into a 16-bucket semantic signature
    ///    `(copy_ratio_tier x residual_magnitude_tier)`.
    /// 2. Builds exact channel histograms only for the `<= 16` buckets.
    /// 3. Greedily merges bucket pairs whenever merging lowers total bit cost (data + header).
    /// 4. Returns `Some(num_groups)` (and populates `self.huff_image` + `self.groups[0..num_groups]`)
    ///    only if multi-group strictly saves `> 2048` bits over a single global group.
    fn try_build_meta_huffman(
        &mut self,
        width: usize,
        height: usize,
        huff_bits: u32,
        green_alpha: usize,
        has_alpha: bool,
        kmeans_iters: usize,
    ) -> Option<usize> {
        let hw = subsample_size(width, huff_bits);
        let hh = subsample_size(height, huff_bits);
        let n_blocks = hw * hh;
        if n_blocks < 4 {
            return None;
        }

        self.blk_stats.clear();
        self.blk_stats.resize(n_blocks, [0; 5]);
        // blk_stats[b] = [total_tokens, copy_tokens, cache_tokens, sum_abs_g, sum_abs_rb]
        let mut x = 0usize;
        let mut y = 0usize;
        for &tok in &self.final_tokens {
            let b = (y >> huff_bits) * hw + (x >> huff_bits);
            let st = &mut self.blk_stats[b];
            st[0] += 1;
            let adv = if is_literal(tok) {
                let p = tok as u32;
                let g = ((p >> 8) as u8 as i8 as i32).unsigned_abs();
                let r = ((p >> 16) as u8 as i8 as i32).unsigned_abs();
                let bl = (p as u8 as i8 as i32).unsigned_abs();
                st[3] += g;
                st[4] += r + bl;
                1
            } else if is_cache(tok) {
                st[2] += 1;
                1
            } else {
                st[1] += 1;
                copy_len(tok)
            };
            x += adv;
            while x >= width {
                x -= width;
                y += 1;
            }
        }

        // Quantize each block into one of 32 semantic buckets:
        // `(copy/cache tier [0..4]) x (green residual tier [0..4]) x (chroma vs grayscale [0..2])`.
        self.blk_bucket.clear();
        self.blk_bucket.resize(n_blocks, 0);
        let mut bucket_nonempty = [false; MAX_META_GROUPS];
        for b in 0..n_blocks {
            let st = self.blk_stats[b];
            let tot = st[0].max(1);
            let lits = tot.saturating_sub(st[1] + st[2]);
            let copy_tier = if st[1] * 4 >= tot * 3 {
                3usize
            } else if st[1] * 3 >= tot {
                2
            } else if st[2] * 3 >= tot {
                1
            } else {
                0
            };
            let mean_g = st[3].checked_div(lits).unwrap_or(0);
            let mean_rb = (st[4] >> 1).checked_div(lits).unwrap_or(0);
            let mean_res = mean_g + mean_rb;
            let mag_tier = if mean_res <= 2 {
                0usize
            } else if mean_res <= 8 {
                1
            } else if mean_res <= 24 {
                2
            } else {
                3
            };
            let chroma_bit = usize::from(mean_rb > (mean_g >> 1) + 2);
            let bucket = (copy_tier << 3) | (mag_tier << 1) | chroma_bit;
            self.blk_bucket[b] = bucket as u8;
            bucket_nonempty[bucket] = true;
        }

        // Accumulate exact channel histograms for each of the <= 32 buckets.
        for group in self.groups.iter_mut().take(MAX_META_GROUPS) {
            group.reset_hists(green_alpha);
        }
        x = 0;
        y = 0;
        for &tok in &self.final_tokens {
            let b = (y >> huff_bits) * hw + (x >> huff_bits);
            let bucket = self.blk_bucket[b] as usize;
            self.groups[bucket].add_token(tok, &self.plane_mapper);
            let adv = if is_literal(tok) || is_cache(tok) {
                1
            } else {
                copy_len(tok)
            };
            x += adv;
            while x >= width {
                x -= width;
                y += 1;
            }
        }

        // Compute single-group baseline cost.
        let mut single_group_cost = 0.0f64;
        {
            self.merge_scratch_g.clear();
            self.merge_scratch_g.resize(green_alpha, 0);
            self.merge_scratch_r.fill(0);
            self.merge_scratch_b.fill(0);
            self.merge_scratch_a.fill(0);
            self.merge_scratch_d.fill(0);
            for g in 0..MAX_META_GROUPS {
                if !bucket_nonempty[g] {
                    continue;
                }
                for (a, &b) in self.merge_scratch_g.iter_mut().zip(self.groups[g].hist_g.iter()) {
                    *a += b;
                }
                for i in 0..256 {
                    self.merge_scratch_r[i] += self.groups[g].hist_r[i];
                    self.merge_scratch_b[i] += self.groups[g].hist_b[i];
                    self.merge_scratch_a[i] += self.groups[g].hist_a[i];
                }
                for i in 0..NUM_DISTANCE_CODES {
                    self.merge_scratch_d[i] += self.groups[g].hist_d[i];
                }
            }
            single_group_cost += histogram_bit_cost(&self.merge_scratch_g)
                + histogram_bit_cost(&self.merge_scratch_r)
                + histogram_bit_cost(&self.merge_scratch_b)
                + histogram_bit_cost(&self.merge_scratch_d);
            if has_alpha {
                single_group_cost += histogram_bit_cost(&self.merge_scratch_a);
            }
        }

        // Track active bucket -> merged leader mapping and costs.
        let mut active = bucket_nonempty;
        let mut group_cost = [0.0f64; MAX_META_GROUPS];
        for g in 0..MAX_META_GROUPS {
            if active[g] {
                group_cost[g] = self.groups[g].est_bit_cost(has_alpha);
            }
        }
        let mut remap = [0u8; MAX_META_GROUPS];
        for (i, slot) in remap.iter_mut().enumerate() {
            *slot = i as u8;
        }

        // Precompute upper-triangle pairwise merge gains once (`O(K^2)`), then update only
        // the `O(K)` pairs touching the merged leader on each step (`O(K^2)` total instead of `O(K^3)`).
        let mut pair_gain = [[f64::NEG_INFINITY; MAX_META_GROUPS]; MAX_META_GROUPS];
        let mut pair_merged = [[0.0f64; MAX_META_GROUPS]; MAX_META_GROUPS];
        for i in 0..MAX_META_GROUPS {
            if !active[i] {
                continue;
            }
            for j in (i + 1)..MAX_META_GROUPS {
                if !active[j] {
                    continue;
                }
                let merged = self.groups[i].est_merged_bit_cost(&self.groups[j], has_alpha);
                pair_merged[i][j] = merged;
                pair_gain[i][j] = (group_cost[i] + group_cost[j]) - merged;
            }
        }

        // Greedily merge any pair of buckets whose merged cost beats keeping them separate.
        loop {
            let mut best_gain = 0.0f64;
            let mut best_pair = (0usize, 0usize);
            let mut best_merged_cost = 0.0f64;

            for i in 0..MAX_META_GROUPS {
                if !active[i] {
                    continue;
                }
                for j in (i + 1)..MAX_META_GROUPS {
                    if !active[j] {
                        continue;
                    }
                    let gain = pair_gain[i][j];
                    if gain > best_gain {
                        best_gain = gain;
                        best_pair = (i, j);
                        best_merged_cost = pair_merged[i][j];
                    }
                }
            }

            if best_gain <= 0.0 {
                break;
            }
            let (i, j) = best_pair;
            let (lo, hi) = self.groups.split_at_mut(j);
            lo[i].merge_from(&hi[0]);
            active[j] = false;
            group_cost[i] = best_merged_cost;
            for r in &mut remap {
                if *r == j as u8 {
                    *r = i as u8;
                }
            }
            // Recompute only pairs involving the updated leader `i`.
            for (k, &is_act) in active.iter().enumerate() {
                if !is_act || k == i {
                    continue;
                }
                let (lo_idx, hi_idx) = if k < i { (k, i) } else { (i, k) };
                let merged = self.groups[lo_idx].est_merged_bit_cost(&self.groups[hi_idx], has_alpha);
                pair_merged[lo_idx][hi_idx] = merged;
                pair_gain[lo_idx][hi_idx] = (group_cost[lo_idx] + group_cost[hi_idx]) - merged;
            }
        }

        // Compact active groups into `0..num_groups`.
        let mut dense_id = [0u8; MAX_META_GROUPS];
        let mut num_groups = 0usize;
        let mut total_multi_cost = 0.0f64;
        for g in 0..MAX_META_GROUPS {
            if active[g] {
                if g != num_groups {
                    self.groups.swap(g, num_groups);
                }
                dense_id[g] = num_groups as u8;
                total_multi_cost += group_cost[g];
                num_groups += 1;
            }
        }
        if num_groups <= 1 {
            return None;
        }
        for b in 0..n_blocks {
            self.blk_bucket[b] = dense_id[remap[self.blk_bucket[b] as usize] as usize];
        }

        // Exact k-means block reassignment (1..2 iterations, early-exiting when converged) with
        // light left-neighbor RLE hysteresis (-3 bits) + post-k-means greedy merge pass.
        if kmeans_iters > 0 && num_groups <= 24 {
            #[inline(always)]
            fn sym_bits(code: &HuffEncCode, sym: usize) -> u32 {
                if code.active_count <= 1 {
                    if code.active_count == 1 && sym == code.sym0 as usize {
                        0
                    } else {
                        20
                    }
                } else {
                    let l = code.lengths[sym] as u32;
                    if l > 0 { l } else { 20 }
                }
            }

            let flush_row = |by: usize,
                             hw: usize,
                             num_groups: usize,
                             row_costs: &mut [u32],
                             has_tok: &mut [bool],
                             blk_bucket: &mut [u8],
                             moved: &mut usize| {
                let base = by * hw;
                let mut prev_g = blk_bucket[base] as usize;
                for bx in 0..hw {
                    if has_tok[bx] {
                        let off = bx * num_groups;
                        let mut best_g = 0usize;
                        let mut best_c = row_costs[off].saturating_sub(if prev_g == 0 { 3 } else { 0 });
                        for g in 1..num_groups {
                            let c = row_costs[off + g].saturating_sub(if prev_g == g { 3 } else { 0 });
                            if c < best_c {
                                best_c = c;
                                best_g = g;
                            }
                        }
                        if blk_bucket[base + bx] != best_g as u8 {
                            *moved += 1;
                            blk_bucket[base + bx] = best_g as u8;
                        }
                        prev_g = best_g;
                    } else {
                        // Empty block (covered by earlier copy): inherit left neighbor for better RLE.
                        blk_bucket[base + bx] = prev_g as u8;
                    }
                }
                row_costs.fill(0);
                has_tok.fill(false);
            };

            for iter in 0..kmeans_iters {
                for g in 0..num_groups {
                    self.groups[g].build_codes(&mut self.huff_scratch);
                }
                let row_slots = hw * num_groups;
                self.row_group_costs.clear();
                self.row_group_costs.resize(row_slots, 0);
                self.row_blk_has_tok.clear();
                self.row_blk_has_tok.resize(hw, false);

                let mut moved = 0usize;
                let mut cur_by = 0usize;
                x = 0;
                y = 0;
                for &tok in &self.final_tokens {
                    let by = y >> huff_bits;
                    if by != cur_by {
                        flush_row(
                            cur_by,
                            hw,
                            num_groups,
                            &mut self.row_group_costs,
                            &mut self.row_blk_has_tok,
                            &mut self.blk_bucket,
                            &mut moved,
                        );
                        cur_by = by;
                    }
                    let bx = x >> huff_bits;
                    self.row_blk_has_tok[bx] = true;
                    let off = bx * num_groups;
                    let adv = if is_literal(tok) {
                        let p = tok as u32;
                        let gs = ((p >> 8) & 0xFF) as usize;
                        let rs = ((p >> 16) & 0xFF) as usize;
                        let bs = (p & 0xFF) as usize;
                        let as_ = ((p >> 24) & 0xFF) as usize;
                        for g in 0..num_groups {
                            let grp = &self.groups[g];
                            let mut c = sym_bits(&grp.green, gs) + sym_bits(&grp.red, rs) + sym_bits(&grp.blue, bs);
                            if has_alpha {
                                c += sym_bits(&grp.alpha, as_);
                            }
                            self.row_group_costs[off + g] += c;
                        }
                        1
                    } else if is_cache(tok) {
                        let gs = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_idx(tok);
                        for g in 0..num_groups {
                            self.row_group_costs[off + g] += sym_bits(&self.groups[g].green, gs);
                        }
                        1
                    } else {
                        let l = copy_len(tok);
                        let d = copy_dist(tok);
                        let pcode = self.plane_mapper.map(d);
                        let (lcode, _, _) = prefix_encode(l);
                        let (dcode, _, _) = prefix_encode(pcode);
                        let gs = NUM_LITERAL_CODES + lcode;
                        for g in 0..num_groups {
                            let grp = &self.groups[g];
                            self.row_group_costs[off + g] += sym_bits(&grp.green, gs) + sym_bits(&grp.dist, dcode);
                        }
                        l
                    };
                    x += adv;
                    while x >= width {
                        x -= width;
                        y += 1;
                    }
                }
                flush_row(
                    cur_by,
                    hw,
                    num_groups,
                    &mut self.row_group_costs,
                    &mut self.row_blk_has_tok,
                    &mut self.blk_bucket,
                    &mut moved,
                );

                // Re-accumulate exact histograms after reassignment and compact any emptied groups.
                for group in self.groups.iter_mut().take(num_groups) {
                    group.reset_hists(green_alpha);
                }
                let mut used = [false; MAX_META_GROUPS];
                x = 0;
                y = 0;
                for &tok in &self.final_tokens {
                    let b = (y >> huff_bits) * hw + (x >> huff_bits);
                    let g = self.blk_bucket[b] as usize;
                    self.groups[g].add_token(tok, &self.plane_mapper);
                    used[g] = true;
                    let adv = if is_literal(tok) || is_cache(tok) {
                        1
                    } else {
                        copy_len(tok)
                    };
                    x += adv;
                    while x >= width {
                        x -= width;
                        y += 1;
                    }
                }
                let mut new_num = 0usize;
                let mut compact = [0u8; MAX_META_GROUPS];
                total_multi_cost = 0.0;
                for g in 0..num_groups {
                    if used[g] {
                        if g != new_num {
                            self.groups.swap(g, new_num);
                        }
                        compact[g] = new_num as u8;
                        group_cost[new_num] = self.groups[new_num].est_bit_cost(has_alpha);
                        total_multi_cost += group_cost[new_num];
                        new_num += 1;
                    }
                }
                num_groups = new_num;
                if num_groups <= 1 {
                    return None;
                }
                for slot in self.blk_bucket.iter_mut().take(n_blocks) {
                    let old = *slot as usize;
                    *slot = if used[old] { compact[old] } else { 0 };
                }
                if iter + 1 < kmeans_iters && moved * 50 <= n_blocks {
                    break;
                }
            }

            // Post-k-means greedy merge pass: collapse any pair of refined groups whose
            // combined histogram + header cost strictly beats keeping them separate.
            let mut active2 = [false; MAX_META_GROUPS];
            let mut remap2 = [0u8; MAX_META_GROUPS];
            for g in 0..num_groups {
                active2[g] = true;
                remap2[g] = g as u8;
            }
            for i in 0..num_groups {
                for j in (i + 1)..num_groups {
                    let merged = self.groups[i].est_merged_bit_cost(&self.groups[j], has_alpha);
                    pair_merged[i][j] = merged;
                    pair_gain[i][j] = (group_cost[i] + group_cost[j]) - merged;
                }
            }
            let mut any_merged = false;
            loop {
                let mut best_gain = 0.0f64;
                let mut best_pair = (0usize, 0usize);
                let mut best_merged_cost = 0.0f64;
                for i in 0..num_groups {
                    if !active2[i] {
                        continue;
                    }
                    for j in (i + 1)..num_groups {
                        if !active2[j] {
                            continue;
                        }
                        let gain = pair_gain[i][j];
                        if gain > best_gain {
                            best_gain = gain;
                            best_pair = (i, j);
                            best_merged_cost = pair_merged[i][j];
                        }
                    }
                }
                if best_gain <= 0.0 {
                    break;
                }
                any_merged = true;
                let (i, j) = best_pair;
                let (lo, hi) = self.groups.split_at_mut(j);
                lo[i].merge_from(&hi[0]);
                active2[j] = false;
                group_cost[i] = best_merged_cost;
                for r in remap2.iter_mut().take(num_groups) {
                    if *r == j as u8 {
                        *r = i as u8;
                    }
                }
                for (k, &is_act) in active2.iter().enumerate().take(num_groups) {
                    if !is_act || k == i {
                        continue;
                    }
                    let (lo_idx, hi_idx) = if k < i { (k, i) } else { (i, k) };
                    let merged = self.groups[lo_idx].est_merged_bit_cost(&self.groups[hi_idx], has_alpha);
                    pair_merged[lo_idx][hi_idx] = merged;
                    pair_gain[lo_idx][hi_idx] = (group_cost[lo_idx] + group_cost[hi_idx]) - merged;
                }
            }
            if any_merged {
                let mut dense2 = [0u8; MAX_META_GROUPS];
                let mut final_groups = 0usize;
                total_multi_cost = 0.0;
                for g in 0..num_groups {
                    if active2[g] {
                        if g != final_groups {
                            self.groups.swap(g, final_groups);
                        }
                        dense2[g] = final_groups as u8;
                        total_multi_cost += group_cost[g];
                        final_groups += 1;
                    }
                }
                num_groups = final_groups;
                if num_groups <= 1 {
                    return None;
                }
                for slot in self.blk_bucket.iter_mut().take(n_blocks) {
                    *slot = dense2[remap2[*slot as usize] as usize];
                }
            }
        }

        // Account for the entropy sub-image header + map bits (~3 bits/block + 256 bits).
        let meta_overhead = (n_blocks as f64) * 3.0 + 256.0;
        if total_multi_cost + meta_overhead + 256.0 >= single_group_cost {
            return None;
        }

        self.huff_image.clear();
        self.huff_image.resize(n_blocks, 0);
        for b in 0..n_blocks {
            self.huff_image[b] = (self.blk_bucket[b] as u32) << 8;
        }
        Some(num_groups)
    }
}

/// Maps `(total_pixels, effort, lit_bits_est)` to LZ77 matcher configuration.
#[inline]
fn match_config_for(total: usize, effort: u8, lit_bits_est: u32) -> MatchConfig {
    let max_window = if total <= 8192 {
        total
    } else if effort == 0 {
        1 << 17 // 128K pixels (~25 rows of 5K)
    } else if effort <= 2 {
        1 << 19 // 512K pixels (~100 rows of 5K = 2+ lines of Retina text)
    } else {
        MAX_WINDOW_DIST // full RFC 9649 1M-pixel window (~204 rows of 5K)
    };
    let (chain_limit, lazy) = if total <= 8192 && effort >= 4 {
        // Pass 2 (`optimal_dp_small`) replaces Pass 1's tokens with the globally optimal DP parse,
        // so Pass 1 only needs a fast non-lazy match pass to seed Pass 1 Huffman bit lengths and
        // color-cache sizing.
        (6, false)
    } else {
        match effort {
            0 => (4, false),
            1 => (8, false),
            2..=3 => (16, true),
            4..=5 => (24, true),
            _ => (48, true),
        }
    };
    MatchConfig {
        chain_limit,
        max_window,
        lazy,
        allow_2d: true,
        lit_bits_est,
    }
}

/// Helper returning the minimum output buffer length (`RIFF_VP8L_HEADER_LEN`).
#[inline]
pub const fn min_vp8l_output_bytes() -> usize {
    RIFF_VP8L_HEADER_LEN + 12
}
