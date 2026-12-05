//! Forward VP8L image transforms for encoding (RFC 9649 §3.4):
//! - Color Indexing (fast generation-stamped palette detection, smart ordering, 1/2/4-bit packing)
//! - Subtract Green
//! - Predictor (14-mode per-block selection with wrapped-signed SAD pre-screening + incremental entropy)
//! - Cross-Color (analytical 2x2 least-squares multiplier estimation + entropy gate)
//!
//! All functions in this module are pure safe Rust (`#![forbid(unsafe_code)]`) and
//! reuse caller-owned scratch buffers (`INV-7`).

#![forbid(unsafe_code)]

use crate::simd_vp8l_enc;
use crate::vp8l_huffman_enc::{histogram_entropy_bits, histogram_entropy_bits_u16, histogram_xlogx_delta_u16};
use crate::vp8l_transforms::{ARGB_BLACK, predict_pixel, subsample_size};

/// Component-wise wrapping subtraction `a - b` modulo 256 per ARGB channel.
/// Exact inverse of `vp8l_transforms::add_pixels`: `add_pixels(sub_pixels(a, b), b) == a`.
#[inline(always)]
pub fn sub_pixels(a: u32, b: u32) -> u32 {
    let ag = ((a & 0xFF00_FF00) | 0x0001_0000).wrapping_sub(b & 0xFF00_FF00) & 0xFF00_FF00;
    let rb = ((a & 0x00FF_00FF) | 0x0100_0100).wrapping_sub(b & 0x00FF_00FF) & 0x00FF_00FF;
    ag | rb
}

#[inline(always)]
fn color_transform_delta(t: i8, c: u8) -> u8 {
    (((t as i32) * (c as i8 as i32)) >> 5) as u8
}

/// Forward Subtract-Green transform (`R -= G`, `B -= G` mod 256).
/// Exact inverse of `vp8l_transforms::inverse_subtract_green`.
#[inline]
pub fn forward_subtract_green_scalar(pixels: &mut [u32]) {
    for px in pixels.iter_mut() {
        let p = *px;
        let g = (p >> 8) & 0xFF;
        let r = ((p >> 16) & 0xFF).wrapping_sub(g) & 0xFF;
        let b = (p & 0xFF).wrapping_sub(g) & 0xFF;
        *px = (p & 0xFF00_FF00) | (r << 16) | b;
    }
}

/// Returns `true` if any pixel has `alpha != 0xFF`.
#[inline]
pub fn has_non_opaque_alpha_scalar(pixels: &[u32]) -> bool {
    let mut acc = 0xFF00_0000u32;
    for &p in pixels {
        acc &= p;
    }
    (acc >> 24) != 0xFF
}

/// Reusable generation-stamped hash table for O(N) exact palette detection (`<= 256` colors)
/// with zero per-tile memset overhead.
pub struct PaletteDetector {
    keys: [u32; 1024],
    gens: [u32; 1024],
    vals: [u8; 1024],
    epoch: u32,
    pub colors: [u32; 256],
    pub counts: [u32; 256],
    /// Hash-table slot occupied by each discovered color `0..n` (avoids 1024-slot remap scan).
    used_slots: [u16; 256],
    /// Remapping table from initial insertion id -> sorted palette index.
    remap: [u8; 256],
}

impl Default for PaletteDetector {
    fn default() -> Self {
        Self {
            keys: [0; 1024],
            gens: [0; 1024],
            vals: [0; 1024],
            epoch: 0,
            colors: [0; 256],
            counts: [0; 256],
            used_slots: [0; 256],
            remap: [0; 256],
        }
    }
}

impl PaletteDetector {
    /// Scans `pixels` and returns `Some(num_colors)` if `pixels` contains at most
    /// `max_colors` (`<= 256`) distinct ARGB colors, populating `self.colors[..n]`
    /// and `self.counts[..n]`. Aborts immediately as soon as `num_colors > max_colors`.
    pub fn scan(&mut self, pixels: &[u32], max_colors: usize) -> Option<usize> {
        let limit = max_colors.min(256);
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.gens.fill(0);
            self.epoch = 1;
        }
        let g = self.epoch;
        let mut n = 0usize;
        let mut last_px = 0u32;
        let mut last_id = 0usize;
        let mut has_last = false;

        for &px in pixels {
            if has_last && px == last_px {
                self.counts[last_id] += 1;
                continue;
            }
            let mut slot = ((px.wrapping_mul(0x1e35_a7bd)) >> 22) as usize;
            loop {
                if self.gens[slot] != g {
                    if n >= limit {
                        return None;
                    }
                    self.gens[slot] = g;
                    self.keys[slot] = px;
                    self.vals[slot] = n as u8;
                    self.colors[n] = px;
                    self.counts[n] = 1;
                    self.used_slots[n] = slot as u16;
                    last_px = px;
                    last_id = n;
                    has_last = true;
                    n += 1;
                    break;
                }
                if self.keys[slot] == px {
                    let id = self.vals[slot] as usize;
                    self.counts[id] += 1;
                    last_px = px;
                    last_id = id;
                    has_last = true;
                    break;
                }
                slot = (slot + 1) & 1023;
            }
        }
        Some(n)
    }

    /// Sorts the detected `n` colors (`2..=256`) to minimize both delta-encoded palette
    /// size and packed index entropy, writing the sorted palette into `out_palette[..n]`
    /// and updating internal lookup slots to point directly to sorted indices.
    ///
    /// - `n <= 4`: sort descending by frequency (background = index `0` -> `0x00` runs in 1/2-bit packing).
    /// - `5..=256`: when `greedy_nn` is true, greedy nearest-neighbor L1 ARGB tour starting
    ///   from the most frequent color (keeps index 0 = background while minimizing delta palette bytes);
    ///   otherwise fast `(A, G, R, B)` lexicographic sort (with most-frequent moved to 0).
    pub fn sort_and_remap(&mut self, n: usize, greedy_nn: bool, out_palette: &mut Vec<u32>) {
        debug_assert!((2..=256).contains(&n));
        out_palette.clear();

        // Build ordering as indices into `self.colors[..n]`.
        let mut order = [0u8; 256];
        for (i, slot) in order[..n].iter_mut().enumerate() {
            *slot = i as u8;
        }

        if n <= 4 {
            order[..n].sort_unstable_by(|&a, &b| self.counts[b as usize].cmp(&self.counts[a as usize]));
        } else if !greedy_nn {
            // Fast sort for effort 0: put most frequent color first, sort rest by luminance/channel.
            let mut best_i = 0usize;
            for i in 1..n {
                if self.counts[i] > self.counts[best_i] {
                    best_i = i;
                }
            }
            order.swap(0, best_i);
            order[1..n].sort_unstable_by_key(|&id| {
                let c = self.colors[id as usize];
                let a = (c >> 24) & 0xFF;
                let r = (c >> 16) & 0xFF;
                let g = (c >> 8) & 0xFF;
                let b = c & 0xFF;
                let lum = (r * 3 + g * 6 + b) >> 2;
                (a, lum, g, r, b)
            });
        } else {
            // Greedy nearest-neighbor L1 ARGB tour starting at the most frequent color,
            // accelerated 4-colors-at-a-time via NEON/SSE2 on a contiguous color buffer.
            let mut work_colors = [0u32; 256];
            work_colors[..n].copy_from_slice(&self.colors[..n]);
            let mut best_i = 0usize;
            for i in 1..n {
                if self.counts[i] > self.counts[best_i] {
                    best_i = i;
                }
            }
            order.swap(0, best_i);
            work_colors.swap(0, best_i);
            for pos in 1..n {
                let prev = work_colors[pos - 1];
                let rel = simd_vp8l_enc::nearest_argb_l1(prev, &work_colors[pos..n]);
                let best_j = pos + rel;
                order.swap(pos, best_j);
                work_colors.swap(pos, best_j);
            }
        }

        for (new_idx, &old_id) in order[..n].iter().enumerate() {
            self.remap[old_id as usize] = new_idx as u8;
            out_palette.push(self.colors[old_id as usize]);
        }

        // Update only the `n` active hash slots (`O(n)` instead of scanning all 1024 slots).
        for old_id in 0..n {
            let slot = self.used_slots[old_id] as usize;
            self.vals[slot] = self.remap[old_id];
        }
    }

    #[inline(always)]
    fn lookup_index(&self, px: u32) -> u8 {
        let mut slot = ((px.wrapping_mul(0x1e35_a7bd)) >> 22) as usize;
        loop {
            if self.keys[slot] == px && self.gens[slot] == self.epoch {
                return self.vals[slot];
            }
            slot = (slot + 1) & 1023;
        }
    }

    /// Maps `pixels[0..width*height]` into indexed (and bit-packed when `num_colors <= 16`)
    /// green-channel pixels (`0x0000_GG00`), returning `(packed_width, width_bits)`.
    pub fn apply_color_indexing(
        &self,
        pixels: &[u32],
        width: usize,
        height: usize,
        num_colors: usize,
        palette: &[u32],
        out_indexed: &mut Vec<u32>,
    ) -> (usize, u32) {
        let width_bits: u32 = if num_colors <= 2 {
            3
        } else if num_colors <= 4 {
            2
        } else if num_colors <= 16 {
            1
        } else {
            0
        };
        let packed_w = subsample_size(width, width_bits);
        out_indexed.clear();
        out_indexed.resize(packed_w * height, 0);

        match width_bits {
            3 => {
                // 1-bit packing (2 colors, 8 pixels per u32): direct register compare against `palette[0]`,
                // zero hash probes!
                let c0 = palette[0];
                for y in 0..height {
                    let srow = &pixels[y * width..(y + 1) * width];
                    let drow = &mut out_indexed[y * packed_w..(y + 1) * packed_w];
                    let octs = width >> 3;
                    for (i, dst) in drow[..octs].iter_mut().enumerate() {
                        let base = i * 8;
                        let v = u32::from(srow[base] != c0)
                            | (u32::from(srow[base + 1] != c0) << 1)
                            | (u32::from(srow[base + 2] != c0) << 2)
                            | (u32::from(srow[base + 3] != c0) << 3)
                            | (u32::from(srow[base + 4] != c0) << 4)
                            | (u32::from(srow[base + 5] != c0) << 5)
                            | (u32::from(srow[base + 6] != c0) << 6)
                            | (u32::from(srow[base + 7] != c0) << 7);
                        *dst = v << 8;
                    }
                    let rem = width & 7;
                    if rem != 0 {
                        let mut v = 0u32;
                        for k in 0..rem {
                            v |= u32::from(srow[octs * 8 + k] != c0) << k;
                        }
                        drow[octs] = v << 8;
                    }
                }
                return (packed_w, width_bits);
            }
            2 => {
                // 2-bit packing (3..4 colors, 4 pixels per u32): direct register compare, zero hash probes!
                let c0 = palette[0];
                let c1 = palette[1];
                let c2 = palette[2];
                #[inline(always)]
                fn idx4(px: u32, c0: u32, c1: u32, c2: u32) -> u32 {
                    if px == c0 {
                        0
                    } else if px == c1 {
                        1
                    } else if px == c2 {
                        2
                    } else {
                        3
                    }
                }
                for y in 0..height {
                    let srow = &pixels[y * width..(y + 1) * width];
                    let drow = &mut out_indexed[y * packed_w..(y + 1) * packed_w];
                    let quads = width >> 2;
                    for (i, dst) in drow[..quads].iter_mut().enumerate() {
                        let base = i * 4;
                        let v = idx4(srow[base], c0, c1, c2)
                            | (idx4(srow[base + 1], c0, c1, c2) << 2)
                            | (idx4(srow[base + 2], c0, c1, c2) << 4)
                            | (idx4(srow[base + 3], c0, c1, c2) << 6);
                        *dst = v << 8;
                    }
                    let rem = width & 3;
                    if rem != 0 {
                        let mut v = 0u32;
                        for k in 0..rem {
                            v |= idx4(srow[quads * 4 + k], c0, c1, c2) << (k * 2);
                        }
                        drow[quads] = v << 8;
                    }
                }
                return (packed_w, width_bits);
            }
            _ => {}
        }

        let mut last_px = pixels[0];
        let mut last_idx = self.lookup_index(last_px);
        let mut map_px = |px: u32| -> u8 {
            if px == last_px {
                last_idx
            } else {
                last_px = px;
                last_idx = self.lookup_index(px);
                last_idx
            }
        };

        if width_bits == 0 {
            for (src, dst) in pixels.iter().zip(out_indexed.iter_mut()) {
                *dst = (map_px(*src) as u32) << 8;
            }
        } else {
            // 4-bit packing (2 pixels per u32).
            for y in 0..height {
                let srow = &pixels[y * width..(y + 1) * width];
                let drow = &mut out_indexed[y * packed_w..(y + 1) * packed_w];
                let pairs = width >> 1;
                for i in 0..pairs {
                    let lo = map_px(srow[i * 2]);
                    let hi = map_px(srow[i * 2 + 1]);
                    drow[i] = ((lo | (hi << 4)) as u32) << 8;
                }
                if (width & 1) != 0 {
                    drow[pairs] = (map_px(srow[width - 1]) as u32) << 8;
                }
            }
        }
        (packed_w, width_bits)
    }
}

/// Delta-encodes `palette` into `out_delta` matching RFC 9649 `ColorIndexing` sub-image format.
pub fn delta_encode_palette(palette: &[u32], out_delta: &mut Vec<u32>) {
    out_delta.clear();
    if palette.is_empty() {
        return;
    }
    out_delta.push(palette[0]);
    for i in 1..palette.len() {
        out_delta.push(sub_pixels(palette[i], palette[i - 1]));
    }
}

#[inline(always)]
fn argb_l1(a: u32, b: u32) -> u32 {
    let da = ((a >> 24) & 0xFF).abs_diff((b >> 24) & 0xFF);
    let dr = ((a >> 16) & 0xFF).abs_diff((b >> 16) & 0xFF);
    let dg = ((a >> 8) & 0xFF).abs_diff((b >> 8) & 0xFF);
    let db = (a & 0xFF).abs_diff(b & 0xFF);
    da + dr + dg + db
}

/// Scalar reference for `simd_vp8l_enc::nearest_argb_l1`.
pub fn nearest_argb_l1_scalar(target: u32, candidates: &[u32]) -> usize {
    let mut best_j = 0usize;
    let mut best_d = u32::MAX;
    for (j, &c) in candidates.iter().enumerate() {
        let d = argb_l1(target, c);
        if d < best_d {
            best_d = d;
            best_j = j;
        }
    }
    best_j
}

/// Reusable scratch for predictor mode selection and cross-color search (`INV-7`).
pub struct TransformSearchScratch {
    /// Accumulated per-channel residual histograms across previous blocks (incremental entropy).
    acc_hist: [[u32; 256]; 4],
    /// Candidate per-channel residual histograms for one block (`<= 8192` px fits in `u16`).
    cand_hist: [[u16; 256]; 4],
    /// Best candidate per-channel residual histograms for the current block.
    best_hist: [[u16; 256]; 4],
    /// Row residual scratch for SIMD histogram accumulation.
    row_res: Vec<u32>,
}

impl Default for TransformSearchScratch {
    fn default() -> Self {
        Self {
            acc_hist: [[0; 256]; 4],
            cand_hist: [[0; 256]; 4],
            best_hist: [[0; 256]; 4],
            row_res: Vec::new(),
        }
    }
}

/// Wrapped signed byte L1 magnitude (`|res as i8|`) summed across all 4 ARGB channels.
#[inline(always)]
fn residual_sad(res: u32) -> u32 {
    let a = ((res >> 24) as u8 as i8 as i32).unsigned_abs();
    let r = ((res >> 16) as u8 as i8 as i32).unsigned_abs();
    let g = ((res >> 8) as u8 as i8 as i32).unsigned_abs();
    let b = (res as u8 as i8 as i32).unsigned_abs();
    a + r + g + b
}

/// Evaluates wrapped-signed L1 SAD of predictor `mode` across block `[x0..x1) x [y0..y1)`
/// (scalar reference; Step 5 adds NEON/SSE2 acceleration).
pub fn predictor_block_sad_scalar(
    src: &[u32],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    mode: u32,
) -> u32 {
    let mut sad = 0u32;
    for y in y0.max(1)..y1 {
        let row = &src[y * width..(y + 1) * width];
        let upper = &src[(y - 1) * width..y * width];
        let xs = x0.max(1);
        let xe = x1.min(width - 1);
        for x in xs..xe {
            let pred = predict_pixel(mode, row[x - 1], upper[x - 1], upper[x], upper[x + 1]);
            sad += residual_sad(sub_pixels(row[x], pred));
        }
        if x1 == width && width > 1 {
            let last = width - 1;
            let pred = predict_pixel(mode, row[last - 1], upper[last - 1], upper[last], row[0]);
            sad += residual_sad(sub_pixels(row[last], pred));
        }
    }
    sad
}

/// Accumulates 4-channel residual histograms of predictor `mode` over block `[x0..x1) x [y0..y1)`.
#[allow(clippy::too_many_arguments)]
fn predictor_block_hist(
    src: &[u32],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    mode: u32,
    has_alpha: bool,
    row_res: &mut Vec<u32>,
    hist: &mut [[u16; 256]; 4],
) {
    hist[0].fill(0);
    hist[1].fill(0);
    hist[2].fill(0);
    if has_alpha {
        hist[3].fill(0);
    }
    let xs = x0.max(1);
    let xe = x1.min(width.saturating_sub(1));
    let span_len = xe.saturating_sub(xs);
    if row_res.len() < span_len {
        row_res.resize(span_len, 0);
    }
    let span_buf = &mut row_res[..span_len];

    for y in y0.max(1)..y1 {
        let row = &src[y * width..(y + 1) * width];
        let upper = &src[(y - 1) * width..y * width];
        if span_len > 0 {
            simd_vp8l_enc::predictor_span_residuals(
                mode,
                &row[xs..xe],
                &row[xs - 1..xe - 1],
                &upper[xs - 1..xe - 1],
                &upper[xs..xe],
                &upper[xs + 1..xe + 1],
                span_buf,
            );
            if has_alpha {
                for &res in span_buf.iter() {
                    hist[0][(res & 0xFF) as usize] += 1;
                    hist[1][((res >> 8) & 0xFF) as usize] += 1;
                    hist[2][((res >> 16) & 0xFF) as usize] += 1;
                    hist[3][((res >> 24) & 0xFF) as usize] += 1;
                }
            } else {
                for &res in span_buf.iter() {
                    hist[0][(res & 0xFF) as usize] += 1;
                    hist[1][((res >> 8) & 0xFF) as usize] += 1;
                    hist[2][((res >> 16) & 0xFF) as usize] += 1;
                }
            }
        }
        if x1 == width && width > 1 {
            let last = width - 1;
            let pred = predict_pixel(mode, row[last - 1], upper[last - 1], upper[last], row[0]);
            let res = sub_pixels(row[last], pred);
            hist[0][(res & 0xFF) as usize] += 1;
            hist[1][((res >> 8) & 0xFF) as usize] += 1;
            hist[2][((res >> 16) & 0xFF) as usize] += 1;
            if has_alpha {
                hist[3][((res >> 24) & 0xFF) as usize] += 1;
            }
        }
    }
}

/// Selects per-block predictor modes into `out_modes` (`tw * th` pixels encoded as `mode << 8`),
/// returns the effective `size_bits` (which may collapse to a single global mode when a single
/// predictor beats the tiled map + map overhead, e.g. linear gradients and alpha ramps),
/// and writes the forward-predicted residuals into `dst[0..width*height]`.
///
/// - `exact_entropy_top_k == 0`: pure wrapped-signed L1 SAD across candidate modes (ultra-fast effort 0).
/// - `exact_entropy_top_k > 0`: pre-screens all 14 modes with L1 SAD, then picks the minimum
///   incremental Shannon entropy among the top-`k` SAD modes plus sharp-UI anchors `{0, 1, 2, 11}`.
#[allow(clippy::too_many_arguments)]
pub fn choose_and_apply_predictor(
    src: &[u32],
    width: usize,
    height: usize,
    size_bits: u32,
    has_alpha: bool,
    exact_entropy_top_k: usize,
    fast_mode_subset: bool,
    scratch: &mut TransformSearchScratch,
    out_modes: &mut Vec<u32>,
    dst: &mut Vec<u32>,
) -> u32 {
    let tiles_w = subsample_size(width, size_bits);
    let tiles_h = subsample_size(height, size_bits);
    let block = 1usize << size_bits;
    out_modes.clear();
    out_modes.resize(tiles_w * tiles_h, 0);

    if exact_entropy_top_k > 0 {
        for hist in &mut scratch.acc_hist {
            hist.fill(0);
        }
    }

    let channels = if has_alpha { 4 } else { 3 };
    let fast_modes: [u32; 7] = [0, 1, 2, 7, 11, 12, 13];
    let all_modes: [u32; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let candidate_modes: &[u32] = if fast_mode_subset { &fast_modes } else { &all_modes };

    let mut global_sads = [0u64; 14];
    for by in 0..tiles_h {
        let y0 = by * block;
        let y1 = (y0 + block).min(height);
        for bx in 0..tiles_w {
            let x0 = bx * block;
            let x1 = (x0 + block).min(width);
            if y1 <= 1 || x1 <= 1 {
                out_modes[by * tiles_w + bx] = 1u32 << 8;
                continue;
            }

            // Stage 1: single-pass SIMD L1 SAD across all 14 predictor modes simultaneously.
            let sads = simd_vp8l_enc::predictor_block_sads_14(src, width, x0, x1, y0, y1);
            for m in 0..14 {
                global_sads[m] += sads[m] as u64;
            }
            let mut scores = [(u32::MAX, 0u32); 14];
            let mut n_cand = 0usize;
            for &m in candidate_modes {
                scores[n_cand] = (sads[m as usize], m);
                n_cand += 1;
            }
            scores[..n_cand].sort_unstable();

            let best_mode = if exact_entropy_top_k == 0 {
                scores[0].1
            } else if scores[0].0 == 0 {
                // Exact zero SAD: every residual pixel in this block is `0x0000_0000` (globally
                // minimum 0-bit entropy). Skip all `predictor_block_hist` calls in O(1)!
                let ys = y0.max(1);
                let xs = x0.max(1);
                let n_px = (y1.saturating_sub(ys) * x1.saturating_sub(xs)) as u32;
                for h in scratch.acc_hist.iter_mut().take(channels) {
                    h[0] += n_px;
                }
                scores[0].1
            } else {
                // Stage 2: exact incremental 4-channel Shannon entropy on finalists.
                let mut finalists = [0u32; 14];
                let mut n_fin = 0usize;
                let mut used_mask = 0u16;
                let take = exact_entropy_top_k.min(n_cand);
                for &(_, m) in &scores[..take] {
                    if (used_mask & (1u16 << m)) == 0 {
                        used_mask |= 1u16 << m;
                        finalists[n_fin] = m;
                        n_fin += 1;
                    }
                }
                // Always include sharp-edge UI anchors (Black/Left/Top/Select) when testing >= 3 finalists;
                // mode 0 (Black) can have huge L1 SAD on bright UI/text while achieving tiny entropy.
                if exact_entropy_top_k >= 3 && !fast_mode_subset {
                    for &anchor in &[0u32, 1, 2, 11] {
                        if (used_mask & (1u16 << anchor)) == 0 {
                            used_mask |= 1u16 << anchor;
                            finalists[n_fin] = anchor;
                            n_fin += 1;
                        }
                    }
                }

                let mut chosen = finalists[0];
                // Minimizing `H(acc + cand)` across modes for a fixed block pixel count is
                // mathematically equivalent to maximizing `sum_{cand > 0} (xlogx(a+c) - xlogx(a))`.
                let mut best_gain = f64::NEG_INFINITY;
                for &m in &finalists[..n_fin] {
                    predictor_block_hist(
                        src,
                        width,
                        x0,
                        x1,
                        y0,
                        y1,
                        m,
                        has_alpha,
                        &mut scratch.row_res,
                        &mut scratch.cand_hist,
                    );
                    let mut gain = 0.0f64;
                    for ch in 0..channels {
                        gain += histogram_xlogx_delta_u16(&scratch.acc_hist[ch], &scratch.cand_hist[ch]);
                    }
                    if gain > best_gain {
                        best_gain = gain;
                        chosen = m;
                        for ch in 0..channels {
                            scratch.best_hist[ch].copy_from_slice(&scratch.cand_hist[ch]);
                        }
                    }
                }
                for ch in 0..channels {
                    for bin in 0..256 {
                        scratch.acc_hist[ch][bin] += scratch.best_hist[ch][bin] as u32;
                    }
                }
                chosen
            };

            out_modes[by * tiles_w + bx] = best_mode << 8;
        }
    }

    // On small/medium images (`<= 8192` px) with a multi-block map, check whether a single
    // global predictor (top-2 global SAD modes + core modes) beats the tiled map once
    // mode-map overhead is accounted for. Always run even when `all_same == true`, because
    // greedy block-0 mode lock-in (e.g. Mode 12 before a modulo-256 wrap) can trap every
    // subsequent block into a globally worse mode.
    let mut final_bits = size_bits;
    if exact_entropy_top_k > 0 && tiles_w * tiles_h > 1 && width * height <= 8192 && width > 1 && height > 1 {
        let mut tiled_entropy = 0.0f64;
        for hist in scratch.acc_hist.iter().take(channels) {
            tiled_entropy += histogram_entropy_bits(hist);
        }
        let first_m = out_modes[0];
        let all_same = out_modes.iter().all(|&m| m == first_m);
        let mut g_scores = [(u64::MAX, 0u32); 14];
        for m in 0..14 {
            g_scores[m] = (global_sads[m], m as u32);
        }
        g_scores.sort_unstable();
        let skip_global = all_same && g_scores[0].0 == 0;
        if !skip_global {
            let mut cands = [0u32; 8];
            let mut nc = 0usize;
            // When all blocks already picked `first_m`, its exact entropy is already `tiled_entropy`,
            // so skip re-scanning it while still checking alternative global modes (including 7 & 12
            // for 2D gradients).
            let mut mask = if all_same { 1u16 << (first_m >> 8) } else { 0u16 };
            let probe: &[u32] = if exact_entropy_top_k >= 3 {
                &[g_scores[0].1, g_scores[1].1, 1, 2, 7, 10, 11, 12]
            } else {
                &[g_scores[0].1, g_scores[1].1, 1, 2, 7, 12]
            };
            for &m in probe {
                if (mask & (1u16 << m)) == 0 {
                    mask |= 1u16 << m;
                    cands[nc] = m;
                    nc += 1;
                }
            }
            let map_overhead = if all_same {
                0.0
            } else {
                40.0 + (tiles_w * tiles_h) as f64 * 4.0
            };
            let mut best_global_mode = None;
            let mut best_global_ent = tiled_entropy + map_overhead;
            for &m in &cands[..nc] {
                predictor_block_hist(
                    src,
                    width,
                    0,
                    width,
                    0,
                    height,
                    m,
                    has_alpha,
                    &mut scratch.row_res,
                    &mut scratch.cand_hist,
                );
                let mut ent = 0.0f64;
                for hist in scratch.cand_hist.iter().take(channels) {
                    ent += histogram_entropy_bits_u16(hist);
                }
                if ent < best_global_ent {
                    best_global_ent = ent;
                    best_global_mode = Some(m);
                }
            }
            if let Some(gm) = best_global_mode {
                let single_bits = 6u32.max((width.max(height).next_power_of_two().trailing_zeros()).min(9));
                final_bits = single_bits.clamp(2, 9);
                let nw = subsample_size(width, final_bits);
                let nh = subsample_size(height, final_bits);
                out_modes.clear();
                out_modes.resize(nw * nh, gm << 8);
            }
        }
    }

    // If every block chose the identical predictor mode, collapse the mode sub-image to the
    // largest legal `size_bits` (up to 9 -> 512x512 blocks) so its header is tiny.
    if out_modes.len() > 1 {
        let first_m = out_modes[0];
        if out_modes.iter().all(|&m| m == first_m) {
            let max_bits = 9u32.min(width.max(height).next_power_of_two().trailing_zeros().max(final_bits));
            if max_bits > final_bits {
                final_bits = max_bits;
                let nw = subsample_size(width, final_bits);
                let nh = subsample_size(height, final_bits);
                out_modes.clear();
                out_modes.resize(nw * nh, first_m);
            }
        }
    }

    apply_forward_predictor(src, width, height, final_bits, out_modes, dst);
    final_bits
}

/// Applies the forward Predictor transform using `modes` (`(mode << 8)`) from `src` into `dst`.
/// Exact inverse of `vp8l_transforms::inverse_predictor`.
pub fn apply_forward_predictor(
    src: &[u32],
    width: usize,
    height: usize,
    size_bits: u32,
    modes: &[u32],
    dst: &mut Vec<u32>,
) {
    let total = width * height;
    dst.clear();
    dst.resize(total, 0);
    if total == 0 {
        return;
    }
    let tiles_w = subsample_size(width, size_bits);

    // Row 0: (0, 0) predicted by ARGB_BLACK, (x, 0) predicted by Left.
    dst[0] = sub_pixels(src[0], ARGB_BLACK);
    for x in 1..width {
        dst[x] = sub_pixels(src[x], src[x - 1]);
    }

    // Rows 1..height.
    for y in 1..height {
        let row_off = y * width;
        let srow = &src[row_off..row_off + width];
        let upper = &src[row_off - width..row_off];
        let drow = &mut dst[row_off..row_off + width];

        // Column 0 always uses Top.
        drow[0] = sub_pixels(srow[0], upper[0]);
        if width == 1 {
            continue;
        }

        let tile_row = (y >> size_bits) * tiles_w;
        let interior_end = width - 1;
        let mut x = 1usize;
        while x < interior_end {
            let mut tile_x = x >> size_bits;
            let mode = (modes[tile_row + tile_x] >> 8) & 0x0F;
            let mut block_end = ((tile_x + 1) << size_bits).min(interior_end);
            while block_end < interior_end {
                tile_x += 1;
                if ((modes[tile_row + tile_x] >> 8) & 0x0F) != mode {
                    break;
                }
                block_end = ((tile_x + 1) << size_bits).min(interior_end);
            }
            simd_vp8l_enc::predictor_span_residuals(
                mode,
                &srow[x..block_end],
                &srow[x - 1..block_end - 1],
                &upper[x - 1..block_end - 1],
                &upper[x..block_end],
                &upper[x + 1..block_end + 1],
                &mut drow[x..block_end],
            );
            x = block_end;
        }

        // Rightmost pixel wraps `tr = srow[0]` (matching RFC 9649 & `inverse_predictor`).
        let last = width - 1;
        let last_mode = (modes[tile_row + (last >> size_bits)] >> 8) & 0x0F;
        let pred = predict_pixel(last_mode, srow[last - 1], upper[last - 1], upper[last], srow[0]);
        drow[last] = sub_pixels(srow[last], pred);
    }
}

/// Scalar reference for `simd_vp8l_enc::cross_color_stats_block`.
pub fn cross_color_stats_block_scalar(
    pixels: &[u32],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> [i64; 5] {
    let mut sum_gg = 0i64;
    let mut sum_rr = 0i64;
    let mut sum_rg = 0i64;
    let mut sum_bg = 0i64;
    let mut sum_br = 0i64;
    for y in y0..y1 {
        let row = &pixels[y * width + x0..y * width + x1];
        for &p in row {
            let g = ((p >> 8) as u8 as i8) as i64;
            let r = ((p >> 16) as u8 as i8) as i64;
            let b = (p as u8 as i8) as i64;
            sum_gg += g * g;
            sum_rr += r * r;
            sum_rg += r * g;
            sum_bg += b * g;
            sum_br += b * r;
        }
    }
    [sum_gg, sum_rr, sum_rg, sum_bg, sum_br]
}

/// Scalar reference for `simd_vp8l_enc::apply_cross_color_span`.
pub fn apply_cross_color_span_scalar(pixels: &mut [u32], g2r: i8, g2b: i8, r2b: i8) {
    for p in pixels.iter_mut() {
        let v = *p;
        let g = (v >> 8) as u8;
        let r = (v >> 16) as u8;
        let b = v as u8;
        let nr = r.wrapping_sub(color_transform_delta(g2r, g));
        // Forward cross-color subtracts `r2b` using ORIGINAL `r` (exact inverse).
        let nb = b
            .wrapping_sub(color_transform_delta(g2b, g))
            .wrapping_sub(color_transform_delta(r2b, r));
        *p = (v & 0xFF00_FF00) | ((nr as u32) << 16) | (nb as u32);
    }
}

/// Computes analytical 2x2 least-squares cross-color multipliers `(g2r, g2b, r2b)` over
/// block `[x0..x1) x [y0..y1)` of residual pixels, keeping the multipliers only when they
/// strictly reduce R+B Shannon entropy.
///
/// Returns `true` if `pixels` was modified in place and `out_cc` should be emitted.
pub fn choose_and_apply_cross_color(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u32,
    out_cc: &mut Vec<u32>,
) -> bool {
    let tiles_w = subsample_size(width, size_bits);
    let tiles_h = subsample_size(height, size_bits);
    let block = 1usize << size_bits;
    out_cc.clear();
    out_cc.resize(tiles_w * tiles_h, 0);

    let mut total_bits_saved = 0.0f64;
    let mut any_nonzero = false;

    let mut r_orig_hist = [0u16; 256];
    let mut b_orig_hist = [0u16; 256];
    let mut r_new_hist = [0u16; 256];
    let mut b_new_hist = [0u16; 256];

    for by in 0..tiles_h {
        let y0 = by * block;
        let y1 = (y0 + block).min(height);
        for bx in 0..tiles_w {
            let x0 = bx * block;
            let x1 = (x0 + block).min(width);

            let [sum_gg, sum_rr, sum_rg, sum_bg, sum_br] =
                simd_vp8l_enc::cross_color_stats_block(pixels, width, x0, x1, y0, y1);

            let g2r: i8 = if sum_gg > 0 {
                ((sum_rg as f64 / sum_gg as f64) * 32.0).round().clamp(-128.0, 127.0) as i8
            } else {
                0
            };

            let det = (sum_gg as f64) * (sum_rr as f64) - (sum_rg as f64) * (sum_rg as f64);
            let (g2b, r2b): (i8, i8) = if det > 1e-6 {
                let gb = (((sum_rr as f64) * (sum_bg as f64) - (sum_rg as f64) * (sum_br as f64)) / det * 32.0)
                    .round()
                    .clamp(-128.0, 127.0) as i8;
                let rb = (((sum_gg as f64) * (sum_br as f64) - (sum_rg as f64) * (sum_bg as f64)) / det * 32.0)
                    .round()
                    .clamp(-128.0, 127.0) as i8;
                (gb, rb)
            } else if sum_gg > 0 {
                (
                    ((sum_bg as f64 / sum_gg as f64) * 32.0).round().clamp(-128.0, 127.0) as i8,
                    0,
                )
            } else if sum_rr > 0 {
                (
                    0,
                    ((sum_br as f64 / sum_rr as f64) * 32.0).round().clamp(-128.0, 127.0) as i8,
                )
            } else {
                (0, 0)
            };

            let check_r = g2r != 0;
            let check_b = (g2b | r2b) != 0;
            if !check_r && !check_b {
                continue;
            }

            // Verify only the non-zero candidate channel(s) genuinely reduce Shannon entropy.
            if check_r {
                r_orig_hist.fill(0);
                r_new_hist.fill(0);
            }
            if check_b {
                b_orig_hist.fill(0);
                b_new_hist.fill(0);
            }
            if check_r && check_b {
                for y in y0..y1 {
                    let row = &pixels[y * width + x0..y * width + x1];
                    for &p in row {
                        let g = (p >> 8) as u8;
                        let r = (p >> 16) as u8;
                        let b = p as u8;
                        r_orig_hist[r as usize] += 1;
                        b_orig_hist[b as usize] += 1;
                        let nr = r.wrapping_sub(color_transform_delta(g2r, g));
                        let nb = b
                            .wrapping_sub(color_transform_delta(g2b, g))
                            .wrapping_sub(color_transform_delta(r2b, r));
                        r_new_hist[nr as usize] += 1;
                        b_new_hist[nb as usize] += 1;
                    }
                }
            } else if check_r {
                for y in y0..y1 {
                    let row = &pixels[y * width + x0..y * width + x1];
                    for &p in row {
                        let g = (p >> 8) as u8;
                        let r = (p >> 16) as u8;
                        r_orig_hist[r as usize] += 1;
                        let nr = r.wrapping_sub(color_transform_delta(g2r, g));
                        r_new_hist[nr as usize] += 1;
                    }
                }
            } else {
                for y in y0..y1 {
                    let row = &pixels[y * width + x0..y * width + x1];
                    for &p in row {
                        let g = (p >> 8) as u8;
                        let r = (p >> 16) as u8;
                        let b = p as u8;
                        b_orig_hist[b as usize] += 1;
                        let nb = b
                            .wrapping_sub(color_transform_delta(g2b, g))
                            .wrapping_sub(color_transform_delta(r2b, r));
                        b_new_hist[nb as usize] += 1;
                    }
                }
            }
            let r_saved = if check_r {
                histogram_entropy_bits_u16(&r_orig_hist) - histogram_entropy_bits_u16(&r_new_hist)
            } else {
                0.0
            };
            let b_saved = if check_b {
                histogram_entropy_bits_u16(&b_orig_hist) - histogram_entropy_bits_u16(&b_new_hist)
            } else {
                0.0
            };

            let final_g2r = if r_saved > 2.0 { g2r } else { 0 };
            let (final_g2b, final_r2b) = if b_saved > 2.0 { (g2b, r2b) } else { (0, 0) };
            let saved = (if final_g2r != 0 { r_saved } else { 0.0 })
                + (if (final_g2b | final_r2b) != 0 { b_saved } else { 0.0 });

            if saved > 4.0 {
                out_cc[by * tiles_w + bx] =
                    ((final_r2b as u8 as u32) << 16) | ((final_g2b as u8 as u32) << 8) | (final_g2r as u8 as u32);
                total_bits_saved += saved;
                any_nonzero = true;
            }
        }
    }

    // Header overhead for a CrossColor transform sub-image is ~128 bits minimum + ~16 bits/block.
    let overhead = 128.0 + (tiles_w * tiles_h) as f64 * 12.0;
    if !any_nonzero || total_bits_saved <= overhead {
        return false;
    }

    // Apply chosen forward cross-color transform in place (SIMD).
    for by in 0..tiles_h {
        let y0 = by * block;
        let y1 = (y0 + block).min(height);
        for bx in 0..tiles_w {
            let code = out_cc[by * tiles_w + bx];
            if code == 0 {
                continue;
            }
            let g2r = (code & 0xFF) as u8 as i8;
            let g2b = ((code >> 8) & 0xFF) as u8 as i8;
            let r2b = ((code >> 16) & 0xFF) as u8 as i8;
            let x0 = bx * block;
            let x1 = (x0 + block).min(width);
            for y in y0..y1 {
                let row = &mut pixels[y * width + x0..y * width + x1];
                simd_vp8l_enc::apply_cross_color_span(row, g2r, g2b, r2b);
            }
        }
    }
    true
}
