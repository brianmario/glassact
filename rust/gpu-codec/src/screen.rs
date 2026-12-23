//! Data-parallel screen-content coding tools:
//! 1. **Global shift finder**: discovers dominant whole-frame / window scroll & drag vectors.
//! 2. **2-phase parallel Intra Block Copy (IBC)**: arbitrary 1-pixel `(dx, dy)` copies inside
//!    Pass-2A decoded anchors (strict dependency depth 1, cycle-free, GPU-parallel!).
//! 3. **Persistent Cross-Frame Glyph/Patch Cache**: deterministic ring buffer of decoded 8x8
//!    patches usable in inter frames too (depth 0 — reads only previous frames!).
//! 4. **Parallel In-Block Palette**: 2..=8 `(Y, Co, Cg)` colors per 8x8 block with strictly
//!    inside-block index contexts.

use std::collections::HashMap;

use crate::color::YCoCgFrame;
use crate::predict::mc_block_qpel;

pub const MAX_GLOBAL_MVS: usize = 15;
pub const PATCH_CACHE_SIZE: usize = 1024;
pub const MAX_PALETTE_COLORS: usize = 8;

/// Fast 64-bit hash of an 8x8 patch at arbitrary `(x, y)` in a `YCoCgFrame`.
#[inline]
pub fn hash_patch_8x8(frame: &YCoCgFrame, x0: usize, y0: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let w = frame.width;
    for r in 0..8 {
        let row = (y0 + r) * w + x0;
        for c in 0..8 {
            let idx = row + c;
            let v = (frame.y[idx] as u16 as u64)
                | (((frame.co[idx] + 256) as u16 as u64) << 10)
                | (((frame.cg[idx] + 256) as u16 as u64) << 20);
            h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Fast luma-only hash of an 8x8 patch at `(x0, y0)` quantized to 4 bits with rounding
/// (tolerates subpixel antialiasing differences for near-match IBC).
#[inline]
pub fn hash_patch_8x8_coarse(frame: &YCoCgFrame, x0: usize, y0: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let w = frame.width;
    for r in (0..8).step_by(2) {
        let row = (y0 + r) * w + x0;
        for c in (0..8).step_by(2) {
            let idx = row + c;
            let yq = (((frame.y[idx] as u16) + 8) >> 4) as u64;
            let coq = ((((frame.co[idx] + 256) as u16) + 16) >> 5) as u64;
            let cgq = ((((frame.cg[idx] + 256) as u16) + 16) >> 5) as u64;
            let v = yq | (coq << 5) | (cgq << 10);
            h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Check if an 8x8 block in `frame` is completely flat (all pixels within the clipped rect identical).
#[inline]
pub fn is_flat_8x8(frame: &YCoCgFrame, x0: usize, y0: usize) -> bool {
    let w = frame.width;
    let h = frame.height;
    let y1 = (y0 + 8).min(h);
    let x1 = (x0 + 8).min(w);
    if x0 >= x1 || y0 >= y1 {
        return true;
    }
    let idx0 = y0 * w + x0;
    let y_ref = frame.y[idx0];
    let co_ref = frame.co[idx0];
    let cg_ref = frame.cg[idx0];
    for yy in y0..y1 {
        let row = yy * w;
        for xx in x0..x1 {
            let i = row + xx;
            if frame.y[i] != y_ref || frame.co[i] != co_ref || frame.cg[i] != cg_ref {
                return false;
            }
        }
    }
    true
}

/// Check if an 8x8 patch has enough contrast (`y_max - y_min >= min_range` or chroma range)
/// to be worth searching with Intra Block Copy (smooth low-contrast blocks are cheaper in DCT!).
#[inline]
pub fn has_contrast_8x8(frame: &YCoCgFrame, x0: usize, y0: usize, min_range: i16) -> bool {
    let w = frame.width;
    let idx0 = y0 * w + x0;
    let (mut min_y, mut max_y) = (frame.y[idx0], frame.y[idx0]);
    let (mut min_co, mut max_co) = (frame.co[idx0], frame.co[idx0]);
    let (mut min_cg, mut max_cg) = (frame.cg[idx0], frame.cg[idx0]);
    for r in 0..8 {
        let row = (y0 + r) * w + x0;
        for c in 0..8 {
            let i = row + c;
            let yv = frame.y[i];
            let cov = frame.co[i];
            let cgv = frame.cg[i];
            if yv < min_y {
                min_y = yv;
            }
            if yv > max_y {
                max_y = yv;
            }
            if cov < min_co {
                min_co = cov;
            }
            if cov > max_co {
                max_co = cov;
            }
            if cgv < min_cg {
                min_cg = cgv;
            }
            if cgv > max_cg {
                max_cg = cgv;
            }
        }
    }
    (max_y - min_y) >= min_range
        || (max_co - min_co) >= min_range * 2
        || (max_cg - min_cg) >= min_range * 2
}

/// Weighted RGB-equivalent squared error between two 8x8 patches in `(frame_a, ax, ay)` and
/// `(frame_b, bx, by)`. Uses exact YCoCg-R RGB MSE proportionality (`Y^2 + Co^2/6 + Cg^2/4`).
#[inline]
pub fn patch_sse_8x8(
    a: &YCoCgFrame,
    ax: usize,
    ay: usize,
    b: &YCoCgFrame,
    bx: usize,
    by: usize,
) -> f64 {
    let mut sy = 0i64;
    let mut sco = 0i64;
    let mut scg = 0i64;
    let aw = a.width;
    let bw = b.width;
    for r in 0..8 {
        let ra = (ay + r) * aw + ax;
        let rb = (by + r) * bw + bx;
        for c in 0..8 {
            let dy = (a.y[ra + c] - b.y[rb + c]) as i64;
            let dco = (a.co[ra + c] - b.co[rb + c]) as i64;
            let dcg = (a.cg[ra + c] - b.cg[rb + c]) as i64;
            sy += dy * dy;
            sco += dco * dco;
            scg += dcg * dcg;
        }
    }
    sy as f64 + sco as f64 / 6.0 + scg as f64 * 0.25
}

/// Discover up to `MAX_GLOBAL_MVS` dominant `(ref_idx, dx_q, dy_q)` **quarter-pel** shifts
/// across all active reference frames in the DPB (`refs[0]` = `LAST`, `refs[1..]` = older /
/// phase-diverse / golden references).
///
/// Exact integer shifts on ANY active reference frame (e.g. matching a prior subpixel phase
/// or scrolling/uncovering content) are ranked first, alongside changed-region-focused qpel
/// search against `refs[0]` for newly introduced fractional shifts or pans.
pub fn find_global_mvs_multi_ref(
    cur: &YCoCgFrame,
    refs: &[Option<(&YCoCgFrame, u64)>],
    enable_qpel: bool,
    threads: usize,
) -> Vec<(u8, i16, i16)> {
    let Some((prev0, _)) = refs.first().and_then(|&x| x) else {
        return Vec::new();
    };
    let w = cur.width;
    let h = cur.height;
    if w < 16 || h < 16 {
        return Vec::new();
    }

    // 1. Collect all changed non-flat 8x8 blocks vs prev0 once (reused across all refs!).
    let bw = w / 8;
    let bh = h / 8;
    let bstep = if bw > 200 { 2 } else { 1 };
    let mut changed_b8: Vec<(usize, usize)> = Vec::new();
    for by in (0..bh).step_by(bstep) {
        for bx in (0..bw).step_by(bstep) {
            let x = bx * 8;
            let y = by * 8;
            if is_flat_8x8(cur, x, y) {
                continue;
            }
            if patch_sse_8x8(cur, x, y, prev0, x, y) == 0.0 {
                continue;
            }
            changed_b8.push((x, y));
        }
    }
    if changed_b8.is_empty() {
        return Vec::new();
    }

    let mut ranked_all: Vec<((u8, i16, i16), u32)> = Vec::new();
    let mut unique_refs: Vec<(usize, &YCoCgFrame)> = Vec::with_capacity(refs.len());
    let mut seen_ids: Vec<u64> = Vec::with_capacity(refs.len());
    for (r_idx, slot) in refs.iter().enumerate() {
        let Some((rframe, rid)) = *slot else {
            continue;
        };
        if seen_ids.contains(&rid) {
            continue;
        }
        seen_ids.push(rid);
        unique_refs.push((r_idx, rframe));
    }

    // 2. Exact integer hash voting across every distinct active reference frame (parallel across refs!).
    let step = if w >= 2560 { 4 } else { 2 };
    let n_refs_total = refs.len();
    let vote_one_ref = |r_idx: usize, rframe: &YCoCgFrame| -> Vec<((u8, i16, i16), u32)> {
        let mut table: HashMap<u64, (u16, u16)> =
            HashMap::with_capacity((w / step) * (h / step) / 6);
        let mut py = 0;
        while py + 8 <= h {
            let mut px = 0;
            while px + 8 <= w {
                if !is_flat_8x8(rframe, px, py) {
                    let hval = hash_patch_8x8(rframe, px, py);
                    table.entry(hval).or_insert((px as u16, py as u16));
                }
                px += step;
            }
            py += step;
        }

        let mut votes: HashMap<(i16, i16), u32> = HashMap::new();
        for &(x, y) in &changed_b8 {
            // Check offsets covering all phases mod `step` so arbitrary 1-pixel shifts always hit!
            'off: for oy in 0..step {
                if y + oy + 8 > h {
                    continue;
                }
                for ox in 0..step {
                    if x + ox + 8 > w {
                        continue;
                    }
                    let hval = hash_patch_8x8(cur, x + ox, y + oy);
                    if let Some(&(sx, sy)) = table.get(&hval) {
                        let dx = sx as i32 - (x + ox) as i32;
                        let dy = sy as i32 - (y + oy) as i32;
                        let allow_zero = r_idx > 0;
                        if (allow_zero || dx != 0 || dy != 0)
                            && dx.abs() <= 2048
                            && dy.abs() <= 2048
                        {
                            *votes.entry((dx as i16, dy as i16)).or_insert(0) += 1;
                            break 'off;
                        }
                    }
                }
            }
        }

        let mut local_ranked: Vec<((i16, i16), u32)> =
            votes.into_iter().filter(|&(_, c)| c >= 4).collect();
        local_ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Keep top 4 exact shifts per reference; favor fresher ref slightly on ties.
        let recency_bonus = (n_refs_total.saturating_sub(r_idx)) as u32 * 4;
        local_ranked
            .into_iter()
            .take(4)
            .map(|((dx, dy), c)| {
                let score = c * 16 + if c >= 12 { 600 } else { 0 } + recency_bonus;
                ((r_idx as u8, dx * 4, dy * 4), score)
            })
            .collect()
    };

    let use_par = unique_refs.len() > 1
        && (threads == 0 && std::thread::available_parallelism().map_or(1, |n| n.get()) > 1
            || threads > 1);
    if use_par {
        type RefVote = ((u8, i16, i16), u32);
        let per_ref: Vec<Vec<RefVote>> = std::thread::scope(|s| {
            let handles: Vec<_> = unique_refs
                .iter()
                .map(|&(r_idx, rframe)| s.spawn(move || vote_one_ref(r_idx, rframe)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("ref vote worker panicked"))
                .collect()
        });
        for chunk in per_ref {
            ranked_all.extend(chunk);
        }
    } else {
        for &(r_idx, rframe) in &unique_refs {
            ranked_all.extend(vote_one_ref(r_idx, rframe));
        }
    }

    // 3. Changed-region-focused 16x16 diamond + qpel search against `prev0` (catches fractional
    //    scrolls/pans even when the scrolling window is a small portion of the screen!).
    let mb_w = w / 16;
    let mb_h = h / 16;
    if mb_w >= 2 && mb_h >= 2 {
        let mut changed_mbs: Vec<(usize, usize)> = Vec::new();
        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                let x0 = mbx * 16;
                let y0 = mby * 16;
                if !has_contrast_8x8(cur, x0, y0, 14) {
                    continue;
                }
                let mut diff0 = 0i64;
                for r in (0..16).step_by(2) {
                    let row = (y0 + r) * w + x0;
                    for c in (0..16).step_by(2) {
                        diff0 += (cur.y[row + c] - prev0.y[row + c]).abs() as i64;
                    }
                }
                if diff0 >= 96 {
                    changed_mbs.push((x0, y0));
                }
            }
        }

        if !changed_mbs.is_empty() {
            let max_samples = 80usize;
            let stride = (changed_mbs.len() / max_samples).max(1);
            let mut qvotes: HashMap<(i16, i16), u32> = HashMap::new();
            let mut pred = [0i16; 256];
            let mut src_blk = [0i16; 256];
            let prev0_seeds: Vec<(i16, i16)> = ranked_all
                .iter()
                .filter(|&&((r, _, _), _)| r == 0)
                .map(|&((_, gx, gy), _)| (gx >> 2, gy >> 2))
                .collect();

            for &(x0, y0) in changed_mbs.iter().step_by(stride).take(max_samples) {
                let mut diff0 = 0i64;
                for r in 0..16 {
                    let row = (y0 + r) * w + x0;
                    for c in 0..16 {
                        let v = cur.y[row + c];
                        src_blk[r * 16 + c] = v;
                        diff0 += (v - prev0.y[row + c]).abs() as i64;
                    }
                }
                if diff0 < 256 {
                    continue;
                }
                let mut bx = 0i16;
                let mut by = 0i16;
                let mut best_sad = diff0;
                for &(gx, gy) in &prev0_seeds {
                    let sx = x0 as isize + gx as isize;
                    let sy = y0 as isize + gy as isize;
                    if sx >= 0 && sy >= 0 && (sx as usize) + 16 <= w && (sy as usize) + 16 <= h {
                        let s = sad_16x16_int(&src_blk, &prev0.y, w, sx as usize, sy as usize);
                        if s < best_sad {
                            best_sad = s;
                            bx = gx;
                            by = gy;
                        }
                    }
                }
                for &dstep in &[128i16, 64, 32, 16, 8, 4, 2, 1] {
                    loop {
                        let mut imp = false;
                        for &(ox, oy) in &[(dstep, 0), (-dstep, 0), (0, dstep), (0, -dstep)] {
                            let nx = bx + ox;
                            let ny = by + oy;
                            if nx.abs() > 320 || ny.abs() > 320 {
                                continue;
                            }
                            let sx = x0 as isize + nx as isize;
                            let sy = y0 as isize + ny as isize;
                            if sx < 0 || sy < 0 || (sx as usize) + 16 > w || (sy as usize) + 16 > h
                            {
                                continue;
                            }
                            let s = sad_16x16_int(&src_blk, &prev0.y, w, sx as usize, sy as usize);
                            if s < best_sad {
                                best_sad = s;
                                bx = nx;
                                by = ny;
                                imp = true;
                            }
                        }
                        if !imp {
                            break;
                        }
                    }
                }
                let mut qx = bx * 4;
                let mut qy = by * 4;
                if enable_qpel && best_sad > 0 {
                    for &qstep in &[2i16, 1] {
                        let (cx, cy) = (qx, qy);
                        for oy in [-qstep, 0, qstep] {
                            for ox in [-qstep, 0, qstep] {
                                if ox == 0 && oy == 0 {
                                    continue;
                                }
                                mc_block_qpel(
                                    &prev0.y,
                                    w,
                                    h,
                                    x0,
                                    y0,
                                    16,
                                    cx + ox,
                                    cy + oy,
                                    0,
                                    &mut pred,
                                );
                                let s: i64 =
                                    (0..256).map(|i| (src_blk[i] - pred[i]).abs() as i64).sum();
                                if s < best_sad {
                                    best_sad = s;
                                    qx = cx + ox;
                                    qy = cy + oy;
                                }
                            }
                        }
                    }
                }
                if (qx != 0 || qy != 0) && best_sad * 2 < diff0 {
                    *qvotes.entry((qx, qy)).or_insert(0) += 20;
                }
            }

            let mut qranked: Vec<((i16, i16), u32)> =
                qvotes.into_iter().filter(|&(_, c)| c >= 40).collect();
            qranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for ((qx, qy), score) in qranked.into_iter().take(6) {
                if !ranked_all.iter().any(|&(k, _)| k == (0, qx, qy)) {
                    ranked_all.push(((0, qx, qy), score));
                }
            }
        }
    }

    ranked_all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked_all.truncate(MAX_GLOBAL_MVS);
    ranked_all.into_iter().map(|(mv, _)| mv).collect()
}

#[inline]
fn sad_16x16_int(src_blk: &[i16; 256], prev_y: &[i16], w: usize, sx: usize, sy: usize) -> i64 {
    let mut sad = 0i64;
    for r in 0..16 {
        let prow = (sy + r) * w + sx;
        let srow = r * 16;
        for c in 0..16 {
            sad += (src_blk[srow + c] - prev_y[prow + c]).abs() as i64;
        }
    }
    sad
}

/// Discover up to `MAX_GLOBAL_MVS` dominant `(dx, dy)` pixel shifts (scrolls / dragged windows)
/// between `prev` and `cur` by parallel-friendly hash voting on non-flat 8x8 patches.
/// Returns `(dx, dy)` in full-pixel units (nonzero only).
pub fn find_global_mvs(cur: &YCoCgFrame, prev: &YCoCgFrame) -> Vec<(i16, i16)> {
    let w = cur.width;
    let h = cur.height;
    if w < 16 || h < 16 {
        return Vec::new();
    }

    // Index non-flat 8x8 patches in `prev` at stride 2 (or 4 on 5K to keep CPU prototype snappy).
    let step = if w >= 2560 { 4 } else { 2 };
    let mut table: HashMap<u64, (u16, u16)> = HashMap::with_capacity((w / step) * (h / step) / 4);
    let mut py = 0;
    while py + 8 <= h {
        let mut px = 0;
        while px + 8 <= w {
            if !is_flat_8x8(prev, px, py) {
                let hval = hash_patch_8x8(prev, px, py);
                table.entry(hval).or_insert((px as u16, py as u16));
            }
            px += step;
        }
        py += step;
    }

    // Vote on changed non-flat 8x8 grid blocks in `cur`.
    let mut votes: HashMap<(i16, i16), u32> = HashMap::new();
    let bw = w / 8;
    let bh = h / 8;
    let bstep = if bw > 200 { 2 } else { 1 };
    for by in (0..bh).step_by(bstep) {
        for bx in (0..bw).step_by(bstep) {
            let x = bx * 8;
            let y = by * 8;
            if is_flat_8x8(cur, x, y) {
                continue;
            }
            // Skip blocks that didn't change in place.
            if patch_sse_8x8(cur, x, y, prev, x, y) == 0.0 {
                continue;
            }
            // Also check small sub-stride offsets around (x, y) to recover odd pixel shifts!
            for oy in 0..step.min(2) {
                for ox in 0..step.min(2) {
                    if x + ox + 8 <= w && y + oy + 8 <= h {
                        let hval = hash_patch_8x8(cur, x + ox, y + oy);
                        if let Some(&(sx, sy)) = table.get(&hval) {
                            let dx = sx as i32 - (x + ox) as i32;
                            let dy = sy as i32 - (y + oy) as i32;
                            if (dx != 0 || dy != 0) && dx.abs() <= 2048 && dy.abs() <= 2048 {
                                *votes.entry((dx as i16, dy as i16)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut ranked: Vec<((i16, i16), u32)> = votes.into_iter().filter(|&(_, c)| c >= 3).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(MAX_GLOBAL_MVS);
    ranked.into_iter().map(|(mv, _)| mv).collect()
}

/// Deterministic persistent cross-frame 8x8 glyph/patch cache (`PATCH_CACHE_SIZE` slots).
/// Both encoder and decoder update it identically at the end of every frame.
#[derive(Clone)]
pub struct PatchCache {
    pub y: Vec<[i16; 64]>,
    pub co: Vec<[i16; 64]>,
    pub cg: Vec<[i16; 64]>,
    pub count: usize,
    pub cursor: usize,
    /// Encoder-only lookup: exact hash -> slot index (rebuilt/updated alongside ring buffer).
    exact_map: HashMap<u64, u16>,
    coarse_map: HashMap<u64, u16>,
}

impl Default for PatchCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchCache {
    pub fn new() -> Self {
        Self {
            y: vec![[0; 64]; PATCH_CACHE_SIZE],
            co: vec![[0; 64]; PATCH_CACHE_SIZE],
            cg: vec![[0; 64]; PATCH_CACHE_SIZE],
            count: 0,
            cursor: 0,
            exact_map: HashMap::with_capacity(PATCH_CACHE_SIZE),
            coarse_map: HashMap::with_capacity(PATCH_CACHE_SIZE),
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.cursor = 0;
        self.exact_map.clear();
        self.coarse_map.clear();
    }

    /// Look up best matching cache slot for an 8x8 block at `(x0, y0)` in `src`.
    /// Returns `Some((slot, sse))` if a strong match is found.
    pub fn lookup(&self, src: &YCoCgFrame, x0: usize, y0: usize) -> Option<(u16, f64)> {
        if self.count == 0 || x0 + 8 > src.width || y0 + 8 > src.height {
            return None;
        }
        let eh = hash_patch_8x8(src, x0, y0);
        if let Some(&slot) = self.exact_map.get(&eh) {
            let sse = self.slot_sse(slot as usize, src, x0, y0);
            if sse == 0.0 {
                return Some((slot, 0.0));
            }
        }
        let ch = hash_patch_8x8_coarse(src, x0, y0);
        if let Some(&slot) = self.coarse_map.get(&ch) {
            let sse = self.slot_sse(slot as usize, src, x0, y0);
            return Some((slot, sse));
        }
        None
    }

    #[inline]
    pub fn slot_sse(&self, slot: usize, src: &YCoCgFrame, x0: usize, y0: usize) -> f64 {
        let mut sy = 0i64;
        let mut sco = 0i64;
        let mut scg = 0i64;
        let w = src.width;
        let py = &self.y[slot];
        let pco = &self.co[slot];
        let pcg = &self.cg[slot];
        for r in 0..8 {
            let row = (y0 + r) * w + x0;
            for c in 0..8 {
                let k = r * 8 + c;
                let dy = (src.y[row + c] - py[k]) as i64;
                let dco = (src.co[row + c] - pco[k]) as i64;
                let dcg = (src.cg[row + c] - pcg[k]) as i64;
                sy += dy * dy;
                sco += dco * dco;
                scg += dcg * dcg;
            }
        }
        let (wco, wcg) = crate::color::ycocg_rd_weight_chroma();
        sy as f64 + sco as f64 * wco + scg as f64 * wcg
    }

    /// Deterministically insert a decoded 8x8 patch into the cache if it has sharp screen-like
    /// contrast (edge/glyph candidate) and isn't already flat. Called identically on enc & dec!
    pub fn maybe_insert(&mut self, recon: &YCoCgFrame, x0: usize, y0: usize, index_for_enc: bool) {
        let _ = self.maybe_insert_slices(
            &recon.y,
            &recon.co,
            &recon.cg,
            recon.width,
            recon.height,
            x0,
            y0,
            index_for_enc,
        );
    }

    /// Same as `maybe_insert`, reading directly from planar slices (e.g., unified GPU memory)
    /// and returning `Some(slot_index)` when a new patch was written.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_insert_slices(
        &mut self,
        y_plane: &[i16],
        co_plane: &[i16],
        cg_plane: &[i16],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        index_for_enc: bool,
    ) -> Option<usize> {
        if x0 + 8 > width || y0 + 8 > height {
            return None;
        }
        let w = width;
        let mut min_y = 255i16;
        let mut max_y = 0i16;
        let mut py = [0i16; 64];
        for r in 0..8 {
            let row = (y0 + r) * w + x0;
            let src_row = &y_plane[row..row + 8];
            let dst_row = &mut py[r * 8..r * 8 + 8];
            dst_row.copy_from_slice(src_row);
            for &yv in src_row {
                if yv < min_y {
                    min_y = yv;
                }
                if yv > max_y {
                    max_y = yv;
                }
            }
        }
        // Only cache high-contrast patches (glyphs, UI edges, icons — range >= 24).
        if max_y - min_y < 24 {
            return None;
        }
        let mut pco = [0i16; 64];
        let mut pcg = [0i16; 64];
        for r in 0..8 {
            let row = (y0 + r) * w + x0;
            pco[r * 8..r * 8 + 8].copy_from_slice(&co_plane[row..row + 8]);
            pcg[r * 8..r * 8 + 8].copy_from_slice(&cg_plane[row..row + 8]);
        }
        let slot = self.cursor;
        self.y[slot] = py;
        self.co[slot] = pco;
        self.cg[slot] = pcg;
        self.cursor = (self.cursor + 1) % PATCH_CACHE_SIZE;
        if self.count < PATCH_CACHE_SIZE {
            self.count += 1;
        }
        if index_for_enc {
            let eh = hash_arr_8x8(&py, &pco, &pcg);
            let ch = hash_arr_8x8_coarse(&py, &pco, &pcg);
            self.exact_map.insert(eh, slot as u16);
            self.coarse_map.insert(ch, slot as u16);
        }
        Some(slot)
    }
}

fn hash_arr_8x8(py: &[i16; 64], pco: &[i16; 64], pcg: &[i16; 64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..64 {
        let v = (py[i] as u16 as u64)
            | (((pco[i] + 256) as u16 as u64) << 10)
            | (((pcg[i] + 256) as u16 as u64) << 20);
        h = (h ^ v).wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn hash_arr_8x8_coarse(py: &[i16; 64], pco: &[i16; 64], pcg: &[i16; 64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for r in (0..8).step_by(2) {
        for c in (0..8).step_by(2) {
            let i = r * 8 + c;
            let yq = (((py[i] as u16) + 8) >> 4) as u64;
            let coq = ((((pco[i] + 256) as u16) + 16) >> 5) as u64;
            let cgq = ((((pcg[i] + 256) as u16) + 16) >> 5) as u64;
            let v = yq | (coq << 5) | (cgq << 10);
            h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// 2-phase data-parallel Intra Block Copy (IBC) candidate finder.
///
/// For every eligible intra 8x8 block `(bx, by)`, finds an arbitrary 1-pixel source position
/// `(sx, sy)` inside the same frame whose overlapped 8x8 footprint lies strictly within Pass-2A
/// non-IBC anchor blocks (cycle-free, strict depth 1 on GPU!).
pub struct IbcPlan {
    /// For each 8x8 block: `Some((dx, dy))` where `(sx = bx*8 + dx, sy = by*8 + dy)` if chosen as IBC.
    pub copy_mv: Vec<Option<(i16, i16)>>,
    /// True if this 8x8 block is pinned as a Pass-2A anchor (cannot be IBC).
    pub pinned_anchor: Vec<bool>,
}

/// Find cycle-free parallel IBC candidates across `eligible` 8x8 intra blocks in `src`.
/// `max_near_sse`: maximum allowed weighted RGB SSE per 8x8 block for a near copy (0.0 = exact only).
pub fn plan_parallel_ibc(src: &YCoCgFrame, eligible: &[bool], max_near_sse: f64) -> IbcPlan {
    let w = src.width;
    let h = src.height;
    let bw = w.div_ceil(8);
    let bh = h.div_ceil(8);
    let nblocks = bw * bh;
    let mut copy_mv: Vec<Option<(i16, i16)>> = vec![None; nblocks];
    let mut pinned_anchor = vec![false; nblocks];

    // Check how many eligible non-flat blocks we have; if few, skip indexing.
    let active_blocks = eligible.iter().filter(|&&e| e).count();
    if active_blocks < 4 {
        return IbcPlan {
            copy_mv,
            pinned_anchor,
        };
    }

    // Build 1-pixel-stride hash index over non-flat 8x8 patches inside eligible (or already decoded)
    // areas! For speed on 5K, index every pixel inside eligible 8x8 blocks (only where non-flat).
    // Even on a full 5K key frame, skipping flat 8x8 blocks eliminates 40-60% of pixels, and
    // keeping a rolling or direct hash over eligible blocks is fast.
    // Index at full 1-px vertical stride when active blocks fit comfortably, or even-aligned
    // stride 2 on dense 5K photo frames (always including `y0` so 2x Retina glyphs never miss!).
    let y_stride = if w >= 2560 && active_blocks > 90_000 {
        2
    } else {
        1
    };
    let cap = (active_blocks * 64 / y_stride).min(2_500_000);
    let mut exact_index: HashMap<u64, Vec<(u16, u16)>> = HashMap::with_capacity(cap / 4);
    let mut coarse_index: HashMap<u64, Vec<(u16, u16)>> = if max_near_sse > 0.0 {
        HashMap::with_capacity(cap / 4)
    } else {
        HashMap::new()
    };

    // Helper: check if candidate source rect [sx..sx+8, sy..sy+8] is cycle-free wrt `copy_mv`
    // and doesn't overlap the destination block `(bx, by)`.
    let source_blocks = |sx: usize, sy: usize| -> [(usize, usize); 4] {
        let bx0 = sx / 8;
        let by0 = sy / 8;
        let bx1 = sx.div_ceil(8);
        let by1 = sy.div_ceil(8);
        [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]
    };

    // Pass 1: raster scan over eligible 8x8 blocks. For each block `(bx, by)`:
    // - First query existing index for an earlier match (so anchors naturally stay in Pass 2A!).
    // - If found and cycle-free (no overlapped source block is IBC, and `(bx, by)` is not pinned),
    //   assign IBC and pin source blocks as Pass-2A anchors!
    // - Otherwise, keep `(bx, by)` as a Pass-2A anchor and insert its 1-pixel patches into the index!
    //
    // Wait: why is raster insertion + query cycle-free AND parallel at decode time?
    // Because we ONLY ever insert patches belonging to `!copy_mv` blocks (anchors), and we NEVER
    // allow a `pinned_anchor` block to become a copy! So the set of IBC blocks is strictly a
    // bipartite DAG of depth 1: Pass-2A (all `!copy_mv` blocks in parallel) -> Pass-2B (all `copy_mv`
    // blocks in parallel)!
    let mut recent_mvs: Vec<(i16, i16)> = Vec::with_capacity(32);

    for by in 0..bh {
        for bx in 0..bw {
            let bi = by * bw + bx;
            if !eligible[bi] {
                continue;
            }
            let x0 = bx * 8;
            let y0 = by * 8;
            if x0 + 8 > w || y0 + 8 > h {
                continue;
            }
            if !has_contrast_8x8(src, x0, y0, 20) {
                continue;
            }

            let mut best: Option<(usize, usize, f64)> = None;

            if !pinned_anchor[bi] {
                let is_valid_src = |sx: usize, sy: usize, copy_mv: &[Option<(i16, i16)>]| -> bool {
                    if sx + 8 > w || sy + 8 > h {
                        return false;
                    }
                    // Reject self-overlap
                    if sx + 8 > x0 && sx < x0 + 8 && sy + 8 > y0 && sy < y0 + 8 {
                        return false;
                    }
                    let sbs = source_blocks(sx, sy);
                    for &(sbx, sby) in &sbs {
                        if sbx >= bw || sby >= bh || copy_mv[sby * bw + sbx].is_some() {
                            return false;
                        }
                    }
                    true
                };

                // 1. Check recent IBC displacements first (very cheap to code + exploits repeated lines!).
                for &(rdx, rdy) in &recent_mvs {
                    let sx = x0 as isize + rdx as isize;
                    let sy = y0 as isize + rdy as isize;
                    if sx >= 0 && sy >= 0 {
                        let (usx, usy) = (sx as usize, sy as usize);
                        if is_valid_src(usx, usy, &copy_mv) {
                            let sse = patch_sse_8x8(src, x0, y0, src, usx, usy);
                            if sse <= max_near_sse && best.is_none_or(|b| sse < b.2) {
                                best = Some((usx, usy, sse));
                                if sse == 0.0 {
                                    break;
                                }
                            }
                        }
                    }
                }

                // 2. Exact hash lookup
                if best.is_none_or(|b| b.2 > 0.0) {
                    let eh = hash_patch_8x8(src, x0, y0);
                    if let Some(cands) = exact_index.get(&eh) {
                        for &(csx, csy) in cands {
                            let (usx, usy) = (csx as usize, csy as usize);
                            if is_valid_src(usx, usy, &copy_mv) {
                                let sse = patch_sse_8x8(src, x0, y0, src, usx, usy);
                                if sse == 0.0 {
                                    best = Some((usx, usy, 0.0));
                                    break;
                                }
                            }
                        }
                    }
                }

                // 3. Coarse near-match lookup (lossy IBC, up to 4 bucket candidates!)
                if best.is_none_or(|b| b.2 > 0.0) && max_near_sse > 0.0 {
                    let ch = hash_patch_8x8_coarse(src, x0, y0);
                    if let Some(cands) = coarse_index.get(&ch) {
                        for &(csx, csy) in cands {
                            let (usx, usy) = (csx as usize, csy as usize);
                            if is_valid_src(usx, usy, &copy_mv) {
                                let sse = patch_sse_8x8(src, x0, y0, src, usx, usy);
                                if sse <= max_near_sse && best.is_none_or(|b| sse < b.2) {
                                    best = Some((usx, usy, sse));
                                }
                            }
                        }
                    }
                }
            }

            if let Some((sx, sy, _sse)) = best {
                let dx = (sx as isize - x0 as isize) as i16;
                let dy = (sy as isize - y0 as isize) as i16;
                copy_mv[bi] = Some((dx, dy));
                for &(sbx, sby) in &source_blocks(sx, sy) {
                    pinned_anchor[sby * bw + sbx] = true;
                }
                if !recent_mvs.contains(&(dx, dy)) {
                    if recent_mvs.len() >= 32 {
                        recent_mvs.pop();
                    }
                    recent_mvs.insert(0, (dx, dy));
                }
            } else {
                // Anchor block: index patches starting inside this 8x8 (whose full 8x8 lies in
                // non-IBC blocks — i.e., if neighbor blocks haven't been visited yet, only index
                // positions whose 8x8 falls inside visited/non-IBC region, or specifically the
                // top-left `(x0, y0)` plus positions shifted left/up into already-known anchors!).
                // Wait: indexing `(x0 - ox, y0 - oy)` for `ox in 0..8, oy in 0..8` ONLY touches
                // blocks `(bx, by)`, `(bx-1, by)`, `(bx, by-1)`, `(bx-1, by-1)`, ALL of which are
                // ALREADY decided in raster order!
                let x_start = x0.saturating_sub(7);
                let y_start = if y_stride == 2 {
                    y0.saturating_sub(6)
                } else {
                    y0.saturating_sub(7)
                };
                let mut sy = y_start;
                while sy <= y0 && sy + 8 <= h {
                    let mut sx = x_start;
                    while sx <= x0 && sx + 8 <= w {
                        // Only index if all overlapped source blocks are non-IBC and visited.
                        let sbs = source_blocks(sx, sy);
                        let ok = sbs.iter().all(|&(sbx, sby)| {
                            sbx <= bx && sby <= by && copy_mv[sby * bw + sbx].is_none()
                        });
                        if ok && has_contrast_8x8(src, sx, sy, 20) {
                            let eh = hash_patch_8x8(src, sx, sy);
                            let entry = exact_index.entry(eh).or_default();
                            if entry.len() < 6 {
                                entry.push((sx as u16, sy as u16));
                            }
                            if max_near_sse > 0.0 {
                                let ch = hash_patch_8x8_coarse(src, sx, sy);
                                let centry = coarse_index.entry(ch).or_default();
                                if centry.len() < 8 {
                                    centry.push((sx as u16, sy as u16));
                                }
                            }
                        }
                        sx += 1;
                    }
                    sy += y_stride;
                }
            }
        }
    }

    IbcPlan {
        copy_mv,
        pinned_anchor,
    }
}

/// Cycle-free inter-frame Pass-4 IBC matcher for Intra-fallback 8x8 blocks.
///
/// Searches `recon` (Pass 2 + Pass 3A + Pass 3B decoded canvas) for exact or near copies
/// (`sse <= max_near_sse`) for any block with `eligible[bi] == true`. Guarantees every returned
/// `(bx, by, dx, dy)` reads ONLY non-IBC anchor blocks (zero cycles, depth-1 Pass 4 on GPU!).
pub fn find_inter_ibc_matches(
    src: &YCoCgFrame,
    recon: &YCoCgFrame,
    eligible: &[bool],
    max_near_sse: f64,
) -> Vec<(usize, usize, i16, i16)> {
    let w = src.width;
    let h = src.height;
    let bw = w.div_ceil(8);
    let bh = h.div_ceil(8);
    let nblocks = bw * bh;

    let mut active_blocks: Vec<(usize, usize)> = Vec::new();
    let mut row_near = vec![false; bh];
    let mut min_bx = bw;
    let mut max_bx = 0usize;
    for by in 0..bh {
        for bx in 0..bw {
            let bi = by * bw + bx;
            if !eligible[bi] {
                continue;
            }
            let x0 = bx * 8;
            let y0 = by * 8;
            if x0 + 8 > w || y0 + 8 > h {
                continue;
            }
            if has_contrast_8x8(src, x0, y0, 20) {
                active_blocks.push((bx, by));
                min_bx = min_bx.min(bx);
                max_bx = max_bx.max(bx);
                let r0 = by.saturating_sub(16);
                let r1 = (by + 12).min(bh - 1);
                for slot in &mut row_near[r0..=r1] {
                    *slot = true;
                }
            }
        }
    }
    if active_blocks.len() < 2 {
        return Vec::new();
    }
    let col_lo = min_bx.saturating_sub(32);
    let col_hi = (max_bx + 32).min(bw - 1);
    let near_rows = row_near.iter().filter(|&&r| r).count();
    let near_blocks = near_rows * (col_hi - col_lo + 1);

    let source_blocks = |sx: usize, sy: usize| -> [(usize, usize); 4] {
        let bx0 = sx / 8;
        let by0 = sy / 8;
        let bx1 = sx.div_ceil(8);
        let by1 = sy.div_ceil(8);
        [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]
    };

    let mut exact_index: HashMap<u64, Vec<(u16, u16)>> =
        HashMap::with_capacity(active_blocks.len() * 8 + bw * bh / 4);
    let mut coarse_index: HashMap<u64, Vec<(u16, u16)>> = if max_near_sse > 0.0 {
        HashMap::with_capacity(active_blocks.len() * 8 + bw * bh / 4)
    } else {
        HashMap::new()
    };

    // 1. Index all non-eligible 8x8 grid positions across `recon` (fast global UI/glyph matches)
    //    plus 1-px stride patches inside `row_near x [col_lo..=col_hi]` whose footprint is strictly `!eligible`.
    let y_stride = if w >= 2560 && near_blocks > 24_000 {
        2
    } else {
        1
    };
    for (by, &near_r) in row_near.iter().enumerate().take(bh) {
        let y0 = by * 8;
        if y0 + 8 > h {
            continue;
        }
        for bx in 0..bw {
            let x0 = bx * 8;
            if x0 + 8 > w {
                continue;
            }
            let bi = by * bw + bx;
            if eligible[bi] {
                continue;
            }
            if !has_contrast_8x8(recon, x0, y0, 18) {
                continue;
            }
            let eh = hash_patch_8x8(recon, x0, y0);
            let entry = exact_index.entry(eh).or_default();
            if entry.len() < 4 {
                entry.push((x0 as u16, y0 as u16));
            }
            if max_near_sse > 0.0 {
                let ch = hash_patch_8x8_coarse(recon, x0, y0);
                let centry = coarse_index.entry(ch).or_default();
                if centry.len() < 4 {
                    centry.push((x0 as u16, y0 as u16));
                }
            }
            if near_r && bx >= col_lo && bx <= col_hi {
                let mut sy = y0;
                while sy < y0 + 8 && sy + 8 <= h {
                    for sx in x0..(x0 + 8).min(w.saturating_sub(7)) {
                        if sx == x0 && sy == y0 {
                            continue;
                        }
                        let sbs = source_blocks(sx, sy);
                        if sbs.iter().any(|&(sbx, sby)| eligible[sby * bw + sbx]) {
                            continue;
                        }
                        if has_contrast_8x8(recon, sx, sy, 18) {
                            let eh2 = hash_patch_8x8(recon, sx, sy);
                            let e2 = exact_index.entry(eh2).or_default();
                            if e2.len() < 4 {
                                e2.push((sx as u16, sy as u16));
                            }
                            if max_near_sse > 0.0 {
                                let ch2 = hash_patch_8x8_coarse(recon, sx, sy);
                                let c2 = coarse_index.entry(ch2).or_default();
                                if c2.len() < 4 {
                                    c2.push((sx as u16, sy as u16));
                                }
                            }
                        }
                    }
                    sy += y_stride;
                }
            }
        }
    }

    // 2. Match eligible Intra blocks against index (and index unmatched eligible blocks as anchors!).
    let mut is_chosen = vec![false; nblocks];
    let mut pinned = vec![false; nblocks];
    let mut recent_mvs: Vec<(i16, i16)> = Vec::with_capacity(32);
    let mut matches: Vec<(usize, usize, i16, i16)> = Vec::new();

    for &(bx, by) in &active_blocks {
        let bi = by * bw + bx;
        let x0 = bx * 8;
        let y0 = by * 8;
        let mut best: Option<(usize, usize, f64)> = None;

        if !pinned[bi] {
            let is_valid = |sx: usize, sy: usize, is_chosen: &[bool]| -> bool {
                if sx + 8 > w || sy + 8 > h {
                    return false;
                }
                if sx + 8 > x0 && sx < x0 + 8 && sy + 8 > y0 && sy < y0 + 8 {
                    return false;
                }
                let sbs = source_blocks(sx, sy);
                for &(sbx, sby) in &sbs {
                    if sbx >= bw || sby >= bh || is_chosen[sby * bw + sbx] {
                        return false;
                    }
                }
                true
            };

            for &(rdx, rdy) in &recent_mvs {
                let sx = x0 as isize + rdx as isize;
                let sy = y0 as isize + rdy as isize;
                if sx >= 0 && sy >= 0 {
                    let (usx, usy) = (sx as usize, sy as usize);
                    if is_valid(usx, usy, &is_chosen) {
                        let sse = patch_sse_8x8(src, x0, y0, recon, usx, usy);
                        if sse <= max_near_sse && best.is_none_or(|b| sse < b.2) {
                            best = Some((usx, usy, sse));
                            if sse == 0.0 {
                                break;
                            }
                        }
                    }
                }
            }

            if best.is_none_or(|b| b.2 > 0.0) {
                let eh = hash_patch_8x8(src, x0, y0);
                if let Some(cands) = exact_index.get(&eh) {
                    for &(csx, csy) in cands {
                        let (usx, usy) = (csx as usize, csy as usize);
                        if is_valid(usx, usy, &is_chosen) {
                            let sse = patch_sse_8x8(src, x0, y0, recon, usx, usy);
                            if sse <= max_near_sse && best.is_none_or(|b| sse < b.2) {
                                best = Some((usx, usy, sse));
                                if sse == 0.0 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if best.is_none_or(|b| b.2 > 0.0) && max_near_sse > 0.0 {
                let ch = hash_patch_8x8_coarse(src, x0, y0);
                if let Some(cands) = coarse_index.get(&ch) {
                    for &(csx, csy) in cands {
                        let (usx, usy) = (csx as usize, csy as usize);
                        if is_valid(usx, usy, &is_chosen) {
                            let sse = patch_sse_8x8(src, x0, y0, recon, usx, usy);
                            if sse <= max_near_sse && best.is_none_or(|b| sse < b.2) {
                                best = Some((usx, usy, sse));
                            }
                        }
                    }
                }
            }
        }

        if let Some((sx, sy, _)) = best {
            let dx = (sx as isize - x0 as isize) as i16;
            let dy = (sy as isize - y0 as isize) as i16;
            is_chosen[bi] = true;
            for &(sbx, sby) in &source_blocks(sx, sy) {
                pinned[sby * bw + sbx] = true;
            }
            if !recent_mvs.contains(&(dx, dy)) {
                if recent_mvs.len() >= 32 {
                    recent_mvs.pop();
                }
                recent_mvs.insert(0, (dx, dy));
            }
            matches.push((bx, by, dx, dy));
        } else {
            // Unmatched eligible block stays an Intra anchor -> index its patches in `recon`!
            let x_start = x0.saturating_sub(7);
            let y_start = if y_stride == 2 {
                y0.saturating_sub(6)
            } else {
                y0.saturating_sub(7)
            };
            let mut sy = y_start;
            while sy <= y0 && sy + 8 <= h {
                let mut sx = x_start;
                while sx <= x0 && sx + 8 <= w {
                    let sbs = source_blocks(sx, sy);
                    let ok = sbs.iter().all(|&(sbx, sby)| {
                        let sbi = sby * bw + sbx;
                        !is_chosen[sbi] && (!eligible[sbi] || (sbx <= bx && sby <= by))
                    });
                    if ok && has_contrast_8x8(recon, sx, sy, 18) {
                        let eh = hash_patch_8x8(recon, sx, sy);
                        let e = exact_index.entry(eh).or_default();
                        if e.len() < 4 {
                            e.push((sx as u16, sy as u16));
                        }
                        if max_near_sse > 0.0 {
                            let ch = hash_patch_8x8_coarse(recon, sx, sy);
                            let c = coarse_index.entry(ch).or_default();
                            if c.len() < 4 {
                                c.push((sx as u16, sy as u16));
                            }
                        }
                    }
                    sx += 1;
                }
                sy += y_stride;
            }
        }
    }

    matches
}

/// Parallel in-block palette for an 8x8 block (2..=8 colors, inside-block contexts only).
#[derive(Clone, Debug)]
pub struct PaletteBlock {
    pub colors: Vec<(i16, i16, i16)>, // (Y, Co, Cg)
    pub indices: [u8; 64],
}

/// Build an optimal 2..=8 color palette for an 8x8 block (exact if <= 8 unique colors,
/// otherwise deterministic k-means seeded by farthest-point sampling).
/// Returns `None` if block is flat (1 color) or palette doesn't fit cleanly.
pub fn fit_palette_8x8(
    src: &YCoCgFrame,
    x0: usize,
    y0: usize,
    qstep: i32,
) -> Option<(PaletteBlock, f64)> {
    let w = src.width;
    let h = src.height;
    let mut pixels = [(0i16, 0i16, 0i16); 64];
    if x0 + 8 <= w && y0 + 8 <= h {
        for r in 0..8 {
            let row = (y0 + r) * w + x0;
            for c in 0..8 {
                let i = row + c;
                pixels[r * 8 + c] = (src.y[i], src.co[i], src.cg[i]);
            }
        }
    } else {
        for r in 0..8 {
            let yy = (y0 + r).min(h - 1);
            let row = yy * w;
            for c in 0..8 {
                let xx = (x0 + c).min(w - 1);
                let i = row + xx;
                pixels[r * 8 + c] = (src.y[i], src.co[i], src.cg[i]);
            }
        }
    }

    // Count unique colors across all 64 pixels for the first 8 unique entries so `top8_cov` and
    // `max_cnt` match the 32-lane GPU SIMD-ballot palette fit bit-for-bit.
    let mut uniq: Vec<((i16, i16, i16), u8)> = Vec::with_capacity(8);
    let mut exceeded_8 = false;
    for &p in &pixels {
        if let Some(slot) = uniq.iter_mut().find(|(c, _)| *c == p) {
            slot.1 += 1;
        } else if uniq.len() < MAX_PALETTE_COLORS {
            uniq.push((p, 1));
        } else {
            exceeded_8 = true;
        }
    }

    if !exceeded_8 && uniq.len() <= 1 {
        return None;
    }

    // Sort colors by descending frequency so index 0 is the most frequent background color!
    if !exceeded_8 {
        uniq.sort_by_key(|a| std::cmp::Reverse(a.1));
        let colors: Vec<(i16, i16, i16)> = uniq.into_iter().map(|(c, _)| c).collect();
        let mut indices = [0u8; 64];
        for (i, &p) in pixels.iter().enumerate() {
            indices[i] = colors.iter().position(|&c| c == p).unwrap() as u8;
        }
        return Some((PaletteBlock { colors, indices }, 0.0));
    }

    if qstep <= 4 {
        return None;
    }

    // Guard lossy 2..4-color k-means against smooth gradients/shadows: require a genuine flat
    // background cluster (`max_cnt >= 10 && top8_cov >= 20`) and a sharp 1-pixel contrast step
    // (`max_step * 2 >= y_range && y_range >= 40`) so smooth ramps stay on DCT + postfilter.
    let top8_cov: u16 = uniq.iter().map(|&(_, c)| c as u16).sum();
    let max_cnt: u8 = uniq.iter().map(|&(_, c)| c).max().unwrap_or(0);
    if top8_cov < 20 || max_cnt < 10 {
        return None;
    }
    let min_y = pixels.iter().map(|p| p.0 as i32).min().unwrap_or(0);
    let max_y = pixels.iter().map(|p| p.0 as i32).max().unwrap_or(0);
    let y_range = max_y - min_y;
    let mut max_step = 0i32;
    for r in 0..8 {
        for c in 0..8 {
            let y0_px = pixels[r * 8 + c].0 as i32;
            if c < 7 {
                max_step = max_step.max((y0_px - pixels[r * 8 + c + 1].0 as i32).abs());
            }
            if r < 7 {
                max_step = max_step.max((y0_px - pixels[(r + 1) * 8 + c].0 as i32).abs());
            }
        }
    }
    if y_range < 40 || max_step * 2 < y_range {
        return None;
    }

    // Lossy palette: try K = 2, 3, 4 (text + antialiased edges often cluster tightly into 2-4 levels!).
    // Pick best K by approximate R-D (palette header ~24 bits/color, index ~log2(K)/2 bits/pixel).
    let lambda = (qstep as f64 / 4.0).powi(2) * 0.25;
    let mut best: Option<(PaletteBlock, f64, f64)> = None;

    for k in [2usize, 3, 4] {
        // Farthest-point seeding starting from pixel 0.
        let mut centers = Vec::with_capacity(k);
        centers.push(pixels[0]);
        while centers.len() < k {
            let mut far_p = pixels[0];
            let mut far_d = -1.0_f64;
            for &p in &pixels {
                let dmin = centers
                    .iter()
                    .map(|&c| color_dist2(p, c))
                    .fold(f64::INFINITY, f64::min);
                if dmin > far_d {
                    far_d = dmin;
                    far_p = p;
                }
            }
            if far_d <= 0.0 {
                break;
            }
            centers.push(far_p);
        }
        if centers.len() < 2 {
            continue;
        }
        let mut indices = [0u8; 64];
        for _iter in 0..4 {
            let mut sums = vec![(0i64, 0i64, 0i64, 0i64); centers.len()];
            for (i, &p) in pixels.iter().enumerate() {
                let mut bi = 0;
                let mut bd = f64::INFINITY;
                for (ci, &c) in centers.iter().enumerate() {
                    let d = color_dist2(p, c);
                    if d < bd {
                        bd = d;
                        bi = ci;
                    }
                }
                indices[i] = bi as u8;
                sums[bi].0 += p.0 as i64;
                sums[bi].1 += p.1 as i64;
                sums[bi].2 += p.2 as i64;
                sums[bi].3 += 1;
            }
            for (ci, s) in sums.iter().enumerate() {
                if s.3 > 0 {
                    centers[ci] = (
                        ((s.0 + s.3 / 2) / s.3).clamp(0, 255) as i16,
                        div_round_i64(s.1, s.3).clamp(-255, 255) as i16,
                        div_round_i64(s.2, s.3).clamp(-255, 255) as i16,
                    );
                }
            }
        }
        // Sort by frequency descending so index 0 is dominant.
        let mut counts = vec![0u8; centers.len()];
        for &idx in &indices {
            counts[idx as usize] += 1;
        }
        let mut order: Vec<usize> = (0..centers.len()).filter(|&i| counts[i] > 0).collect();
        if order.len() < 2 {
            continue;
        }
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
        let mut remap = [0u8; MAX_PALETTE_COLORS];
        let mut sorted_colors = Vec::with_capacity(order.len());
        for (new_i, &old_i) in order.iter().enumerate() {
            remap[old_i] = new_i as u8;
            sorted_colors.push(centers[old_i]);
        }
        let mut sse = 0.0;
        for (i, &p) in pixels.iter().enumerate() {
            let ni = remap[indices[i] as usize];
            indices[i] = ni;
            sse += color_dist2(p, sorted_colors[ni as usize]);
        }
        let approx_bits =
            sorted_colors.len() as f64 * 22.0 + 64.0 * (sorted_colors.len() as f64).log2() * 0.55;
        let cost = sse + lambda * approx_bits;
        if best.as_ref().is_none_or(|b| cost < b.2) {
            best = Some((
                PaletteBlock {
                    colors: sorted_colors,
                    indices,
                },
                sse,
                cost,
            ));
        }
    }

    best.map(|(pb, sse, _)| (pb, sse))
}

#[inline]
fn color_dist2(a: (i16, i16, i16), b: (i16, i16, i16)) -> f64 {
    let (wco, wcg) = crate::color::ycocg_rd_weight_chroma();
    let dy = (a.0 - b.0) as f64;
    let dco = (a.1 - b.1) as f64;
    let dcg = (a.2 - b.2) as f64;
    dy * dy + dco * dco * wco + dcg * dcg * wcg
}

#[inline]
fn div_round_i64(num: i64, den: i64) -> i64 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}
