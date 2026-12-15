//! Motion for screen content, from the source alone: candidate shifts (scrolling, dragging) and
//! exact copies.
//!
//! Screen content moves rigidly. A scrolled or dragged region is the previous picture's pixels at a
//! whole-pixel offset, and most of a screen doesn't change at all. A superblock that equals the
//! previous source at some offset can be coded as an inter block with that motion vector and no
//! residual: its picture is then the previous reconstruction moved, as good as it was. That covers
//! unchanged content, scrolling and window drags at a few bits a superblock.
//!
//! - [`ShiftFinder`] proposes candidate offsets from per-band row and column hashes.
//! - [`sb_matches`] checks that a superblock is an exact copy at an offset.
//! - [`inter_sb_cover`] covers a superblock with the largest legal blocks ([`inter_sb_cover128`] a
//!   128x128 one).
//! - [`Motion::classify_ex`] also finds copies of an older picture (GOLDEN_FRAME's).
//! - [`Motion::apply`] / [`Motion::apply_ex`] make a picture's partition with its copies covered.
use crate::dsp::Sample;
use crate::types::{Block, BlockInter, ERR_INVALID, GOLDEN, Tiles};

/// A whole-pixel offset into the previous picture: the superblock at (x, y) copies (x + dx, y + dy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shift {
    pub dx: i32,
    pub dy: i32,
}

/// A plane: samples `stride` apart per row, `width` x `height` of them in use.
#[derive(Clone, Copy, Debug)]
pub struct PlaneS<'a, P> {
    pub data: &'a [P],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// An 8-bit plane.
pub type Plane<'a> = PlaneS<'a, u8>;
/// A 10-bit plane (`0..=1023` samples stored in `u16`; `stride` in samples).
pub type Plane16<'a> = PlaneS<'a, u16>;

/// Whether the 64x64 superblock (luma 64 x 64 at sb_x * 64, sb_y * 64; chroma 32 x 32 for 4:2:0,
/// `planes` 1 or 3) of `cur` equals `prev` at `shift`, over the part inside the picture. The
/// displaced area must lie inside `prev` (no edge extension). Chroma shifts are half the luma ones,
/// so an odd luma shift can't be an exact chroma copy and doesn't match.
pub fn sb_matches(cur: &[Plane; 3], prev: &[Plane; 3], planes: usize, sb_x: usize, sb_y: usize, shift: Shift) -> bool {
    sb_matches_ss(cur, prev, planes, 1, sb_x, sb_y, shift)
}

/// 10-bit [`sb_matches`].
pub fn sb_matches_16(
    cur: &[Plane16; 3],
    prev: &[Plane16; 3],
    planes: usize,
    sb_x: usize,
    sb_y: usize,
    shift: Shift,
) -> bool {
    sb_matches_ss_sample(cur, prev, planes, 1, sb_x, sb_y, shift)
}

/// [`sb_matches`] with the chroma subsampling `ss`: 1 (4:2:0, as there) or 0 (4:4:4: chroma 64 x 64
/// at the luma shift, odd ones too: a 4:4:4 inter block's chroma predicts at its luma motion
/// vector, so a whole-sample one is an exact copy in every plane).
pub fn sb_matches_ss(
    cur: &[Plane; 3],
    prev: &[Plane; 3],
    planes: usize,
    ss: usize,
    sb_x: usize,
    sb_y: usize,
    shift: Shift,
) -> bool {
    sb_matches_ss_sample(cur, prev, planes, ss, sb_x, sb_y, shift)
}

/// 10-bit [`sb_matches_ss`].
pub fn sb_matches_ss_16(
    cur: &[Plane16; 3],
    prev: &[Plane16; 3],
    planes: usize,
    ss: usize,
    sb_x: usize,
    sb_y: usize,
    shift: Shift,
) -> bool {
    sb_matches_ss_sample(cur, prev, planes, ss, sb_x, sb_y, shift)
}

fn sb_matches_ss_sample<P: Sample>(
    cur: &[PlaneS<'_, P>; 3],
    prev: &[PlaneS<'_, P>; 3],
    planes: usize,
    ss: usize,
    sb_x: usize,
    sb_y: usize,
    shift: Shift,
) -> bool {
    if planes == 3 && ss != 0 && (shift.dx & 1 != 0 || shift.dy & 1 != 0) {
        return false;
    }
    for p in 0..planes {
        let sub = if p == 0 { 0 } else { ss };
        let side = 64 >> sub;
        let (c, q) = (&cur[p], &prev[p]);
        let x0 = sb_x * side;
        let y0 = sb_y * side;
        if x0 >= c.width || y0 >= c.height {
            continue;
        }
        let w = side.min(c.width - x0);
        let h = side.min(c.height - y0);
        let (dx, dy) = (shift.dx >> sub, shift.dy >> sub);
        let (px, py) = (x0 as i64 + dx as i64, y0 as i64 + dy as i64);
        if px < 0 || py < 0 || px as usize + w > q.width || py as usize + h > q.height {
            return false;
        }
        let (px, py) = (px as usize, py as usize);
        let rows = |row: usize| (&c.data[(y0 + row) * c.stride + x0..], &q.data[(py + row) * q.stride + px..]);
        // (whole rows as fixed-size arrays: compared inline, not by a memcmp call a row)
        let same = match w {
            64 => (0..h).all(|r| {
                let (a, b) = rows(r);
                <&[P; 64]>::try_from(&a[..64]).unwrap() == <&[P; 64]>::try_from(&b[..64]).unwrap()
            }),
            32 => (0..h).all(|r| {
                let (a, b) = rows(r);
                <&[P; 32]>::try_from(&a[..32]).unwrap() == <&[P; 32]>::try_from(&b[..32]).unwrap()
            }),
            _ => (0..h).all(|r| {
                let (a, b) = rows(r);
                a[..w] == b[..w]
            }),
        };
        if !same {
            return false;
        }
    }
    true
}

/// Whether the 64x64 at (sb_x, sb_y) of luma plane `cur` looks like `old`'s at no shift: a sample
/// of its rows (every 8th, from the 5th) equal. A cheap test for choosing among older pictures
/// ([`Motion::classify_multi`]), not a copy's check ([`sb_matches`] is). Planes of another size
/// don't match.
pub fn golden_score(cur: &Plane, old: &Plane, sb_x: usize, sb_y: usize) -> bool {
    golden_score_sample(cur, old, sb_x, sb_y)
}

/// 10-bit [`golden_score`].
pub fn golden_score_16(cur: &Plane16, old: &Plane16, sb_x: usize, sb_y: usize) -> bool {
    golden_score_sample(cur, old, sb_x, sb_y)
}

fn golden_score_sample<P: Sample>(cur: &PlaneS<'_, P>, old: &PlaneS<'_, P>, sb_x: usize, sb_y: usize) -> bool {
    if old.width != cur.width || old.height != cur.height {
        return false;
    }
    let (x0, y0) = (sb_x * 64, sb_y * 64);
    if x0 >= cur.width || y0 >= cur.height {
        return false;
    }
    let (w, h) = (64.min(cur.width - x0), 64.min(cur.height - y0));
    let first = if h > 4 { 4 } else { 0 };
    (first..h).step_by(8).all(|r| {
        let y = y0 + r;
        cur.data[y * cur.stride + x0..][..w] == old.data[y * old.stride + x0..][..w]
    })
}

/// The blocks that cover superblock (sb_row, sb_col) with the largest legal partition (decisions.h's
/// rules): NONE where it fits, HORZ / VERT where only the top / left half is inside the coded area,
/// SPLIT where neither is. Every block is 8x8 or larger (MiCols and MiRows are even). Fields other
/// than the position and size are left at `template`'s values.
pub fn inter_sb_cover(mi_rows: i32, mi_cols: i32, sb_row: i32, sb_col: i32, template: &Block, out: &mut Vec<Block>) {
    cover_node(mi_rows, mi_cols, sb_row * 16, sb_col * 16, 16, template, out);
}

/// [`inter_sb_cover`] of the 128x128 superblock (sb_row, sb_col) (128x128 units, fp.sb128): one
/// 128x128 block where it fits, a 128x64 / 64x128 one where only the top / left half is inside the
/// coded area, else its quadrants' covers.
pub fn inter_sb_cover128(mi_rows: i32, mi_cols: i32, sb_row: i32, sb_col: i32, template: &Block, out: &mut Vec<Block>) {
    cover_node(mi_rows, mi_cols, sb_row * 32, sb_col * 32, 32, template, out);
}

fn cover_node(mi_rows: i32, mi_cols: i32, r: i32, c: i32, n: i32, t: &Block, out: &mut Vec<Block>) {
    fn bsize(w4: i32, h4: i32) -> u8 {
        use crate::tables::*;
        (match (w4, h4) {
            (32, 32) => BLOCK_128X128,
            (32, 16) => BLOCK_128X64,
            (16, 32) => BLOCK_64X128,
            (16, 16) => BLOCK_64X64,
            (16, 8) => BLOCK_64X32,
            (8, 16) => BLOCK_32X64,
            (8, 8) => BLOCK_32X32,
            (8, 4) => BLOCK_32X16,
            (4, 8) => BLOCK_16X32,
            (4, 4) => BLOCK_16X16,
            (4, 2) => BLOCK_16X8,
            (2, 4) => BLOCK_8X16,
            (2, 2) => BLOCK_8X8,
            _ => unreachable!("no {w4}x{h4} (4x4 units) block in the cover"),
        }) as u8
    }
    if r >= mi_rows || c >= mi_cols {
        return;
    }
    let half = n / 2;
    let below = r + half >= mi_rows;
    let right = c + half >= mi_cols;
    let mut emit = |w4: i32, h4: i32| {
        out.push(Block {
            mi_row: r as u16,
            mi_col: c as u16,
            bsize: bsize(w4, h4),
            ..*t
        });
    };
    match (below, right) {
        (false, false) => emit(n, n),
        (true, false) => emit(n, half),
        (false, true) => emit(half, n),
        (true, true) => {
            for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                cover_node(mi_rows, mi_cols, r + dr, c + dc, half, t, out);
            }
        }
    }
}

/// Saved row/column band hashes for a past picture, keyed by caller-provided monotonic nonzero ID.
struct PicHashes {
    id: u64,
    size: (usize, usize, i32),
    rows: Vec<Vec<u64>>,
    cols: Vec<Vec<u64>>,
}

/// Candidate shifts from the previous picture to this one, from 64-sample bands: per band of
/// columns, row hashes (vertical motion), and per band of rows, column hashes (horizontal motion).
/// Each band votes for the offsets at which its rows (columns) reappear; offsets that enough rows
/// agree on, in some band, are proposed. Only bands with a changed superblock are hashed, in both
/// pictures, on up to `threads` threads.
pub struct ShiftFinder {
    threads: usize,
    /// [`ShiftFinder::candidates_next`]'s: the hashes of the last picture it was given as `cur`,
    /// per band of columns (its row hashes) and per band of rows (its column hashes); empty where
    /// they aren't known. A picture of another size than `cached_size` has none.
    rows_cache: Vec<Vec<u64>>,
    cols_cache: Vec<Vec<u64>>,
    cached_size: (usize, usize, i32),
    /// Nonzero ID of the picture currently in `rows_cache`/`cols_cache` (`0` = anonymous).
    cached_id: u64,
    /// Recently hashed pictures (MRU first, up to 5) keyed by caller-provided monotonic nonzero ID,
    /// so `GOLDEN_FRAME` candidates already hashed as `cur`/`prev` are not re-hashed.
    saved: Vec<PicHashes>,
    /// Recycled band-hash buffers to avoid steady-state heap allocations.
    spare: Vec<Vec<u64>>,
}

const MAX_SAVED_HASH_PICS: usize = 5;

impl Default for ShiftFinder {
    fn default() -> Self {
        Self::new()
    }
}

/// One thread's buffers for [`ShiftFinder`].
#[derive(Default)]
struct BandScratch {
    #[cfg(test)]
    now: Vec<u64>,
    #[cfg(test)]
    before: Vec<u64>,
    #[cfg(test)]
    index: Vec<(u64, u32)>,
    /// [`BandScratch::vote`]'s table of `before`'s lines: (hash, first line, count; 0: empty)
    table: Vec<(u64, u32, u32)>,
    votes: Vec<(i32, u32)>,
    col_hash: Vec<u32>,
}

impl ShiftFinder {
    pub fn new() -> ShiftFinder {
        ShiftFinder {
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(8),
            rows_cache: Vec::new(),
            cols_cache: Vec::new(),
            cached_size: (0, 0, 0),
            cached_id: 0,
            saved: Vec::new(),
            spare: Vec::new(),
        }
    }

    fn recycle(&mut self, mut v: Vec<u64>) {
        if v.capacity() > 0 && self.spare.len() < 512 {
            v.clear();
            self.spare.push(v);
        }
    }

    fn take_spare(&mut self) -> Vec<u64> {
        self.spare.pop().unwrap_or_default()
    }

    fn save_pic(&mut self, id: u64, size: (usize, usize, i32), rows: Vec<Vec<u64>>, cols: Vec<Vec<u64>>) {
        if id == 0 {
            for v in rows.into_iter().chain(cols) {
                self.recycle(v);
            }
            return;
        }
        if let Some(pos) = self.saved.iter().position(|e| e.id == id && e.size == size) {
            let mut entry = self.saved.remove(pos);
            if entry.rows.len() < rows.len() {
                entry.rows.resize_with(rows.len(), Vec::new);
            }
            if entry.cols.len() < cols.len() {
                entry.cols.resize_with(cols.len(), Vec::new);
            }
            for (dst, src) in entry.rows.iter_mut().zip(rows) {
                if !src.is_empty() {
                    let old = std::mem::replace(dst, src);
                    self.recycle(old);
                } else {
                    self.recycle(src);
                }
            }
            for (dst, src) in entry.cols.iter_mut().zip(cols) {
                if !src.is_empty() {
                    let old = std::mem::replace(dst, src);
                    self.recycle(old);
                } else {
                    self.recycle(src);
                }
            }
            self.saved.insert(0, entry);
            return;
        }
        if self.saved.len() >= MAX_SAVED_HASH_PICS
            && let Some(evicted) = self.saved.pop()
        {
            for v in evicted.rows.into_iter().chain(evicted.cols) {
                self.recycle(v);
            }
        }
        self.saved.insert(0, PicHashes { id, size, rows, cols });
    }

    fn take_saved(&mut self, id: u64, size: (usize, usize, i32)) -> Option<PicHashes> {
        if id == 0 {
            return None;
        }
        let pos = self.saved.iter().position(|e| e.id == id && e.size == size)?;
        Some(self.saved.remove(pos))
    }

    /// Up to `max` candidate shifts from `prev` to `cur` (luma planes of one size), best supported
    /// first, excluding no motion. Bands where `changed` (per 64x64, raster, `sb_cols` wide) is all
    /// zero are skipped.
    pub fn candidates(&mut self, cur: &Plane, prev: &Plane, changed: &[u8], sb_cols: usize, max: usize) -> Vec<Shift> {
        self.search_sample(cur, prev, changed, sb_cols, max, None, 0, 0)
    }

    /// 10-bit [`ShiftFinder::candidates`].
    pub fn candidates_16(
        &mut self,
        cur: &Plane16,
        prev: &Plane16,
        changed: &[u8],
        sb_cols: usize,
        max: usize,
    ) -> Vec<Shift> {
        self.search_sample(cur, prev, changed, sb_cols, max, None, 0, 0)
    }

    /// [`ShiftFinder::candidates`] for the next picture of a sequence: the same shifts, from less
    /// hashing. `changed` must be exact: a 64x64 marked 0 equals `prev`'s in every luma sample (as
    /// [`Motion::classify`]'s unchanged ones do), so its lines' hashes are `prev`'s. With
    /// `continues`, `prev` is the last picture given here as `cur` (or equals it), whose hashes
    /// were kept: they're `prev`'s, and only the changed 64x64s' lines are hashed. `cur`'s are kept
    /// for the next call (bands not searched are unchanged, so their kept hashes stay right).
    pub fn candidates_next(
        &mut self,
        cur: &Plane,
        prev: &Plane,
        changed: &[u8],
        sb_cols: usize,
        max: usize,
        continues: bool,
    ) -> Vec<Shift> {
        self.search_sample(cur, prev, changed, sb_cols, max, Some(continues), 0, 0)
    }

    /// 10-bit [`ShiftFinder::candidates_next`].
    pub fn candidates_next_16(
        &mut self,
        cur: &Plane16,
        prev: &Plane16,
        changed: &[u8],
        sb_cols: usize,
        max: usize,
        continues: bool,
    ) -> Vec<Shift> {
        self.search_sample(cur, prev, changed, sb_cols, max, Some(continues), 0, 0)
    }

    /// The kept hashes are no picture's: the next [`ShiftFinder::candidates_next`] hashes `prev`.
    pub fn forget(&mut self) {
        self.rows_cache.iter_mut().for_each(Vec::clear);
        self.cols_cache.iter_mut().for_each(Vec::clear);
        self.cached_id = 0;
        self.saved.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn search_sample<P: MotionSample>(
        &mut self,
        cur: &PlaneS<'_, P>,
        prev: &PlaneS<'_, P>,
        changed: &[u8],
        sb_cols: usize,
        max: usize,
        cache: Option<bool>,
        cur_id: u64,
        prev_id: u64,
    ) -> Vec<Shift> {
        let (w, h) = (cur.width, cur.height);
        if prev.width != w || prev.height != h {
            if cache.is_some() {
                self.forget();
            }
            return Vec::new();
        }
        let size = (w, h, P::BD);
        let (nv, nh) = (w.div_ceil(64), h.div_ceil(64));
        if let Some(continues) = cache {
            if self.cached_size != size {
                self.forget();
                self.spare.clear();
            } else if !continues {
                let old_id = self.cached_id;
                if old_id != 0 {
                    let old_rows = std::mem::take(&mut self.rows_cache);
                    let old_cols = std::mem::take(&mut self.cols_cache);
                    self.cached_id = 0;
                    self.save_pic(old_id, size, old_rows, old_cols);
                } else {
                    self.rows_cache.iter_mut().for_each(Vec::clear);
                    self.cols_cache.iter_mut().for_each(Vec::clear);
                }
                if let Some(hit) = self.take_saved(prev_id, size) {
                    self.rows_cache = hit.rows;
                    self.cols_cache = hit.cols;
                    self.cached_id = prev_id;
                }
            }
            self.cached_size = size;
            self.rows_cache.resize_with(nv, Vec::new);
            self.cols_cache.resize_with(nh, Vec::new);
        }
        // (exact `changed`: an unchanged 64x64's lines are prev's)
        let exact = cache.is_some();
        let sb_rows = changed.len() / sb_cols.max(1);
        let at = |r: usize, c: usize| changed.get(r * sb_cols + c).copied().unwrap_or(0) != 0;
        // (vertical, band, prev_hashes, cur_hashes): bands of columns vote for vertical
        // shifts, bands of rows horizontal ones.
        let mut bands: Vec<(bool, usize, Vec<u64>, Vec<u64>)> = Vec::with_capacity(nv + nh);
        for b in 0..nv {
            if (0..sb_rows).any(|r| at(r, b)) {
                let prev_h = if exact { std::mem::take(&mut self.rows_cache[b]) } else { Vec::new() };
                let cur_h = if exact { self.take_spare() } else { Vec::new() };
                bands.push((true, b, prev_h, cur_h));
            }
        }
        for b in 0..nh {
            if (0..sb_cols).any(|c| at(b, c)) {
                let prev_h = if exact { std::mem::take(&mut self.cols_cache[b]) } else { Vec::new() };
                let cur_h = if exact { self.take_spare() } else { Vec::new() };
                bands.push((false, b, prev_h, cur_h));
            }
        }
        let per = bands.len().div_ceil(self.threads.max(1)).max(1);
        let mut parts: Vec<_> = bands.chunks_mut(per).map(|p| (p, Vec::<(Shift, u32)>::new())).collect();
        crate::pool::each(&mut parts, |(part, out)| {
            let mut t = BandScratch::default();
            for (vertical, b, prev_h, cur_h) in part.iter_mut() {
                let (vertical, b) = (*vertical, *b);
                let n = if vertical { h } else { w };
                // prev's hashes: kept, or made
                if prev_h.len() != n {
                    if vertical {
                        row_hashes(prev, b * 64, w.min(b * 64 + 64), h, prev_h);
                    } else {
                        t.col_hashes(prev, b * 64, h.min(b * 64 + 64), None);
                        prev_h.clear();
                        prev_h.extend(t.col_hash.iter().map(|&k| k as u64));
                    }
                }
                if vertical {
                    let (x0, x1) = (b * 64, w.min(b * 64 + 64));
                    if exact {
                        row_hashes_from(cur, x0, x1, h, prev_h, |j| !at(j, b), cur_h);
                    } else {
                        row_hashes(cur, x0, x1, h, cur_h);
                    }
                    out.extend(t.vote_slices(cur_h, prev_h).into_iter().map(|(s, n)| (Shift { dx: 0, dy: s }, n)));
                } else {
                    let (y0, y1) = (b * 64, h.min(b * 64 + 64));
                    if exact {
                        t.col_hashes(cur, y0, y1, Some(&|c| at(b, c)));
                        cur_h.clear();
                        cur_h.reserve(w);
                        let col = &t.col_hash;
                        cur_h.extend((0..w).map(|x| if at(b, x / 64) { col[x] as u64 } else { prev_h[x] }));
                    } else {
                        t.col_hashes(cur, y0, y1, None);
                        cur_h.clear();
                        cur_h.extend(t.col_hash.iter().map(|&k| k as u64));
                    }
                    out.extend(t.vote_slices(cur_h, prev_h).into_iter().map(|(s, n)| (Shift { dx: s, dy: 0 }, n)));
                }
            }
        });
        let found: Vec<(Shift, u32)> = parts.into_iter().flat_map(|(_, out)| out).collect();
        if exact {
            let save_prev = prev_id != 0 && prev_id != cur_id;
            let mut prev_rows = if save_prev { vec![Vec::new(); nv] } else { Vec::new() };
            let mut prev_cols = if save_prev { vec![Vec::new(); nh] } else { Vec::new() };
            for (vertical, b, prev_h, cur_h) in bands {
                if vertical {
                    self.rows_cache[b] = cur_h;
                    if save_prev {
                        prev_rows[b] = prev_h;
                    } else {
                        self.recycle(prev_h);
                    }
                } else {
                    self.cols_cache[b] = cur_h;
                    if save_prev {
                        prev_cols[b] = prev_h;
                    } else {
                        self.recycle(prev_h);
                    }
                }
            }
            if save_prev {
                self.save_pic(prev_id, size, prev_rows, prev_cols);
            }
            self.cached_id = cur_id;
        }
        Self::merge_votes(found, max)
    }

    /// Searches `cur` against a `GOLDEN_FRAME` picture `golden`, reusing `cur`'s hashes already
    /// cached in `rows_cache`/`cols_cache` (from the preceding `classify_last_sample`) and looking
    /// up `golden_id` in `saved` when nonzero. Never overwrites `rows_cache`/`cols_cache`.
    fn search_golden_sample<P: MotionSample>(
        &mut self,
        cur: &PlaneS<'_, P>,
        golden: &PlaneS<'_, P>,
        changed: &[u8],
        sb_cols: usize,
        max: usize,
        golden_id: u64,
    ) -> Vec<Shift> {
        let (w, h) = (cur.width, cur.height);
        if golden.width != w || golden.height != h {
            return Vec::new();
        }
        let size = (w, h, P::BD);
        let (nv, nh) = (w.div_ceil(64), h.div_ceil(64));
        let cur_cached = self.cached_size == size && self.rows_cache.len() == nv && self.cols_cache.len() == nh;
        let mut g_entry = if golden_id != 0 {
            let mut e = self.take_saved(golden_id, size).unwrap_or_else(|| PicHashes {
                id: golden_id,
                size,
                rows: vec![Vec::new(); nv],
                cols: vec![Vec::new(); nh],
            });
            e.rows.resize_with(nv, Vec::new);
            e.cols.resize_with(nh, Vec::new);
            Some(e)
        } else {
            None
        };
        let sb_rows = changed.len() / sb_cols.max(1);
        let at = |r: usize, c: usize| changed.get(r * sb_cols + c).copied().unwrap_or(0) != 0;
        let mut bands: Vec<(bool, usize, Vec<u64>)> = Vec::with_capacity(nv + nh);
        for b in 0..nv {
            if (0..sb_rows).any(|r| at(r, b)) {
                let g_h = g_entry.as_mut().map_or_else(Vec::new, |e| std::mem::take(&mut e.rows[b]));
                bands.push((true, b, g_h));
            }
        }
        for b in 0..nh {
            if (0..sb_cols).any(|c| at(b, c)) {
                let g_h = g_entry.as_mut().map_or_else(Vec::new, |e| std::mem::take(&mut e.cols[b]));
                bands.push((false, b, g_h));
            }
        }
        let cur_rows = &self.rows_cache;
        let cur_cols = &self.cols_cache;
        let per = bands.len().div_ceil(self.threads.max(1)).max(1);
        let mut parts: Vec<_> = bands.chunks_mut(per).map(|p| (p, Vec::<(Shift, u32)>::new())).collect();
        crate::pool::each(&mut parts, |(part, out)| {
            let mut t = BandScratch::default();
            let mut cur_tmp = Vec::new();
            for (vertical, b, g_h) in part.iter_mut() {
                let (vertical, b) = (*vertical, *b);
                let n = if vertical { h } else { w };
                if g_h.len() != n {
                    if vertical {
                        row_hashes(golden, b * 64, w.min(b * 64 + 64), h, g_h);
                    } else {
                        t.col_hashes(golden, b * 64, h.min(b * 64 + 64), None);
                        g_h.clear();
                        g_h.extend(t.col_hash.iter().map(|&k| k as u64));
                    }
                }
                let cached_now: &[u64] = if cur_cached {
                    if vertical { &cur_rows[b] } else { &cur_cols[b] }
                } else {
                    &[]
                };
                let now_slice: &[u64] = if cached_now.len() == n {
                    cached_now
                } else {
                    if vertical {
                        row_hashes(cur, b * 64, w.min(b * 64 + 64), h, &mut cur_tmp);
                    } else {
                        t.col_hashes(cur, b * 64, h.min(b * 64 + 64), None);
                        cur_tmp.clear();
                        cur_tmp.extend(t.col_hash.iter().map(|&k| k as u64));
                    }
                    &cur_tmp
                };
                if vertical {
                    out.extend(t.vote_slices(now_slice, g_h).into_iter().map(|(s, n)| (Shift { dx: 0, dy: s }, n)));
                } else {
                    out.extend(t.vote_slices(now_slice, g_h).into_iter().map(|(s, n)| (Shift { dx: s, dy: 0 }, n)));
                }
            }
        });
        let found: Vec<(Shift, u32)> = parts.into_iter().flat_map(|(_, out)| out).collect();
        if let Some(mut e) = g_entry {
            for (vertical, b, g_h) in bands {
                if vertical {
                    e.rows[b] = g_h;
                } else {
                    e.cols[b] = g_h;
                }
            }
            self.save_pic(golden_id, size, e.rows, e.cols);
        }
        Self::merge_votes(found, max)
    }

    fn merge_votes(mut found: Vec<(Shift, u32)>, max: usize) -> Vec<Shift> {
        // merge: total support per shift, best first
        found.sort_by_key(|&(s, _)| (s.dx, s.dy));
        let mut merged: Vec<(Shift, u32)> = Vec::new();
        for (s, n) in found {
            match merged.last_mut() {
                Some((t, m)) if *t == s => *m += n,
                _ => merged.push((s, n)),
            }
        }
        merged.sort_by(|a, b| b.1.cmp(&a.1).then((a.0.dx, a.0.dy).cmp(&(b.0.dx, b.0.dy))));
        merged.into_iter().take(max).map(|(s, _)| s).collect()
    }
}

impl BandScratch {
    /// FNV-1a (32-bit) down each column of rows y0..y1, all columns at once (it vectorizes). With
    /// `only`, just the columns of the 64-wide pieces it picks (the rest are left at the basis).
    fn col_hashes<P: Sample>(&mut self, y: &PlaneS<'_, P>, y0: usize, y1: usize, only: Option<&dyn Fn(usize) -> bool>) {
        let w = y.width;
        self.col_hash.clear();
        self.col_hash.resize(w, 0x811c_9dc5);
        let Some(only) = only else {
            for row in y0..y1 {
                let line = &y.data[row * y.stride..][..w];
                for (k, &v) in self.col_hash.iter_mut().zip(line) {
                    *k = (*k ^ v.to_i32() as u32).wrapping_mul(0x0100_0193);
                }
            }
            return;
        };
        // runs of picked pieces, each its rows in order (each column's hash as above)
        let pieces = w.div_ceil(64);
        let mut c = 0;
        while c < pieces {
            if !only(c) {
                c += 1;
                continue;
            }
            let start = c;
            while c < pieces && only(c) {
                c += 1;
            }
            let (x0, x1) = (start * 64, w.min(c * 64));
            let ks = &mut self.col_hash[x0..x1];
            for row in y0..y1 {
                let line = &y.data[row * y.stride + x0..][..x1 - x0];
                for (k, &v) in ks.iter_mut().zip(line) {
                    *k = (*k ^ v.to_i32() as u32).wrapping_mul(0x0100_0193);
                }
            }
        }
    }

    /// Offsets d (now[i] == before[i + d], d != 0) supported by at least 8 lines, each with its
    /// count. Lines that repeat (blank rows) don't vote. `before`'s lines go into an
    /// open-addressing table (key, first line, count), so each changed line finds whether its hash
    /// is in `before` exactly once with one probe sequence: the same votes in the same order as
    /// [`BandScratch::vote_sorted`]'s sort and binary searches, which were most of the copy
    /// finder's time on a new picture.
    #[cfg(test)]
    fn vote(&mut self) -> Vec<(i32, u32)> {
        let now = std::mem::take(&mut self.now);
        let before = std::mem::take(&mut self.before);
        let out = self.vote_slices(&now, &before);
        self.now = now;
        self.before = before;
        out
    }

    fn vote_slices(&mut self, now: &[u64], before: &[u64]) -> Vec<(i32, u32)> {
        let bits = (2 * before.len()).max(16).next_power_of_two().trailing_zeros();
        let mask = (1usize << bits) - 1;
        let slot = |k: u64| (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize;
        self.table.clear();
        self.table.resize(mask + 1, (0, 0, 0));
        for (i, &k) in before.iter().enumerate() {
            let mut s = slot(k);
            loop {
                let e = &mut self.table[s];
                if e.2 == 0 {
                    *e = (k, i as u32, 1);
                    break;
                }
                if e.0 == k {
                    e.2 += 1;
                    break;
                }
                s = (s + 1) & mask;
            }
        }
        self.votes.clear();
        for (i, &k) in now.iter().enumerate() {
            if before[i] == k {
                continue; // unchanged line
            }
            let mut s = slot(k);
            let at = loop {
                let e = self.table[s];
                if e.2 == 0 {
                    break None; // absent
                }
                if e.0 == k {
                    break (e.2 == 1).then_some(e.1); // (not distinctive)
                }
                s = (s + 1) & mask;
            };
            let Some(at) = at else { continue };
            let d = at as i32 - i as i32;
            match self.votes.iter_mut().find(|(s, _)| *s == d) {
                Some((_, c)) => *c += 1,
                None => self.votes.push((d, 1)),
            }
        }
        self.votes.iter().copied().filter(|&(d, c)| d != 0 && c >= 8).collect()
    }

    /// [`BandScratch::vote`] by a sort of `before` and binary searches: the reference.
    #[cfg(test)]
    fn vote_sorted(&mut self) -> Vec<(i32, u32)> {
        let (now, before) = (&self.now, &self.before);
        self.index.clear();
        self.index
            .extend(before.iter().enumerate().map(|(i, &k)| (k, i as u32)));
        self.index.sort_unstable();
        self.votes.clear();
        for (i, &k) in now.iter().enumerate() {
            if before[i] == k {
                continue; // unchanged line
            }
            let lo = self.index.partition_point(|&(x, _)| x < k);
            let hi = self.index.partition_point(|&(x, _)| x <= k);
            if hi - lo != 1 {
                continue; // absent, or not distinctive
            }
            let d = self.index[lo].1 as i32 - i as i32;
            match self.votes.iter_mut().find(|(s, _)| *s == d) {
                Some((_, c)) => *c += 1,
                None => self.votes.push((d, 1)),
            }
        }
        self.votes.iter().copied().filter(|&(d, c)| d != 0 && c >= 8).collect()
    }
}

/// The largest shift (each way, in luma samples) a copy uses: every motion vector, and its
/// difference from any candidate the writer codes it against, stays in AV1's range.
pub const MAX_SHIFT: i32 = 1000;

/// A superblock's decision: copied from the previous picture (with `golden`, from the GOLDEN_FRAME
/// picture) at `shift` (no motion: unchanged), or coded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SbMotion {
    pub copy: bool,
    pub shift: Shift,
    pub golden: bool,
}

/// Exact copies for a picture (av1enc_motion): which superblocks equal the previous source,
/// unchanged or at a shift ([`Motion::classify`]), and the picture's blocks with those superblocks
/// made inter blocks ([`Motion::apply`]).
pub struct Motion {
    finder: ShiftFinder,
    /// per 64x64, raster: the last [`Motion::classify`]'s
    pub sbs: Vec<SbMotion>,
    pub sb_cols: usize,
    pub sb_rows: usize,
    pub blocks: Vec<Block>,
    pub inter: Vec<BlockInter>,
    pub luma_tx: Vec<u8>,
    /// the last [`Motion::classify`]'s shift candidates (usable ones, best first)
    pub candidates: Vec<Shift>,
    threads: usize,
    /// [`Motion::apply_ex`]'s per-64x64 runs of input blocks
    runs: Vec<(u32, u32)>,
    /// the pictures' chroma subsampling: 1 (4:2:0, the default) or 0 (4:4:4:
    /// [`Motion::set_chroma_444`])
    ss: usize,
    /// [`Motion::set_continues`]: the next classify's `prev` is the last one's `cur`
    continues: bool,
    /// [`Motion::set_changed`]: per 64x64 of the next classify's `cur`, 0 where it equals `prev`
    /// (empty: not known)
    changed_hint: Vec<u8>,
    /// [`Motion::set_ids`]: one-shot monotonic nonzero picture IDs (`0` = anonymous) for caching
    /// row/column hashes across `prev` and `GOLDEN_FRAME` lookups.
    cur_id: u64,
    prev_id: u64,
    golden_ids: Vec<u64>,
}

impl Default for Motion {
    fn default() -> Self {
        Self::new()
    }
}

impl Motion {
    pub fn new() -> Motion {
        Motion {
            finder: ShiftFinder::new(),
            sbs: Vec::new(),
            sb_cols: 0,
            sb_rows: 0,
            blocks: Vec::new(),
            inter: Vec::new(),
            luma_tx: Vec::new(),
            candidates: Vec::new(),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(8),
            runs: Vec::new(),
            ss: 1,
            continues: false,
            changed_hint: Vec::new(),
            cur_id: 0,
            prev_id: 0,
            golden_ids: Vec::new(),
        }
    }

    /// av1enc_motion_set_ids: monotonic nonzero picture IDs unique to each picture's samples for
    /// the next classify's `cur`, `prev`, and `goldens` (`0` = anonymous / uncached). One-shot:
    /// consumed by the next classify.
    pub fn set_ids(&mut self, cur_id: u64, prev_id: u64, golden_ids: &[u64]) {
        self.cur_id = cur_id;
        self.prev_id = prev_id;
        self.golden_ids.clear();
        self.golden_ids.extend_from_slice(golden_ids);
    }

    /// av1enc_motion_set_changed: what the next classify's `cur` changed from its `prev`, as the
    /// caller knows it (the Host's own comparison of the frames they came from): per 64x64, raster,
    /// 0 where `cur` equals `prev` in every sample of every plane, nonzero where it may differ.
    /// The 64x64s marked 0 are then unchanged without being compared (debug builds still compare
    /// them and assert it). One classify's: empty, or another count of 64x64s than the picture's,
    /// compares every one, as without it.
    pub fn set_changed(&mut self, changed: &[u8]) {
        self.changed_hint.clear();
        self.changed_hint.extend_from_slice(changed);
    }

    /// av1enc_motion_set_continues: the next classify's `prev` is the last classify's `cur` (or
    /// equals it, every sample), so the copy finder's hashes of it, kept from then, are used
    /// instead of made again. One classify's: each one after it is told again (off: hashed anew).
    pub fn set_continues(&mut self, on: bool) {
        self.continues = on;
    }

    /// av1enc_motion_set_chroma_444: the pictures [`Motion::classify`] and the rest compare are
    /// 4:4:4 (their chroma planes the luma's size, copied at the luma shift, odd ones too) or 4:2:0
    /// (off, the default).
    pub fn set_chroma_444(&mut self, on: bool) {
        self.ss = (!on) as usize;
    }

    /// Whether the pictures are 4:4:4 ([`Motion::set_chroma_444`]).
    pub fn chroma_444(&self) -> bool {
        self.ss == 0
    }

    /// Per 64x64 of `cur`: whether it equals `prev` ([`sb_matches`]) unchanged, or else at a
    /// candidate shift: its left or upper neighbour's, or one of up to `max_candidates` from
    /// [`ShiftFinder`]. Returns how many are copies.
    pub fn classify(&mut self, cur: &[Plane; 3], prev: &[Plane; 3], planes: usize, max_candidates: usize) -> usize {
        self.classify_ex(cur, prev, None, planes, max_candidates)
    }

    /// 10-bit [`Motion::classify`].
    pub fn classify_16(
        &mut self,
        cur: &[Plane16; 3],
        prev: &[Plane16; 3],
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        self.classify_ex_16(cur, prev, None, planes, max_candidates)
    }

    /// [`Motion::classify`], then the 64x64s that don't copy `prev` against `golden` (a picture
    /// before it, GOLDEN_FRAME's) the same way: unchanged, or at its left or upper neighbour's
    /// shift into it or one of `golden`'s own candidates. Its copies have [`SbMotion::golden`];
    /// [`Motion::candidates`] stay `prev`'s (the motion search's).
    pub fn classify_ex(
        &mut self,
        cur: &[Plane; 3],
        prev: &[Plane; 3],
        golden: Option<&[Plane; 3]>,
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        self.classify_ex_sample(cur, prev, golden, planes, max_candidates)
    }

    /// 10-bit [`Motion::classify_ex`].
    pub fn classify_ex_16(
        &mut self,
        cur: &[Plane16; 3],
        prev: &[Plane16; 3],
        golden: Option<&[Plane16; 3]>,
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        self.classify_ex_sample(cur, prev, golden, planes, max_candidates)
    }

    fn classify_ex_sample<P: MotionSample>(
        &mut self,
        cur: &[PlaneS<'_, P>; 3],
        prev: &[PlaneS<'_, P>; 3],
        golden: Option<&[PlaneS<'_, P>; 3]>,
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        let golden_id = self.golden_ids.first().copied().unwrap_or(0);
        self.golden_ids.clear();
        let n = self.classify_last_sample(cur, prev, planes, max_candidates);
        match golden {
            Some(g) if n < self.sbs.len() && g[0].width == cur[0].width && g[0].height == cur[0].height => {
                n + self.classify_golden_sample(cur, g, golden_id, planes, max_candidates)
            }
            _ => n,
        }
    }

    /// [`Motion::classify`], then GOLDEN_FRAME's picture chosen among `goldens` (the long-term
    /// references, most recently used first) and the 64x64s that don't copy `prev` classified
    /// against it as [`Motion::classify_ex`] does. With one, it (exactly `classify_ex`); with more,
    /// the one that the most of those 64x64s equal at no shift by [`golden_score`]'s sample, ties
    /// going to the earlier (the first when nothing is left to copy). Returns the copies' count
    /// and the chosen index (None: no `goldens`).
    pub fn classify_multi(
        &mut self,
        cur: &[Plane; 3],
        prev: &[Plane; 3],
        goldens: &[[Plane; 3]],
        planes: usize,
        max_candidates: usize,
    ) -> (usize, Option<usize>) {
        self.classify_multi_sample(cur, prev, goldens, planes, max_candidates)
    }

    /// 10-bit [`Motion::classify_multi`].
    pub fn classify_multi_16(
        &mut self,
        cur: &[Plane16; 3],
        prev: &[Plane16; 3],
        goldens: &[[Plane16; 3]],
        planes: usize,
        max_candidates: usize,
    ) -> (usize, Option<usize>) {
        self.classify_multi_sample(cur, prev, goldens, planes, max_candidates)
    }

    fn classify_multi_sample<P: MotionSample>(
        &mut self,
        cur: &[PlaneS<'_, P>; 3],
        prev: &[PlaneS<'_, P>; 3],
        goldens: &[[PlaneS<'_, P>; 3]],
        planes: usize,
        max_candidates: usize,
    ) -> (usize, Option<usize>) {
        let golden_ids = std::mem::take(&mut self.golden_ids);
        let n = self.classify_last_sample(cur, prev, planes, max_candidates);
        if goldens.is_empty() {
            return (n, None);
        }
        let mut chosen = 0;
        if goldens.len() > 1 && n < self.sbs.len() {
            let scores = self.golden_scores_sample(cur, goldens);
            for (k, &s) in scores.iter().enumerate() {
                if s > scores[chosen] {
                    chosen = k;
                }
            }
        }
        let g = &goldens[chosen];
        let g_id = golden_ids.get(chosen).copied().unwrap_or(0);
        if n < self.sbs.len() && g[0].width == cur[0].width && g[0].height == cur[0].height {
            return (
                n + self.classify_golden_sample(cur, g, g_id, planes, max_candidates),
                Some(chosen),
            );
        }
        (n, Some(chosen))
    }

    /// Per picture of `goldens`: how many of the 64x64s that aren't copies match it at no shift by
    /// [`golden_score`]'s sample (its rows of SB rows on several threads).
    fn golden_scores_sample<P: Sample>(&self, cur: &[PlaneS<'_, P>; 3], goldens: &[[PlaneS<'_, P>; 3]]) -> Vec<u32> {
        let sb_cols = self.sb_cols;
        let rows_per = self.sb_rows.div_ceil(self.threads.max(1)).max(1);
        let sbs = &self.sbs;
        let mut parts: Vec<(usize, Vec<u32>)> = (0..self.sb_rows.div_ceil(rows_per))
            .map(|k| (k, vec![0; goldens.len()]))
            .collect();
        crate::pool::each(&mut parts, |(k, out)| {
            let range = *k * rows_per * sb_cols..((*k + 1) * rows_per * sb_cols).min(sbs.len());
            for s in range.filter(|&s| !sbs[s].copy) {
                for (o, g) in out.iter_mut().zip(goldens) {
                    *o += golden_score_sample(&cur[0], &g[0], s % sb_cols, s / sb_cols) as u32;
                }
            }
        });
        parts.iter().fold(vec![0; goldens.len()], |mut a, (_, p)| {
            a.iter_mut().zip(p).for_each(|(x, y)| *x += y);
            a
        })
    }

    /// The copies of `golden` among the 64x64s that aren't copies yet; returns how many.
    fn classify_golden_sample<P: MotionSample>(
        &mut self,
        cur: &[PlaneS<'_, P>; 3],
        g: &[PlaneS<'_, P>; 3],
        golden_id: u64,
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        let (sb_cols, ss) = (self.sb_cols, self.ss);
        let rows_per = self.sb_rows.div_ceil(self.threads.max(1)).max(1);
        let mut parts: Vec<_> = self.sbs.chunks_mut(rows_per * sb_cols).enumerate().collect();
        crate::pool::each(&mut parts, |(k, part)| {
            for (i, m) in part.iter_mut().enumerate() {
                let s = *k * rows_per * sb_cols + i;
                if !m.copy && sb_matches_ss_sample(cur, g, planes, ss, s % sb_cols, s / sb_cols, Shift::default()) {
                    *m = SbMotion {
                        copy: true,
                        shift: Shift::default(),
                        golden: true,
                    };
                }
            }
        });
        let changed: Vec<u8> = self.sbs.iter().map(|m| !m.copy as u8).collect();
        let usable = |s: &Shift| {
            s.dx.abs() <= MAX_SHIFT
                && s.dy.abs() <= MAX_SHIFT
                && (planes == 1 || ss == 0 || (s.dx & 1 == 0 && s.dy & 1 == 0))
        };
        let cands: Vec<Shift> = if changed.contains(&1) && max_candidates > 0 {
            self.finder
                .search_golden_sample(&cur[0], &g[0], &changed, sb_cols, max_candidates, golden_id)
                .into_iter()
                .filter(usable)
                .collect()
        } else {
            Vec::new()
        };
        for s in 0..self.sbs.len() {
            if self.sbs[s].copy {
                continue;
            }
            let (x, y) = (s % sb_cols, s / sb_cols);
            let moved = |m: SbMotion| (m.copy && m.golden && m.shift != Shift::default()).then_some(m.shift);
            let left = if x > 0 { moved(self.sbs[s - 1]) } else { None };
            let up = if y > 0 { moved(self.sbs[s - sb_cols]) } else { None };
            let found = up
                .into_iter()
                .chain(left)
                .chain(cands.iter().copied())
                .find(|&d| sb_matches_ss_sample(cur, g, planes, ss, x, y, d));
            if let Some(d) = found {
                self.sbs[s] = SbMotion {
                    copy: true,
                    shift: d,
                    golden: true,
                };
            }
        }
        self.sbs.iter().filter(|m| m.copy && m.golden).count()
    }

    fn classify_last_sample<P: MotionSample>(
        &mut self,
        cur: &[PlaneS<'_, P>; 3],
        prev: &[PlaneS<'_, P>; 3],
        planes: usize,
        max_candidates: usize,
    ) -> usize {
        let ss = self.ss;
        let (sb_cols, sb_rows) = (cur[0].width.div_ceil(64), cur[0].height.div_ceil(64));
        (self.sb_cols, self.sb_rows) = (sb_cols, sb_rows);
        self.sbs.clear();
        self.sbs.resize(sb_cols * sb_rows, SbMotion::default());
        self.candidates.clear();
        let continues = std::mem::take(&mut self.continues);
        let hint = std::mem::take(&mut self.changed_hint);
        let cur_id = std::mem::take(&mut self.cur_id);
        let prev_id = std::mem::take(&mut self.prev_id);
        let same = cur[0].width == prev[0].width && cur[0].height == prev[0].height;
        if !same {
            self.finder.forget();
            return 0;
        }
        // unchanged, rows of superblocks on several threads; with the caller's hint, only those it
        // marks are compared
        let hint = (hint.len() == sb_cols * sb_rows).then_some(&hint[..]);
        let rows_per = sb_rows.div_ceil(self.threads.max(1)).max(1);
        let mut parts: Vec<_> = self.sbs.chunks_mut(rows_per * sb_cols).enumerate().collect();
        crate::pool::each(&mut parts, |(k, part)| {
            for (i, m) in part.iter_mut().enumerate() {
                let s = *k * rows_per * sb_cols + i;
                let (x, y) = (s % sb_cols, s / sb_cols);
                m.copy = if hint.is_some_and(|h| h[s] == 0) {
                    debug_assert!(
                        sb_matches_ss_sample(cur, prev, planes, ss, x, y, Shift::default()),
                        "64x64 ({x}, {y}) marked unchanged differs from the picture before"
                    );
                    true
                } else {
                    sb_matches_ss_sample(cur, prev, planes, ss, x, y, Shift::default())
                };
            }
        });
        let changed: Vec<u8> = self.sbs.iter().map(|m| !m.copy as u8).collect();
        if changed.iter().all(|&c| c == 0) {
            if !continues {
                self.finder.forget(); // (what it kept isn't prev's, so isn't cur's)
            }
            return self.sbs.len();
        }
        let usable = |s: &Shift| {
            s.dx.abs() <= MAX_SHIFT
                && s.dy.abs() <= MAX_SHIFT
                && (planes == 1 || ss == 0 || (s.dx & 1 == 0 && s.dy & 1 == 0))
        };
        let cands: Vec<Shift> = self
            .finder
            .search_sample(&cur[0], &prev[0], &changed, sb_cols, max_candidates, Some(continues), cur_id, prev_id)
            .into_iter()
            .filter(usable)
            .collect();
        self.candidates.clone_from(&cands);
        for s in 0..self.sbs.len() {
            if self.sbs[s].copy {
                continue;
            }
            let (x, y) = (s % sb_cols, s / sb_cols);
            let moved = |m: SbMotion| (m.copy && m.shift != Shift::default()).then_some(m.shift);
            let left = if x > 0 { moved(self.sbs[s - 1]) } else { None };
            let up = if y > 0 { moved(self.sbs[s - sb_cols]) } else { None };
            let found = up
                .into_iter()
                .chain(left)
                .chain(cands.iter().copied())
                .find(|&d| sb_matches_ss_sample(cur, prev, planes, ss, x, y, d));
            if let Some(d) = found {
                self.sbs[s] = SbMotion {
                    copy: true,
                    shift: d,
                    golden: false,
                };
            }
        }
        self.sbs.iter().filter(|m| m.copy).count()
    }

    /// `blocks` (a partition in coding order, 64x64 superblocks; with `luma_tx`, their luma tx
    /// types, and with `inter`, their motion) with every superblock `sbs` copies (per 64x64,
    /// raster, `sb_cols` wide) replaced by its [`inter_sb_cover`]: skip inter blocks at its shift,
    /// intra fields 0, luma tx type 0. Into [`Motion::blocks`], [`Motion::inter`] (one per block)
    /// and [`Motion::luma_tx`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        sbs: &[SbMotion],
        sb_cols: usize,
        blocks: &[Block],
        luma_tx: Option<&[u8]>,
        inter: Option<&[BlockInter]>,
        mi_rows: i32,
        mi_cols: i32,
    ) {
        self.blocks.clear();
        self.inter.clear();
        self.luma_tx.clear();
        let template = Block {
            skip: 1,
            ..Default::default()
        };
        let mut last = usize::MAX;
        for (i, b) in blocks.iter().enumerate() {
            let (sr, sc) = (b.mi_row as usize >> 4, b.mi_col as usize >> 4);
            let s = sr * sb_cols + sc;
            match sbs.get(s) {
                Some(m) if m.copy => {
                    if s != last {
                        let n0 = self.blocks.len();
                        inter_sb_cover(mi_rows, mi_cols, sr as i32, sc as i32, &template, &mut self.blocks);
                        let mv = BlockInter {
                            mv_row: (m.shift.dy * 8) as i16,
                            mv_col: (m.shift.dx * 8) as i16,
                            is_inter: if m.golden { GOLDEN } else { 1 },
                            ..Default::default()
                        };
                        self.inter.resize(self.blocks.len(), mv);
                        self.luma_tx.resize(self.blocks.len(), 0);
                        debug_assert!(self.blocks.len() > n0);
                    }
                }
                _ => {
                    self.blocks.push(*b);
                    self.inter.push(inter.map_or(BlockInter::default(), |v| v[i]));
                    self.luma_tx.push(luma_tx.map_or(0, |l| l[i]));
                }
            }
            last = s;
        }
    }

    /// [`Motion::apply`] for 64x64 (`tiles` None: exactly it) or 128x128 superblocks (`tiles`: the
    /// frame's tiling, [`crate::writer::tile_layout_ex`] with sb128), av1enc_motion_apply_ex.
    ///
    /// With 128x128 superblocks, `blocks` is a partition into 64x64s, each 64x64's blocks
    /// contiguous and in its own coding order (a 64x64 superblock's partition subtree, as
    /// [`Motion::apply`] takes it), the 64x64s in any order (the GPU's: tiles of 64x64s in raster
    /// order); no block crosses a 64x64. Every 64x64 that starts inside the coded area has its
    /// blocks there unless `sbs` copies it. The output is in the 128x128 superblocks' decode order:
    /// tiles, the 128x128s of a tile in raster order, the four 64x64 quadrants of a 128x128 in
    /// raster (Z) order (its partition SPLIT), each quadrant its blocks or, copied, its
    /// [`inter_sb_cover`]. A 128x128 whose quadrants inside the coded area are all copies at one
    /// shift becomes its [`inter_sb_cover128`] (one 128x128 skip inter block where it fits).
    /// Errors: [`ERR_INVALID`] (`blocks` not of that form, or a 64x64 without blocks); the outputs
    /// are then empty.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ex(
        &mut self,
        sbs: &[SbMotion],
        sb_cols: usize,
        blocks: &[Block],
        luma_tx: Option<&[u8]>,
        inter: Option<&[BlockInter]>,
        mi_rows: i32,
        mi_cols: i32,
        tiles: Option<&Tiles>,
    ) -> Result<(), i32> {
        let Some(tiles) = tiles else {
            self.apply(sbs, sb_cols, blocks, luma_tx, inter, mi_rows, mi_cols);
            return Ok(());
        };
        self.blocks.clear();
        self.inter.clear();
        self.luma_tx.clear();
        let r = self.apply128(sbs, sb_cols, blocks, luma_tx, inter, mi_rows, mi_cols, tiles);
        if r.is_err() {
            self.blocks.clear();
            self.inter.clear();
            self.luma_tx.clear();
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn apply128(
        &mut self,
        sbs: &[SbMotion],
        sb_cols: usize,
        blocks: &[Block],
        luma_tx: Option<&[u8]>,
        inter: Option<&[BlockInter]>,
        mi_rows: i32,
        mi_cols: i32,
        tiles: &Tiles,
    ) -> Result<(), i32> {
        let (c64, r64) = (((mi_cols + 15) >> 4) as usize, ((mi_rows + 15) >> 4) as usize);
        if sb_cols != c64 && !sbs.is_empty() {
            return Err(ERR_INVALID);
        }
        // each 64x64's run of blocks
        let mut runs = core::mem::take(&mut self.runs);
        runs.clear();
        runs.resize(c64 * r64, (u32::MAX, 0));
        let r = self.emit128(sbs, blocks, luma_tx, inter, mi_rows, mi_cols, tiles, &mut runs);
        self.runs = runs;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn emit128(
        &mut self,
        sbs: &[SbMotion],
        blocks: &[Block],
        luma_tx: Option<&[u8]>,
        inter: Option<&[BlockInter]>,
        mi_rows: i32,
        mi_cols: i32,
        tiles: &Tiles,
        runs: &mut [(u32, u32)],
    ) -> Result<(), i32> {
        use crate::blockinfo::{bh4, bw4};
        let c64 = ((mi_cols + 15) >> 4) as usize;
        let mut last = usize::MAX;
        for (i, b) in blocks.iter().enumerate() {
            let (r, c, bs) = (b.mi_row as i32, b.mi_col as i32, b.bsize as i32);
            if bs >= crate::tables::BLOCK_SIZES || r >= mi_rows || c >= mi_cols {
                return Err(ERR_INVALID);
            }
            if (r & 15) + bh4(bs) > 16 || (c & 15) + bw4(bs) > 16 {
                return Err(ERR_INVALID); // crosses a 64x64
            }
            let s = (r as usize >> 4) * c64 + (c as usize >> 4);
            if s != last {
                if runs[s].0 != u32::MAX {
                    return Err(ERR_INVALID); // the 64x64's blocks aren't contiguous
                }
                runs[s].0 = i as u32;
            }
            runs[s].1 = i as u32 + 1;
            last = s;
        }
        let template = Block {
            skip: 1,
            ..Default::default()
        };
        let copy_of = |s: usize| sbs.get(s).copied().filter(|m| m.copy);
        let mv_of = |m: SbMotion| BlockInter {
            mv_row: (m.shift.dy * 8) as i16,
            mv_col: (m.shift.dx * 8) as i16,
            is_inter: if m.golden { GOLDEN } else { 1 },
            ..Default::default()
        };
        for tr in 0..tiles.rows as usize {
            for tc in 0..tiles.cols as usize {
                let (rs, re) = (tiles.mi_row_starts[tr] as i32, tiles.mi_row_starts[tr + 1] as i32);
                let (cs, ce) = (tiles.mi_col_starts[tc] as i32, tiles.mi_col_starts[tc + 1] as i32);
                if rs & 31 != 0 || cs & 31 != 0 {
                    return Err(ERR_INVALID); // not a 128x128 tiling
                }
                for r in (rs..re).step_by(32) {
                    for c in (cs..ce).step_by(32) {
                        // the quadrants inside the coded area, in raster order
                        let mut qs = [(0i32, 0i32, 0usize); 4];
                        let mut nq = 0;
                        for (dr, dc) in [(0, 0), (0, 16), (16, 0), (16, 16)] {
                            let (qr, qc) = (r + dr, c + dc);
                            if qr < mi_rows && qc < mi_cols {
                                qs[nq] = (qr, qc, (qr as usize >> 4) * c64 + (qc as usize >> 4));
                                nq += 1;
                            }
                        }
                        let quads = &qs[..nq];
                        let first = copy_of(quads[0].2);
                        let one_copy = first.is_some_and(|m| quads.iter().all(|q| copy_of(q.2) == Some(m)));
                        if let (true, Some(m)) = (one_copy, first) {
                            inter_sb_cover128(mi_rows, mi_cols, r >> 5, c >> 5, &template, &mut self.blocks);
                            self.inter.resize(self.blocks.len(), mv_of(m));
                            self.luma_tx.resize(self.blocks.len(), 0);
                            continue;
                        }
                        for &(qr, qc, s) in quads {
                            if let Some(m) = copy_of(s) {
                                inter_sb_cover(mi_rows, mi_cols, qr >> 4, qc >> 4, &template, &mut self.blocks);
                                self.inter.resize(self.blocks.len(), mv_of(m));
                                self.luma_tx.resize(self.blocks.len(), 0);
                            } else {
                                let (b0, b1) = runs[s];
                                if b0 == u32::MAX {
                                    return Err(ERR_INVALID); // a 64x64 without blocks
                                }
                                for i in b0 as usize..b1 as usize {
                                    self.blocks.push(blocks[i]);
                                    self.inter.push(inter.map_or(BlockInter::default(), |v| v[i]));
                                    self.luma_tx.push(luma_tx.map_or(0, |l| l[i]));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

trait MotionSample: Sample {
    fn hash_row(b: &[Self]) -> u64;
    fn hash4_rows(b: [&[Self]; 4]) -> [u64; 4];
}

impl MotionSample for u8 {
    #[inline(always)]
    fn hash_row(b: &[u8]) -> u64 {
        hash(b)
    }
    #[inline(always)]
    fn hash4_rows(b: [&[u8]; 4]) -> [u64; 4] {
        hash4(b)
    }
}

impl MotionSample for u16 {
    #[inline(always)]
    fn hash_row(b: &[u16]) -> u64 {
        hash_u16(b)
    }
    #[inline(always)]
    fn hash4_rows(b: [&[u16]; 4]) -> [u64; 4] {
        hash4_u16(b)
    }
}

#[inline]
/// [`hash`] of samples x0..x1 of each of rows 0..h, into `out`: four rows at a time
/// ([`hash4`]), so that their chains of multiplies overlap. The same values as a row at a time.
fn row_hashes<P: MotionSample>(p: &PlaneS<'_, P>, x0: usize, x1: usize, h: usize, out: &mut Vec<u64>) {
    out.clear();
    out.reserve(h);
    push_row_hashes(p, x0, x1, 0, h, out);
}

/// [`row_hashes`], except the 64-row pieces j where `same(j)`: those lines' hashes are `from`'s
/// (a picture's that equals `p` there).
fn row_hashes_from<P: MotionSample>(
    p: &PlaneS<'_, P>,
    x0: usize,
    x1: usize,
    h: usize,
    from: &[u64],
    same: impl Fn(usize) -> bool,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(h);
    for j in 0..h.div_ceil(64) {
        let (r0, r1) = (j * 64, h.min(j * 64 + 64));
        if same(j) {
            out.extend_from_slice(&from[r0..r1]);
        } else {
            push_row_hashes(p, x0, x1, r0, r1, out);
        }
    }
}

/// The hashes of rows r0..r1 of `p` (columns x0..x1), four at a time.
fn push_row_hashes<P: MotionSample>(
    p: &PlaneS<'_, P>,
    x0: usize,
    x1: usize,
    r0: usize,
    r1: usize,
    out: &mut Vec<u64>,
) {
    let row = |r: usize| &p.data[r * p.stride..][x0..x1];
    let mut r = r0;
    while r + 4 <= r1 {
        out.extend(P::hash4_rows([row(r), row(r + 1), row(r + 2), row(r + 3)]));
        r += 4;
    }
    out.extend((r..r1).map(|r| P::hash_row(row(r))));
}

#[inline(always)]
fn pack4_u16(c: &[u16; 4]) -> u64 {
    (c[0] as u64) | ((c[1] as u64) << 16) | ((c[2] as u64) << 32) | ((c[3] as u64) << 48)
}

/// Folds 8 10-bit samples into 64 bits (6 unused high bits per 16-bit lane), halving the
/// multiply chain of `hash4_u16` to match 8-bit `hash4` while retaining all 10 bits per sample.
#[inline(always)]
fn pack8_u16(c: &[u16; 8]) -> u64 {
    let lo = pack4_u16(c[0..4].try_into().unwrap());
    let hi = pack4_u16(c[4..8].try_into().unwrap());
    lo ^ hi.rotate_left(7)
}

#[inline(always)]
fn hash4_u16(b: [&[u16]; 4]) -> [u64; 4] {
    let n = b[0].len();
    debug_assert!(b.iter().all(|l| l.len() == n));
    let mut k = [0x9e37_79b9_7f4a_7c15u64 ^ n as u64; 4];
    let full8 = n & !7;
    let mut c = 0;
    while c < full8 {
        for i in 0..4 {
            let v = pack8_u16(b[i][c..c + 8].try_into().unwrap());
            k[i] = (k[i] ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
        }
        c += 8;
    }
    if c + 4 <= n {
        for i in 0..4 {
            let v = pack4_u16(b[i][c..c + 4].try_into().unwrap());
            k[i] = (k[i] ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
        }
        c += 4;
    }
    for (k, line) in k.iter_mut().zip(b) {
        for &v in &line[c..] {
            *k = (*k ^ v as u64).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        }
    }
    k.map(|k| k ^ (k >> 32))
}

fn hash_u16(b: &[u16]) -> u64 {
    let mut k = 0x9e37_79b9_7f4a_7c15u64 ^ b.len() as u64;
    let (chunks8, tail8) = b.as_chunks::<8>();
    for c in chunks8 {
        let v = pack8_u16(c);
        k = (k ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
    }
    let (chunks4, rest) = tail8.as_chunks::<4>();
    for c in chunks4 {
        let v = pack4_u16(c);
        k = (k ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
    }
    for &v in rest {
        k = (k ^ v as u64).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    }
    k ^ (k >> 32)
}

/// [`hash`] of four lines of one length, interleaved.
#[inline(always)]
fn hash4(b: [&[u8]; 4]) -> [u64; 4] {
    let n = b[0].len();
    debug_assert!(b.iter().all(|l| l.len() == n));
    let mut k = [0x9e37_79b9_7f4a_7c15u64 ^ n as u64; 4];
    let full = n / 8 * 8;
    let mut c = 0;
    while c < full {
        for i in 0..4 {
            let v = u64::from_le_bytes(b[i][c..c + 8].try_into().unwrap());
            k[i] = (k[i] ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
        }
        c += 8;
    }
    for (k, line) in k.iter_mut().zip(b) {
        for &v in &line[full..] {
            *k = (*k ^ v as u64).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        }
    }
    k.map(|k| k ^ (k >> 32))
}

fn hash(b: &[u8]) -> u64 {
    let mut k = 0x9e37_79b9_7f4a_7c15u64 ^ b.len() as u64;
    let (chunks, rest) = b.as_chunks::<8>();
    for c in chunks {
        let v = u64::from_le_bytes(*c);
        k = (k ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(29);
    }
    for &v in rest {
        k = (k ^ v as u64).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    }
    k ^ (k >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::*;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Four rows' hashes at once are each row's alone, at every length (whole 8-byte chunks and
    /// a remainder).
    #[test]
    fn row_hashes_are_each_rows_hash() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for n in 0..80usize {
            let (stride, h) = (n + 3, 1 + (rng(&mut s) % 11) as usize);
            let data: Vec<u8> = (0..stride * h + 8).map(|_| rng(&mut s) as u8).collect();
            let p = Plane { data: &data, stride, width: n + 1, height: h };
            let x0 = (rng(&mut s) % 3) as usize;
            let x1 = x0 + n.min(stride - x0);
            let mut got = Vec::new();
            row_hashes(&p, x0, x1, h, &mut got);
            let want: Vec<u64> = (0..h).map(|r| hash(&data[r * stride..][x0..x1])).collect();
            assert_eq!(got, want, "n {n} h {h}");
        }
    }

    /// The table's vote equals the sorted one: lines shifted by several offsets, repeated lines
    /// (blank rows), lines that collide in the table, unchanged lines and new ones.
    #[test]
    fn vote_matches_the_sorted_vote() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut t = BandScratch::default();
        for case in 0..400 {
            let n = 16 + (rng(&mut s) % 3000) as usize;
            // few distinct values in some cases: many repeats and table collisions
            let distinct = if case % 4 == 0 { 1 + rng(&mut s) % 40 } else { u64::MAX };
            let line = |s: &mut u64| {
                let v = rng(s);
                if distinct == u64::MAX {
                    v
                } else {
                    (v % distinct).wrapping_mul(0x1_0000_0001)
                }
            };
            t.before.clear();
            t.before.extend((0..n).map(|_| line(&mut s)));
            t.now.clear();
            let shifts = [0i64, 3, -5, 17, -40, 200];
            for i in 0..n {
                let d = shifts[(rng(&mut s) % 6) as usize];
                let j = i as i64 + d;
                let v = match rng(&mut s) % 5 {
                    0 => line(&mut s),
                    1 => t.before[i],
                    _ if (0..n as i64).contains(&j) => t.before[j as usize],
                    _ => line(&mut s),
                };
                t.now.push(v);
            }
            let a = t.vote();
            let b = t.vote_sorted();
            assert_eq!(a, b, "case {case}");
        }
    }

    #[test]
    fn cover_is_a_legal_partition() {
        // the writer's own validation of a record made of the cover's blocks (as intra blocks)
        for (w, h) in [
            (64, 64),
            (100, 70),
            (333, 201),
            (1280, 720),
            (8, 8),
            (72, 136),
            (1920, 1080),
        ] {
            let mut fp = crate::types::FrameParams {
                version: 1,
                width: w,
                height: h,
                base_q_idx: 100,
                ..Default::default()
            };
            fp.tile_cols_log2 = -1;
            fp.tile_rows_log2 = -1;
            let (mi_cols, mi_rows) = (crate::blockinfo::mi_cols(w as i32), crate::blockinfo::mi_rows(h as i32));
            let mut blocks = Vec::new();
            let t = Block {
                skip: 1,
                ..Default::default()
            };
            for sr in 0..(mi_rows + 15) / 16 {
                for sc in 0..(mi_cols + 15) / 16 {
                    inter_sb_cover(mi_rows, mi_cols, sr, sc, &t, &mut blocks);
                }
            }
            assert!(
                blocks
                    .iter()
                    .all(|b| b.bsize as i32 != BLOCK_4X4 && b.bsize as i32 != BLOCK_4X8 && b.bsize as i32 != BLOCK_8X4)
            );
            let mut rec = crate::writer::Record::new(fp, blocks);
            rec.layout().unwrap();
            crate::writer::validate(rec.as_mut()).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
        }
    }

    #[test]
    fn cover128_is_a_legal_partition() {
        // the writer's validation of an sb128 record made of the 128x128 covers (as intra blocks),
        // and of apply_ex's output for every copy pattern of a 2x2 grid of 128x128s' quadrants
        for (w, h) in [
            (128, 128),
            (100, 70),
            (333, 201),
            (1280, 720),
            (8, 8),
            (72, 136),
            (200, 130),
            (1920, 1080),
        ] {
            let mut fp = crate::types::FrameParams {
                version: 2,
                width: w,
                height: h,
                base_q_idx: 100,
                sb128: 1,
                ..Default::default()
            };
            fp.tile_cols_log2 = -1;
            fp.tile_rows_log2 = -1;
            let (mi_cols, mi_rows) = (crate::blockinfo::mi_cols(w as i32), crate::blockinfo::mi_rows(h as i32));
            let mut blocks = Vec::new();
            let t = Block {
                skip: 1,
                ..Default::default()
            };
            for sr in 0..(mi_rows + 31) / 32 {
                for sc in 0..(mi_cols + 31) / 32 {
                    inter_sb_cover128(mi_rows, mi_cols, sr, sc, &t, &mut blocks);
                }
            }
            if w >= 128 && h >= 128 {
                assert!(blocks.iter().any(|b| b.bsize as i32 == BLOCK_128X128));
            }
            let mut rec = crate::writer::Record::new(fp, blocks);
            rec.layout().unwrap();
            crate::writer::validate(rec.as_mut()).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));

            // apply_ex: a 64x64 partition (each 64x64 one block, or its quadrants) with random copies
            let tiles = crate::writer::tile_layout_ex(w, h, -1, -1, true).unwrap();
            let (c64, r64) = (((mi_cols + 15) >> 4) as usize, ((mi_rows + 15) >> 4) as usize);
            let mut s = 1u64 + w as u64 * 7 + h as u64;
            for _ in 0..8 {
                let mut part = Vec::new();
                for sr in 0..r64 as i32 {
                    for sc in 0..c64 as i32 {
                        if rng(&mut s).is_multiple_of(2) {
                            inter_sb_cover(mi_rows, mi_cols, sr, sc, &t, &mut part);
                        } else {
                            // its 32x32 quadrants' covers
                            for (dr, dc) in [(0, 0), (0, 8), (8, 0), (8, 8)] {
                                cover_node(mi_rows, mi_cols, sr * 16 + dr, sc * 16 + dc, 8, &t, &mut part);
                            }
                        }
                    }
                }
                let sbs: Vec<SbMotion> = (0..c64 * r64)
                    .map(|_| SbMotion {
                        copy: !rng(&mut s).is_multiple_of(3),
                        shift: Shift {
                            dx: 0,
                            dy: [0, 2][rng(&mut s).is_multiple_of(4) as usize],
                        },
                        golden: rng(&mut s).is_multiple_of(5),
                    })
                    .collect();
                let mut m = Motion::new();
                m.apply_ex(&sbs, c64, &part, None, None, mi_rows, mi_cols, Some(&tiles))
                    .unwrap();
                let mut rec = crate::writer::Record::new(fp, m.blocks.clone());
                rec.fp.video = 1;
                rec.fp.frame_type = crate::types::FRAME_INTER;
                rec.fp.allow_screen_content_tools = 1;
                rec.fp.golden_slot = 2; // (GOLDEN_FRAME copies)
                rec.inter = m.inter.clone();
                rec.layout().unwrap();
                crate::writer::validate(rec.as_mut()).unwrap_or_else(|e| panic!("{w}x{h} apply_ex: {e}"));
                // every 64x64 is covered exactly once
                let mut seen = vec![0u32; (mi_rows * mi_cols) as usize];
                for b in &m.blocks {
                    let bs = b.bsize as i32;
                    for y in b.mi_row as i32..(b.mi_row as i32 + crate::blockinfo::bh4(bs)).min(mi_rows) {
                        for x in b.mi_col as i32..(b.mi_col as i32 + crate::blockinfo::bw4(bs)).min(mi_cols) {
                            seen[(y * mi_cols + x) as usize] += 1;
                        }
                    }
                }
                assert!(
                    seen.iter().all(|&k| k == 1),
                    "{w}x{h}: apply_ex's blocks don't tile the picture"
                );
            }
            // a 64x64 whose blocks aren't contiguous, or missing: refused
            let mut part = Vec::new();
            for sr in 0..r64 as i32 {
                for sc in 0..c64 as i32 {
                    inter_sb_cover(mi_rows, mi_cols, sr, sc, &t, &mut part);
                }
            }
            let mut m = Motion::new();
            let sb_of = |b: &Block| (b.mi_row >> 4, b.mi_col >> 4);
            let last = sb_of(part.last().unwrap());
            let rest: Vec<Block> = part.iter().copied().filter(|b| sb_of(b) != last).collect();
            assert_eq!(
                m.apply_ex(&[], 0, &rest, None, None, mi_rows, mi_cols, Some(&tiles)),
                Err(ERR_INVALID)
            );
            if !rest.is_empty() {
                // the last 64x64's blocks split around another's
                let mut mixed = rest.clone();
                let tail: Vec<Block> = part.iter().copied().filter(|b| sb_of(b) == last).collect();
                mixed.insert(0, tail[0]);
                mixed.extend(&tail[1..]);
                let mut again = vec![tail[0]];
                again.extend(&rest);
                again.push(tail[0]);
                assert_eq!(
                    m.apply_ex(&[], 0, &again, None, None, mi_rows, mi_cols, Some(&tiles)),
                    Err(ERR_INVALID)
                );
                if tail.len() > 1 {
                    assert_eq!(
                        m.apply_ex(&[], 0, &mixed, None, None, mi_rows, mi_cols, Some(&tiles)),
                        Err(ERR_INVALID)
                    );
                }
            }
            assert!(m.blocks.is_empty());
        }
    }

    fn plane(d: &[u8], w: usize, h: usize) -> Plane<'_> {
        Plane {
            data: d,
            stride: w,
            width: w,
            height: h,
        }
    }

    #[test]
    fn finds_a_scroll_and_matches_it() {
        let (w, h) = (640usize, 384usize);
        let mut s = 7u64;
        let page: Vec<u8> = (0..w * (h + 200)).map(|_| (rng(&mut s) & 0xff) as u8).collect();
        let frame = |top: usize| -> Vec<u8> { page[top * w..(top + h) * w].to_vec() };
        let (a, b) = (frame(0), frame(37 * 2)); // scrolled down by 74 rows
        let changed = vec![1u8; w.div_ceil(64) * h.div_ceil(64)];
        let mut f = ShiftFinder::new();
        let c = f.candidates(&plane(&b, w, h), &plane(&a, w, h), &changed, w.div_ceil(64), 4);
        assert_eq!(c.first(), Some(&Shift { dx: 0, dy: 74 }), "{c:?}");
        let (pa, pb) = (plane(&a, w, h), plane(&b, w, h));
        let y = [pb, pb, pb];
        let prev = [pa, pa, pa];
        assert!(sb_matches(&y, &prev, 1, 2, 1, Shift { dx: 0, dy: 74 }));
        assert!(!sb_matches(&y, &prev, 1, 2, 1, Shift { dx: 0, dy: 72 }));
        // the bottom superblocks read past the previous picture: no match
        assert!(!sb_matches(&y, &prev, 1, 2, 5, Shift { dx: 0, dy: 74 }));
    }

    /// A sequence classified with the hashes kept from picture to picture (`set_continues`) gives
    /// each picture the copies and candidates of a handle that hashes both pictures anew: scrolls,
    /// changed rectangles, unchanged pictures, pictures that don't continue, a change of size,
    /// partial 64x64s at the edges.
    #[test]
    fn kept_hashes_give_the_same_copies() {
        let mut s = 0x51u64;
        let mut kept = Motion::new();
        let mut last: Option<(usize, usize, Vec<u8>)> = None;
        let (mut checked, mut reused) = (0, 0);
        for (w, h) in [(333usize, 261usize), (256, 192), (333, 261)] {
            let page: Vec<u8> = (0..w * (h + 400)).map(|_| (rng(&mut s) & 0xff) as u8).collect();
            let mut top = 0usize;
            let mut cur: Vec<u8> = page[..w * h].to_vec();
            // an older state: half the page as it was, half new
            let mut golden = page[37 * w..(37 + h) * w].to_vec();
            golden[w * h / 2..].iter_mut().for_each(|v| *v = rng(&mut s) as u8);
            for step in 0..40 {
                let mut next = cur.clone();
                match rng(&mut s) % 5 {
                    0 => {} // unchanged
                    1 => {
                        // a scroll, part of the picture
                        top = (top + 2 + (rng(&mut s) % 40) as usize * 2).min(400);
                        let x1 = w.min(64 + (rng(&mut s) % w as u64) as usize);
                        for r in 0..h {
                            next[r * w..r * w + x1].copy_from_slice(&page[(top + r) * w..(top + r) * w + x1]);
                        }
                    }
                    _ => {
                        // rectangles of new samples
                        for _ in 0..1 + rng(&mut s) % 4 {
                            let (x0, y0) = ((rng(&mut s) % w as u64) as usize, (rng(&mut s) % h as u64) as usize);
                            let (x1, y1) = (w.min(x0 + 1 + (rng(&mut s) % 90) as usize), h.min(y0 + 1 + (rng(&mut s) % 90) as usize));
                            for r in y0..y1 {
                                for c in x0..x1 {
                                    next[r * w + c] = rng(&mut s) as u8;
                                }
                            }
                        }
                    }
                }
                fn p(d: &[u8], w: usize, h: usize) -> [Plane<'_>; 3] {
                    let q = plane(d, w, h);
                    [q, q, q]
                }
                // every 7th picture doesn't continue (another picture came between)
                let continues = step % 7 != 3 && last.as_ref().is_some_and(|(lw, lh, l)| (*lw, *lh) == (w, h) && *l == cur);
                kept.set_continues(continues);
                // (with a GOLDEN_FRAME picture, whose search doesn't keep or use the hashes)
                let goldens = [p(&golden, w, h)];
                let n = kept.classify_multi(&p(&next, w, h), &p(&cur, w, h), &goldens, 1, 8);
                let mut fresh = Motion::new();
                let m = fresh.classify_multi(&p(&next, w, h), &p(&cur, w, h), &goldens, 1, 8);
                assert_eq!((n, &kept.sbs, &kept.candidates), (m, &fresh.sbs, &fresh.candidates), "{w}x{h} step {step}");
                checked += (n.0 < kept.sbs.len()) as usize;
                // what it kept is the new picture's hashes, band by band (the copies are robust to
                // a few wrong ones, so check them directly)
                let q = plane(&next, w, h);
                let mut want = Vec::new();
                for (b, got) in kept.finder.rows_cache.iter().enumerate() {
                    if !got.is_empty() {
                        row_hashes(&q, b * 64, w.min(b * 64 + 64), h, &mut want);
                        assert_eq!(got, &want, "{w}x{h} step {step} rows band {b}");
                        reused += 1;
                    }
                }
                let mut t = BandScratch::default();
                for (b, got) in kept.finder.cols_cache.iter().enumerate() {
                    if !got.is_empty() {
                        t.col_hashes(&q, b * 64, h.min(b * 64 + 64), None);
                        assert!(got.iter().zip(&t.col_hash).all(|(&g, &c)| g == c as u64) && got.len() == w, "{w}x{h} step {step} cols band {b}");
                        reused += 1;
                    }
                }
                last = Some((w, h, next.clone()));
                cur = next;
            }
        }
        assert!(checked > 40 && reused > 200, "{checked} pictures with changes, {reused} bands kept");
    }

    /// The caller's change map (`set_changed`) gives the copies of comparing every 64x64: exact,
    /// or marking more than changed; one of another size is ignored; it lasts one classify.
    #[test]
    fn a_change_map_gives_the_same_copies() {
        let (w, h) = (333usize, 261usize);
        let mut s = 0x77u64;
        let page: Vec<u8> = (0..w * (h + 200)).map(|_| (rng(&mut s) & 0xff) as u8).collect();
        let prev = page[..w * h].to_vec();
        let mut cur = prev.clone();
        // a scroll in the left third, a few new samples elsewhere
        for r in 0..h {
            cur[r * w..r * w + 110].copy_from_slice(&page[(r + 40) * w..(r + 40) * w + 110]);
        }
        cur[200 * w + 300] ^= 0x55;
        cur[10 * w + 200] ^= 0x55;
        let (sb_cols, sb_rows) = (w.div_ceil(64), h.div_ceil(64));
        let exact: Vec<u8> = (0..sb_cols * sb_rows)
            .map(|i| {
                let (x0, y0) = (i % sb_cols * 64, i / sb_cols * 64);
                (y0..h.min(y0 + 64)).any(|r| (x0..w.min(x0 + 64)).any(|c| cur[r * w + c] != prev[r * w + c])) as u8
            })
            .collect();
        assert!(exact.contains(&0) && exact.contains(&1));
        let p = |d: &'static [u8]| -> [Plane<'static>; 3] {
            let q = plane(d, w, h);
            [q, q, q]
        };
        let (cur, prev): (&'static [u8], &'static [u8]) = (cur.leak(), prev.leak());
        let mut want = Motion::new();
        let n = want.classify(&p(&cur), &p(&prev), 1, 8);
        let mut more = exact.clone();
        more.iter_mut().step_by(3).for_each(|v| *v = 1);
        for (label, map) in [("exact", exact.clone()), ("more", more), ("all", vec![1; exact.len()]), ("other size", vec![0; 5])] {
            let mut m = Motion::new();
            m.set_changed(&map);
            assert_eq!((m.classify(&p(&cur), &p(&prev), 1, 8), &m.sbs, &m.candidates), (n, &want.sbs, &want.candidates), "{label}");
        }
        // one classify's: the next compares every 64x64 (here a map of nothing changed, then the
        // same pictures without one)
        let mut m = Motion::new();
        m.set_changed(&exact);
        m.classify(&p(&cur), &p(&prev), 1, 8);
        assert_eq!(m.classify(&p(&cur), &p(&prev), 1, 8), n);
        assert_eq!(m.sbs, want.sbs);
    }

    /// A 64x64 marked unchanged that differs fails a debug build's check.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "marked unchanged differs")]
    fn a_wrong_change_map_fails_the_debug_check() {
        let (w, h) = (128usize, 64usize);
        let prev = vec![7u8; w * h];
        let mut cur = prev.clone();
        cur[5 * w + 70] = 9;
        fn q(d: &[u8], w: usize, h: usize) -> [Plane<'_>; 3] {
            let p = plane(d, w, h);
            [p, p, p]
        }
        let mut m = Motion::new();
        m.set_changed(&[1, 0]);
        m.classify(&q(&cur, w, h), &q(&prev, w, h), 1, 8);
    }

    #[test]
    fn classify_multi_chooses_the_matching_golden() {
        let (w, h) = (333usize, 201usize);
        let mut s = 11u64;
        let mut noise = || -> Vec<u8> { (0..w * h).map(|_| (rng(&mut s) & 0xff) as u8).collect() };
        let scenes: Vec<Vec<u8>> = (0..4).map(|_| noise()).collect();
        // the new picture: scene 2, but the previous picture's top-left 64x64
        let prev = noise();
        let mut cur = scenes[2].clone();
        for r in 0..64 {
            cur[r * w..r * w + 64].copy_from_slice(&prev[r * w..r * w + 64]);
        }
        fn p(d: &[u8], w: usize, h: usize) -> [Plane<'_>; 3] {
            let q = plane(d, w, h);
            [q, q, q]
        }
        let goldens: Vec<[Plane; 3]> = [0, 1, 2, 3].iter().map(|&k| p(&scenes[k], w, h)).collect();
        let mut m = Motion::new();
        let (n, chosen) = m.classify_multi(&p(&cur, w, h), &p(&prev, w, h), &goldens, 1, 8);
        assert_eq!(chosen, Some(2));
        assert_eq!(n, m.sbs.len());
        assert!(m.sbs[0].copy && !m.sbs[0].golden);
        assert!(m.sbs[1..].iter().all(|x| x.copy && x.golden));
        // one golden: classify_ex's decisions, whichever it is
        let (n1, c1) = m.classify_multi(&p(&cur, w, h), &p(&prev, w, h), &goldens[..1], 1, 8);
        let multi = m.sbs.clone();
        let n2 = m.classify_ex(&p(&cur, w, h), &p(&prev, w, h), Some(&goldens[0]), 1, 8);
        assert_eq!((n1, c1), (n2, Some(0)));
        assert_eq!(multi, m.sbs);
        // nothing to choose by: the first
        let (_, c) = m.classify_multi(&p(&prev, w, h), &p(&prev, w, h), &goldens, 1, 8);
        assert_eq!(c, Some(0));
    }

    #[test]
    fn ten_bit_motion_scroll_kept_hashes_and_multi_golden() {
        let mut s = 0x10b1_7a55u64;
        // 1. row_hashes u16 matches hash_u16 at every length
        for n in 0..40usize {
            let (stride, h) = (n + 3, 1 + (rng(&mut s) % 9) as usize);
            let data: Vec<u16> = (0..stride * h + 8).map(|_| (rng(&mut s) & 0x3ff) as u16).collect();
            let p = Plane16 { data: &data, stride, width: n + 1, height: h };
            let x0 = (rng(&mut s) % 3) as usize;
            let x1 = x0 + n.min(stride - x0);
            let mut got = Vec::new();
            row_hashes(&p, x0, x1, h, &mut got);
            let want: Vec<u64> = (0..h).map(|r| hash_u16(&data[r * stride..][x0..x1])).collect();
            assert_eq!(got, want, "u16 row_hashes n {n} h {h}");
        }
        // 2. scroll & kept hashes & 10-bit LSB sensitivity (values differing only in bit 0)
        let (w, h) = (320usize, 256usize);
        let page: Vec<u16> = (0..w * (h + 200)).map(|_| (rng(&mut s) & 0x3ff) as u16).collect();
        let a: Vec<u16> = page[..w * h].to_vec();
        let mut b: Vec<u16> = page[74 * w..(74 + h) * w].to_vec();
        fn p16(d: &[u16], w: usize, h: usize) -> [Plane16<'_>; 3] {
            let q = Plane16 { data: d, stride: w, width: w, height: h };
            [q, q, q]
        }
        let mut kept = Motion::new();
        let mut fresh = Motion::new();
        let (n1, c1) = kept.classify_multi_16(&p16(&b, w, h), &p16(&a, w, h), &[], 1, 8);
        let (n2, c2) = fresh.classify_multi_16(&p16(&b, w, h), &p16(&a, w, h), &[], 1, 8);
        assert_eq!((n1, c1), (n2, c2));
        assert_eq!(kept.candidates.first(), Some(&Shift { dx: 0, dy: 74 }));
        assert!(kept.sbs[0].copy && kept.sbs[0].shift == Shift { dx: 0, dy: 74 });
        // Flip only 10-bit LSB in SB (0, 0): must NOT match as exact copy
        b[3 * w + 5] ^= 1;
        kept.set_continues(true);
        let mut c = b.clone();
        c[64 * w + 5] ^= 1;
        let (n3, _) = kept.classify_multi_16(&p16(&c, w, h), &p16(&b, w, h), &[p16(&a, w, h)], 1, 8);
        let mut fresh2 = Motion::new();
        let (n4, _) = fresh2.classify_multi_16(&p16(&c, w, h), &p16(&b, w, h), &[p16(&a, w, h)], 1, 8);
        assert_eq!((n3, &kept.sbs, &kept.candidates), (n4, &fresh2.sbs, &fresh2.candidates));
        // SB (0, 1) had 1-LSB flip vs prev (b) and wasn't exact in golden (a) either
        assert!(!kept.sbs[w.div_ceil(64)].copy);
    }

    #[test]
    fn id_cached_golden_matches_fresh() {
        let (w, h) = (320usize, 256usize);
        let mut s = 0x1d_caceu64;
        // 8-bit & 10-bit sequences with scrolls, partial edits, and returning to an older golden
        let page8: Vec<u8> = (0..w * (h + 200)).map(|_| (rng(&mut s) & 0xff) as u8).collect();
        let f0 = page8[..w * h].to_vec();
        let f1 = page8[44 * w..(44 + h) * w].to_vec();
        let mut f2 = page8[96 * w..(96 + h) * w].to_vec();
        // Partially match f0 in the top half, scrolled in the bottom half
        for r in 0..128 {
            f2[r * w..(r + 1) * w].copy_from_slice(&f0[r * w..(r + 1) * w]);
        }
        let mut f3 = f1.clone();
        f3[130 * w + 10] ^= 0x33;

        fn p8(d: &[u8], w: usize, h: usize) -> [Plane<'_>; 3] {
            let q = Plane { data: d, stride: w, width: w, height: h };
            [q, q, q]
        }
        let frames8: [(&[u8], u64); 4] = [(&f0, 10), (&f1, 11), (&f2, 12), (&f3, 13)];
        let mut cached = Motion::new();
        for step in 1..frames8.len() {
            let (cur, cid) = frames8[step];
            let (prev, pid) = frames8[step - 1];
            let goldens: Vec<[Plane<'_>; 3]> = (0..step - 1).rev().map(|k| p8(frames8[k].0, w, h)).collect();
            let gids: Vec<u64> = (0..step - 1).rev().map(|k| frames8[k].1).collect();
            cached.set_continues(step > 1);
            cached.set_ids(cid, pid, &gids);
            let r_cached = cached.classify_multi(&p8(cur, w, h), &p8(prev, w, h), &goldens, 1, 8);
            let mut fresh = Motion::new();
            let r_fresh = fresh.classify_multi(&p8(cur, w, h), &p8(prev, w, h), &goldens, 1, 8);
            assert_eq!(r_cached, r_fresh, "8-bit step {step}");
            assert_eq!((&cached.sbs, &cached.candidates), (&fresh.sbs, &fresh.candidates), "8-bit step {step}");
        }

        // 10-bit with 1-LSB edits
        let to16 = |v: &[u8]| -> Vec<u16> { v.iter().map(|&x| (x as u16) << 2).collect() };
        let g0 = to16(&f0);
        let g1 = to16(&f1);
        let mut g2 = to16(&f2);
        g2[5 * w + 7] ^= 1;
        let mut g3 = to16(&f3);
        g3[130 * w + 10] ^= 1;
        fn p16(d: &[u16], w: usize, h: usize) -> [Plane16<'_>; 3] {
            let q = Plane16 { data: d, stride: w, width: w, height: h };
            [q, q, q]
        }
        let frames16: [(&[u16], u64); 4] = [(&g0, 20), (&g1, 21), (&g2, 22), (&g3, 23)];
        let mut cached16 = Motion::new();
        for step in 1..frames16.len() {
            let (cur, cid) = frames16[step];
            let (prev, pid) = frames16[step - 1];
            let goldens: Vec<[Plane16<'_>; 3]> = (0..step - 1).rev().map(|k| p16(frames16[k].0, w, h)).collect();
            let gids: Vec<u64> = (0..step - 1).rev().map(|k| frames16[k].1).collect();
            cached16.set_continues(step > 1);
            cached16.set_ids(cid, pid, &gids);
            let r_cached = cached16.classify_multi_16(&p16(cur, w, h), &p16(prev, w, h), &goldens, 1, 8);
            let mut fresh = Motion::new();
            let r_fresh = fresh.classify_multi_16(&p16(cur, w, h), &p16(prev, w, h), &goldens, 1, 8);
            assert_eq!(r_cached, r_fresh, "10-bit step {step}");
            assert_eq!((&cached16.sbs, &cached16.candidates), (&fresh.sbs, &fresh.candidates), "10-bit step {step}");
        }
    }

    #[test]
    #[ignore]
    fn bench_motion_5k() {
        let (w, h) = (5120usize, 2880usize);
        let (cw, ch) = (w / 2, h / 2);
        let mut s = 0x5120_2880u64;
        // 3 distinct noisy 5K frames (simulating video: 0% unchanged, golden = frame N-2)
        let mk8 = |s: &mut u64| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut mk = |n: usize| -> Vec<u8> {
                let mut v = vec![0u8; n];
                for chunk in v.as_chunks_mut::<8>().0 {
                    let x = rng(s);
                    *chunk = x.to_le_bytes();
                }
                v
            };
            (mk(w * h), mk(cw * ch), mk(cw * ch))
        };
        let f0 = mk8(&mut s);
        let f1 = mk8(&mut s);
        let f2 = mk8(&mut s);
        fn p8(f: &(Vec<u8>, Vec<u8>, Vec<u8>), w: usize, h: usize) -> [Plane<'_>; 3] {
            let (cw, ch) = (w / 2, h / 2);
            [
                Plane { data: &f.0, stride: w, width: w, height: h },
                Plane { data: &f.1, stride: cw, width: cw, height: ch },
                Plane { data: &f.2, stride: cw, width: cw, height: ch },
            ]
        }
        let to16 = |f: &(Vec<u8>, Vec<u8>, Vec<u8>)| -> (Vec<u16>, Vec<u16>, Vec<u16>) {
            (
                f.0.iter().map(|&x| (x as u16) << 2).collect(),
                f.1.iter().map(|&x| (x as u16) << 2).collect(),
                f.2.iter().map(|&x| (x as u16) << 2).collect(),
            )
        };
        let g0 = to16(&f0);
        let g1 = to16(&f1);
        let g2 = to16(&f2);
        fn p16(f: &(Vec<u16>, Vec<u16>, Vec<u16>), w: usize, h: usize) -> [Plane16<'_>; 3] {
            let (cw, ch) = (w / 2, h / 2);
            [
                Plane16 { data: &f.0, stride: w, width: w, height: h },
                Plane16 { data: &f.1, stride: cw, width: cw, height: ch },
                Plane16 { data: &f.2, stride: cw, width: cw, height: ch },
            ]
        }
        let (a8, b8, c8) = (p8(&f0, w, h), p8(&f1, w, h), p8(&f2, w, h));
        let (a16, b16, c16) = (p16(&g0, w, h), p16(&g1, w, h), p16(&g2, w, h));

        let mut m8 = Motion::new();
        m8.set_ids(2, 1, &[]);
        m8.classify_multi(&b8, &a8, &[], 3, 8);
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            m8.set_continues(true);
            m8.set_ids(3, 2, &[1, 1, 1, 1]);
            let _ = m8.classify_multi(&c8, &b8, &[a8, a8, a8, a8], 3, 8);
            m8.set_continues(true);
            m8.set_ids(2, 3, &[1, 1, 1, 1]);
            let _ = m8.classify_multi(&b8, &c8, &[a8, a8, a8, a8], 3, 8);
        }
        let ms8 = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;

        let mut m16 = Motion::new();
        m16.set_ids(12, 11, &[]);
        m16.classify_multi_16(&b16, &a16, &[], 3, 8);
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            m16.set_continues(true);
            m16.set_ids(13, 12, &[11, 11, 11, 11]);
            let _ = m16.classify_multi_16(&c16, &b16, &[a16, a16, a16, a16], 3, 8);
            m16.set_continues(true);
            m16.set_ids(12, 13, &[11, 11, 11, 11]);
            let _ = m16.classify_multi_16(&b16, &c16, &[a16, a16, a16, a16], 3, 8);
        }
        let ms16 = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;

        // Also isolate classify without golden (last only)
        let t2 = std::time::Instant::now();
        for _ in 0..10 {
            m8.set_continues(true);
            let _ = m8.classify_multi(&c8, &b8, &[], 3, 8);
            m8.set_continues(true);
            let _ = m8.classify_multi(&b8, &c8, &[], 3, 8);
        }
        let ms8_last = t2.elapsed().as_secs_f64() * 1000.0 / 20.0;

        let t3 = std::time::Instant::now();
        for _ in 0..10 {
            m16.set_continues(true);
            let _ = m16.classify_multi_16(&c16, &b16, &[], 3, 8);
            m16.set_continues(true);
            let _ = m16.classify_multi_16(&b16, &c16, &[], 3, 8);
        }
        let ms16_last = t3.elapsed().as_secs_f64() * 1000.0 / 20.0;

        // Isolate row_hashes & col_hashes alone (single thread, full 5K)
        let mut buf = Vec::new();
        let t4 = std::time::Instant::now();
        for b in 0..w / 64 {
            row_hashes(&c8[0], b * 64, b * 64 + 64, h, &mut buf);
        }
        let rh8 = t4.elapsed().as_secs_f64() * 1000.0;
        let t5 = std::time::Instant::now();
        for b in 0..w / 64 {
            row_hashes(&c16[0], b * 64, b * 64 + 64, h, &mut buf);
        }
        let rh16 = t5.elapsed().as_secs_f64() * 1000.0;
        let mut sc = BandScratch::default();
        let t6 = std::time::Instant::now();
        for b in 0..h / 64 {
            sc.col_hashes(&c8[0], b * 64, b * 64 + 64, None);
        }
        let ch8 = t6.elapsed().as_secs_f64() * 1000.0;
        let t7 = std::time::Instant::now();
        for b in 0..h / 64 {
            sc.col_hashes(&c16[0], b * 64, b * 64 + 64, None);
        }
        let ch16 = t7.elapsed().as_secs_f64() * 1000.0;

        println!(
            "5K motion (4 goldens, id-cached): 8-bit {ms8:.2} ms (last-only {ms8_last:.2} ms) | 10-bit {ms16:.2} ms (last-only {ms16_last:.2} ms)"
        );
        println!(
            "5K 1-thread hash: row_hashes 8b {rh8:.2} ms vs 10b {rh16:.2} ms | col_hashes 8b {ch8:.2} ms vs 10b {ch16:.2} ms"
        );
    }
}
