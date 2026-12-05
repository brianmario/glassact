//! VP8L LZ77 backward-reference matcher, 2D plane-code distance mapping,
//! automatic color-cache sizing, and 2-pass cost-modeled optimal DP for 64x64 tiles
//! (RFC 9649 §3.5.2).
//!
//! Uses generation-stamped hash tables so 64x64 tile encodes pay zero memset cost
//! and zero steady-state allocations (`INV-7`).

#![forbid(unsafe_code)]

use crate::vp8l_huffman_enc::{HuffEncCode, histogram_bit_cost};

pub const NUM_LITERAL_CODES: usize = 256;
pub const NUM_LENGTH_CODES: usize = 24;
pub const NUM_DISTANCE_CODES: usize = 40;
pub const MAX_MATCH_LEN: usize = 4096;
pub const MAX_WINDOW_DIST: usize = (1 << 20) - 120;
pub const COLOR_CACHE_HASH_MUL: u32 = 0x1e35_a7bd;

/// Packed token encoding in `Vec<u64>`:
/// - Bit 63 == 0: literal ARGB in bits `0..32`.
/// - Bit 63 == 1, bit 62 == 0: copy with `len` (`1..=4096`) in bits `0..16`, `dist` in bits `16..48`.
/// - Bit 63 == 1, bit 62 == 1: color-cache index in bits `0..16`.
pub const TOKEN_COPY_TAG: u64 = 1u64 << 63;
pub const TOKEN_CACHE_TAG: u64 = (1u64 << 63) | (1u64 << 62);

#[inline(always)]
pub const fn make_literal_token(argb: u32) -> u64 {
    argb as u64
}

#[inline(always)]
pub const fn make_copy_token(len: usize, dist: usize) -> u64 {
    TOKEN_COPY_TAG | ((dist as u64) << 16) | (len as u64)
}

#[inline(always)]
pub const fn make_cache_token(idx: usize) -> u64 {
    TOKEN_CACHE_TAG | (idx as u64)
}

#[inline(always)]
pub const fn is_literal(tok: u64) -> bool {
    (tok & TOKEN_COPY_TAG) == 0
}

#[inline(always)]
pub const fn is_cache(tok: u64) -> bool {
    (tok & TOKEN_CACHE_TAG) == TOKEN_CACHE_TAG
}

#[inline(always)]
pub const fn copy_len(tok: u64) -> usize {
    (tok & 0xFFFF) as usize
}

#[inline(always)]
pub const fn copy_dist(tok: u64) -> usize {
    ((tok >> 16) & 0xFFFF_FFFF) as usize
}

#[inline(always)]
pub const fn cache_idx(tok: u64) -> usize {
    (tok & 0xFFFF) as usize
}

/// RFC 9649 §3.5.2.2 2D spatial distance table `(dx, dy)` for plane codes `1..=120`.
const DISTANCE_MAP: [(i32, i32); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// Reverse lookup table `PLANE_CODE_LUT[dy][dx + 7] -> plane_code (1..=120, or 0 if absent)`.
const PLANE_CODE_LUT: [[u8; 16]; 8] = {
    let mut lut = [[0u8; 16]; 8];
    let mut i = 0usize;
    while i < 120 {
        let (dx, dy) = DISTANCE_MAP[i];
        lut[dy as usize][(dx + 7) as usize] = (i + 1) as u8;
        i += 1;
    }
    lut
};

/// Encodes a positive 1-based value (`1..=1_048_576`) into `(prefix_code, extra_bits, extra_val)`.
/// Exact inverse of `vp8l::read_prefix_code`.
#[inline(always)]
pub fn prefix_encode(val: usize) -> (usize, u32, u32) {
    debug_assert!(val >= 1);
    let v = (val - 1) as u32;
    if v < 4 {
        (v as usize, 0, 0)
    } else {
        let highest = 31 - v.leading_zeros();
        let second = (v >> (highest - 1)) & 1;
        let extra_bits = highest - 1;
        let code = (2 * highest + second) as usize;
        let extra_val = v & ((1u32 << extra_bits) - 1);
        (code, extra_bits, extra_val)
    }
}

/// Zero-division 2D plane-code mapper (`distance_to_plane_code` fast path).
///
/// - For `width <= 256` (all 64x64 tiles, `DELTA` sub-rects, and sub-images), builds a tiny
///   L1-resident LUT `lut[dist] -> 1..=120` directly from `DISTANCE_MAP` in ~120 iterations.
/// - For `width > 256` (e.g. 2560x128 stripes), uses an exact 36-bit reciprocal multiply
///   instead of a 64-bit integer division (`yoffset = ((dist + 8) * recip) >> 36`).
#[derive(Default)]
pub struct PlaneCodeMapper {
    width: usize,
    max_2d: usize,
    recip36: u64,
    lut: Vec<u8>,
}

impl PlaneCodeMapper {
    /// Prepares the mapper for images of `width` pixels. Reuses `self.lut` capacity (`INV-7`).
    pub fn prepare(&mut self, width: usize) {
        if self.width == width && (width > 256 || !self.lut.is_empty()) {
            return;
        }
        self.width = width;
        self.max_2d = 7 * width + 8;
        self.recip36 = if width > 0 {
            (1u64 << 36).div_ceil(width as u64)
        } else {
            0
        };
        if width > 0 && width <= 256 {
            let need = self.max_2d + 1;
            self.lut.clear();
            self.lut.resize(need, 0);
            for (i, &(dx, dy)) in DISTANCE_MAP.iter().enumerate() {
                let d = (dy as isize) * (width as isize) + (dx as isize);
                if d >= 1 {
                    let du = d as usize;
                    if du < need && self.lut[du] == 0 {
                        self.lut[du] = (i + 1) as u8;
                    }
                }
            }
        } else {
            self.lut.clear();
        }
    }

    #[inline(always)]
    pub fn map(&self, dist: usize) -> usize {
        if !self.lut.is_empty() {
            if dist < self.lut.len() {
                let c = self.lut[dist];
                if c != 0 {
                    return c as usize;
                }
            }
            return dist + 120;
        }
        if dist == 1 {
            return 2;
        }
        if dist == self.width {
            return 1;
        }
        if dist <= self.max_2d {
            let yoffset = (((dist + 8) as u64).wrapping_mul(self.recip36) >> 36) as usize;
            let xoffset = (dist as isize) - (yoffset as isize) * (self.width as isize);
            if yoffset < 8 && (-7..=8).contains(&xoffset) {
                let code = PLANE_CODE_LUT[yoffset][(xoffset + 7) as usize] as usize;
                if code != 0 {
                    return code;
                }
            }
        }
        dist + 120
    }
}

/// Maps linear pixel distance `dist` (`>= 1`) to RFC 9649 plane code (`1..=120` for 2D offsets,
/// else `dist + 120`). Only used for the top-level image (`allow_2d == true`).
#[inline(always)]
pub fn distance_to_plane_code(width: usize, dist: usize) -> usize {
    if dist == 1 {
        return 2; // (dx=1, dy=0)
    }
    if dist == width {
        return 1; // (dx=0, dy=1)
    }
    let max_2d = 7 * width + 8;
    if dist <= max_2d {
        let mut yoffset = dist / width;
        let mut xoffset = (dist - yoffset * width) as isize;
        if xoffset > 8 {
            xoffset -= width as isize;
            yoffset += 1;
        }
        if yoffset < 8 && (-7..=8).contains(&xoffset) {
            let code = PLANE_CODE_LUT[yoffset][(xoffset + 7) as usize] as usize;
            if code != 0 {
                // Verify round-trip (`dy * width + dx` could clamp to 1 on very narrow images).
                let check = (yoffset as isize) * (width as isize) + xoffset;
                if check == dist as isize {
                    return code;
                }
            }
        }
    }
    dist + 120
}

#[inline(always)]
pub fn color_cache_hash(argb: u32, cache_bits: u32) -> usize {
    (COLOR_CACHE_HASH_MUL.wrapping_mul(argb) >> (32 - cache_bits)) as usize
}

/// LZ77 matcher configuration derived from effort preset and image dimensions.
#[derive(Clone, Copy)]
pub struct MatchConfig {
    pub chain_limit: usize,
    pub max_window: usize,
    pub lazy: bool,
    pub allow_2d: bool,
    pub lit_bits_est: u32,
}

const SMALL_HASH_BITS: u32 = 13;
const SMALL_HASH_SIZE: usize = 1 << SMALL_HASH_BITS;
const LARGE_HASH_BITS: u32 = 17;
const LARGE_HASH_SIZE: usize = 1 << LARGE_HASH_BITS;

/// Reusable scratch buffers for hash-chain matching, color-cache selection, and 2-pass DP (`INV-7`).
///
/// Uses offset-based epoch stamps (`head[h] = base + pos`, valid iff `head[h] >= base`) so
/// there is NO separate generation array — cutting hash-table footprint and L1/L2 cache
/// misses in half with zero per-tile memset cost.
pub struct Lz77Scratch {
    small_head: [u32; SMALL_HASH_SIZE],
    small_base: u32,

    large_head: Vec<u32>,
    large_base: u32,

    prev: Vec<u32>,
    color_cache: Vec<u32>,
    plane_mapper: PlaneCodeMapper,

    // 2-pass optimal DP scratch (allocated lazily only for small tiles <= 8192 px).
    dp_cost: Vec<u32>,
    dp_len: Vec<u16>,
    dp_dist: Vec<u32>,
    dp_rev: Vec<u64>,
    dp_cache_cost: Vec<u16>,

    // Reusable histograms for color-cache sizing.
    base_g: [u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES],
    base_r: [u32; 256],
    base_b: [u32; 256],
    base_a: [u32; 256],
    hist_g: Vec<u32>,
    hist_r: [u32; 256],
    hist_b: [u32; 256],
    hist_a: [u32; 256],
}

impl Default for Lz77Scratch {
    fn default() -> Self {
        Self {
            small_head: [0; SMALL_HASH_SIZE],
            small_base: 1,
            large_head: Vec::new(),
            large_base: 1,
            prev: Vec::new(),
            color_cache: Vec::new(),
            plane_mapper: PlaneCodeMapper::default(),
            dp_cost: Vec::new(),
            dp_len: Vec::new(),
            dp_dist: Vec::new(),
            dp_rev: Vec::new(),
            dp_cache_cost: Vec::new(),
            base_g: [0; NUM_LITERAL_CODES + NUM_LENGTH_CODES],
            base_r: [0; 256],
            base_b: [0; 256],
            base_a: [0; 256],
            hist_g: Vec::new(),
            hist_r: [0; 256],
            hist_b: [0; 256],
            hist_a: [0; 256],
        }
    }
}

#[inline(always)]
fn hash_pair(p0: u32, p1: u32, shift: u32) -> usize {
    let h = p0.wrapping_mul(0x1e35_a7bd) ^ p1.wrapping_mul(0x9e37_79b1);
    (h >> shift) as usize
}

#[inline(always)]
fn match_len(pixels: &[u32], a: usize, b: usize, max_len: usize) -> usize {
    let s1 = &pixels[a..a + max_len];
    let s2 = &pixels[b..b + max_len];
    let mut len = 0usize;
    let quads = max_len & !3;
    while len < quads {
        let diff = (s1[len] ^ s2[len])
            | (s1[len + 1] ^ s2[len + 1])
            | (s1[len + 2] ^ s2[len + 2])
            | (s1[len + 3] ^ s2[len + 3]);
        if diff != 0 {
            if s1[len] != s2[len] {
                return len;
            }
            if s1[len + 1] != s2[len + 1] {
                return len + 1;
            }
            if s1[len + 2] != s2[len + 2] {
                return len + 2;
            }
            return len + 3;
        }
        len += 4;
    }
    while len < max_len && s1[len] == s2[len] {
        len += 1;
    }
    len
}

#[inline(always)]
fn score_match(len: usize, dist: usize, mapper: &PlaneCodeMapper, allow_2d: bool, lit_bits_est: u32) -> i32 {
    let pcode = if allow_2d { mapper.map(dist) } else { dist };
    let (_, lextra, _) = prefix_encode(len);
    let (_, dextra, _) = prefix_encode(pcode);
    let dist_penalty = if pcode <= 2 {
        3
    } else if pcode <= 12 {
        5
    } else if pcode <= 120 {
        7
    } else {
        9
    };
    let copy_bits = 6 + lextra + dextra + dist_penalty;
    (len as i32) * (lit_bits_est as i32) - (copy_bits as i32)
}

/// Estimates average literal bit cost per pixel from a sample of `pixels` so the
/// LZ77 matcher never emits copies that cost more bits than the literals they replace.
/// When `green_only` is true (palette-indexed images with `R=B=A=0`), skips R/B/A histograms.
pub fn estimate_literal_bits_mode(pixels: &[u32], has_alpha: bool, green_only: bool) -> u32 {
    let n = pixels.len();
    if n == 0 {
        return 12;
    }
    // Odd stride (`| 1`) is coprime to every power-of-two width (64, 2560, 5120) so sampling
    // never aliases onto vertical column multiples.
    let step = if n <= 1024 { 1 } else { ((n / 512).max(1)) | 1 };
    let mut hg = [0u16; 256];
    let mut count = 0u32;
    if green_only {
        let mut i = 0usize;
        while i < n {
            hg[((pixels[i] >> 8) & 0xFF) as usize] += 1;
            count += 1;
            i += step;
        }
        if count <= 1 {
            return 4;
        }
        let bits = crate::vp8l_huffman_enc::histogram_entropy_bits_u16(&hg);
        return (bits / (count as f64)).round().clamp(2.0, 28.0) as u32;
    }
    let mut hr = [0u16; 256];
    let mut hb = [0u16; 256];
    let mut ha = [0u16; 256];
    let mut i = 0usize;
    if has_alpha {
        while i < n {
            let p = pixels[i];
            hg[((p >> 8) & 0xFF) as usize] += 1;
            hr[((p >> 16) & 0xFF) as usize] += 1;
            hb[(p & 0xFF) as usize] += 1;
            ha[((p >> 24) & 0xFF) as usize] += 1;
            count += 1;
            i += step;
        }
    } else {
        while i < n {
            let p = pixels[i];
            hg[((p >> 8) & 0xFF) as usize] += 1;
            hr[((p >> 16) & 0xFF) as usize] += 1;
            hb[(p & 0xFF) as usize] += 1;
            count += 1;
            i += step;
        }
    }
    if count <= 1 {
        return 4;
    }
    let mut bits = crate::vp8l_huffman_enc::histogram_entropy_bits_u16(&hg)
        + crate::vp8l_huffman_enc::histogram_entropy_bits_u16(&hr)
        + crate::vp8l_huffman_enc::histogram_entropy_bits_u16(&hb);
    if has_alpha {
        bits += crate::vp8l_huffman_enc::histogram_entropy_bits_u16(&ha);
    }
    (bits / (count as f64)).round().clamp(2.0, 28.0) as u32
}

/// Estimates average literal bit cost per pixel across all active channels.
#[inline]
pub fn estimate_literal_bits(pixels: &[u32], has_alpha: bool) -> u32 {
    estimate_literal_bits_mode(pixels, has_alpha, false)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn relax_dp(
    pos: usize,
    mlen: usize,
    dist: usize,
    base_cost: u32,
    d_bits: u32,
    allow_len1: bool,
    len_short_cost: &[u16; 7],
    len_sym_cost: &[u32; NUM_LENGTH_CODES],
    dp_cost: &mut [u32],
    dp_len: &mut [u16],
    dp_dist: &mut [u32],
) {
    let d_edge = base_cost + d_bits;
    let min_l = if allow_len1 { 1 } else { 2 };
    let short_end = mlen.min(6);
    for (l, &lcost) in len_short_cost.iter().enumerate().take(short_end + 1).skip(min_l) {
        let cost = d_edge + lcost as u32;
        let dst = pos + l;
        if cost < dp_cost[dst] {
            dp_cost[dst] = cost;
            dp_len[dst] = l as u16;
            dp_dist[dst] = dist as u32;
        }
    }
    if mlen > short_end {
        let (lcode, lextra, _) = prefix_encode(mlen);
        let cost = d_edge + len_sym_cost[lcode] + (lextra << 4);
        let dst = pos + mlen;
        if cost < dp_cost[dst] {
            dp_cost[dst] = cost;
            dp_len[dst] = mlen as u16;
            dp_dist[dst] = dist as u32;
        }
    }
}

impl Lz77Scratch {
    /// Exposes the reusable zero-division plane-code mapper prepared for `width`.
    #[inline]
    pub fn prepare_plane_mapper(&mut self, width: usize) -> &PlaneCodeMapper {
        self.plane_mapper.prepare(width);
        &self.plane_mapper
    }

    /// Runs greedy or 1-step lazy hash-chain LZ77 over `pixels[0..width*height]`,
    /// emitting `Literal` and `Copy` tokens into `out_tokens` (color cache is applied next).
    pub fn find_matches(&mut self, pixels: &[u32], width: usize, cfg: MatchConfig, out_tokens: &mut Vec<u64>) {
        let n = pixels.len();
        out_tokens.clear();
        if n == 0 {
            return;
        }
        if n == 1 {
            out_tokens.push(make_literal_token(pixels[0]));
            return;
        }

        if cfg.allow_2d {
            self.plane_mapper.prepare(width);
        }
        let mapper = &self.plane_mapper;

        let use_small = n <= 8192;
        let max_window = cfg.max_window.min(MAX_WINDOW_DIST);
        let chain_limit = cfg.chain_limit;
        let allow_2d = cfg.allow_2d;
        let lit_bits = cfg.lit_bits_est;

        // Ultra-fast 2-way inline associative matcher for large `effort == 0` stripes:
        // zero `prev[]` array reads/writes and zero pointer chasing (1 cache line per lookup).
        if !use_small && !cfg.lazy && chain_limit <= 4 {
            if self.large_head.len() < LARGE_HASH_SIZE {
                self.large_head.resize(LARGE_HASH_SIZE, 0);
                self.large_base = 1;
            }
            let span = (n as u32).saturating_add(1);
            if self.large_base.checked_add(span).is_none() {
                self.large_head.fill(0);
                self.large_base = 1;
            }
            let base = self.large_base;
            self.large_base = base + span;
            let pair_shift = 32 - (LARGE_HASH_BITS - 1);
            let head = &mut self.large_head;

            let h0 = hash_pair(pixels[0], pixels[1], pair_shift) << 1;
            head[h0] = base;
            head[h0 + 1] = 0;
            out_tokens.push(make_literal_token(pixels[0]));

            let mut pos = 1usize;
            while pos < n {
                let max_len = (n - pos).min(MAX_MATCH_LEN);
                if max_len < 2 {
                    out_tokens.push(make_literal_token(pixels[pos]));
                    pos += 1;
                    continue;
                }
                let p0 = pixels[pos];
                let p1 = pixels[pos + 1];
                let mut best_len = 0usize;
                let mut best_dist = 0usize;
                let mut best_score = 0i32;

                // 1. Direct RLE (`dist == 1`).
                if pixels[pos - 1] == p0 && p1 == p0 {
                    let mut rle = 2usize;
                    let s = &pixels[pos..pos + max_len];
                    let quads = max_len & !3;
                    while rle + 4 <= quads {
                        if s[rle] != p0 || s[rle + 1] != p0 || s[rle + 2] != p0 || s[rle + 3] != p0 {
                            break;
                        }
                        rle += 4;
                    }
                    while rle < max_len && s[rle] == p0 {
                        rle += 1;
                    }
                    let sc = score_match(rle, 1, mapper, allow_2d, lit_bits);
                    if sc > best_score {
                        best_len = rle;
                        best_dist = 1;
                        best_score = sc;
                    }
                    if rle >= 16 {
                        out_tokens.push(make_copy_token(best_len, 1));
                        let end = pos + best_len;
                        let last = end - 1;
                        if last + 1 < n {
                            let h = hash_pair(pixels[last], pixels[last + 1], pair_shift) << 1;
                            head[h + 1] = head[h];
                            head[h] = base + last as u32;
                        }
                        pos = end;
                        continue;
                    }
                }

                // 2. Direct vertical (`dist == width`).
                if allow_2d && pos >= width && pixels[pos - width] == p0 && pixels[pos - width + 1] == p1 {
                    let l = 2 + match_len(pixels, pos - width + 2, pos + 2, max_len - 2);
                    let sc = score_match(l, width, mapper, true, lit_bits);
                    if sc > best_score {
                        best_len = l;
                        best_dist = width;
                        best_score = sc;
                    }
                }

                // 3. 2-way inline hash probe (2 adjacent `u32` slots in 1 cache line).
                let h = hash_pair(p0, p1, pair_shift) << 1;
                let s0 = head[h];
                let s1 = head[h + 1];
                head[h + 1] = s0;
                head[h] = base + pos as u32;

                if best_len < 32 {
                    let min_raw = base + pos.saturating_sub(max_window) as u32;
                    for cand in [s0, s1] {
                        if cand < min_raw {
                            continue;
                        }
                        let cpos = (cand - base) as usize;
                        let dist = pos - cpos;
                        if best_len >= 3 && dist >= best_dist && pixels[cpos + best_len - 1] != pixels[pos + best_len - 1]
                        {
                            continue;
                        }
                        if pixels[cpos] == p0 && pixels[cpos + 1] == p1 {
                            let l = 2 + match_len(pixels, cpos + 2, pos + 2, max_len - 2);
                            let sc = score_match(l, dist, mapper, allow_2d, lit_bits);
                            if sc > best_score {
                                best_len = l;
                                best_dist = dist;
                                best_score = sc;
                                if l >= 32 {
                                    break;
                                }
                            }
                        }
                    }
                }

                if best_len < 2 || best_score <= 0 {
                    out_tokens.push(make_literal_token(p0));
                    pos += 1;
                } else {
                    out_tokens.push(make_copy_token(best_len, best_dist));
                    let end = pos + best_len;
                    if best_dist == 1 {
                        let last = end - 1;
                        if last + 1 < n {
                            let he = hash_pair(pixels[last], pixels[last + 1], pair_shift) << 1;
                            head[he + 1] = head[he];
                            head[he] = base + last as u32;
                        }
                    } else {
                        let insert_cap = (pos + 6).min(end).min(n - 1);
                        for ip in (pos + 1)..insert_cap {
                            let hi = hash_pair(pixels[ip], pixels[ip + 1], pair_shift) << 1;
                            head[hi + 1] = head[hi];
                            head[hi] = base + ip as u32;
                        }
                    }
                    pos = end;
                }
            }
            return;
        }

        if self.prev.len() < n {
            self.prev.resize(n, 0);
        }
        let span = (n as u32).saturating_add(1);
        let (head, base, hash_shift): (&mut [u32], u32, u32) = if use_small {
            if self.small_base.checked_add(span).is_none() {
                self.small_head.fill(0);
                self.small_base = 1;
            }
            let b = self.small_base;
            self.small_base = b + span;
            (&mut self.small_head, b, 32 - SMALL_HASH_BITS)
        } else {
            if self.large_head.len() < LARGE_HASH_SIZE {
                self.large_head.resize(LARGE_HASH_SIZE, 0);
                self.large_base = 1;
            }
            if self.large_base.checked_add(span).is_none() {
                self.large_head.fill(0);
                self.large_base = 1;
            }
            let b = self.large_base;
            self.large_base = b + span;
            (&mut self.large_head, b, 32 - LARGE_HASH_BITS)
        };
        let prev = &mut self.prev;

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn best_match_at(
            pixels: &[u32],
            pos: usize,
            width: usize,
            max_window: usize,
            chain_limit: usize,
            allow_2d: bool,
            lit_bits: u32,
            mapper: &PlaneCodeMapper,
            head: &mut [u32],
            base: u32,
            hash_shift: u32,
            prev: &mut [u32],
        ) -> (usize, usize, i32) {
            let n = pixels.len();
            let max_len = (n - pos).min(MAX_MATCH_LEN);
            if max_len < 2 || pos == 0 {
                return (0, 0, 0);
            }

            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let mut best_score = 0i32;

            // 1. Direct RLE check (`dist == 1`): huge win on solid UI bars and flat runs.
            let p0 = pixels[pos];
            let p1 = pixels[pos + 1];
            if pixels[pos - 1] == p0 && p1 == p0 {
                let mut rle = 2usize;
                let s = &pixels[pos..pos + max_len];
                let quads = max_len & !3;
                while rle + 4 <= quads {
                    if s[rle] != p0 || s[rle + 1] != p0 || s[rle + 2] != p0 || s[rle + 3] != p0 {
                        break;
                    }
                    rle += 4;
                }
                while rle < max_len && s[rle] == p0 {
                    rle += 1;
                }
                let score = score_match(rle, 1, mapper, allow_2d, lit_bits);
                if score > best_score {
                    best_len = rle;
                    best_dist = 1;
                    best_score = score;
                }
                // Long RLE run: skip chain walk and avoid poisoning hash chain with duplicate `(p0, p0)`.
                if rle >= 32 {
                    return (best_len, best_dist, best_score);
                }
            }

            // 2. Direct vertical match (`dist == width`, 2D plane_code == 1).
            if allow_2d && pos >= width && pixels[pos - width] == p0 && pixels[pos - width + 1] == p1 {
                let l = 2 + match_len(pixels, pos - width + 2, pos + 2, max_len - 2);
                let s = score_match(l, width, mapper, true, lit_bits);
                if s > best_score {
                    best_len = l;
                    best_dist = width;
                    best_score = s;
                }
            }

            // 3. Hash-chain lookup & insert at `pos` (offset-based epoch: 1 cache line, zero `gen` array).
            let h = hash_pair(p0, p1, hash_shift);
            let mut cand = head[h];
            prev[pos] = cand;
            head[h] = base + pos as u32;

            let min_raw = base + pos.saturating_sub(max_window) as u32;
            let mut tail_off = best_len.saturating_sub(1);
            let mut tail_px = if best_len >= 3 { pixels[pos + tail_off] } else { 0 };
            let mut steps = 0usize;
            while cand >= min_raw && steps < chain_limit {
                let cpos = (cand - base) as usize;
                let dist = pos - cpos;
                if (best_len < 3 || dist < best_dist || pixels[cpos + tail_off] == tail_px)
                    && pixels[cpos] == p0
                    && pixels[cpos + 1] == p1
                {
                    let l = 2 + match_len(pixels, cpos + 2, pos + 2, max_len - 2);
                    let s = score_match(l, dist, mapper, allow_2d, lit_bits);
                    if s > best_score {
                        best_len = l;
                        best_dist = dist;
                        best_score = s;
                        if l >= 128 {
                            break;
                        }
                        if l >= 3 {
                            tail_off = l - 1;
                            tail_px = pixels[pos + tail_off];
                        }
                    }
                }
                cand = prev[cpos];
                steps += 1;
            }

            (best_len, best_dist, best_score)
        }

        // Insert position 0 into hash table and emit literal 0.
        let h0 = hash_pair(pixels[0], pixels[1], hash_shift);
        prev[0] = 0;
        head[h0] = base;
        out_tokens.push(make_literal_token(pixels[0]));

        let mut pos = 1usize;
        let mut pending: Option<(usize, usize, i32)> = None;

        while pos < n {
            let (mut blen, mut bdist, mut bscore) = if let Some(p) = pending.take() {
                p
            } else {
                best_match_at(
                    pixels,
                    pos,
                    width,
                    max_window,
                    chain_limit,
                    allow_2d,
                    lit_bits,
                    mapper,
                    head,
                    base,
                    hash_shift,
                    prev,
                )
            };

            if blen < 2 || bscore <= 0 {
                out_tokens.push(make_literal_token(pixels[pos]));
                pos += 1;
                continue;
            }

            // 1-step lazy matching: if `pos + 1` offers a clearly better match, emit literal `pos`.
            if cfg.lazy && blen < 128 && pos + 2 < n {
                let (nlen, ndist, nscore) = best_match_at(
                    pixels,
                    pos + 1,
                    width,
                    max_window,
                    chain_limit >> 1,
                    allow_2d,
                    lit_bits,
                    mapper,
                    head,
                    base,
                    hash_shift,
                    prev,
                );
                if nlen >= 2 && nscore > bscore + ((lit_bits as i32) >> 2) {
                    out_tokens.push(make_literal_token(pixels[pos]));
                    pos += 1;
                    pending = Some((nlen, ndist, nscore));
                    continue;
                }
                out_tokens.push(make_copy_token(blen, bdist));
                let end = pos + blen;
                if bdist == 1 {
                    // Only hash the run-exit transition pair to avoid poisoning chains with `(p, p)`.
                    let last = end - 1;
                    if last + 1 < n {
                        let h = hash_pair(pixels[last], pixels[last + 1], hash_shift);
                        prev[last] = head[h];
                        head[h] = base + last as u32;
                    }
                } else {
                    let insert_cap = if blen <= 64 { end } else { (pos + 16).min(end) };
                    for ip in (pos + 2)..insert_cap.min(n - 1) {
                        let h = hash_pair(pixels[ip], pixels[ip + 1], hash_shift);
                        prev[ip] = head[h];
                        head[h] = base + ip as u32;
                    }
                }
                pos = end;
                continue;
            }

            if bdist == 0 {
                blen = 0;
                bdist = 1;
                bscore = 0;
            }
            let _ = bscore;
            out_tokens.push(make_copy_token(blen, bdist));
            let end = pos + blen;
            if bdist == 1 {
                let last = end - 1;
                if last + 1 < n {
                    let h = hash_pair(pixels[last], pixels[last + 1], hash_shift);
                    prev[last] = head[h];
                    head[h] = base + last as u32;
                }
            } else {
                let insert_cap = if blen <= 64 { end } else { (pos + 16).min(end) };
                for ip in (pos + 1)..insert_cap.min(n - 1) {
                    let h = hash_pair(pixels[ip], pixels[ip + 1], hash_shift);
                    prev[ip] = head[h];
                    head[h] = base + ip as u32;
                }
            }
            pos = end;
        }
    }

    /// Evaluates candidate `cache_bits` values on `raw_tokens` (Literals + Copies) using
    /// exact histogram + header cost, rewrites literal cache hits in place into `out_tokens`,
    /// and returns the optimal `cache_bits` (`0` = cache disabled).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_best_color_cache(
        &mut self,
        pixels: &[u32],
        width: usize,
        allow_2d: bool,
        has_alpha: bool,
        candidates: &[u32],
        raw_tokens: &[u64],
        out_tokens: &mut Vec<u64>,
    ) -> u32 {
        if candidates.is_empty() || raw_tokens.is_empty() || (candidates.len() == 1 && candidates[0] == 0) {
            out_tokens.clear();
            out_tokens.extend_from_slice(raw_tokens);
            return 0;
        }

        let _ = (width, allow_2d);
        // Single pass computes base (`cb = 0`) literal/length histograms. Copy distance cost
        // is invariant across all `cache_bits` candidates and cancels out of comparison.
        self.base_g.fill(0);
        self.base_r.fill(0);
        self.base_b.fill(0);
        if has_alpha {
            self.base_a.fill(0);
        }
        for &tok in raw_tokens {
            if is_literal(tok) {
                let argb = tok as u32;
                self.base_g[((argb >> 8) & 0xFF) as usize] += 1;
                self.base_r[((argb >> 16) & 0xFF) as usize] += 1;
                self.base_b[(argb & 0xFF) as usize] += 1;
                if has_alpha {
                    self.base_a[((argb >> 24) & 0xFF) as usize] += 1;
                }
            } else {
                let (lcode, _, _) = prefix_encode(copy_len(tok));
                self.base_g[NUM_LITERAL_CODES + lcode] += 1;
            }
        }

        // Fast fused path when comparing `[0, cb]` (e.g. `effort == 0` stripes & palette):
        // materialize `out_tokens` on the fly during the single `cb` evaluation pass so we
        // never traverse `raw_tokens` + `pixels` a third time!
        if candidates.len() == 2 && candidates[0] == 0 && candidates[1] > 0 {
            let cb = candidates[1];
            let mut cost0 =
                histogram_bit_cost(&self.base_g) + histogram_bit_cost(&self.base_r) + histogram_bit_cost(&self.base_b);
            if has_alpha {
                cost0 += histogram_bit_cost(&self.base_a);
            }

            let cache_size = 1usize << cb;
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
            self.hist_g.clear();
            self.hist_g.extend_from_slice(&self.base_g);
            self.hist_g.resize(green_alpha, 0);
            self.hist_r = self.base_r;
            self.hist_b = self.base_b;
            if has_alpha {
                self.hist_a = self.base_a;
            }
            self.color_cache.clear();
            self.color_cache.resize(cache_size, 0);
            out_tokens.clear();
            out_tokens.reserve(raw_tokens.len());

            let mut cur_pos = 0usize;
            for &tok in raw_tokens {
                if is_literal(tok) {
                    let argb = tok as u32;
                    let idx = color_cache_hash(argb, cb);
                    if self.color_cache[idx] == argb {
                        self.hist_g[((argb >> 8) & 0xFF) as usize] -= 1;
                        self.hist_r[((argb >> 16) & 0xFF) as usize] -= 1;
                        self.hist_b[(argb & 0xFF) as usize] -= 1;
                        if has_alpha {
                            self.hist_a[((argb >> 24) & 0xFF) as usize] -= 1;
                        }
                        self.hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx] += 1;
                        out_tokens.push(make_cache_token(idx));
                    } else {
                        self.color_cache[idx] = argb;
                        out_tokens.push(tok);
                    }
                    cur_pos += 1;
                } else {
                    let l = copy_len(tok);
                    out_tokens.push(tok);
                    if copy_dist(tok) == 1 {
                        let p = pixels[cur_pos];
                        self.color_cache[color_cache_hash(p, cb)] = p;
                    } else {
                        let slice = &pixels[cur_pos..cur_pos + l];
                        let mut last = slice[0];
                        self.color_cache[color_cache_hash(last, cb)] = last;
                        for &p in &slice[1..] {
                            if p != last {
                                last = p;
                                self.color_cache[color_cache_hash(p, cb)] = p;
                            }
                        }
                    }
                    cur_pos += l;
                }
            }

            let mut cost_cb = histogram_bit_cost(&self.hist_g)
                + histogram_bit_cost(&self.hist_r)
                + histogram_bit_cost(&self.hist_b)
                + 4.0;
            if has_alpha {
                cost_cb += histogram_bit_cost(&self.hist_a);
            }
            if cost_cb < cost0 {
                return cb;
            }
            out_tokens.clear();
            out_tokens.extend_from_slice(raw_tokens);
            return 0;
        }

        let eval_cb = |cb: u32,
                       hist_g: &mut Vec<u32>,
                       hist_r: &mut [u32; 256],
                       hist_b: &mut [u32; 256],
                       hist_a: &mut [u32; 256],
                       color_cache: &mut Vec<u32>,
                       base_g: &[u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES],
                       base_r: &[u32; 256],
                       base_b: &[u32; 256],
                       base_a: &[u32; 256]|
         -> f64 {
            if cb == 0 {
                let mut cost = histogram_bit_cost(base_g) + histogram_bit_cost(base_r) + histogram_bit_cost(base_b);
                if has_alpha {
                    cost += histogram_bit_cost(base_a);
                }
                return cost;
            }
            let cache_size = 1usize << cb;
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
            hist_g.clear();
            hist_g.extend_from_slice(base_g);
            hist_g.resize(green_alpha, 0);
            *hist_r = *base_r;
            *hist_b = *base_b;
            if has_alpha {
                *hist_a = *base_a;
            }
            color_cache.clear();
            color_cache.resize(cache_size, 0);

            let mut cur_pos = 0usize;
            for &tok in raw_tokens {
                if is_literal(tok) {
                    let argb = tok as u32;
                    let idx = color_cache_hash(argb, cb);
                    if color_cache[idx] == argb {
                        // Cache hit: replace literal (g, r, b, a) with cache symbol in green alphabet.
                        hist_g[((argb >> 8) & 0xFF) as usize] -= 1;
                        hist_r[((argb >> 16) & 0xFF) as usize] -= 1;
                        hist_b[(argb & 0xFF) as usize] -= 1;
                        if has_alpha {
                            hist_a[((argb >> 24) & 0xFF) as usize] -= 1;
                        }
                        hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx] += 1;
                    } else {
                        color_cache[idx] = argb;
                    }
                    cur_pos += 1;
                } else {
                    let l = copy_len(tok);
                    if copy_dist(tok) == 1 {
                        let p = pixels[cur_pos];
                        color_cache[color_cache_hash(p, cb)] = p;
                    } else {
                        let slice = &pixels[cur_pos..cur_pos + l];
                        let mut last = slice[0];
                        color_cache[color_cache_hash(last, cb)] = last;
                        for &p in &slice[1..] {
                            if p != last {
                                last = p;
                                color_cache[color_cache_hash(p, cb)] = p;
                            }
                        }
                    }
                    cur_pos += l;
                }
            }

            let mut cost = histogram_bit_cost(hist_g) + histogram_bit_cost(hist_r) + histogram_bit_cost(hist_b) + 4.0;
            if has_alpha {
                cost += histogram_bit_cost(hist_a);
            }
            cost
        };

        let mut best_cb = 0u32;
        let mut best_cost = f64::INFINITY;

        // Coarse-to-fine search when >= 6 candidates (e.g. `[0, 5, 6, 7, 8, 9, 10]` on stripes):
        // evaluates 0 + even stride first, then refines +/-1 around the winning `cb`.
        if candidates.len() >= 6 && candidates[0] == 0 {
            let mut tested_mask = 0u32;
            let mut try_one = |cb: u32,
                               best_cb: &mut u32,
                               best_cost: &mut f64,
                               hist_g: &mut Vec<u32>,
                               hist_r: &mut [u32; 256],
                               hist_b: &mut [u32; 256],
                               hist_a: &mut [u32; 256],
                               color_cache: &mut Vec<u32>| {
                if (tested_mask & (1u32 << cb)) != 0 {
                    return;
                }
                tested_mask |= 1u32 << cb;
                let cost = eval_cb(
                    cb,
                    hist_g,
                    hist_r,
                    hist_b,
                    hist_a,
                    color_cache,
                    &self.base_g,
                    &self.base_r,
                    &self.base_b,
                    &self.base_a,
                );
                if cost < *best_cost {
                    *best_cost = cost;
                    *best_cb = cb;
                }
            };
            // Test 0 and every second non-zero candidate (plus the max candidate).
            try_one(
                0,
                &mut best_cb,
                &mut best_cost,
                &mut self.hist_g,
                &mut self.hist_r,
                &mut self.hist_b,
                &mut self.hist_a,
                &mut self.color_cache,
            );
            for (idx, &cb) in candidates.iter().enumerate().skip(1) {
                if idx % 2 == 0 || idx + 1 == candidates.len() {
                    try_one(
                        cb,
                        &mut best_cb,
                        &mut best_cost,
                        &mut self.hist_g,
                        &mut self.hist_r,
                        &mut self.hist_b,
                        &mut self.hist_a,
                        &mut self.color_cache,
                    );
                }
            }
            // Refine immediate neighbors of `best_cb` present in `candidates`.
            let center = best_cb;
            for &cb in candidates {
                if cb > 0 && cb.abs_diff(center) == 1 {
                    try_one(
                        cb,
                        &mut best_cb,
                        &mut best_cost,
                        &mut self.hist_g,
                        &mut self.hist_r,
                        &mut self.hist_b,
                        &mut self.hist_a,
                        &mut self.color_cache,
                    );
                }
            }
        } else {
            for &cb in candidates {
                let cost = eval_cb(
                    cb,
                    &mut self.hist_g,
                    &mut self.hist_r,
                    &mut self.hist_b,
                    &mut self.hist_a,
                    &mut self.color_cache,
                    &self.base_g,
                    &self.base_r,
                    &self.base_b,
                    &self.base_a,
                );
                if cost < best_cost {
                    best_cost = cost;
                    best_cb = cb;
                }
            }
        }

        // Materialize final token stream with `best_cb`.
        out_tokens.clear();
        if best_cb == 0 {
            out_tokens.extend_from_slice(raw_tokens);
            return 0;
        }
        let cache_size = 1usize << best_cb;
        self.color_cache.clear();
        self.color_cache.resize(cache_size, 0);
        let mut cur_pos = 0usize;
        for &tok in raw_tokens {
            if is_literal(tok) {
                let argb = tok as u32;
                let idx = color_cache_hash(argb, best_cb);
                if self.color_cache[idx] == argb {
                    out_tokens.push(make_cache_token(idx));
                } else {
                    self.color_cache[idx] = argb;
                    out_tokens.push(tok);
                }
                cur_pos += 1;
            } else {
                let l = copy_len(tok);
                out_tokens.push(tok);
                if copy_dist(tok) == 1 {
                    let p = pixels[cur_pos];
                    self.color_cache[color_cache_hash(p, best_cb)] = p;
                } else {
                    let slice = &pixels[cur_pos..cur_pos + l];
                    let mut last = slice[0];
                    self.color_cache[color_cache_hash(last, best_cb)] = last;
                    for &p in &slice[1..] {
                        if p != last {
                            last = p;
                            self.color_cache[color_cache_hash(p, best_cb)] = p;
                        }
                    }
                }
                cur_pos += l;
            }
        }
        best_cb
    }

    /// Pass 2 cost-modeled optimal DP for small images (`<= 8192` px, e.g. 64x64 tiles)
    /// using the exact Huffman bit lengths from Pass 1 (`g_code`, `r_code`, `b_code`, `a_code`, `d_code`).
    ///
    /// Finds the globally minimum-bit sequence of literals, color-cache hits, and LZ77 copies
    /// under the Pass 1 symbol cost model, then re-applies exact color-cache synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn optimal_dp_small(
        &mut self,
        pixels: &[u32],
        width: usize,
        allow_2d: bool,
        cache_bits: u32,
        g_code: &HuffEncCode,
        r_code: &HuffEncCode,
        b_code: &HuffEncCode,
        a_code: &HuffEncCode,
        d_code: &HuffEncCode,
        chain_limit: usize,
        out_tokens: &mut Vec<u64>,
    ) {
        let n = pixels.len();
        if n <= 2 || n > 8192 {
            return;
        }

        if allow_2d {
            self.plane_mapper.prepare(width);
        }

        // Pre-bake flat `[u16; 256]` symbol cost tables (in 1/16 bits) so the inner pixel
        // loop performs direct L1 array loads with zero branches and zero slice bounds checks.
        let fill_256 = |code: &HuffEncCode, fallback: u16| -> [u16; 256] {
            let mut out = [0u16; 256];
            if code.active_count > 1 {
                let lim = code.lengths.len().min(256);
                for i in 0..lim {
                    let l = code.lengths[i] as u16;
                    out[i] = if l > 0 { l << 4 } else { fallback << 4 };
                }
                for slot in &mut out[lim..] {
                    *slot = fallback << 4;
                }
            }
            out
        };
        let g_lit_cost = fill_256(g_code, 12);
        let r_lit_cost = fill_256(r_code, 12);
        let b_lit_cost = fill_256(b_code, 12);
        let a_active = a_code.active_count > 1;
        let a_lit_cost = if a_active { fill_256(a_code, 12) } else { [0u16; 256] };

        let sym_cost = |code: &HuffEncCode, sym: usize, fallback: u32| -> u32 {
            if code.active_count <= 1 {
                0
            } else {
                let l = code.lengths.get(sym).copied().unwrap_or(0) as u32;
                if l > 0 { l << 4 } else { fallback << 4 }
            }
        };

        let mut len_sym_cost = [0u32; NUM_LENGTH_CODES];
        for (i, slot) in len_sym_cost.iter_mut().enumerate() {
            *slot = sym_cost(g_code, NUM_LITERAL_CODES + i, 12);
        }
        // Precomputed total length cost (symbol + extra bits) for short lengths `1..=6`.
        let mut len_short_cost = [0u16; 7];
        for (l, slot) in len_short_cost.iter_mut().enumerate().skip(1) {
            let (lcode, lextra, _) = prefix_encode(l);
            *slot = (len_sym_cost[lcode] + (lextra << 4)) as u16;
        }

        let mut dist_sym_cost = [0u32; NUM_DISTANCE_CODES];
        for (i, slot) in dist_sym_cost.iter_mut().enumerate() {
            *slot = sym_cost(d_code, i, 12);
        }
        // Precomputed total distance cost for all 120 2D plane codes (`1..=120`) and global
        // minimum distance cost across all valid distance codes (for exact dominance pruning).
        let mut pcode_cost = [0u16; 121];
        let mut min_d_bits = u32::MAX;
        for (p, slot) in pcode_cost.iter_mut().enumerate().skip(1) {
            let (dcode, dextra, _) = prefix_encode(p);
            let c = dist_sym_cost[dcode] + (dextra << 4);
            *slot = c as u16;
            if c < min_d_bits {
                min_d_bits = c;
            }
        }
        for (dcode, &sc) in dist_sym_cost.iter().enumerate().skip(12) {
            let extra = ((dcode - 2) >> 1) as u32;
            let c = sc + (extra << 4);
            if c < min_d_bits {
                min_d_bits = c;
            }
        }

        let cache_size = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
        if cache_bits > 0 {
            self.color_cache.clear();
            self.color_cache.resize(cache_size, 0);
            self.dp_cache_cost.clear();
            self.dp_cache_cost.reserve(cache_size);
            for i in 0..cache_size {
                self.dp_cache_cost
                    .push(sym_cost(g_code, NUM_LITERAL_CODES + NUM_LENGTH_CODES + i, 13) as u16);
            }
        }

        // Prepare DP tables and offset-epoch small hash chain.
        self.dp_cost.clear();
        self.dp_cost.resize(n + 1, u32::MAX / 2);
        self.dp_len.clear();
        self.dp_len.resize(n + 1, 0);
        self.dp_dist.clear();
        self.dp_dist.resize(n + 1, 0);
        self.dp_cost[0] = 0;

        if self.prev.len() < n {
            self.prev.resize(n, 0);
        }
        let span = (n as u32) + 1;
        if self.small_base.checked_add(span).is_none() {
            self.small_head.fill(0);
            self.small_base = 1;
        }
        let base = self.small_base;
        self.small_base = base + span;
        let hash_shift = 32 - SMALL_HASH_BITS;

        let mapper = &self.plane_mapper;
        let dp_cost = &mut self.dp_cost[..=n];
        let dp_len = &mut self.dp_len[..=n];
        let dp_dist = &mut self.dp_dist[..=n];
        let small_head = &mut self.small_head;
        let prev = &mut self.prev[..n];
        let color_cache = &mut self.color_cache;
        let dp_cache_cost = &self.dp_cache_cost;

        let dist_bits_of = |pcode: usize| -> u32 {
            if pcode <= 120 {
                pcode_cost[pcode] as u32
            } else {
                let (dcode, dextra, _) = prefix_encode(pcode);
                dist_sym_cost[dcode] + (dextra << 4)
            }
        };
        let rle_d_bits = dist_bits_of(if allow_2d { 2 } else { 1 });
        let vert_d_bits = dist_bits_of(1);

        let mut rle_end = 0usize;
        let mut vert_end = 0usize;

        for pos in 0..n {
            let base_cost = dp_cost[pos];
            let px = pixels[pos];

            // 1. Literal / Color-Cache transition (`pos -> pos + 1`).
            let step1_cost: u32 = if cache_bits > 0 {
                let idx = color_cache_hash(px, cache_bits);
                let hit = color_cache[idx] == px;
                color_cache[idx] = px;
                if hit {
                    dp_cache_cost[idx] as u32
                } else {
                    let mut c = g_lit_cost[((px >> 8) & 0xFF) as usize] as u32
                        + r_lit_cost[((px >> 16) & 0xFF) as usize] as u32
                        + b_lit_cost[(px & 0xFF) as usize] as u32;
                    if a_active {
                        c += a_lit_cost[((px >> 24) & 0xFF) as usize] as u32;
                    }
                    c
                }
            } else {
                let mut c = g_lit_cost[((px >> 8) & 0xFF) as usize] as u32
                    + r_lit_cost[((px >> 16) & 0xFF) as usize] as u32
                    + b_lit_cost[(px & 0xFF) as usize] as u32;
                if a_active {
                    c += a_lit_cost[((px >> 24) & 0xFF) as usize] as u32;
                }
                c
            };

            let c1 = base_cost + step1_cost;
            if c1 < dp_cost[pos + 1] {
                dp_cost[pos + 1] = c1;
                dp_len[pos + 1] = 1;
                dp_dist[pos + 1] = 0;
            }

            let max_len = (n - pos).min(MAX_MATCH_LEN);
            if max_len < 2 {
                continue;
            }

            // Explicit RLE (`dist == 1`, O(1) amortized via `rle_end`).
            let mut best_seen = 0usize;
            let mut best_d_bits = u32::MAX;
            if pos > 0 && pixels[pos - 1] == px {
                if pos >= rle_end {
                    let mut end = pos + 1;
                    while end < n && pixels[end] == px {
                        end += 1;
                    }
                    rle_end = end;
                }
                let rle = (rle_end - pos).min(max_len);
                relax_dp(
                    pos,
                    rle,
                    1,
                    base_cost,
                    rle_d_bits,
                    true,
                    &len_short_cost,
                    &len_sym_cost,
                    dp_cost,
                    dp_len,
                    dp_dist,
                );
                best_seen = rle;
                best_d_bits = rle_d_bits;
                if rle >= 32 {
                    continue;
                }
            }

            // Explicit vertical (`dist == width`, O(1) amortized via `vert_end`).
            if allow_2d && pos >= width && pixels[pos - width] == px {
                if pos >= vert_end {
                    let l = 1 + match_len(pixels, pos - width + 1, pos + 1, n - pos - 1);
                    vert_end = pos + l;
                }
                let l = (vert_end - pos).min(max_len);
                relax_dp(
                    pos,
                    l,
                    width,
                    base_cost,
                    vert_d_bits,
                    true,
                    &len_short_cost,
                    &len_sym_cost,
                    dp_cost,
                    dp_len,
                    dp_dist,
                );
                if l > best_seen || (l == best_seen && vert_d_bits < best_d_bits) {
                    best_seen = l;
                    best_d_bits = vert_d_bits;
                }
            }

            let p1 = pixels[pos + 1];
            let h = hash_pair(px, p1, hash_shift);
            let mut cand = small_head[h];
            // Skip redundant interior insertions of solid runs (`best_seen >= 6` with `px == p1`).
            if best_seen < 6 || px != p1 {
                prev[pos] = cand;
                small_head[h] = base + pos as u32;
            }

            // Hash-chain candidates with exact distance-cost dominance pruning.
            // Cap initial `longest` at `6` because `relax_dp` relaxes every `1..=6` plus `mlen`,
            // guaranteeing lengths `1..=longest` are all already relaxed with cost <= `longest_d_bits`.
            if best_seen < 32 {
                let mut steps = 0usize;
                let mut longest = best_seen.clamp(1, 6);
                let mut longest_d_bits = if best_seen >= 2 { best_d_bits } else { u32::MAX };
                let mut longest_px = if pos + longest < n { pixels[pos + longest] } else { 0 };
                while cand >= base && steps < chain_limit {
                    let cpos = (cand - base) as usize;
                    // Exact pre-check: if our current `longest` already uses the globally cheapest
                    // distance cost, any candidate failing `pixels[cpos + longest] == longest_px`
                    // is strictly dominated for every length `1..=longest`!
                    if longest >= 2
                        && longest_d_bits <= min_d_bits
                        && (pos + longest >= n || pixels[cpos + longest] != longest_px)
                    {
                        cand = prev[cpos];
                        steps += 1;
                        continue;
                    }
                    if pixels[cpos] == px && pixels[cpos + 1] == p1 {
                        let dist = pos - cpos;
                        let pcode = if allow_2d { mapper.map(dist) } else { dist };
                        let d_bits = dist_bits_of(pcode);
                        let dominated = longest >= 2
                            && d_bits >= longest_d_bits
                            && (pos + longest >= n || pixels[cpos + longest] != longest_px);
                        if !dominated {
                            let l = 2 + match_len(pixels, cpos + 2, pos + 2, max_len - 2);
                            if l > longest || d_bits < longest_d_bits {
                                relax_dp(
                                    pos,
                                    l,
                                    dist,
                                    base_cost,
                                    d_bits,
                                    pcode <= 2,
                                    &len_short_cost,
                                    &len_sym_cost,
                                    dp_cost,
                                    dp_len,
                                    dp_dist,
                                );
                                if l > longest || (l == longest && d_bits < longest_d_bits) {
                                    longest = l;
                                    longest_d_bits = d_bits;
                                    if longest >= 64 {
                                        break;
                                    }
                                    if pos + longest < n {
                                        longest_px = pixels[pos + longest];
                                    }
                                }
                            }
                        }
                    }
                    cand = prev[cpos];
                    steps += 1;
                }
            }
        }

        // Backtrack minimum-bit path from `n` to `0`.
        self.dp_rev.clear();
        let mut cur = n;
        while cur > 0 {
            let l = self.dp_len[cur] as usize;
            let d = self.dp_dist[cur] as usize;
            debug_assert!(l >= 1 && l <= cur);
            cur -= l;
            if d == 0 {
                self.dp_rev.push(make_literal_token(pixels[cur]));
            } else {
                self.dp_rev.push(make_copy_token(l, d));
            }
        }

        // Emit forward tokens with synchronized color-cache hits.
        out_tokens.clear();
        if cache_bits == 0 {
            for &tok in self.dp_rev.iter().rev() {
                out_tokens.push(tok);
            }
            return;
        }
        self.color_cache.clear();
        self.color_cache.resize(cache_size, 0);
        let mut cur_pos = 0usize;
        for &tok in self.dp_rev.iter().rev() {
            if is_literal(tok) {
                let argb = tok as u32;
                let idx = color_cache_hash(argb, cache_bits);
                if self.color_cache[idx] == argb {
                    out_tokens.push(make_cache_token(idx));
                } else {
                    self.color_cache[idx] = argb;
                    out_tokens.push(tok);
                }
                cur_pos += 1;
            } else {
                let l = copy_len(tok);
                out_tokens.push(tok);
                if copy_dist(tok) == 1 {
                    let p = pixels[cur_pos];
                    self.color_cache[color_cache_hash(p, cache_bits)] = p;
                } else {
                    let slice = &pixels[cur_pos..cur_pos + l];
                    let mut last = slice[0];
                    self.color_cache[color_cache_hash(last, cache_bits)] = last;
                    for &p in &slice[1..] {
                        if p != last {
                            last = p;
                            self.color_cache[color_cache_hash(p, cache_bits)] = p;
                        }
                    }
                }
                cur_pos += l;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_code_to_dist_ref(width: usize, plane_code: usize) -> usize {
        if plane_code > 120 {
            plane_code - 120
        } else {
            let (dx, dy) = DISTANCE_MAP[plane_code - 1];
            ((dy as isize) * (width as isize) + (dx as isize)).max(1) as usize
        }
    }

    #[test]
    fn plane_code_mapper_exact_roundtrip() {
        let mut mapper = PlaneCodeMapper::default();
        // Small widths (LUT path): every mapped plane code must decode back to exact `dist`
        // and be <= the reference `distance_to_plane_code` (strictly better or equal on tiny widths).
        for width in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 32, 64, 128, 255, 256] {
            mapper.prepare(width);
            let max_d = 8 * width + 32;
            for dist in 1..=max_d {
                let got = mapper.map(dist);
                let decoded = plane_code_to_dist_ref(width, got);
                assert_eq!(decoded, dist, "width={width} dist={dist} got={got}");
                let reference = distance_to_plane_code(width, dist);
                if width >= 16 {
                    assert_eq!(got, reference, "width={width} dist={dist}");
                } else {
                    assert!(got <= reference, "width={width} dist={dist} got={got} ref={reference}");
                }
            }
        }
        // Large widths (reciprocal path): must match `distance_to_plane_code` identically.
        for width in [257usize, 320, 640, 1024, 1920, 2560, 5120, 16384] {
            mapper.prepare(width);
            // Test all boundary offsets around every row 0..=8 plus linear distances.
            for dy in 0..=8usize {
                for dx in -12isize..=12 {
                    let d = (dy as isize) * (width as isize) + dx;
                    if d >= 1 {
                        let dist = d as usize;
                        let got = mapper.map(dist);
                        let reference = distance_to_plane_code(width, dist);
                        assert_eq!(got, reference, "width={width} dy={dy} dx={dx} dist={dist}");
                        assert_eq!(plane_code_to_dist_ref(width, got), dist);
                    }
                }
            }
        }
    }
}
