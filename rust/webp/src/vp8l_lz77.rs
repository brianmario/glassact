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

const SMALL_HASH_BITS: u32 = 12;
const SMALL_HASH_SIZE: usize = 1 << SMALL_HASH_BITS;
const LARGE_HASH_BITS: u32 = 17;
const LARGE_HASH_SIZE: usize = 1 << LARGE_HASH_BITS;

/// Reusable scratch buffers for hash-chain matching, color-cache selection, and 2-pass DP (`INV-7`).
pub struct Lz77Scratch {
    small_head: [u32; SMALL_HASH_SIZE],
    small_gen: [u32; SMALL_HASH_SIZE],
    small_cur_gen: u32,

    large_head: Vec<u32>,
    large_gen: Vec<u32>,
    large_cur_gen: u32,

    prev: Vec<u32>,
    color_cache: Vec<u32>,

    // 2-pass optimal DP scratch (allocated lazily only for small tiles <= 8192 px).
    dp_cost: Vec<u32>,
    dp_len: Vec<u16>,
    dp_dist: Vec<u32>,
    dp_rev: Vec<u64>,

    // Reusable histograms for color-cache sizing.
    hist_g: Vec<u32>,
    hist_r: [u32; 256],
    hist_b: [u32; 256],
    hist_a: [u32; 256],
    hist_d: [u32; NUM_DISTANCE_CODES],
}

impl Default for Lz77Scratch {
    fn default() -> Self {
        Self {
            small_head: [0; SMALL_HASH_SIZE],
            small_gen: [0; SMALL_HASH_SIZE],
            small_cur_gen: 0,
            large_head: Vec::new(),
            large_gen: Vec::new(),
            large_cur_gen: 0,
            prev: Vec::new(),
            color_cache: Vec::new(),
            dp_cost: Vec::new(),
            dp_len: Vec::new(),
            dp_dist: Vec::new(),
            dp_rev: Vec::new(),
            hist_g: Vec::new(),
            hist_r: [0; 256],
            hist_b: [0; 256],
            hist_a: [0; 256],
            hist_d: [0; NUM_DISTANCE_CODES],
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
    let mut len = 0usize;
    let s1 = &pixels[a..a + max_len];
    let s2 = &pixels[b..b + max_len];
    // Compare 4 pixels at a time in the hot loop for long UI/blank runs.
    let quads = max_len & !3;
    while len < quads {
        if s1[len] != s2[len] || s1[len + 1] != s2[len + 1] || s1[len + 2] != s2[len + 2] || s1[len + 3] != s2[len + 3]
        {
            while len < max_len && s1[len] == s2[len] {
                len += 1;
            }
            return len;
        }
        len += 4;
    }
    while len < max_len && s1[len] == s2[len] {
        len += 1;
    }
    len
}

#[inline(always)]
fn score_match(len: usize, dist: usize, width: usize, allow_2d: bool, lit_bits_est: u32) -> i32 {
    let pcode = if allow_2d {
        distance_to_plane_code(width, dist)
    } else {
        dist
    };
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
pub fn estimate_literal_bits(pixels: &[u32], has_alpha: bool) -> u32 {
    let n = pixels.len();
    if n == 0 {
        return 12;
    }
    let step = (n / 2048).max(1);
    let mut hg = [0u32; 256];
    let mut hr = [0u32; 256];
    let mut hb = [0u32; 256];
    let mut ha = [0u32; 256];
    let mut count = 0u32;
    let mut i = 0usize;
    while i < n {
        let p = pixels[i];
        hg[((p >> 8) & 0xFF) as usize] += 1;
        hr[((p >> 16) & 0xFF) as usize] += 1;
        hb[(p & 0xFF) as usize] += 1;
        if has_alpha {
            ha[((p >> 24) & 0xFF) as usize] += 1;
        }
        count += 1;
        i += step;
    }
    if count <= 1 {
        return 4;
    }
    let mut bits = crate::vp8l_huffman_enc::histogram_entropy_bits(&hg)
        + crate::vp8l_huffman_enc::histogram_entropy_bits(&hr)
        + crate::vp8l_huffman_enc::histogram_entropy_bits(&hb);
    if has_alpha {
        bits += crate::vp8l_huffman_enc::histogram_entropy_bits(&ha);
    }
    (bits / (count as f64)).round().clamp(2.0, 28.0) as u32
}

impl Lz77Scratch {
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

        let use_small = n <= 8192;
        if self.prev.len() < n {
            self.prev.resize(n, u32::MAX);
        }
        let (head, head_gen, cur_gen, hash_shift): (&mut [u32], &mut [u32], u32, u32) = if use_small {
            self.small_cur_gen = self.small_cur_gen.wrapping_add(1);
            if self.small_cur_gen == 0 {
                self.small_gen.fill(0);
                self.small_cur_gen = 1;
            }
            (
                &mut self.small_head,
                &mut self.small_gen,
                self.small_cur_gen,
                32 - SMALL_HASH_BITS,
            )
        } else {
            if self.large_head.len() < LARGE_HASH_SIZE {
                self.large_head.resize(LARGE_HASH_SIZE, 0);
                self.large_gen.resize(LARGE_HASH_SIZE, 0);
            }
            self.large_cur_gen = self.large_cur_gen.wrapping_add(1);
            if self.large_cur_gen == 0 {
                self.large_gen.fill(0);
                self.large_cur_gen = 1;
            }
            (
                &mut self.large_head,
                &mut self.large_gen,
                self.large_cur_gen,
                32 - LARGE_HASH_BITS,
            )
        };
        let prev = &mut self.prev;

        let max_window = cfg.max_window.min(MAX_WINDOW_DIST);
        let chain_limit = cfg.chain_limit;
        let allow_2d = cfg.allow_2d;
        let lit_bits = cfg.lit_bits_est;

        // Helper closure-style macro via inline function operating on borrowed slices.
        #[allow(clippy::too_many_arguments)]
        #[inline]
        fn best_match_at(
            pixels: &[u32],
            pos: usize,
            width: usize,
            max_window: usize,
            chain_limit: usize,
            allow_2d: bool,
            lit_bits: u32,
            head: &mut [u32],
            head_gen: &mut [u32],
            cur_gen: u32,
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
            if pixels[pos - 1] == p0 {
                let mut rle = 1usize;
                while rle < max_len && pixels[pos + rle] == p0 {
                    rle += 1;
                }
                if rle >= 2 {
                    let s = score_match(rle, 1, width, allow_2d, lit_bits);
                    if s > best_score {
                        best_len = rle;
                        best_dist = 1;
                        best_score = s;
                    }
                    // Long RLE run: insert current position and skip chain walk.
                    if rle >= 64 {
                        if pos + 1 < n {
                            let h = hash_pair(p0, pixels[pos + 1], hash_shift);
                            prev[pos] = if head_gen[h] == cur_gen { head[h] } else { u32::MAX };
                            head[h] = pos as u32;
                            head_gen[h] = cur_gen;
                        }
                        return (best_len, best_dist, best_score);
                    }
                }
            }

            // 2. Direct vertical match (`dist == width`, 2D plane_code == 1).
            if allow_2d && pos >= width && pixels[pos - width] == p0 && pixels[pos - width + 1] == pixels[pos + 1] {
                let l = 2 + match_len(pixels, pos - width + 2, pos + 2, max_len - 2);
                let s = score_match(l, width, width, true, lit_bits);
                if s > best_score {
                    best_len = l;
                    best_dist = width;
                    best_score = s;
                }
            }

            // 3. Hash-chain lookup & insert at `pos`.
            let p1 = pixels[pos + 1];
            let h = hash_pair(p0, p1, hash_shift);
            let mut cand = if head_gen[h] == cur_gen { head[h] } else { u32::MAX };
            prev[pos] = cand;
            head[h] = pos as u32;
            head_gen[h] = cur_gen;

            let min_pos = pos.saturating_sub(max_window);
            let mut steps = 0usize;
            while cand != u32::MAX && steps < chain_limit {
                let cpos = cand as usize;
                if cpos < min_pos {
                    break;
                }
                let dist = pos - cpos;
                // Only use the tail-pixel quick reject when `dist >= best_dist` so shorter-distance
                // 2D matches with a better score are never skipped.
                if pixels[cpos] == p0
                    && pixels[cpos + 1] == p1
                    && (best_len < 3 || dist < best_dist || pixels[cpos + best_len - 1] == pixels[pos + best_len - 1])
                {
                    let l = 2 + match_len(pixels, cpos + 2, pos + 2, max_len - 2);
                    let s = score_match(l, dist, width, allow_2d, lit_bits);
                    if s > best_score {
                        best_len = l;
                        best_dist = dist;
                        best_score = s;
                        if l >= 128 {
                            break;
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
        prev[0] = u32::MAX;
        head[h0] = 0;
        head_gen[h0] = cur_gen;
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
                    head,
                    head_gen,
                    cur_gen,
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
                    head,
                    head_gen,
                    cur_gen,
                    hash_shift,
                    prev,
                );
                if nlen >= 2 && nscore > bscore + (lit_bits as i32) {
                    out_tokens.push(make_literal_token(pixels[pos]));
                    pos += 1;
                    pending = Some((nlen, ndist, nscore));
                    continue;
                }
                // `pos + 1` was already inserted into the hash table during lazy peek;
                // only insert `pos + 2..pos + blen` below.
                out_tokens.push(make_copy_token(blen, bdist));
                let end = pos + blen;
                let insert_cap = if blen <= 64 { end } else { (pos + 16).min(end) };
                for ip in (pos + 2)..insert_cap.min(n - 1) {
                    let h = hash_pair(pixels[ip], pixels[ip + 1], hash_shift);
                    prev[ip] = if head_gen[h] == cur_gen { head[h] } else { u32::MAX };
                    head[h] = ip as u32;
                    head_gen[h] = cur_gen;
                }
                pos = end;
                continue;
            }

            // Re-check RLE extension in case a non-lazy match landed on a run.
            if bdist == 0 {
                blen = 0;
                bdist = 1;
                bscore = 0;
            }
            let _ = bscore;
            out_tokens.push(make_copy_token(blen, bdist));
            let end = pos + blen;
            // For very long copies, only hash a prefix + tail to stay O(N) on solid images.
            let insert_cap = if blen <= 64 { end } else { (pos + 16).min(end) };
            for ip in (pos + 1)..insert_cap.min(n - 1) {
                let h = hash_pair(pixels[ip], pixels[ip + 1], hash_shift);
                prev[ip] = if head_gen[h] == cur_gen { head[h] } else { u32::MAX };
                head[h] = ip as u32;
                head_gen[h] = cur_gen;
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
        if candidates.is_empty() || raw_tokens.is_empty() {
            out_tokens.clear();
            out_tokens.extend_from_slice(raw_tokens);
            return 0;
        }

        // Precompute distance histogram once (independent of color cache).
        self.hist_d.fill(0);
        let mut copy_extra_bits = 0.0f64;
        for &tok in raw_tokens {
            if !is_literal(tok) {
                let l = copy_len(tok);
                let d = copy_dist(tok);
                let pcode = if allow_2d { distance_to_plane_code(width, d) } else { d };
                let (_, lextra, _) = prefix_encode(l);
                let (dcode, dextra, _) = prefix_encode(pcode);
                self.hist_d[dcode] += 1;
                copy_extra_bits += (lextra + dextra) as f64;
            }
        }
        let dist_cost = histogram_bit_cost(&self.hist_d) + copy_extra_bits;

        let mut best_cb = 0u32;
        let mut best_cost = f64::INFINITY;

        for &cb in candidates {
            let cache_size = if cb > 0 { 1usize << cb } else { 0 };
            let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
            self.hist_g.clear();
            self.hist_g.resize(green_alpha, 0);
            self.hist_r.fill(0);
            self.hist_b.fill(0);
            if has_alpha {
                self.hist_a.fill(0);
            }
            if cb > 0 {
                self.color_cache.clear();
                self.color_cache.resize(cache_size, 0);
            }

            let mut cur_pos = 0usize;
            for &tok in raw_tokens {
                if is_literal(tok) {
                    let argb = tok as u32;
                    if cb > 0 {
                        let idx = color_cache_hash(argb, cb);
                        if self.color_cache[idx] == argb {
                            self.hist_g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx] += 1;
                            cur_pos += 1;
                            continue;
                        }
                        self.color_cache[idx] = argb;
                    }
                    self.hist_g[((argb >> 8) & 0xFF) as usize] += 1;
                    self.hist_r[((argb >> 16) & 0xFF) as usize] += 1;
                    self.hist_b[(argb & 0xFF) as usize] += 1;
                    if has_alpha {
                        self.hist_a[((argb >> 24) & 0xFF) as usize] += 1;
                    }
                    cur_pos += 1;
                } else {
                    let l = copy_len(tok);
                    let (lcode, _, _) = prefix_encode(l);
                    self.hist_g[NUM_LITERAL_CODES + lcode] += 1;
                    if cb > 0 {
                        for &p in &pixels[cur_pos..cur_pos + l] {
                            let idx = color_cache_hash(p, cb);
                            self.color_cache[idx] = p;
                        }
                    }
                    cur_pos += l;
                }
            }

            let mut cost = dist_cost
                + histogram_bit_cost(&self.hist_g)
                + histogram_bit_cost(&self.hist_r)
                + histogram_bit_cost(&self.hist_b);
            if has_alpha {
                cost += histogram_bit_cost(&self.hist_a);
            }
            if cb > 0 {
                cost += 4.0; // `use_color_cache` flag + 4-bit `cache_bits`
            }
            if cost < best_cost {
                best_cost = cost;
                best_cb = cb;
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
                for &p in &pixels[cur_pos..cur_pos + l] {
                    let idx = color_cache_hash(p, best_cb);
                    self.color_cache[idx] = p;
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

        // Fractional 1/16-bit symbol costs from Pass 1 Huffman frequencies/lengths so DP
        // sees sub-bit differences accurately across 4,096 pixels.
        let sym_cost = |code: &HuffEncCode, sym: usize, fallback: u32| -> u32 {
            if code.active_count <= 1 {
                0
            } else {
                let l = code.lengths.get(sym).copied().unwrap_or(0) as u32;
                if l > 0 { l * 16 } else { fallback * 16 }
            }
        };

        // Precompute length & distance prefix-code costs (in 1/16 bits).
        let mut len_sym_cost = [0u32; NUM_LENGTH_CODES];
        for (i, slot) in len_sym_cost.iter_mut().enumerate() {
            *slot = sym_cost(g_code, NUM_LITERAL_CODES + i, 12);
        }
        let mut dist_sym_cost = [0u32; NUM_DISTANCE_CODES];
        for (i, slot) in dist_sym_cost.iter_mut().enumerate() {
            *slot = sym_cost(d_code, i, 12);
        }

        // Simulate color cache along `pixels` so DP knows exact cache-hit cost at every pixel `i`.
        // (Color-cache contents depend ONLY on the pixel stream `pixels[0..i]`, independent of
        // whether prior pixels were emitted as literals, cache hits, or LZ77 copies!)
        let cache_size = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
        if cache_bits > 0 {
            self.color_cache.clear();
            self.color_cache.resize(cache_size, 0);
        }

        // Prepare DP tables and fresh small hash chain.
        self.dp_cost.clear();
        self.dp_cost.resize(n + 1, u32::MAX / 2);
        self.dp_len.clear();
        self.dp_len.resize(n + 1, 0);
        self.dp_dist.clear();
        self.dp_dist.resize(n + 1, 0);
        self.dp_cost[0] = 0;

        if self.prev.len() < n {
            self.prev.resize(n, u32::MAX);
        }
        self.small_cur_gen = self.small_cur_gen.wrapping_add(1);
        if self.small_cur_gen == 0 {
            self.small_gen.fill(0);
            self.small_cur_gen = 1;
        }
        let cur_gen = self.small_cur_gen;
        let hash_shift = 32 - SMALL_HASH_BITS;
        // Cached run ends keep RLE and vertical checks strictly O(N) on solid-background UI tiles.
        let mut rle_end = 0usize;
        let mut vert_end = 0usize;

        for pos in 0..n {
            let base_cost = self.dp_cost[pos];
            let px = pixels[pos];

            // 1. Literal / Color-Cache transition (`pos -> pos + 1`).
            let step1_cost = if cache_bits > 0 {
                let idx = color_cache_hash(px, cache_bits);
                let hit = self.color_cache[idx] == px;
                self.color_cache[idx] = px;
                if hit {
                    sym_cost(g_code, NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx, 13)
                } else {
                    sym_cost(g_code, ((px >> 8) & 0xFF) as usize, 12)
                        + sym_cost(r_code, ((px >> 16) & 0xFF) as usize, 12)
                        + sym_cost(b_code, (px & 0xFF) as usize, 12)
                        + sym_cost(a_code, ((px >> 24) & 0xFF) as usize, 12)
                }
            } else {
                sym_cost(g_code, ((px >> 8) & 0xFF) as usize, 12)
                    + sym_cost(r_code, ((px >> 16) & 0xFF) as usize, 12)
                    + sym_cost(b_code, (px & 0xFF) as usize, 12)
                    + sym_cost(a_code, ((px >> 24) & 0xFF) as usize, 12)
            };

            let c1 = base_cost + step1_cost;
            if c1 < self.dp_cost[pos + 1] {
                self.dp_cost[pos + 1] = c1;
                self.dp_len[pos + 1] = 1;
                self.dp_dist[pos + 1] = 0;
            }

            let max_len = (n - pos).min(MAX_MATCH_LEN);
            if max_len < 2 {
                continue;
            }

            // Helper to relax DP edges for a match `(mlen, dist)` (in 1/16 bits).
            let mut relax = |mlen: usize, dist: usize| {
                let pcode = if allow_2d {
                    distance_to_plane_code(width, dist)
                } else {
                    dist
                };
                let (dcode, dextra, _) = prefix_encode(pcode);
                let d_bits = dist_sym_cost[dcode] + (dextra << 4);

                // Try short prefix lengths (1..=min(mlen, 6)) plus full length so DP can
                // emit profitable 1-pixel RLE/vertical copies when cache_bits == 0 or cut
                // a match early for a better match right after.
                let min_l = if pcode <= 2 { 1 } else { 2 };
                let short_end = mlen.min(6);
                for l in min_l..=short_end {
                    let (lcode, lextra, _) = prefix_encode(l);
                    let cost = base_cost + len_sym_cost[lcode] + (lextra << 4) + d_bits;
                    if cost < self.dp_cost[pos + l] {
                        self.dp_cost[pos + l] = cost;
                        self.dp_len[pos + l] = l as u16;
                        self.dp_dist[pos + l] = dist as u32;
                    }
                }
                if mlen > short_end {
                    let (lcode, lextra, _) = prefix_encode(mlen);
                    let cost = base_cost + len_sym_cost[lcode] + (lextra << 4) + d_bits;
                    if cost < self.dp_cost[pos + mlen] {
                        self.dp_cost[pos + mlen] = cost;
                        self.dp_len[pos + mlen] = mlen as u16;
                        self.dp_dist[pos + mlen] = dist as u32;
                    }
                }
            };

            // Explicit RLE (`dist == 1`, O(1) amortized via `rle_end`).
            let mut best_seen = 0usize;
            if pos > 0 && pixels[pos - 1] == px {
                if pos >= rle_end {
                    let mut end = pos + 1;
                    while end < n && pixels[end] == px {
                        end += 1;
                    }
                    rle_end = end;
                }
                let rle = (rle_end - pos).min(max_len);
                relax(rle, 1);
                best_seen = rle;
                // Deep inside a solid RLE run: no distant match beats `dist == 1`, and
                // skipping duplicate `(px, px)` hash inserts prevents degenerate chains.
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
                relax(l, width);
                if l > best_seen {
                    best_seen = l;
                }
            }

            let p1 = pixels[pos + 1];
            let h = hash_pair(px, p1, hash_shift);
            let mut cand = if self.small_gen[h] == cur_gen {
                self.small_head[h]
            } else {
                u32::MAX
            };
            // Skip redundant interior insertions of solid runs (`best_seen >= 6` with `px == p1`).
            if best_seen < 6 || px != p1 {
                self.prev[pos] = cand;
                self.small_head[h] = pos as u32;
                self.small_gen[h] = cur_gen;
            }

            // Hash-chain candidates (skipping dominated longer-distance shorter matches).
            if best_seen < 32 {
                let mut steps = 0usize;
                let mut longest = 1usize;
                while cand != u32::MAX && steps < chain_limit {
                    let cpos = cand as usize;
                    let dist = pos - cpos;
                    if pixels[cpos] == px && pixels[cpos + 1] == p1 {
                        let l = 2 + match_len(pixels, cpos + 2, pos + 2, max_len - 2);
                        if l > longest || (allow_2d && distance_to_plane_code(width, dist) <= 120) {
                            relax(l, dist);
                            if l > longest {
                                longest = l;
                                if longest >= 64 {
                                    break;
                                }
                            }
                        }
                    }
                    cand = self.prev[cpos];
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
                for &p in &pixels[cur_pos..cur_pos + l] {
                    let idx = color_cache_hash(p, cache_bits);
                    self.color_cache[idx] = p;
                }
                cur_pos += l;
            }
        }
    }
}
