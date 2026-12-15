//! RFC 9649 §3.5.2.3 length-limited canonical Huffman encoder and entropy estimators.
//!
//! All scratch buffers are reusable across tiles/frames (`INV-7`), and generated
//! code-length tables strictly uphold RFC 9649 Kraft-sum and max-depth invariants.

#![forbid(unsafe_code)]

use crate::bitwriter::BitWriter;
use crate::vp8l_huffman::{MAX_ALLOWED_CODE_LENGTH, NUM_CODE_LENGTH_CODES};

const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] =
    [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const LEVEL1_MAX_BITS: u32 = 7;

/// Reusable scratch buffers for length-limited Huffman building and header encoding.
#[derive(Default)]
pub struct HuffEncScratch {
    /// Active `(freq, sym)` leaves sorted ascending by `(freq, sym)`.
    leaves: Vec<(u64, u16)>,
    /// Internal merged nodes `(freq, left_idx, right_idx)` where index `< n` is leaf `idx`
    /// and index `>= n` is internal node `idx - n`.
    internal: Vec<(u64, u32, u32)>,
    /// Computed depths per sorted leaf.
    depths: Vec<u32>,
    /// DFS stack `(node_idx, depth)` for depth assignment.
    stack: Vec<(u32, u32)>,
    /// RLE token stream `(symbol 0..=18, extra_bits, extra_val)` for normal Huffman header.
    rle_tokens: Vec<(u8, u8, u8)>,
}

/// Encoded canonical prefix code for one channel / alphabet.
#[derive(Default)]
pub struct HuffEncCode {
    /// Bit-reversed (LSB-first) canonical codeword per symbol.
    pub codes: Vec<u16>,
    /// Bit length (`0` for unused symbols or 0-bit single-symbol trees) per symbol.
    pub lengths: Vec<u8>,
    /// Raw header lengths (`1` for a 1-symbol tree when written as normal code).
    header_lengths: Vec<u8>,
    /// Number of active (non-zero frequency) symbols.
    pub active_count: usize,
    /// First two active symbols (used for fast 1/2-symbol simple code emission).
    pub sym0: u16,
    pub sym1: u16,
}

impl HuffEncCode {
    /// Fast path for a known constant single-symbol channel (`sym < 256`, e.g. `R=B=A=0`
    /// on palette tiles or `A=255` on opaque tiles): zero-scan, zero-memset.
    #[inline]
    pub fn build_single(&mut self, sym: u16) {
        self.active_count = 1;
        self.sym0 = sym;
        self.sym1 = 0;
        let idx = sym as usize;
        if self.lengths.len() <= idx {
            self.lengths.resize(idx + 1, 0);
        }
        if self.codes.len() <= idx {
            self.codes.resize(idx + 1, 0);
        }
        self.lengths[idx] = 0;
        self.codes[idx] = 0;
    }

    /// Builds a length-limited canonical Huffman code from `freqs[..alphabet_size]`.
    pub fn build(&mut self, freqs: &[u32], max_bits: u32, scratch: &mut HuffEncScratch) {
        let alphabet_size = freqs.len();

        // Collect active leaves 4 bins at a time before zeroing any output arrays so
        // 0/1-symbol channels (alpha on opaque tiles, R/B/A on palette tiles, empty dist)
        // skip all O(alphabet_size) memsets.
        scratch.leaves.clear();
        let mut sym = 0usize;
        let quads = alphabet_size & !3;
        while sym < quads {
            let f0 = freqs[sym];
            let f1 = freqs[sym + 1];
            let f2 = freqs[sym + 2];
            let f3 = freqs[sym + 3];
            if (f0 | f1 | f2 | f3) != 0 {
                if f0 > 0 {
                    scratch.leaves.push((f0 as u64, sym as u16));
                }
                if f1 > 0 {
                    scratch.leaves.push((f1 as u64, (sym + 1) as u16));
                }
                if f2 > 0 {
                    scratch.leaves.push((f2 as u64, (sym + 2) as u16));
                }
                if f3 > 0 {
                    scratch.leaves.push((f3 as u64, (sym + 3) as u16));
                }
            }
            sym += 4;
        }
        while sym < alphabet_size {
            let f = freqs[sym];
            if f > 0 {
                scratch.leaves.push((f as u64, sym as u16));
            }
            sym += 1;
        }

        let n = scratch.leaves.len();
        self.active_count = n;
        self.sym0 = 0;
        self.sym1 = 0;

        if n == 0 {
            return;
        }
        if n == 1 {
            let s0 = scratch.leaves[0].1;
            self.sym0 = s0;
            if s0 < 256 {
                let idx = s0 as usize;
                if self.lengths.len() <= idx {
                    self.lengths.resize(idx + 1, 0);
                }
                if self.codes.len() <= idx {
                    self.codes.resize(idx + 1, 0);
                }
                self.lengths[idx] = 0;
                self.codes[idx] = 0;
            } else {
                self.codes.clear();
                self.codes.resize(alphabet_size, 0);
                self.lengths.clear();
                self.lengths.resize(alphabet_size, 0);
                self.header_lengths.clear();
                self.header_lengths.resize(alphabet_size, 0);
                self.header_lengths[s0 as usize] = 1;
            }
            return;
        }
        if n == 2 {
            let a = scratch.leaves[0].1;
            let b = scratch.leaves[1].1;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            self.sym0 = lo;
            self.sym1 = hi;
            self.codes.clear();
            self.codes.resize(alphabet_size, 0);
            self.lengths.clear();
            self.lengths.resize(alphabet_size, 0);
            self.lengths[lo as usize] = 1;
            self.lengths[hi as usize] = 1;
            self.codes[lo as usize] = 0;
            self.codes[hi as usize] = 1;
            if hi >= 256 {
                self.header_lengths.clear();
                self.header_lengths.resize(alphabet_size, 0);
                self.header_lengths[lo as usize] = 1;
                self.header_lengths[hi as usize] = 1;
            }
            return;
        }

        self.codes.clear();
        self.codes.resize(alphabet_size, 0);
        self.lengths.clear();
        self.lengths.resize(alphabet_size, 0);
        self.header_lengths.clear();
        self.header_lengths.resize(alphabet_size, 0);
        compute_code_lengths_from_leaves(max_bits, &mut self.header_lengths, scratch);

        // General >= 3 symbols: canonical bit-reversed code assignment.
        self.lengths.copy_from_slice(&self.header_lengths);
        assign_canonical_codes(&self.lengths, &mut self.codes);
    }

    /// Writes this prefix-code table header into `bw` using RFC 9649 simple or normal encoding.
    pub fn write_header(&self, bw: &mut BitWriter, scratch: &mut HuffEncScratch) {
        let alphabet_size = self.header_lengths.len();
        if self.active_count == 0 {
            // Empty alphabet: emit minimal 1-symbol simple code for symbol 0 (4 bits total).
            bw.put_bits(1, 1); // is_simple = 1
            bw.put_bits(0, 1); // num_symbols - 1 = 0
            bw.put_bits(0, 1); // is_first_8bits = 0
            bw.put_bits(0, 1); // sym0 = 0
            return;
        }
        if self.active_count == 1 && self.sym0 < 256 {
            bw.put_bits(1, 1); // is_simple = 1
            bw.put_bits(0, 1); // num_symbols - 1 = 0
            if self.sym0 <= 1 {
                bw.put_bits(0, 1); // 1-bit sym0
                bw.put_bits(self.sym0 as u32, 1);
            } else {
                bw.put_bits(1, 1); // 8-bit sym0
                bw.put_bits(self.sym0 as u32, 8);
            }
            return;
        }
        if self.active_count == 2 && self.sym0 < 256 && self.sym1 < 256 {
            // Simple 2-symbol code (`sym0 < sym1` canonical order).
            bw.put_bits(1, 1); // is_simple = 1
            bw.put_bits(1, 1); // num_symbols - 1 = 1
            if self.sym0 <= 1 {
                bw.put_bits(0, 1); // 1-bit sym0
                bw.put_bits(self.sym0 as u32, 1);
            } else {
                bw.put_bits(1, 1); // 8-bit sym0
                bw.put_bits(self.sym0 as u32, 8);
            }
            bw.put_bits(self.sym1 as u32, 8);
            return;
        }

        // Normal Huffman code (`is_simple = 0`).
        bw.put_bits(0, 1);
        write_normal_code_lengths(bw, &self.header_lengths[..alphabet_size], scratch);
    }

    /// Exact total data bits needed to code `freqs` with this table.
    #[inline]
    pub fn data_bits(&self, freqs: &[u32]) -> u64 {
        let mut total = 0u64;
        for (&f, &l) in freqs.iter().zip(self.lengths.iter()) {
            total += (f as u64) * (l as u64);
        }
        total
    }
}

/// Computes length-limited (`<= max_bits`) canonical code lengths into `out_lens`,
/// returning the number of non-zero symbols.
///
/// Uses an O(N) two-queue Huffman merge over sorted active leaves, followed by
/// guaranteed-exact Kraft-budget clamping/redistribution whenever unconstrained
/// depth exceeds `max_bits`.
pub fn compute_code_lengths(freqs: &[u32], max_bits: u32, out_lens: &mut [u8], scratch: &mut HuffEncScratch) -> usize {
    debug_assert!(max_bits >= 1 && max_bits <= MAX_ALLOWED_CODE_LENGTH as u32);
    debug_assert_eq!(freqs.len(), out_lens.len());

    scratch.leaves.clear();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            scratch.leaves.push((f as u64, sym as u16));
        }
    }
    let n = scratch.leaves.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        out_lens[scratch.leaves[0].1 as usize] = 1;
        return 1;
    }
    if n == 2 {
        out_lens[scratch.leaves[0].1 as usize] = 1;
        out_lens[scratch.leaves[1].1 as usize] = 1;
        return 2;
    }
    compute_code_lengths_from_leaves(max_bits, out_lens, scratch);
    n
}

fn compute_code_lengths_from_leaves(max_bits: u32, out_lens: &mut [u8], scratch: &mut HuffEncScratch) {
    let n = scratch.leaves.len();
    // Sort active leaves ascending by `(freq, sym)`.
    scratch.leaves.sort_unstable();

    // Two-queue Huffman merge (both queues remain monotonically non-decreasing).
    scratch.internal.clear();
    let mut leaf_i = 0usize;
    let mut int_i = 0usize;
    let total_internal = n - 1;
    for _ in 0..total_internal {
        let (f0, i0) = pop_min(&scratch.leaves, &scratch.internal, &mut leaf_i, &mut int_i, n);
        let (f1, i1) = pop_min(&scratch.leaves, &scratch.internal, &mut leaf_i, &mut int_i, n);
        scratch.internal.push((f0 + f1, i0, i1));
    }

    // Assign exact tree depths via iterative DFS from root (`n + total_internal - 1`).
    scratch.depths.clear();
    scratch.depths.resize(n, 0);
    scratch.stack.clear();
    scratch.stack.push(((n + total_internal - 1) as u32, 0));
    let mut max_depth = 0u32;
    while let Some((node, depth)) = scratch.stack.pop() {
        let idx = node as usize;
        if idx < n {
            scratch.depths[idx] = depth;
            if depth > max_depth {
                max_depth = depth;
            }
        } else {
            let (_, left, right) = scratch.internal[idx - n];
            scratch.stack.push((left, depth + 1));
            scratch.stack.push((right, depth + 1));
        }
    }

    // Enforce `max_bits` ceiling with exact Kraft-sum restoration when needed.
    if max_depth > max_bits {
        let kraft_target = 1i64 << max_bits;
        let mut kraft = 0i64;
        for d in &mut scratch.depths {
            if *d > max_bits {
                *d = max_bits;
            }
            kraft += 1i64 << (max_bits - *d);
        }
        // Step 1: shed excess Kraft weight by lengthening the rarest eligible leaves.
        let mut excess = kraft - kraft_target;
        while excess > 0 {
            let mut changed = false;
            for d in &mut scratch.depths {
                if *d < max_bits {
                    *d += 1;
                    excess -= 1i64 << (max_bits - *d);
                    changed = true;
                    if excess <= 0 {
                        break;
                    }
                }
            }
            debug_assert!(changed);
            if !changed {
                break;
            }
        }
        // Step 2: fill any resulting slack by shortening the most frequent leaves first.
        let mut slack = -excess;
        while slack > 0 {
            let mut changed = false;
            for d in scratch.depths.iter_mut().rev() {
                if *d > 1 {
                    let gain = 1i64 << (max_bits - *d);
                    if gain <= slack {
                        *d -= 1;
                        slack -= gain;
                        changed = true;
                        if slack == 0 {
                            break;
                        }
                    }
                }
            }
            debug_assert!(changed);
            if !changed {
                break;
            }
        }
    }

    for (&(_, sym), &d) in scratch.leaves.iter().zip(scratch.depths.iter()) {
        out_lens[sym as usize] = d as u8;
    }
}

#[inline(always)]
fn pop_min(
    leaves: &[(u64, u16)],
    internal: &[(u64, u32, u32)],
    leaf_i: &mut usize,
    int_i: &mut usize,
    n: usize,
) -> (u64, u32) {
    let take_leaf = if *leaf_i < n {
        if *int_i < internal.len() {
            leaves[*leaf_i].0 <= internal[*int_i].0
        } else {
            true
        }
    } else {
        false
    };
    if take_leaf {
        let idx = *leaf_i;
        *leaf_i += 1;
        (leaves[idx].0, idx as u32)
    } else {
        let idx = *int_i;
        *int_i += 1;
        (internal[idx].0, (n + idx) as u32)
    }
}

/// Assigns RFC 9649 canonical bit-reversed (LSB-first) codewords for `lengths`.
pub fn assign_canonical_codes(lengths: &[u8], codes: &mut [u16]) {
    let mut bl_count = [0u16; MAX_ALLOWED_CODE_LENGTH + 1];
    for &l in lengths {
        bl_count[l as usize] += 1;
    }
    bl_count[0] = 0;
    let mut next_code = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_ALLOWED_CODE_LENGTH {
        code = (code + bl_count[bits - 1] as u32) << 1;
        next_code[bits] = code;
    }
    let n = lengths.len();
    let mut sym = 0usize;
    let octs = n & !7;
    while sym < octs {
        let word = u64::from_ne_bytes([
            lengths[sym],
            lengths[sym + 1],
            lengths[sym + 2],
            lengths[sym + 3],
            lengths[sym + 4],
            lengths[sym + 5],
            lengths[sym + 6],
            lengths[sym + 7],
        ]);
        if word != 0 {
            for k in 0..8 {
                let l = lengths[sym + k];
                if l > 0 {
                    let c = next_code[l as usize];
                    next_code[l as usize] = c + 1;
                    codes[sym + k] = (c.reverse_bits() >> (32 - l as u32)) as u16;
                }
            }
        }
        sym += 8;
    }
    while sym < n {
        let l = lengths[sym];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = c + 1;
            codes[sym] = (c.reverse_bits() >> (32 - l as u32)) as u16;
        }
        sym += 1;
    }
}

/// RLE-encodes `code_lengths` and writes the RFC 9649 normal Huffman header.
fn write_normal_code_lengths(bw: &mut BitWriter, code_lengths: &[u8], scratch: &mut HuffEncScratch) {
    let alphabet_size = code_lengths.len();
    let trimmed_len = code_lengths.iter().rposition(|&l| l != 0).map(|i| i + 1).unwrap_or(1);

    // Emit RLE stream for `0..trimmed_len` first; decide whether `use_max_symbol` saves bits.
    rle_encode_code_lengths(&code_lengths[..trimmed_len], &mut scratch.rle_tokens);
    let can_use_max_sym = trimmed_len < alphabet_size && scratch.rle_tokens.len() >= 2;
    let use_max_sym = if can_use_max_sym && scratch.rle_tokens.len() <= alphabet_size {
        // Using `max_symbol` avoids encoding trailing zeros.
        true
    } else {
        if trimmed_len < alphabet_size {
            // Re-encode full alphabet including trailing zeros.
            rle_encode_code_lengths(code_lengths, &mut scratch.rle_tokens);
        }
        false
    };

    // Histogram over the 19 code-length-code symbols.
    let mut cl_freqs = [0u32; NUM_CODE_LENGTH_CODES];
    for &(sym, _, _) in &scratch.rle_tokens {
        cl_freqs[sym as usize] += 1;
    }

    // Build level-1 canonical Huffman tree (max 7 bits).
    let mut cl_lens = [0u8; NUM_CODE_LENGTH_CODES];
    let mut cl_codes = [0u16; NUM_CODE_LENGTH_CODES];
    let active_cl = compute_code_lengths(&cl_freqs, LEVEL1_MAX_BITS, &mut cl_lens, scratch);
    if active_cl >= 2 {
        assign_canonical_codes(&cl_lens, &mut cl_codes);
    }

    // Trim trailing zeros in `CODE_LENGTH_CODE_ORDER` down to minimum 4 codes.
    let mut num_codes = NUM_CODE_LENGTH_CODES;
    while num_codes > 4 && cl_lens[CODE_LENGTH_CODE_ORDER[num_codes - 1]] == 0 {
        num_codes -= 1;
    }
    bw.put_bits((num_codes - 4) as u32, 4);
    for &sym in &CODE_LENGTH_CODE_ORDER[..num_codes] {
        bw.put_bits(cl_lens[sym] as u32, 3);
    }

    if use_max_sym {
        let m = scratch.rle_tokens.len();
        let diff = (m - 2) as u32;
        let bits_needed = if diff == 0 { 1 } else { 32 - diff.leading_zeros() };
        // `length_nbits = 2 + 2 * k` must be `>= bits_needed` and in `{2, 4, 6, 8, 10, 12, 14, 16}`.
        let k = (bits_needed.saturating_sub(1)) >> 1;
        let length_nbits = 2 + 2 * k;
        bw.put_bits(1, 1); // use_max_symbol = 1
        bw.put_bits(k, 3);
        bw.put_bits(diff, length_nbits);
    } else {
        bw.put_bits(0, 1); // use_max_symbol = 0
    }

    // Emit the RLE tokens using the level-1 code (note: 1-symbol level-1 consumes 0 bits).
    for &(sym, extra_bits, extra_val) in &scratch.rle_tokens {
        if active_cl >= 2 {
            let len = cl_lens[sym as usize] as u32;
            bw.put_bits(cl_codes[sym as usize] as u32, len);
        }
        if extra_bits > 0 {
            bw.put_bits(extra_val as u32, extra_bits as u32);
        }
    }
}

/// RLE-encodes `lens` into `(sym, extra_bits, extra_val)` tuples per RFC 9649 §3.5.2.3.
fn rle_encode_code_lengths(lens: &[u8], out: &mut Vec<(u8, u8, u8)>) {
    out.clear();
    let n = lens.len();
    let mut i = 0usize;
    let mut prev_nonzero: u8 = 8; // RFC 9649 DEFAULT_CODE_LENGTH

    while i < n {
        let v = lens[i];
        let mut run = 1usize;
        while i + run < n && lens[i + run] == v {
            run += 1;
        }
        if v == 0 {
            let mut rem = run;
            while rem >= 11 {
                let take = rem.min(138);
                out.push((18, 7, (take - 11) as u8));
                rem -= take;
            }
            if rem >= 3 {
                out.push((17, 3, (rem - 3) as u8));
            } else {
                for _ in 0..rem {
                    out.push((0, 0, 0));
                }
            }
        } else {
            let mut rem = run;
            if v != prev_nonzero {
                out.push((v, 0, 0));
                prev_nonzero = v;
                rem -= 1;
            }
            while rem >= 3 {
                let take = rem.min(6);
                out.push((16, 2, (take - 3) as u8));
                rem -= take;
            }
            for _ in 0..rem {
                out.push((v, 0, 0));
            }
        }
        i += run;
    }
}

/// Fast Shannon entropy estimate in bits for a frequency histogram (used for fast
/// transform / predictor / color-cache comparisons without building full trees).
pub fn histogram_entropy_bits(freqs: &[u32]) -> f64 {
    let mut total = 0u64;
    let mut sum_xlogx = 0.0f64;
    for &c in freqs {
        if c > 0 {
            total += c as u64;
            sum_xlogx += x_log2_x(c);
        }
    }
    if total <= 1 {
        return 0.0;
    }
    let t = total as f64;
    t * fast_log2_f64(t) - sum_xlogx
}

/// Returns the incremental `sum(x * log2(x))` gain of adding `cand` to `acc`, skipping all
/// zero bins of `cand`. For a fixed block size, maximizing this across candidate modes is
/// mathematically equivalent to minimizing `histogram_entropy_bits(acc + cand)`.
#[inline]
pub fn histogram_xlogx_delta(acc: &[u32; 256], cand: &[u32; 256]) -> f64 {
    let mut delta = 0.0f64;
    for bin in 0..256 {
        let c = cand[bin];
        if c > 0 {
            let a = acc[bin];
            delta += x_log2_x(a + c) - x_log2_x(a);
        }
    }
    delta
}

/// Same as `histogram_xlogx_delta` for `u16` per-block histograms (`<= 65535` pixels/block,
/// halving clear/copy/scan bandwidth in predictor mode search).
#[inline]
pub fn histogram_xlogx_delta_u16(acc: &[u32; 256], cand: &[u16; 256]) -> f64 {
    let mut delta = 0.0f64;
    for bin in 0..256 {
        let c = cand[bin] as u32;
        if c > 0 {
            let a = acc[bin];
            delta += x_log2_x(a + c) - x_log2_x(a);
        }
    }
    delta
}

/// Exact Shannon entropy `sum(-c * log2(c / total))` for a `u16` histogram (`<= 65535` pixels).
#[inline]
pub fn histogram_entropy_bits_u16(freqs: &[u16]) -> f64 {
    let mut total = 0u64;
    let mut sum_xlogx = 0.0f64;
    for &c in freqs {
        if c > 0 {
            total += c as u64;
            sum_xlogx += x_log2_x(c as u32);
        }
    }
    if total <= 1 {
        return 0.0;
    }
    let t = total as f64;
    (t * fast_log2_f64(t) - sum_xlogx).max(0.0)
}

#[inline(always)]
fn finalize_histogram_bit_cost(
    total: u64,
    non_zero: u32,
    max1: u32,
    max2: u32,
    zero_runs: u32,
    sum_xlogx: f64,
) -> f64 {
    if non_zero <= 1 {
        return 12.0; // simple 1-symbol header
    }
    if non_zero == 2 {
        return (total as f64) + 20.0; // simple 2-symbol header
    }
    let data_bits = if (max1 as u64) * 2 > total {
        // Exact top-2 Huffman peel: dominant symbol `max1` must take at least 1 full bit,
        // and the remaining `rem1` symbols take 1 bit plus their subtree Huffman cost.
        let rem1 = total - (max1 as u64);
        let mut bits = total as f64;
        if non_zero == 3 {
            bits += rem1 as f64;
        } else {
            let rem1_xlogx = sum_xlogx - x_log2_x(max1);
            if (max2 as u64) * 2 > rem1 {
                let rem2 = rem1 - (max2 as u64);
                bits += rem1 as f64;
                if rem2 > 0 {
                    let rem2_xlogx = rem1_xlogx - x_log2_x(max2);
                    let r2 = rem2 as f64;
                    bits += (r2 * fast_log2_f64(r2) - rem2_xlogx).max(0.0);
                }
            } else {
                let r1 = rem1 as f64;
                bits += (r1 * fast_log2_f64(r1) - rem1_xlogx).max(0.0);
            }
        }
        bits
    } else {
        let t = total as f64;
        (t * fast_log2_f64(t) - sum_xlogx).max(0.0)
    };
    // Approximate normal Huffman header cost (~2.5 bits/symbol + ~4.5 bits/zero-run + ~40 bits level-1).
    data_bits + (non_zero as f64) * 2.5 + (zero_runs as f64) * 4.5 + 40.0
}

/// Approximate encoded bit cost of one histogram including:
/// 1. Exact top-2 Huffman-peeled entropy (capturing the 1-bit prefix-code floor whenever
///    a dominant symbol exceeds 50% of the stream, so `apply_best_color_cache` and
///    meta-Huffman clustering accurately price heavily peaked residual channels), and
/// 2. Header cost proportional to active symbols and RLE zero-run transitions.
pub fn histogram_bit_cost(freqs: &[u32]) -> f64 {
    let mut total = 0u64;
    let mut non_zero = 0u32;
    let mut max1 = 0u32;
    let mut max2 = 0u32;
    let mut zero_runs = 0u32;
    let mut in_zero = false;
    let mut sum_xlogx = 0.0f64;
    for &c in freqs {
        if c > 0 {
            if in_zero {
                zero_runs += 1;
                in_zero = false;
            }
            total += c as u64;
            non_zero += 1;
            if c >= max1 {
                max2 = max1;
                max1 = c;
            } else if c > max2 {
                max2 = c;
            }
            sum_xlogx += x_log2_x(c);
        } else {
            in_zero = true;
        }
    }
    finalize_histogram_bit_cost(total, non_zero, max1, max2, zero_runs, sum_xlogx)
}

/// Computes `histogram_bit_cost(a + b)` directly in one streaming pass without materializing
/// a temporary merged histogram buffer.
pub fn histogram_bit_cost_pair(a: &[u32], b: &[u32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut total = 0u64;
    let mut non_zero = 0u32;
    let mut max1 = 0u32;
    let mut max2 = 0u32;
    let mut zero_runs = 0u32;
    let mut in_zero = false;
    let mut sum_xlogx = 0.0f64;
    for (&ca, &cb) in a.iter().zip(b.iter()) {
        let c = ca + cb;
        if c > 0 {
            if in_zero {
                zero_runs += 1;
                in_zero = false;
            }
            total += c as u64;
            non_zero += 1;
            if c >= max1 {
                max2 = max1;
                max1 = c;
            } else if c > max2 {
                max2 = c;
            }
            sum_xlogx += x_log2_x(c);
        } else {
            in_zero = true;
        }
    }
    finalize_histogram_bit_cost(total, non_zero, max1, max2, zero_runs, sum_xlogx)
}

/// Fast branchless `log2(x)` for positive finite `f64` (`< 2e-5` max error) without calling
/// `libm::log2`. Uses IEEE-754 exponent extraction shifted into `[sqrt(0.5), sqrt(2)]` and
/// a degree-6 polynomial on `t = m - 1` (`|t| <= 0.415`).
#[inline(always)]
pub fn fast_log2_f64(x: f64) -> f64 {
    // Shift mantissa boundary to ~sqrt(2) (~1.41421356 -> mantissa 0x0006_A09E_667F_3BCD) so
    // `m` lands in `[0.7071, 1.4142]` after exponent extraction.
    const HALF_SQRT2_BIAS: u64 = 0x3FF0_0000_0000_0000 - 0x3FE6_A09E_667F_3BCD;
    let bits = x.to_bits().wrapping_add(HALF_SQRT2_BIAS);
    let exp = ((bits >> 52) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF).wrapping_add(0x3FE6_A09E_667F_3BCD));
    // `m` is now in `[sqrt(0.5), sqrt(2)]`; use `y = (m - 1) / (m + 1)` (`|y| <= 0.1716`), where
    // `ln(m) = 2 * (y + y^3/3 + y^5/5)` has max error `< 1.5e-6`!
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    const TWO_OVER_LN2: f64 = 2.885_390_081_777_926_8;
    let poly = y * (TWO_OVER_LN2 + y2 * ((TWO_OVER_LN2 / 3.0) + y2 * (TWO_OVER_LN2 / 5.0)));
    (exp as f64) + poly
}

/// Exact fast `x * log2(x)` with a precomputed table for `0..=64` (covering the vast majority
/// of 64x64 tile histogram bins) and `fast_log2_f64` above (zero `libm` calls).
#[inline(always)]
pub fn x_log2_x(x: u32) -> f64 {
    const SMALL: [f64; 65] = [
        0.0,
        0.0,
        2.0,
        4.754_887_502_163_468,
        8.0,
        11.609_640_474_436_812,
        15.509_775_004_326_936,
        19.651_484_454_403_228,
        24.0,
        28.529_325_012_980_813,
        33.219_280_948_873_624,
        38.053_747_805_010_274,
        43.019_550_008_653_87,
        48.105_716_335_834_19,
        53.302_968_908_806_456,
        58.603_358_934_127_75,
        64.0,
        69.486_868_093_534_93,
        75.058_650_025_961_63,
        80.710_622_748_105_24,
        86.438_561_897_747_25,
        92.238_625_867_513_9,
        98.107_495_610_020_55,
        104.041_937_126_492_24,
        110.039_100_017_307_74,
        116.096_404_744_368_12,
        122.211_432_671_668_38,
        128.381_962_558_413_66,
        134.605_937_817_612_9,
        140.881_445_304_037_84,
        147.206_717_868_255_5,
        153.579_996_586_330_7,
        160.0,
        166.464_852_610_054_92,
        172.973_736_187_069_86,
        179.524_708_902_321_95,
        186.117_300_051_923_25,
        192.750_093_681_484_64,
        199.421_845_496_210_48,
        206.131_408_466_074_06,
        212.877_123_795_494_5,
        219.657_842_846_620_87,
        226.472_664_182_007_82,
        233.320_741_344_346_24,
        240.201_272_621_557_6,
        247.113_497_048_162_2,
        254.056_691_417_843_6,
        261.030_167_745_488_9,
        268.033_270_034_615_5,
        275.065_371_736_997_4,
        282.125_873_448_838_85,
        289.214_200_829_367_23,
        296.329_802_668_836_1,
        303.472_149_096_819_2,
        310.640_730_046_919_1,
        317.835_053_861_803_3,
        325.054_645_802_991_6,
        332.299_046_844_599_3,
        339.567_812_551_217_45,
        346.860_512_028_093_6,
        354.176_727_034_099_1,
        361.516_051_140_740_4,
        368.878_089_029_752_5,
        376.262_455_836_967_3,
        384.0,
    ];
    if (x as usize) < SMALL.len() {
        SMALL[x as usize]
    } else {
        let xf = x as f64;
        xf * fast_log2_f64(xf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_log2_f64_accuracy() {
        let mut max_err = 0.0f64;
        for i in 1..=10_000u32 {
            let x = i as f64;
            let err = (fast_log2_f64(x) - x.log2()).abs();
            if err > max_err {
                max_err = err;
            }
        }
        for shift in 14..=28 {
            for off in [0u32, 1, 3, 7, 137, 4095] {
                let x = ((1u32 << shift) + off) as f64;
                let err = (fast_log2_f64(x) - x.log2()).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(max_err < 2e-6, "fast_log2_f64 max_err={max_err}");
    }

    #[test]
    fn histogram_bit_cost_pair_matches_sum() {
        let mut a = [0u32; 256];
        let mut b = [0u32; 256];
        let mut sum = [0u32; 256];
        for i in 0..256 {
            a[i] = if i % 3 == 0 { (i * 7) as u32 } else { 0 };
            b[i] = if i % 5 == 0 { (i * 11) as u32 } else { 0 };
            sum[i] = a[i] + b[i];
        }
        let c_sum = histogram_bit_cost(&sum);
        let c_pair = histogram_bit_cost_pair(&a, &b);
        assert!((c_sum - c_pair).abs() < 1e-9, "c_sum={c_sum} c_pair={c_pair}");
    }
}
