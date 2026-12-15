//! 32-lane interleaved static-table rANS entropy coder (zero serial adaptation).
//!
//! Matches `docs/GPU-CODEC.md`:
//! - **32 interleaved lanes** (`LANES = 32`, matching Apple GPU SIMD-group width) so
//!   encode and decode run in parallel across 32 independent states with zero serial
//!   CDF adaptation.
//! - **12-bit probability precision** (`PROB_BITS = 12`, `PROB_SCALE = 4096`),
//!   32-bit state (`RANS_L = 1 << 16`), 16-bit renormalization output words.
//! - **Per-frame static probability tables** built by a histogram pass over the frame's
//!   `(ctx, sym)` tokens, with per-context 1-bit `custom_vs_prior` gating so tiny inter
//!   frames reuse prior/previous-frame tables for 1 bit/context instead of paying table
//!   headers, while rich key/photo frames get exact per-frame histograms.
//! - **Hostile-input safe decoding** (`INV-6`): every table count, cumulative sum,
//!   stream length, and lane state is validated before indexing.

pub const LANES: usize = 32;
pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
pub(crate) const PROB_MASK: u32 = PROB_SCALE - 1;
pub(crate) const RANS_L: u32 = 1 << 16;

/// A normalized static frequency table for one context (`sum(freqs) == 4096`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolTable {
    pub alphabet_size: usize,
    pub freqs: Vec<u16>,
    pub cum: Vec<u16>,
    /// Lookup table: `slot -> symbol` for O(1) GPU/CPU decode (`4096` entries).
    pub lut: Vec<u16>,
}

impl SymbolTable {
    /// Uniform table over `alphabet_size` symbols (`1..=256`).
    pub fn uniform(alphabet_size: usize) -> Self {
        assert!((1..=256).contains(&alphabet_size));
        let counts = vec![1u64; alphabet_size];
        Self::from_counts(&counts)
    }

    /// Normalize raw symbol counts into a valid rANS table summing to `PROB_SCALE`.
    /// Any symbol with `count > 0` receives at least `freq >= 1`.
    /// If all counts are zero, produces a uniform table.
    pub fn from_counts(counts: &[u64]) -> Self {
        let n = counts.len();
        assert!((1..=256).contains(&n));
        let total: u64 = counts.iter().sum();
        let mut freqs = vec![0u16; n];
        if total == 0 {
            let base = (PROB_SCALE as usize / n) as u16;
            let rem = PROB_SCALE as usize % n;
            for (i, f) in freqs.iter_mut().enumerate() {
                *f = base + u16::from(i < rem);
            }
            return Self::from_freqs(freqs).expect("uniform freqs valid");
        }

        let nonzero: Vec<usize> = counts
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c > 0).then_some(i))
            .collect();

        // Single-symbol certainty: give it full PROB_SCALE (0 bits per symbol!).
        if nonzero.len() == 1 {
            freqs[nonzero[0]] = PROB_SCALE as u16;
            return Self::from_freqs(freqs).expect("singleton freqs valid");
        }

        // Initial proportional scaling with floor >= 1 for every active symbol.
        let mut sum = 0u32;
        for &i in &nonzero {
            let scaled = ((counts[i] as u128 * PROB_SCALE as u128) / total as u128) as u32;
            let f = scaled.max(1).min(PROB_SCALE - (nonzero.len() as u32 - 1));
            freqs[i] = f as u16;
            sum += f;
        }

        // Adjust sum to exactly PROB_SCALE greedily by largest relative gain/smallest relative loss.
        while sum < PROB_SCALE {
            let mut best = nonzero[0];
            let mut best_score = -1.0_f64;
            for &i in &nonzero {
                let f = freqs[i] as f64;
                // Gain of increasing f -> f+1 is counts[i] * log((f+1)/f).
                let score = counts[i] as f64 * ((f + 1.0) / f).ln();
                if score > best_score {
                    best_score = score;
                    best = i;
                }
            }
            freqs[best] += 1;
            sum += 1;
        }
        while sum > PROB_SCALE {
            let mut best = nonzero[0];
            let mut best_loss = f64::INFINITY;
            for &i in &nonzero {
                if freqs[i] <= 1 {
                    continue;
                }
                let f = freqs[i] as f64;
                let loss = counts[i] as f64 * (f / (f - 1.0)).ln();
                if loss < best_loss {
                    best_loss = loss;
                    best = i;
                }
            }
            freqs[best] -= 1;
            sum -= 1;
        }

        Self::from_freqs(freqs).expect("normalized freqs valid")
    }

    pub fn from_freqs(freqs: Vec<u16>) -> Result<Self, &'static str> {
        let n = freqs.len();
        if n == 0 || n > 256 {
            return Err("invalid alphabet size");
        }
        let mut cum = vec![0u16; n];
        let mut lut = vec![0u16; PROB_SCALE as usize];
        let mut acc = 0u32;
        for (sym, &f) in freqs.iter().enumerate() {
            let f32 = f as u32;
            if acc + f32 > PROB_SCALE {
                return Err("frequency sum exceeds PROB_SCALE");
            }
            cum[sym] = acc as u16;
            for slot in acc..(acc + f32) {
                lut[slot as usize] = sym as u16;
            }
            acc += f32;
        }
        if acc != PROB_SCALE {
            return Err("frequency sum != PROB_SCALE");
        }
        Ok(Self {
            alphabet_size: n,
            freqs,
            cum,
            lut,
        })
    }

    /// True if all probability mass sits on a single symbol (`freq[sym] == PROB_SCALE`).
    #[inline]
    pub fn is_singleton(&self) -> bool {
        self.freqs.iter().any(|&f| f as u32 == PROB_SCALE)
    }

    /// Exact Shannon bit cost of encoding `sym` under this table.
    #[inline]
    pub fn symbol_bits(&self, sym: u8) -> f64 {
        let f = self.freqs[sym as usize];
        if f == 0 {
            return 24.0;
        }
        PROB_BITS as f64 - (f as f64).log2()
    }

    /// Check whether every nonzero count has `freqs[sym] > 0`.
    pub fn covers(&self, counts: &[u64]) -> bool {
        counts
            .iter()
            .enumerate()
            .all(|(i, &c)| c == 0 || self.freqs[i] > 0)
    }

    /// Expected payload bits for encoding `counts` with this table.
    pub fn payload_bits(&self, counts: &[u64]) -> f64 {
        let mut bits = 0.0;
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                let f = self.freqs[i];
                if f == 0 {
                    return f64::INFINITY;
                }
                bits += c as f64 * (PROB_BITS as f64 - (f as f64).log2());
            }
        }
        bits
    }

    /// Compact serialization of this table into `out`:
    /// - Mode 0 (`0x00`, 2 bytes total): singleton `(sym)` -> `freq[sym] = 4096`.
    /// - Mode 1 (`0x01`, `1 + 1 + 2*k` bytes): sparse `(k-1)` pairs of `(sym u8, freq u16-packed)`.
    ///   Actually we pack `(sym: u8, f_minus_1: u12)` or simpler: `k` symbols, last symbol's
    ///   freq is implied (`4096 - sum_prev`)! Each `(sym u8, freq_lo u8, freq_hi_nibble)` or
    ///   varint (`0..127` in 1 byte, `128..4095` in 2 bytes!).
    ///   Using varint for frequencies (1 byte when `< 128`, 2 bytes otherwise) and omitting the
    ///   last active symbol's frequency makes typical 2-8 symbol contexts only **3–12 bytes**!
    pub fn serialize(&self, out: &mut Vec<u8>) {
        let active: Vec<(u8, u16)> = self
            .freqs
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f > 0).then_some((i as u8, f)))
            .collect();
        debug_assert!(!active.is_empty());
        if active.len() == 1 {
            out.push(0); // singleton
            out.push(active[0].0);
            return;
        }
        // Check if dense (all symbols 0..n active and dense is cheaper than sparse)
        let sparse_len = 2
            + active.len()
            + active[..active.len() - 1]
                .iter()
                .map(|&(_, f)| if f < 128 { 1 } else { 2 })
                .sum::<usize>();
        let dense_len = 1 + self.freqs[..self.alphabet_size - 1]
            .iter()
            .map(|&f| if f < 128 { 1 } else { 2 })
            .sum::<usize>();
        if dense_len < sparse_len {
            out.push(2); // dense over 0..alphabet_size
            for &f in &self.freqs[..self.alphabet_size - 1] {
                write_u12_varint(f, out);
            }
        } else {
            out.push(1); // sparse
            out.push((active.len() - 1) as u8);
            for &(sym, _) in &active {
                out.push(sym);
            }
            for &(_, f) in &active[..active.len() - 1] {
                write_u12_varint(f, out);
            }
        }
    }

    pub fn serialized_len(&self) -> usize {
        let mut tmp = Vec::new();
        self.serialize(&mut tmp);
        tmp.len()
    }

    pub fn deserialize(
        alphabet_size: usize,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<Self, &'static str> {
        if *pos >= data.len() {
            return Err("truncated table mode");
        }
        let mode = data[*pos];
        *pos += 1;
        let mut freqs = vec![0u16; alphabet_size];
        match mode {
            0 => {
                if *pos >= data.len() {
                    return Err("truncated singleton sym");
                }
                let sym = data[*pos] as usize;
                *pos += 1;
                if sym >= alphabet_size {
                    return Err("singleton sym out of range");
                }
                freqs[sym] = PROB_SCALE as u16;
                Self::from_freqs(freqs)
            }
            1 => {
                if *pos >= data.len() {
                    return Err("truncated sparse count");
                }
                let k = data[*pos] as usize + 1;
                *pos += 1;
                if k > alphabet_size || *pos + k > data.len() {
                    return Err("invalid sparse table");
                }
                let syms = &data[*pos..*pos + k];
                *pos += k;
                let mut seen = vec![false; alphabet_size];
                for &s in syms {
                    let si = s as usize;
                    if si >= alphabet_size || seen[si] {
                        return Err("invalid or duplicate sparse sym");
                    }
                    seen[si] = true;
                }
                let mut sum = 0u32;
                for &s in &syms[..k - 1] {
                    let f = read_u12_varint(data, pos)?;
                    if f == 0 || sum + f as u32 >= PROB_SCALE {
                        return Err("invalid sparse freq");
                    }
                    freqs[s as usize] = f;
                    sum += f as u32;
                }
                freqs[syms[k - 1] as usize] = (PROB_SCALE - sum) as u16;
                Self::from_freqs(freqs)
            }
            2 => {
                let mut sum = 0u32;
                for fslot in freqs.iter_mut().take(alphabet_size - 1) {
                    let f = read_u12_varint(data, pos)?;
                    if sum + f as u32 > PROB_SCALE {
                        return Err("invalid dense freq sum");
                    }
                    *fslot = f;
                    sum += f as u32;
                }
                freqs[alphabet_size - 1] = (PROB_SCALE - sum) as u16;
                Self::from_freqs(freqs)
            }
            _ => Err("unknown table mode"),
        }
    }
}

#[inline]
fn write_u12_varint(v: u16, out: &mut Vec<u8>) {
    if v < 128 {
        out.push(v as u8);
    } else {
        out.push(((v & 0x7F) as u8) | 0x80);
        out.push((v >> 7) as u8);
    }
}

#[inline]
fn read_u12_varint(data: &[u8], pos: &mut usize) -> Result<u16, &'static str> {
    if *pos >= data.len() {
        return Err("truncated varint");
    }
    let b0 = data[*pos];
    *pos += 1;
    if b0 < 128 {
        Ok(b0 as u16)
    } else {
        if *pos >= data.len() {
            return Err("truncated varint hi");
        }
        let b1 = data[*pos];
        *pos += 1;
        let v = ((b0 & 0x7F) as u16) | ((b1 as u16) << 7);
        if v as u32 > PROB_SCALE {
            return Err("varint exceeds PROB_SCALE");
        }
        Ok(v)
    }
}

/// A single symbol emission: `(context_id, symbol)`.
#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub ctx: u16,
    pub sym: u8,
}

/// Frame-level rANS table set across all contexts, with prior-table reuse for small frames.
#[derive(Clone, Debug)]
pub struct RansModel {
    pub tables: Vec<SymbolTable>,
}

impl RansModel {
    pub fn uniform(alphabet_sizes: &[usize]) -> Self {
        Self {
            tables: alphabet_sizes
                .iter()
                .map(|&n| SymbolTable::uniform(n))
                .collect(),
        }
    }

    #[inline]
    pub fn symbol_bits(&self, ctx: usize, sym: u8) -> f64 {
        self.tables[ctx].symbol_bits(sym)
    }

    /// Encoder-only Laplace-smoothed R-D probability model blending `self` with `fallback`
    /// so no valid symbol is ever poisoned to 24 bits simply because the previous frame didn't
    /// emit it (e.g. inter/skip/cache modes after a key frame or static pause).
    pub fn smoothed_for_rd(&self, fallback: &RansModel) -> Self {
        let mut tables = Vec::with_capacity(self.tables.len());
        for (cur, fb) in self.tables.iter().zip(fallback.tables.iter()) {
            let n = cur.alphabet_size;
            let mut counts = vec![0u64; n];
            let cur_singleton = cur.is_singleton();
            for i in 0..n {
                let cf = cur.freqs[i] as u64;
                let ff = fb.freqs[i] as u64;
                // If `cur` is a singleton (e.g. static frame), lean on `fallback`; otherwise 80/20 blend with floor!
                let blended = if cur_singleton {
                    (cf + ff * 3) / 4
                } else {
                    (cf * 4 + ff) / 5
                };
                counts[i] = blended.max(8);
            }
            tables.push(SymbolTable::from_counts(&counts));
        }
        Self { tables }
    }
}

/// Serialize table header (bitmask of custom contexts + custom tables) and 32-lane interleaved
/// rANS payload for `tokens`, returning `(encoded_bytes, active_tables, next_priors_for_next_frame)`.
pub fn encode_tokens(
    tokens: &[Token],
    alphabet_sizes: &[usize],
    priors: &RansModel,
) -> (Vec<u8>, RansModel, RansModel) {
    let num_ctx = alphabet_sizes.len();
    debug_assert_eq!(priors.tables.len(), num_ctx);

    // 1. Parallelizable histogram pass over tokens.
    let mut counts: Vec<Vec<u64>> = alphabet_sizes.iter().map(|&n| vec![0u64; n]).collect();
    for &t in tokens {
        counts[t.ctx as usize][t.sym as usize] += 1;
    }

    // 2. Per-context decision: reuse prior (0 extra table bytes) vs serialize custom table.
    //    `next_priors` only updates on non-singleton custom tables so a static/tiny frame
    //    never clobbers rich inter priors with a 1-symbol table! (100% deterministic enc=dec.)
    let mut active = Vec::with_capacity(num_ctx);
    let mut next_priors = Vec::with_capacity(num_ctx);
    let mut custom_flags = vec![false; num_ctx];
    for c in 0..num_ctx {
        let total: u64 = counts[c].iter().sum();
        if total == 0 {
            active.push(priors.tables[c].clone());
            next_priors.push(priors.tables[c].clone());
            continue;
        }
        let custom = SymbolTable::from_counts(&counts[c]);
        let custom_bits = custom.payload_bits(&counts[c]) + (custom.serialized_len() * 8) as f64;
        let prior_bits = if priors.tables[c].covers(&counts[c]) {
            priors.tables[c].payload_bits(&counts[c])
        } else {
            f64::INFINITY
        };
        if custom_bits + 0.5 < prior_bits {
            custom_flags[c] = true;
            if custom.is_singleton() {
                next_priors.push(priors.tables[c].clone());
            } else {
                next_priors.push(custom.clone());
            }
            active.push(custom);
        } else {
            active.push(priors.tables[c].clone());
            next_priors.push(priors.tables[c].clone());
        }
    }

    // 3. Serialize header: custom-table bitmask + custom tables.
    let mut out = Vec::with_capacity(tokens.len() / 2 + 256);
    let mask_bytes = num_ctx.div_ceil(8);
    let mask_start = out.len();
    out.resize(mask_start + mask_bytes, 0u8);
    for (c, &is_custom) in custom_flags.iter().enumerate() {
        if is_custom {
            out[mask_start + (c >> 3)] |= 1 << (c & 7);
            active[c].serialize(&mut out);
        }
    }

    // 4. Reverse-encode tokens into 32 interleaved rANS lanes (or 1 lane for small streams;
    //    0 lanes when every symbol is a singleton -> 0 renorm words & all states == RANS_L!).
    let active_lanes = if tokens.len() < LANES * 8 { 1 } else { LANES };
    if tokens.is_empty() {
        out.push(0);
        return (
            out,
            RansModel { tables: active },
            RansModel {
                tables: next_priors,
            },
        );
    }

    let mut states = [RANS_L; LANES];
    let mut words: Vec<u16> = Vec::with_capacity(tokens.len() / 2 + 64);

    for idx in (0..tokens.len()).rev() {
        let lane = if active_lanes == 1 {
            0
        } else {
            idx & (LANES - 1)
        };
        let tok = tokens[idx];
        let tbl = &active[tok.ctx as usize];
        let f = tbl.freqs[tok.sym as usize] as u32;
        let c = tbl.cum[tok.sym as usize] as u32;
        debug_assert!(f > 0);
        if f == PROB_SCALE {
            // Singleton symbol: 0 bits!
            continue;
        }
        let mut x = states[lane];
        // Renormalize while x >= ((RANS_L >> PROB_BITS) << 16) * f = (f << 20).
        let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
        while x >= x_max {
            words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        states[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
    }

    // If all emitted symbols were singletons (e.g. completely static inter frame), emit 1 byte!
    if words.is_empty() && states[..active_lanes].iter().all(|&s| s == RANS_L) {
        out.push(0);
        return (
            out,
            RansModel { tables: active },
            RansModel {
                tables: next_priors,
            },
        );
    }
    // If a small frame ended up with < 64 renorm words under 32 lanes, re-encode with 1 lane
    // to avoid paying 124 bytes of lane-state header for a tiny inter frame!
    if active_lanes == LANES && words.len() < 64 {
        let mut st = RANS_L;
        words.clear();
        for tok in tokens.iter().rev() {
            let tbl = &active[tok.ctx as usize];
            let f = tbl.freqs[tok.sym as usize] as u32;
            let c = tbl.cum[tok.sym as usize] as u32;
            if f == PROB_SCALE {
                continue;
            }
            let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
            while st >= x_max {
                words.push((st & 0xFFFF) as u16);
                st >>= 16;
            }
            st = ((st / f) << PROB_BITS) + (st % f) + c;
        }
        out.push(1);
        out.extend_from_slice(&st.to_le_bytes());
        let word_count = words.len() as u32;
        out.extend_from_slice(&word_count.to_le_bytes());
        for &w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        return (
            out,
            RansModel { tables: active },
            RansModel {
                tables: next_priors,
            },
        );
    }

    out.push(active_lanes as u8);
    // Emit final lane states (u32 LE) followed by renorm words in reverse order (decode order).
    for &st in &states[..active_lanes] {
        out.extend_from_slice(&st.to_le_bytes());
    }
    let word_count = words.len() as u32;
    out.extend_from_slice(&word_count.to_le_bytes());
    for &w in words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }

    (
        out,
        RansModel { tables: active },
        RansModel {
            tables: next_priors,
        },
    )
}

/// Streaming 32-lane interleaved rANS decoder (validates all bounds, `INV-6`).
pub struct RansDecoder<'a> {
    pub model: RansModel,
    pub next_priors: RansModel,
    active_lanes: usize,
    states: [u32; LANES],
    words: &'a [u8],
    word_pos: usize,
    token_idx: usize,
}

impl<'a> RansDecoder<'a> {
    pub fn new(
        data: &'a [u8],
        pos: &mut usize,
        alphabet_sizes: &[usize],
        priors: &RansModel,
    ) -> Result<Self, &'static str> {
        let num_ctx = alphabet_sizes.len();
        if priors.tables.len() != num_ctx {
            return Err("prior context count mismatch");
        }
        let mask_bytes = num_ctx.div_ceil(8);
        if *pos + mask_bytes > data.len() {
            return Err("truncated context mask");
        }
        let mask = &data[*pos..*pos + mask_bytes];
        *pos += mask_bytes;

        let mut tables = Vec::with_capacity(num_ctx);
        let mut next_priors = Vec::with_capacity(num_ctx);
        for (c, &alpha) in alphabet_sizes.iter().enumerate() {
            let is_custom = (mask[c >> 3] & (1 << (c & 7))) != 0;
            if is_custom {
                let tbl = SymbolTable::deserialize(alpha, data, pos)?;
                if tbl.is_singleton() {
                    next_priors.push(priors.tables[c].clone());
                } else {
                    next_priors.push(tbl.clone());
                }
                tables.push(tbl);
            } else {
                tables.push(priors.tables[c].clone());
                next_priors.push(priors.tables[c].clone());
            }
        }

        if *pos >= data.len() {
            return Err("truncated lane count");
        }
        let active_lanes = data[*pos] as usize;
        *pos += 1;
        if active_lanes == 0 {
            return Ok(Self {
                model: RansModel { tables },
                next_priors: RansModel {
                    tables: next_priors,
                },
                active_lanes: 1,
                states: [RANS_L; LANES],
                words: &[],
                word_pos: 0,
                token_idx: 0,
            });
        }
        if active_lanes != 1 && active_lanes != LANES {
            return Err("invalid lane count");
        }

        let state_bytes = active_lanes * 4;
        if *pos + state_bytes + 4 > data.len() {
            return Err("truncated rans states");
        }
        let mut states = [RANS_L; LANES];
        for st in states.iter_mut().take(active_lanes) {
            let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
            if v < RANS_L {
                return Err("corrupt rans initial state");
            }
            *st = v;
            *pos += 4;
        }
        let word_count = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        let words_bytes = word_count.checked_mul(2).ok_or("word count overflow")?;
        if *pos + words_bytes > data.len() {
            return Err("truncated rans word stream");
        }
        let words = &data[*pos..*pos + words_bytes];
        *pos += words_bytes;

        Ok(Self {
            model: RansModel { tables },
            next_priors: RansModel {
                tables: next_priors,
            },
            active_lanes,
            states,
            words,
            word_pos: 0,
            token_idx: 0,
        })
    }

    #[inline]
    pub fn decode(&mut self, ctx: usize) -> Result<u8, &'static str> {
        let tbl = &self.model.tables[ctx];
        let lane = if self.active_lanes == 1 {
            0
        } else {
            self.token_idx & (LANES - 1)
        };
        self.token_idx += 1;

        let mut x = self.states[lane];
        let slot = (x & PROB_MASK) as usize;
        let sym = tbl.lut[slot];
        let f = tbl.freqs[sym as usize] as u32;
        if f == PROB_SCALE {
            return Ok(sym as u8);
        }
        let c = tbl.cum[sym as usize] as u32;
        x = f * (x >> PROB_BITS) + (slot as u32 - c);
        while x < RANS_L {
            if self.word_pos + 2 > self.words.len() {
                return Err("rans underflow");
            }
            let w = u16::from_le_bytes([self.words[self.word_pos], self.words[self.word_pos + 1]]);
            self.word_pos += 2;
            x = (x << 16) | (w as u32);
        }
        self.states[lane] = x;
        Ok(sym as u8)
    }

    pub fn finish(&self) -> Result<(), &'static str> {
        if self.word_pos != self.words.len() {
            return Err("unconsumed rans words");
        }
        for &st in &self.states[..self.active_lanes] {
            if st != RANS_L {
                return Err("non-terminal rans lane state");
            }
        }
        Ok(())
    }
}

/// Zero-copy persistent rANS prior table store for high-throughput frame decoding.
///
/// Reuses `priors` in place without cloning unchanged 8 KiB LUTs on every inter frame,
/// staging any per-frame custom tables in `custom_tables` and only committing them to
/// `priors` after the entire frame validates cleanly (`INV-6`).
#[cfg(target_os = "macos")]
pub(crate) struct FastRansState {
    priors: Vec<SymbolTable>,
    custom_tables: Vec<Option<SymbolTable>>,
    active_is_custom: Vec<bool>,
}

#[cfg(target_os = "macos")]
impl FastRansState {
    pub fn new(initial_priors: &RansModel) -> Self {
        let n = initial_priors.tables.len();
        Self {
            priors: initial_priors.tables.clone(),
            custom_tables: vec![None; n],
            active_is_custom: vec![false; n],
        }
    }

    pub fn begin_frame<'a>(
        &'a mut self,
        data: &'a [u8],
        pos: &mut usize,
        alphabet_sizes: &[usize],
    ) -> Result<FastRansDecoder<'a>, &'static str> {
        let num_ctx = alphabet_sizes.len();
        if self.priors.len() != num_ctx {
            return Err("prior context count mismatch");
        }
        let mask_bytes = num_ctx.div_ceil(8);
        if *pos + mask_bytes > data.len() {
            return Err("truncated context mask");
        }
        let mask = &data[*pos..*pos + mask_bytes];
        *pos += mask_bytes;

        self.active_is_custom.fill(false);
        for (c, &alpha) in alphabet_sizes.iter().enumerate() {
            let is_custom = (mask[c >> 3] & (1 << (c & 7))) != 0;
            if is_custom {
                let tbl = SymbolTable::deserialize(alpha, data, pos)?;
                self.custom_tables[c] = Some(tbl);
                self.active_is_custom[c] = true;
            }
        }

        if *pos >= data.len() {
            return Err("truncated lane count");
        }
        let active_lanes = data[*pos] as usize;
        *pos += 1;
        if active_lanes == 0 {
            return Ok(FastRansDecoder {
                priors: &self.priors,
                custom_tables: &self.custom_tables,
                active_is_custom: &self.active_is_custom,
                active_lanes: 1,
                states: [RANS_L; LANES],
                words: &[],
                word_pos: 0,
                token_idx: 0,
            });
        }
        if active_lanes != 1 && active_lanes != LANES {
            return Err("invalid lane count");
        }

        let state_bytes = active_lanes * 4;
        if *pos + state_bytes + 4 > data.len() {
            return Err("truncated rans states");
        }
        let mut states = [RANS_L; LANES];
        for st in states.iter_mut().take(active_lanes) {
            let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
            if v < RANS_L {
                return Err("corrupt rans initial state");
            }
            *st = v;
            *pos += 4;
        }
        let word_count = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        let words_bytes = word_count.checked_mul(2).ok_or("word count overflow")?;
        if *pos + words_bytes > data.len() {
            return Err("truncated rans word stream");
        }
        let words = &data[*pos..*pos + words_bytes];
        *pos += words_bytes;

        Ok(FastRansDecoder {
            priors: &self.priors,
            custom_tables: &self.custom_tables,
            active_is_custom: &self.active_is_custom,
            active_lanes,
            states,
            words,
            word_pos: 0,
            token_idx: 0,
        })
    }

    /// Commit non-singleton custom tables from the validated frame into `priors` in O(1).
    pub fn commit_frame(&mut self) {
        for c in 0..self.priors.len() {
            if self.active_is_custom[c]
                && let Some(tbl) = self.custom_tables[c].take()
                && !tbl.is_singleton()
            {
                self.priors[c] = tbl;
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) struct FastRansDecoder<'a> {
    priors: &'a [SymbolTable],
    custom_tables: &'a [Option<SymbolTable>],
    active_is_custom: &'a [bool],
    active_lanes: usize,
    states: [u32; LANES],
    words: &'a [u8],
    word_pos: usize,
    token_idx: usize,
}

#[cfg(target_os = "macos")]
impl FastRansDecoder<'_> {
    #[inline]
    pub fn decode(&mut self, ctx: usize) -> Result<u8, &'static str> {
        let tbl = if self.active_is_custom[ctx] {
            self.custom_tables[ctx].as_ref().unwrap()
        } else {
            &self.priors[ctx]
        };
        let lane = if self.active_lanes == 1 {
            0
        } else {
            self.token_idx & (LANES - 1)
        };
        self.token_idx += 1;

        let mut x = self.states[lane];
        let slot = (x & PROB_MASK) as usize;
        let sym = tbl.lut[slot];
        let f = tbl.freqs[sym as usize] as u32;
        if f == PROB_SCALE {
            return Ok(sym as u8);
        }
        let c = tbl.cum[sym as usize] as u32;
        x = f * (x >> PROB_BITS) + (slot as u32 - c);
        while x < RANS_L {
            if self.word_pos + 2 > self.words.len() {
                return Err("rans underflow");
            }
            let w = u16::from_le_bytes([self.words[self.word_pos], self.words[self.word_pos + 1]]);
            self.word_pos += 2;
            x = (x << 16) | (w as u32);
        }
        self.states[lane] = x;
        Ok(sym as u8)
    }

    pub fn finish(&self) -> Result<(), &'static str> {
        if self.word_pos != self.words.len() {
            return Err("unconsumed rans words");
        }
        for &st in &self.states[..self.active_lanes] {
            if st != RANS_L {
                return Err("non-terminal rans lane state");
            }
        }
        Ok(())
    }
}

/// Zero-alloc, reciprocal-multiply 32-lane interleaved static-table rANS encoder.
///
/// Produces output **100% byte-identical** to `encode_tokens`, while reusing `priors`,
/// histograms, renorm word buffers, and precomputed integer reciprocals across frames.
pub struct FastRansEncoder {
    alphabet_sizes: Vec<usize>,
    priors: Vec<SymbolTable>,
    default_priors: Vec<SymbolTable>,
    counts: Vec<Vec<u64>>,
    words: Vec<u16>,
    /// Flat per-context `(freq: u16, cum: u16, rcp: u32)` for active frame tables.
    /// `rcp = ((1u64 << 32) / freq) as u32` for `freq >= 2` (exact quotient with 1 fixup).
    active_f: Vec<Vec<u16>>,
    active_c: Vec<Vec<u16>>,
    active_rcp: Vec<Vec<u64>>,
}

impl FastRansEncoder {
    pub fn new(alphabet_sizes: &[usize], default_model: &RansModel) -> Self {
        assert_eq!(alphabet_sizes.len(), default_model.tables.len());
        let counts = alphabet_sizes.iter().map(|&n| vec![0u64; n]).collect();
        let active_f = alphabet_sizes.iter().map(|&n| vec![0u16; n]).collect();
        let active_c = alphabet_sizes.iter().map(|&n| vec![0u16; n]).collect();
        let active_rcp = alphabet_sizes.iter().map(|&n| vec![0u64; n]).collect();
        Self {
            alphabet_sizes: alphabet_sizes.to_vec(),
            priors: default_model.tables.clone(),
            default_priors: default_model.tables.clone(),
            counts,
            words: Vec::with_capacity(65_536),
            active_f,
            active_c,
            active_rcp,
        }
    }

    pub fn reset(&mut self) {
        for (dst, src) in self.priors.iter_mut().zip(self.default_priors.iter()) {
            dst.freqs.copy_from_slice(&src.freqs);
            dst.cum.copy_from_slice(&src.cum);
            dst.lut.copy_from_slice(&src.lut);
        }
    }

    /// Compute the Laplace-smoothed R-D model for the upcoming frame and write
    /// `(ctx_offsets, sym_bits)` directly into caller-provided buffers (zero heap alloc).
    pub fn fill_rd_cost_lut(&self, ctx_offsets: &mut [u16], sym_bits: &mut [f32]) {
        let mut off = 0usize;
        for (c, (cur, fb)) in self
            .priors
            .iter()
            .zip(self.default_priors.iter())
            .enumerate()
        {
            ctx_offsets[c] = off as u16;
            let n = cur.alphabet_size;
            let cur_singleton = cur.is_singleton();
            let mut counts = [0u64; 64];
            debug_assert!(n <= 64);
            for i in 0..n {
                let cf = cur.freqs[i] as u64;
                let ff = fb.freqs[i] as u64;
                let blended = if cur_singleton {
                    (cf + ff * 3) / 4
                } else {
                    (cf * 4 + ff) / 5
                };
                counts[i] = blended.max(8);
            }
            let tbl = SymbolTable::from_counts(&counts[..n]);
            for i in 0..n {
                sym_bits[off + i] = tbl.symbol_bits(i as u8) as f32;
            }
            off += n;
        }
    }

    /// Encode `tokens` into `out` (appending to `out`, leaving prefix intact) and update
    /// internal `priors` identically to `encode_tokens`.
    pub fn encode_into(&mut self, tokens: &[Token], out: &mut Vec<u8>) {
        let num_ctx = self.alphabet_sizes.len();
        for hist in &mut self.counts {
            hist.fill(0);
        }
        for &t in tokens {
            self.counts[t.ctx as usize][t.sym as usize] += 1;
        }

        let mask_bytes = num_ctx.div_ceil(8);
        let mask_start = out.len();
        out.resize(mask_start + mask_bytes, 0u8);

        for c in 0..num_ctx {
            let total: u64 = self.counts[c].iter().sum();
            let use_custom = if total == 0 {
                false
            } else {
                let custom = SymbolTable::from_counts(&self.counts[c]);
                let custom_bits =
                    custom.payload_bits(&self.counts[c]) + (custom.serialized_len() * 8) as f64;
                let prior_bits = if self.priors[c].covers(&self.counts[c]) {
                    self.priors[c].payload_bits(&self.counts[c])
                } else {
                    f64::INFINITY
                };
                if custom_bits + 0.5 < prior_bits {
                    out[mask_start + (c >> 3)] |= 1 << (c & 7);
                    custom.serialize(out);
                    self.active_f[c].copy_from_slice(&custom.freqs);
                    self.active_c[c].copy_from_slice(&custom.cum);
                    if !custom.is_singleton() {
                        self.priors[c] = custom;
                    }
                    true
                } else {
                    false
                }
            };
            if !use_custom {
                self.active_f[c].copy_from_slice(&self.priors[c].freqs);
                self.active_c[c].copy_from_slice(&self.priors[c].cum);
            }
            for i in 0..self.alphabet_sizes[c] {
                let f = self.active_f[c][i] as u64;
                self.active_rcp[c][i] = (1u64 << 32).checked_div(f).unwrap_or(0);
            }
        }

        if tokens.is_empty() {
            out.push(0);
            return;
        }

        let active_lanes = if tokens.len() < LANES * 8 { 1 } else { LANES };
        let mut states = [RANS_L; LANES];
        self.words.clear();

        #[inline(always)]
        fn rans_step(x_in: u32, f: u32, c: u32, rcp: u64, words: &mut Vec<u16>) -> u32 {
            let mut x = x_in;
            let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
            while x >= x_max {
                words.push((x & 0xFFFF) as u16);
                x >>= 16;
            }
            let mut q = ((x as u64 * rcp) >> 32) as u32;
            let mut r = x - q * f;
            if r >= f {
                q += 1;
                r -= f;
            }
            (q << PROB_BITS) + r + c
        }

        if active_lanes == 1 {
            let mut st = RANS_L;
            for tok in tokens.iter().rev() {
                let ctx = tok.ctx as usize;
                let sym = tok.sym as usize;
                let f = self.active_f[ctx][sym] as u32;
                if f == PROB_SCALE {
                    continue;
                }
                let c = self.active_c[ctx][sym] as u32;
                let rcp = self.active_rcp[ctx][sym];
                st = rans_step(st, f, c, rcp, &mut self.words);
            }
            states[0] = st;
        } else {
            for idx in (0..tokens.len()).rev() {
                let lane = idx & (LANES - 1);
                let tok = tokens[idx];
                let ctx = tok.ctx as usize;
                let sym = tok.sym as usize;
                let f = self.active_f[ctx][sym] as u32;
                if f == PROB_SCALE {
                    continue;
                }
                let c = self.active_c[ctx][sym] as u32;
                let rcp = self.active_rcp[ctx][sym];
                states[lane] = rans_step(states[lane], f, c, rcp, &mut self.words);
            }
        }

        if self.words.is_empty() && states[..active_lanes].iter().all(|&s| s == RANS_L) {
            out.push(0);
            return;
        }

        if active_lanes == LANES && self.words.len() < 64 {
            let mut st = RANS_L;
            self.words.clear();
            for tok in tokens.iter().rev() {
                let ctx = tok.ctx as usize;
                let sym = tok.sym as usize;
                let f = self.active_f[ctx][sym] as u32;
                if f == PROB_SCALE {
                    continue;
                }
                let c = self.active_c[ctx][sym] as u32;
                let rcp = self.active_rcp[ctx][sym];
                st = rans_step(st, f, c, rcp, &mut self.words);
            }
            out.push(1);
            out.extend_from_slice(&st.to_le_bytes());
            let word_count = self.words.len() as u32;
            out.extend_from_slice(&word_count.to_le_bytes());
            out.reserve(self.words.len() * 2);
            for &w in self.words.iter().rev() {
                out.extend_from_slice(&w.to_le_bytes());
            }
            return;
        }

        out.push(active_lanes as u8);
        for &st in &states[..active_lanes] {
            out.extend_from_slice(&st.to_le_bytes());
        }
        let word_count = self.words.len() as u32;
        out.extend_from_slice(&word_count.to_le_bytes());
        out.reserve(self.words.len() * 2);
        for &w in self.words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_rans_encoder_matches_reference_byte_exact() {
        let sizes = [2, 8, 16, 33, 64];
        let priors = RansModel::uniform(&sizes);
        let mut fast = FastRansEncoder::new(&sizes, &priors);
        let mut ref_priors = priors.clone();
        let mut rng = 0xCAFE_BABE_1234_5678u64;

        for frame in 0..5 {
            let ntok = match frame {
                0 => 25_000,
                1 => 40,
                2 => 0,
                3 => 300, // singleton
                _ => 4_000,
            };
            let mut tokens = Vec::with_capacity(ntok);
            for i in 0..ntok {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let (ctx, sym) = if frame == 3 {
                    (0u16, 1u8)
                } else {
                    let c = (i % sizes.len()) as u16;
                    let s = if (rng >> 60) < 10 {
                        0
                    } else {
                        ((rng >> 32) as usize % sizes[c as usize]) as u8
                    };
                    (c, s)
                };
                tokens.push(Token { ctx, sym });
            }
            let (expected, _, next_p) = encode_tokens(&tokens, &sizes, &ref_priors);
            let mut got = Vec::new();
            fast.encode_into(&tokens, &mut got);
            assert_eq!(got, expected, "frame {frame} mismatch");
            ref_priors = next_p;
        }
    }

    #[test]
    fn rans_32_lane_roundtrip_multi_context() {
        let sizes = [2, 8, 16, 64, 256];
        let priors = RansModel::uniform(&sizes);
        let mut tokens = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..20_000 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let ctx = (i % sizes.len()) as u16;
            let max_s = sizes[ctx as usize];
            // Skewed distribution so custom tables win easily.
            let sym = if (rng >> 60) < 12 {
                0
            } else {
                ((rng >> 32) as usize % max_s) as u8
            };
            tokens.push(Token { ctx, sym });
        }
        let (encoded, active_m, model2) = encode_tokens(&tokens, &sizes, &priors);
        let mut pos = 0;
        let mut dec = RansDecoder::new(&encoded, &mut pos, &sizes, &priors).unwrap();
        assert_eq!(pos, encoded.len());
        assert_eq!(dec.model.tables, active_m.tables);
        assert_eq!(dec.next_priors.tables, model2.tables);
        for &t in &tokens {
            let got = dec.decode(t.ctx as usize).unwrap();
            assert_eq!(got, t.sym);
        }
        dec.finish().unwrap();

        // Second frame with identical distribution should reuse prior tables for tiny header!
        let (encoded2, _, _) = encode_tokens(&tokens[..64], &sizes, &model2);
        let mut pos2 = 0;
        let mut dec2 = RansDecoder::new(&encoded2, &mut pos2, &sizes, &model2).unwrap();
        for &t in &tokens[..64] {
            assert_eq!(dec2.decode(t.ctx as usize).unwrap(), t.sym);
        }
        dec2.finish().unwrap();
    }

    #[test]
    fn rans_singleton_and_empty_roundtrip() {
        let sizes = [4, 16];
        let priors = RansModel::uniform(&sizes);
        let tokens: Vec<Token> = (0..500).map(|_| Token { ctx: 0, sym: 2 }).collect();
        let (encoded, _, next_p) = encode_tokens(&tokens, &sizes, &priors);
        // Singleton takes ~0 payload bytes and does NOT clobber prior table!
        assert!(encoded.len() < 160);
        assert_eq!(next_p.tables, priors.tables);
        let mut pos = 0;
        let mut dec = RansDecoder::new(&encoded, &mut pos, &sizes, &priors).unwrap();
        assert_eq!(dec.next_priors.tables, priors.tables);
        for &t in &tokens {
            assert_eq!(dec.decode(t.ctx as usize).unwrap(), t.sym);
        }
        dec.finish().unwrap();

        let (empty, _, _) = encode_tokens(&[], &sizes, &priors);
        let mut pos = 0;
        let dec = RansDecoder::new(&empty, &mut pos, &sizes, &priors).unwrap();
        dec.finish().unwrap();
    }
}
