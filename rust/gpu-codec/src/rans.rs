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

const PROB_LUT_LEN: usize = (PROB_SCALE as usize) + 1;

/// Compile-time ceiling reciprocals `ceil(2^63 / f)` for `1 <= f <= PROB_SCALE`, eliminating all
/// runtime 128-bit software divisions (`__udivti3`) during per-frame rANS table setup.
static RCP_LUT: [u64; PROB_LUT_LEN] = {
    let mut lut = [0u64; PROB_LUT_LEN];
    let num: u128 = 1u128 << 63;
    let mut f = 1usize;
    while f <= PROB_SCALE as usize {
        lut[f] = num.div_ceil(f as u128) as u64;
        f += 1;
    }
    lut
};

/// Process-wide IEEE-754 bit-exact logarithm tables for `1 <= f <= PROB_SCALE`, computed once
/// using the exact same runtime `f64::log2` / `f64::ln` calls so per-frame frequency normalization,
/// table cost evaluation, and R-D LUT construction avoid thousands of `libm` calls (`INV-7`).
struct RansMathLuts {
    bits_f64: [f64; PROB_LUT_LEN],
    bits_f32: [f32; PROB_LUT_LEN],
    ln_inc: [f64; PROB_LUT_LEN],
    ln_dec: [f64; PROB_LUT_LEN],
}

#[inline]
fn math_luts() -> &'static RansMathLuts {
    use std::sync::OnceLock;
    static LUTS: OnceLock<RansMathLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut bits_f64 = [24.0_f64; PROB_LUT_LEN];
        let mut bits_f32 = [24.0_f32; PROB_LUT_LEN];
        let mut ln_inc = [0.0_f64; PROB_LUT_LEN];
        let mut ln_dec = [0.0_f64; PROB_LUT_LEN];
        for f_idx in 1..PROB_LUT_LEN {
            let f = f_idx as f64;
            let b = PROB_BITS as f64 - f.log2();
            bits_f64[f_idx] = b;
            bits_f32[f_idx] = b as f32;
            ln_inc[f_idx] = ((f + 1.0) / f).ln();
            if f_idx > 1 {
                ln_dec[f_idx] = (f / (f - 1.0)).ln();
            }
        }
        RansMathLuts {
            bits_f64,
            bits_f32,
            ln_inc,
            ln_dec,
        }
    })
}

/// A normalized static frequency table for one context (`sum(freqs) == 4096`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolTable {
    pub alphabet_size: usize,
    pub freqs: Vec<u16>,
    pub cum: Vec<u16>,
    /// Lookup table: `slot -> symbol` for O(1) GPU/CPU decode (`4096` entries).
    pub lut: Vec<u16>,
    /// Packed single-lookup CPU decode entry: `((freq - 1) << 20) | ((slot - cum) << 8) | sym`.
    pub packed_lut: Box<[u32; PROB_SCALE as usize]>,
}

/// Normalize raw symbol counts into `freqs` summing to `PROB_SCALE` (zero heap alloc).
/// Any symbol with `count > 0` receives at least `freq >= 1`.
fn normalize_counts_to_freqs(counts: &[u64], freqs: &mut [u16]) {
    let n = counts.len();
    assert!((1..=256).contains(&n));
    debug_assert_eq!(freqs.len(), n);
    freqs.fill(0);
    let total: u64 = counts.iter().sum();
    if total == 0 {
        let base = (PROB_SCALE as usize / n) as u16;
        let rem = PROB_SCALE as usize % n;
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = base + u16::from(i < rem);
        }
        return;
    }

    let mut nonzero = [0usize; 256];
    let mut nz_len = 0usize;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            nonzero[nz_len] = i;
            nz_len += 1;
        }
    }
    let nz = &nonzero[..nz_len];

    // Single-symbol certainty: give it full PROB_SCALE (0 bits per symbol!).
    if nz_len == 1 {
        freqs[nz[0]] = PROB_SCALE as u16;
        return;
    }

    // Initial proportional scaling with floor >= 1 for every active symbol.
    let mut sum = 0u32;
    for &i in nz {
        let scaled = ((counts[i] as u128 * PROB_SCALE as u128) / total as u128) as u32;
        let f = scaled.max(1).min(PROB_SCALE - (nz_len as u32 - 1));
        freqs[i] = f as u16;
        sum += f;
    }

    // Adjust sum to exactly PROB_SCALE greedily by largest relative gain/smallest relative loss.
    let luts = math_luts();
    while sum < PROB_SCALE {
        let mut best = nz[0];
        let mut best_score = -1.0_f64;
        for &i in nz {
            let fi = freqs[i] as usize;
            // Gain of increasing f -> f+1 is counts[i] * log((f+1)/f).
            let score = counts[i] as f64 * luts.ln_inc[fi];
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        freqs[best] += 1;
        sum += 1;
    }
    while sum > PROB_SCALE {
        let mut best = nz[0];
        let mut best_loss = f64::INFINITY;
        for &i in nz {
            let fi = freqs[i] as usize;
            if fi <= 1 {
                continue;
            }
            let loss = counts[i] as f64 * luts.ln_dec[fi];
            if loss < best_loss {
                best_loss = loss;
                best = i;
            }
        }
        freqs[best] -= 1;
        sum -= 1;
    }
}

#[inline]
fn freqs_is_singleton(freqs: &[u16]) -> bool {
    freqs.iter().any(|&f| f as u32 == PROB_SCALE)
}

#[inline]
fn freqs_covers(freqs: &[u16], counts: &[u64]) -> bool {
    counts
        .iter()
        .enumerate()
        .all(|(i, &c)| c == 0 || freqs[i] > 0)
}

#[inline]
fn freqs_payload_bits(freqs: &[u16], counts: &[u64]) -> f64 {
    let bits_lut = &math_luts().bits_f64;
    let mut bits = 0.0;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            let f = freqs[i] as usize;
            if f == 0 {
                return f64::INFINITY;
            }
            bits += c as f64 * bits_lut[f];
        }
    }
    bits
}

fn freqs_serialized_len(freqs: &[u16]) -> usize {
    let mut active_cnt = 0usize;
    let mut active_varint_sum = 0usize;
    let mut last_active_f = 0u16;
    for &f in freqs {
        if f > 0 {
            active_cnt += 1;
            active_varint_sum += if f < 128 { 1 } else { 2 };
            last_active_f = f;
        }
    }
    debug_assert!(active_cnt > 0);
    if active_cnt == 1 {
        return 2;
    }
    let sparse_len = 2 + active_cnt + active_varint_sum - if last_active_f < 128 { 1 } else { 2 };
    let dense_len = 1 + freqs[..freqs.len() - 1]
        .iter()
        .map(|&f| if f < 128 { 1 } else { 2 })
        .sum::<usize>();
    sparse_len.min(dense_len)
}

fn serialize_freqs(freqs: &[u16], out: &mut Vec<u8>) {
    let mut active = [(0u8, 0u16); 256];
    let mut active_len = 0usize;
    for (i, &f) in freqs.iter().enumerate() {
        if f > 0 {
            active[active_len] = (i as u8, f);
            active_len += 1;
        }
    }
    debug_assert!(active_len > 0);
    if active_len == 1 {
        out.push(0); // singleton
        out.push(active[0].0);
        return;
    }
    let act = &active[..active_len];
    let sparse_len = 2
        + active_len
        + act[..active_len - 1]
            .iter()
            .map(|&(_, f)| if f < 128 { 1 } else { 2 })
            .sum::<usize>();
    let dense_len = 1 + freqs[..freqs.len() - 1]
        .iter()
        .map(|&f| if f < 128 { 1 } else { 2 })
        .sum::<usize>();
    if dense_len < sparse_len {
        out.push(2); // dense over 0..alphabet_size
        for &f in &freqs[..freqs.len() - 1] {
            write_u12_varint(f, out);
        }
    } else {
        out.push(1); // sparse
        out.push((active_len - 1) as u8);
        for &(sym, _) in act {
            out.push(sym);
        }
        for &(_, f) in &act[..active_len - 1] {
            write_u12_varint(f, out);
        }
    }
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
        let mut freqs = vec![0u16; counts.len()];
        normalize_counts_to_freqs(counts, &mut freqs);
        Self::from_freqs(freqs).expect("normalized freqs valid")
    }

    pub fn from_freqs(freqs: Vec<u16>) -> Result<Self, &'static str> {
        let n = freqs.len();
        if n == 0 || n > 256 {
            return Err("invalid alphabet size");
        }
        let mut tbl = Self {
            alphabet_size: n,
            freqs,
            cum: vec![0u16; n],
            lut: vec![0u16; PROB_SCALE as usize],
            packed_lut: Box::new([0u32; PROB_SCALE as usize]),
        };
        tbl.rebuild_luts()?;
        Ok(tbl)
    }

    /// Rebuilds `cum`, `lut`, and `packed_lut` in-place from `self.freqs` (zero heap allocs).
    fn rebuild_luts(&mut self) -> Result<(), &'static str> {
        let n = self.freqs.len();
        if n == 0 || n > 256 {
            return Err("invalid alphabet size");
        }
        self.alphabet_size = n;
        if self.cum.len() != n {
            self.cum.resize(n, 0);
        }
        let mut acc = 0u32;
        for (sym, &f) in self.freqs.iter().enumerate() {
            let f32 = f as u32;
            if acc + f32 > PROB_SCALE {
                return Err("frequency sum exceeds PROB_SCALE");
            }
            self.cum[sym] = acc as u16;
            if f32 > 0 {
                let hi = (f32 - 1) << 20;
                let sym_u32 = sym as u32;
                for rem in 0..f32 {
                    let slot = (acc + rem) as usize;
                    self.lut[slot] = sym as u16;
                    self.packed_lut[slot] = hi | (rem << 8) | sym_u32;
                }
            }
            acc += f32;
        }
        if acc != PROB_SCALE {
            return Err("frequency sum != PROB_SCALE");
        }
        Ok(())
    }

    /// Copies all frequency and LUT buffers in-place from `src` (zero heap allocs when same size).
    pub fn copy_from(&mut self, src: &Self) {
        self.alphabet_size = src.alphabet_size;
        if self.freqs.len() != src.freqs.len() {
            self.freqs.resize(src.freqs.len(), 0);
        }
        self.freqs.copy_from_slice(&src.freqs);
        if self.cum.len() != src.cum.len() {
            self.cum.resize(src.cum.len(), 0);
        }
        self.cum.copy_from_slice(&src.cum);
        self.lut.copy_from_slice(&src.lut);
        self.packed_lut.copy_from_slice(&*src.packed_lut);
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
        serialize_freqs(&self.freqs, out);
    }

    pub fn serialized_len(&self) -> usize {
        freqs_serialized_len(&self.freqs)
    }

    pub fn deserialize(
        alphabet_size: usize,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<Self, &'static str> {
        if alphabet_size == 0 || alphabet_size > 256 {
            return Err("invalid alphabet size");
        }
        let mut tbl = Self {
            alphabet_size,
            freqs: vec![0u16; alphabet_size],
            cum: vec![0u16; alphabet_size],
            lut: vec![0u16; PROB_SCALE as usize],
            packed_lut: Box::new([0u32; PROB_SCALE as usize]),
        };
        tbl.deserialize_into(alphabet_size, data, pos)?;
        Ok(tbl)
    }

    /// Zero-allocation in-place table deserialization (`INV-7`).
    pub fn deserialize_into(
        &mut self,
        alphabet_size: usize,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), &'static str> {
        if alphabet_size == 0 || alphabet_size > 256 {
            return Err("invalid alphabet size");
        }
        if *pos >= data.len() {
            return Err("truncated table mode");
        }
        let mode = data[*pos];
        *pos += 1;
        if self.freqs.len() != alphabet_size {
            self.freqs.resize(alphabet_size, 0);
        } else {
            self.freqs.fill(0);
        }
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
                self.freqs[sym] = PROB_SCALE as u16;
                self.rebuild_luts()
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
                let mut seen = [false; 256];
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
                    self.freqs[s as usize] = f;
                    sum += f as u32;
                }
                self.freqs[syms[k - 1] as usize] = (PROB_SCALE - sum) as u16;
                self.rebuild_luts()
            }
            2 => {
                let mut sum = 0u32;
                for fslot in self.freqs.iter_mut().take(alphabet_size - 1) {
                    let f = read_u12_varint(data, pos)?;
                    if sum + f as u32 > PROB_SCALE {
                        return Err("invalid dense freq sum");
                    }
                    *fslot = f;
                    sum += f as u32;
                }
                self.freqs[alphabet_size - 1] = (PROB_SCALE - sum) as u16;
                self.rebuild_luts()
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
        let entry = tbl.packed_lut[(x & PROB_MASK) as usize];
        let sym = entry as u8;
        let f = (entry >> 20) + 1;
        if f == PROB_SCALE {
            return Ok(sym);
        }
        x = f * (x >> PROB_BITS) + ((entry >> 8) & PROB_MASK);
        if x < RANS_L {
            if self.word_pos + 2 > self.words.len() {
                return Err("rans underflow");
            }
            let w = u16::from_le_bytes([self.words[self.word_pos], self.words[self.word_pos + 1]]);
            self.word_pos += 2;
            x = (x << 16) | (w as u32);
            debug_assert!(x >= RANS_L);
        }
        self.states[lane] = x;
        Ok(sym)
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

/// Zero-alloc persistent rANS prior table store for high-throughput frame decoding (`INV-7`).
///
/// Reuses `priors`, `defaults`, and `custom_tables` in place with zero per-frame allocations on
/// both key and inter frames, only committing tables to `priors` after the entire frame validates
/// cleanly (`INV-6`).
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) struct FastRansState {
    defaults: Vec<SymbolTable>,
    priors: Vec<SymbolTable>,
    custom_tables: Vec<SymbolTable>,
    active_is_custom: Vec<bool>,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl FastRansState {
    pub fn new(initial_priors: &RansModel) -> Self {
        let n = initial_priors.tables.len();
        Self {
            defaults: initial_priors.tables.clone(),
            priors: initial_priors.tables.clone(),
            custom_tables: initial_priors.tables.clone(),
            active_is_custom: vec![false; n],
        }
    }

    pub fn reset(&mut self) {
        for (dst, src) in self.priors.iter_mut().zip(&self.defaults) {
            dst.copy_from(src);
        }
        self.active_is_custom.fill(false);
    }

    pub fn begin_frame<'a>(
        &'a mut self,
        data: &'a [u8],
        pos: &mut usize,
        alphabet_sizes: &[usize],
        use_defaults: bool,
    ) -> Result<FastRansDecoder<'a>, &'static str> {
        let num_ctx = alphabet_sizes.len();
        if self.priors.len() != num_ctx || num_ctx > MAX_FAST_DEC_CTX {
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
                self.custom_tables[c].deserialize_into(alpha, data, pos)?;
                self.active_is_custom[c] = true;
            }
        }

        let base_tables = if use_defaults {
            &self.defaults
        } else {
            &self.priors
        };
        let dummy_lut: &[u32; PROB_SCALE as usize] = &base_tables[0].packed_lut;
        let mut active_luts = [dummy_lut; MAX_FAST_DEC_CTX];
        for (c, slot) in active_luts.iter_mut().enumerate().take(num_ctx) {
            *slot = if self.active_is_custom[c] {
                &self.custom_tables[c].packed_lut
            } else {
                &base_tables[c].packed_lut
            };
        }

        if *pos >= data.len() {
            return Err("truncated lane count");
        }
        let active_lanes = data[*pos] as usize;
        *pos += 1;
        if active_lanes == 0 {
            return Ok(FastRansDecoder {
                active_luts,
                active_lanes: 1,
                lane_mask: 0,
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
            active_luts,
            active_lanes,
            lane_mask: active_lanes - 1,
            states,
            words,
            word_pos: 0,
            token_idx: 0,
        })
    }

    /// Commit non-singleton custom tables from the validated frame into `priors` with zero allocs.
    pub fn commit_frame(&mut self, use_defaults: bool) {
        for c in 0..self.priors.len() {
            if self.active_is_custom[c] && !self.custom_tables[c].is_singleton() {
                core::mem::swap(&mut self.priors[c], &mut self.custom_tables[c]);
            } else if use_defaults {
                self.priors[c].copy_from(&self.defaults[c]);
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
const MAX_FAST_DEC_CTX: usize = 96;

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) struct FastRansDecoder<'a> {
    active_luts: [&'a [u32; PROB_SCALE as usize]; MAX_FAST_DEC_CTX],
    active_lanes: usize,
    lane_mask: usize,
    states: [u32; LANES],
    words: &'a [u8],
    word_pos: usize,
    token_idx: usize,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl FastRansDecoder<'_> {
    #[inline(always)]
    pub fn decode(&mut self, ctx: usize) -> Result<u8, &'static str> {
        let lane = self.token_idx & self.lane_mask;
        self.token_idx += 1;

        let mut x = self.states[lane];
        let entry = self.active_luts[ctx][(x & PROB_MASK) as usize];
        let sym = entry as u8;
        let f = (entry >> 20) + 1;
        if f == PROB_SCALE {
            return Ok(sym);
        }
        x = f * (x >> PROB_BITS) + ((entry >> 8) & PROB_MASK);
        if x < RANS_L {
            let wp = self.word_pos;
            if wp + 2 > self.words.len() {
                return Err("rans underflow");
            }
            let w = u16::from_le_bytes([self.words[wp], self.words[wp + 1]]);
            self.word_pos = wp + 2;
            x = (x << 16) | (w as u32);
            debug_assert!(x >= RANS_L);
        }
        self.states[lane] = x;
        Ok(sym)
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ActiveSym {
    /// Ceiling reciprocal `ceil(2^63 / freq)` for `1 <= freq <= 4096`.
    /// For every `0 <= x < (freq << 20)` (and every `u32` when `freq == 4096`),
    /// `((((x as u64) << 1) as u128 * rcp as u128) >> 64) as u32` equals `x / freq`
    /// exactly with zero branch or fixup.
    rcp: u64,
    /// `(freq << 4)`: since `x_max = freq << 20`, `(x >> 16) >= x_max_hi` is exact for
    /// `1 <= freq <= 4095` AND unconditionally `false` for `freq == 4096` (`x_max_hi == 65536 > 65535`),
    /// making singletons 100% branchless with zero state change!
    x_max_hi: u32,
    freq: u16,
    cum: u16,
}

#[inline(always)]
fn rans_step_fast(x_in: u32, s: ActiveSym, words: &mut Vec<u16>) -> u32 {
    let mut x = x_in;
    // x < 2^32 and x_max = freq << 20 >= 2^20, so at most one 16-bit renorm is ever needed.
    if (x >> 16) >= s.x_max_hi {
        words.push(x as u16);
        x >>= 16;
    }
    let q = ((((x as u64) << 1) as u128 * s.rcp as u128) >> 64) as u32;
    let f = s.freq as u32;
    let r = x - q * f;
    (q << PROB_BITS) + r + s.cum as u32
}

#[inline]
fn append_words_rev_le(words: &[u16], out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + words.len() * 2, 0);
    let dst = &mut out[base..];
    let n4 = words.len() & !3;
    let tail = words.len() - n4;
    for i in 0..tail {
        let b = words[words.len() - 1 - i].to_le_bytes();
        dst[i * 2] = b[0];
        dst[i * 2 + 1] = b[1];
    }
    for (d, src) in dst[tail * 2..]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(words[..n4].as_chunks::<4>().0.iter().rev())
    {
        let packed = (src[3] as u64)
            | ((src[2] as u64) << 16)
            | ((src[1] as u64) << 32)
            | ((src[0] as u64) << 48);
        *d = packed.to_le_bytes();
    }
}

const PAR_RANS_GROUPS: usize = LANES / 4; // 8 groups of 4 independent rANS lanes
const PAR_RANS_BLK_CHUNKS: usize = 2048;

#[derive(Clone, Copy)]
enum AlignedSegIdx {
    Strip {
        strip_idx: usize,
        elem_offset: usize,
        chunk_count: usize,
    },
    Boundary(usize),
}

/// Reusable payload scratch buffers for 32-lane rANS payload encoding (`INV-7`: zero steady-state allocs).
/// Separated from `FastRansEncoder`'s adaptive probability tables so Frame `N`'s CPU rANS payload
/// encoding can overlap concurrently with Frame `N + 1`'s GPU execution + tokenization while keeping
/// the output bitstream 100% byte-identical.
pub(crate) struct RansPayloadScratch {
    words: Vec<u16>,
    boundary_chunks: Vec<[u16; LANES]>,
    segs_scratch: Vec<AlignedSegIdx>,
    par_words: [Vec<u16>; PAR_RANS_GROUPS],
    par_chunk_cnts: [Vec<u8>; PAR_RANS_GROUPS],
    par_blk_cnts: [Vec<u32>; PAR_RANS_GROUPS],
    par_blk_out_off: Vec<usize>,
}

impl RansPayloadScratch {
    pub(crate) fn new() -> Self {
        Self {
            words: Vec::with_capacity(65_536),
            boundary_chunks: Vec::with_capacity(128),
            segs_scratch: Vec::with_capacity(256),
            par_words: std::array::from_fn(|_| Vec::new()),
            par_chunk_cnts: std::array::from_fn(|_| Vec::new()),
            par_blk_cnts: std::array::from_fn(|_| Vec::new()),
            par_blk_out_off: Vec::new(),
        }
    }

    pub(crate) fn encode_strips_with_active(
        &mut self,
        active_syms: &[ActiveSym],
        sym_mask: usize,
        strips: &[&[u16]],
        out: &mut Vec<u8>,
    ) {
        let total_len: usize = strips.iter().map(|s| s.len()).sum();
        if total_len == 0 {
            out.push(0);
            return;
        }

        let active_lanes = if total_len < LANES * 8 { 1 } else { LANES };
        let mut states = [RANS_L; LANES];
        self.words.clear();
        if self.words.capacity() < total_len / 2 + 64 {
            self.words.reserve(total_len / 2 + 64);
        }

        let words = &mut self.words;
        let mut wbuf = [0u16; 1024];

        if active_lanes == 1 {
            let mut st = RANS_L;
            for &strip in strips.iter().rev() {
                for &sym_id in strip.iter().rev() {
                    debug_assert!((sym_id as usize) <= sym_mask);
                    let s = active_syms[(sym_id as usize) & sym_mask];
                    st = rans_step_fast(st, s, words);
                }
            }
            states[0] = st;
        } else {
            let mut cur_global = total_len;
            for &strip in strips.iter().rev() {
                if strip.is_empty() {
                    continue;
                }
                let mut slice = strip;
                let tail_rem = cur_global & (LANES - 1);
                if tail_rem != 0 {
                    let take = tail_rem.min(slice.len());
                    let split = slice.len() - take;
                    for &sym_id in slice[split..].iter().rev() {
                        cur_global -= 1;
                        let lane = cur_global & (LANES - 1);
                        debug_assert!((sym_id as usize) <= sym_mask);
                        let s = active_syms[(sym_id as usize) & sym_mask];
                        states[lane] = rans_step_fast(states[lane], s, words);
                    }
                    slice = &slice[..split];
                }
                if slice.is_empty() {
                    continue;
                }
                debug_assert_eq!(cur_global & (LANES - 1), 0);
                let head_rem = slice.len() & (LANES - 1);
                let mut aligned = &slice[head_rem..];
                cur_global -= aligned.len();
                while !aligned.is_empty() {
                    let take = aligned.len().min(1024);
                    let split = aligned.len() - take;
                    let block = &aligned[split..];
                    aligned = &aligned[..split];
                    let mut wpos = 0usize;
                    for chunk in block.as_chunks::<LANES>().0.iter().rev() {
                        for g in (0..(LANES / 4)).rev() {
                            let l3 = g * 4 + 3;
                            let l2 = g * 4 + 2;
                            let l1 = g * 4 + 1;
                            let l0 = g * 4;
                            let s3 = active_syms[(chunk[l3] as usize) & sym_mask];
                            let s2 = active_syms[(chunk[l2] as usize) & sym_mask];
                            let s1 = active_syms[(chunk[l1] as usize) & sym_mask];
                            let s0 = active_syms[(chunk[l0] as usize) & sym_mask];
                            let x3 = states[l3];
                            let x2 = states[l2];
                            let x1 = states[l1];
                            let x0 = states[l0];
                            let n3 = (x3 >> 16) >= s3.x_max_hi;
                            let n2 = (x2 >> 16) >= s2.x_max_hi;
                            let n1 = (x1 >> 16) >= s1.x_max_hi;
                            let n0 = (x0 >> 16) >= s0.x_max_hi;
                            wbuf[wpos & 1023] = x3 as u16;
                            wpos += usize::from(n3);
                            wbuf[wpos & 1023] = x2 as u16;
                            wpos += usize::from(n2);
                            wbuf[wpos & 1023] = x1 as u16;
                            wpos += usize::from(n1);
                            wbuf[wpos & 1023] = x0 as u16;
                            wpos += usize::from(n0);
                            let y3 = if n3 { x3 >> 16 } else { x3 };
                            let y2 = if n2 { x2 >> 16 } else { x2 };
                            let y1 = if n1 { x1 >> 16 } else { x1 };
                            let y0 = if n0 { x0 >> 16 } else { x0 };
                            let q3 = ((((y3 as u64) << 1) as u128 * s3.rcp as u128) >> 64) as u32;
                            let q2 = ((((y2 as u64) << 1) as u128 * s2.rcp as u128) >> 64) as u32;
                            let q1 = ((((y1 as u64) << 1) as u128 * s1.rcp as u128) >> 64) as u32;
                            let q0 = ((((y0 as u64) << 1) as u128 * s0.rcp as u128) >> 64) as u32;
                            states[l3] =
                                (q3 << PROB_BITS) + (y3 - q3 * s3.freq as u32) + s3.cum as u32;
                            states[l2] =
                                (q2 << PROB_BITS) + (y2 - q2 * s2.freq as u32) + s2.cum as u32;
                            states[l1] =
                                (q1 << PROB_BITS) + (y1 - q1 * s1.freq as u32) + s1.cum as u32;
                            states[l0] =
                                (q0 << PROB_BITS) + (y0 - q0 * s0.freq as u32) + s0.cum as u32;
                        }
                    }
                    words.extend_from_slice(&wbuf[..wpos]);
                }
                if head_rem != 0 {
                    for &sym_id in slice[..head_rem].iter().rev() {
                        cur_global -= 1;
                        let lane = cur_global & (LANES - 1);
                        debug_assert!((sym_id as usize) <= sym_mask);
                        let s = active_syms[(sym_id as usize) & sym_mask];
                        states[lane] = rans_step_fast(states[lane], s, words);
                    }
                }
            }
            debug_assert_eq!(cur_global, 0);
        }

        if words.is_empty() && states[..active_lanes].iter().all(|&s| s == RANS_L) {
            out.push(0);
            return;
        }

        if active_lanes == LANES && words.len() < 64 {
            let mut st = RANS_L;
            words.clear();
            for &strip in strips.iter().rev() {
                for &sym_id in strip.iter().rev() {
                    debug_assert!((sym_id as usize) <= sym_mask);
                    let s = active_syms[(sym_id as usize) & sym_mask];
                    st = rans_step_fast(st, s, words);
                }
            }
            out.push(1);
            out.extend_from_slice(&st.to_le_bytes());
            let word_count = words.len() as u32;
            out.extend_from_slice(&word_count.to_le_bytes());
            append_words_rev_le(words, out);
            return;
        }

        out.push(active_lanes as u8);
        for &st in &states[..active_lanes] {
            out.extend_from_slice(&st.to_le_bytes());
        }
        let word_count = words.len() as u32;
        out.extend_from_slice(&word_count.to_le_bytes());
        append_words_rev_le(words, out);
    }

    pub(crate) fn encode_strips_parallel_with_active(
        &mut self,
        active_512: &[ActiveSym; 512],
        sym_mask: usize,
        strips: &[&[u16]],
        out: &mut Vec<u8>,
        mut dispatch: impl FnMut(usize, *const (), fn(*const (), usize)),
    ) {
        let total_len: usize = strips.iter().map(|s| s.len()).sum();
        if total_len < 65_536 || sym_mask != 511 {
            self.encode_strips_with_active(active_512, sym_mask, strips, out);
            return;
        }

        // 1. Peel `< 32` trailing symbols on the main thread so remaining `aligned_len` is a multiple of 32.
        let mut states = [RANS_L; LANES];
        let mut tail_words = [0u16; LANES];
        let mut tail_word_cnt = 0usize;
        let tail_rem = total_len & (LANES - 1);
        let aligned_len = total_len - tail_rem;
        let num_chunks = aligned_len / LANES;

        if tail_rem != 0 {
            let mut cur_global = total_len;
            let mut rem_peel = tail_rem;
            for &strip in strips.iter().rev() {
                if rem_peel == 0 {
                    break;
                }
                if strip.is_empty() {
                    continue;
                }
                let take = rem_peel.min(strip.len());
                for &sym_id in strip[strip.len() - take..].iter().rev() {
                    cur_global -= 1;
                    let lane = cur_global & (LANES - 1);
                    let s = active_512[(sym_id as usize) & 511];
                    let mut x = states[lane];
                    if (x >> 16) >= s.x_max_hi {
                        tail_words[tail_word_cnt] = x as u16;
                        tail_word_cnt += 1;
                        x >>= 16;
                    }
                    let q = ((((x as u64) << 1) as u128 * s.rcp as u128) >> 64) as u32;
                    states[lane] = (q << PROB_BITS) + (x - q * s.freq as u32) + s.cum as u32;
                }
                rem_peel -= take;
            }
            debug_assert_eq!(cur_global, aligned_len);
        }

        // 2. Partition `0..aligned_len` into zero-copy `&[[u16; 32]]` slices + `<= strips.len()` boundary chunks.
        self.boundary_chunks.clear();
        self.segs_scratch.clear();
        let mut carry = [0u16; LANES];
        let mut carry_len = 0usize;
        let mut consumed = 0usize;
        for (strip_idx, &strip) in strips.iter().enumerate() {
            if consumed >= aligned_len {
                break;
            }
            let avail = strip.len().min(aligned_len - consumed);
            if avail == 0 {
                continue;
            }
            consumed += avail;
            let mut s = &strip[..avail];
            let mut elem_offset = 0usize;
            if carry_len > 0 {
                if carry_len + s.len() < LANES {
                    carry[carry_len..carry_len + s.len()].copy_from_slice(s);
                    carry_len += s.len();
                    continue;
                }
                let need = LANES - carry_len;
                carry[carry_len..LANES].copy_from_slice(&s[..need]);
                let b_idx = self.boundary_chunks.len();
                self.boundary_chunks.push(carry);
                self.segs_scratch.push(AlignedSegIdx::Boundary(b_idx));
                s = &s[need..];
                elem_offset = need;
                carry_len = 0;
            }
            let (chunks, rem) = s.as_chunks::<LANES>();
            if !chunks.is_empty() {
                self.segs_scratch.push(AlignedSegIdx::Strip {
                    strip_idx,
                    elem_offset,
                    chunk_count: chunks.len(),
                });
            }
            if !rem.is_empty() {
                carry[..rem.len()].copy_from_slice(rem);
                carry_len = rem.len();
            }
        }
        debug_assert_eq!(consumed, aligned_len);
        debug_assert_eq!(carry_len, 0);

        // 3. Pass 1: Parallel 8-worker × 4-lane rANS encode!
        let num_blocks = num_chunks.div_ceil(PAR_RANS_BLK_CHUNKS);
        let mut final_states = [[0u32; 4]; PAR_RANS_GROUPS];
        {
            struct LaneEncodeCtx<'a> {
                num_chunks: usize,
                num_blocks: usize,
                init_states: &'a [u32; LANES],
                active_512: &'a [ActiveSym; 512],
                strips: &'a [&'a [u16]],
                segs: &'a [AlignedSegIdx],
                boundaries: &'a [[u16; LANES]],
                words_ptr: *mut Vec<u16>,
                cnts_ptr: *mut Vec<u8>,
                blk_cnts_ptr: *mut Vec<u32>,
                final_states_ptr: *mut [u32; 4],
            }

            fn run_lane_group(raw: *const (), g: usize) {
                let ctx = unsafe { &*(raw as *const LaneEncodeCtx<'_>) };
                if g >= PAR_RANS_GROUPS {
                    return;
                }
                let l0 = g * 4;
                let l1 = l0 + 1;
                let l2 = l0 + 2;
                let l3 = l0 + 3;
                let mut x0 = ctx.init_states[l0];
                let mut x1 = ctx.init_states[l1];
                let mut x2 = ctx.init_states[l2];
                let mut x3 = ctx.init_states[l3];
                let active = ctx.active_512;

                let words_slot = unsafe { &mut *ctx.words_ptr.add(g) };
                let cnts_slot = unsafe { &mut *ctx.cnts_ptr.add(g) };
                let blk_slot = unsafe { &mut *ctx.blk_cnts_ptr.add(g) };
                let mut local_words = std::mem::take(words_slot);
                let mut local_cnts = std::mem::take(cnts_slot);
                let mut local_blks = std::mem::take(blk_slot);

                local_words.clear();
                let max_words = ctx.num_chunks * 4;
                if local_words.capacity() < max_words {
                    local_words.reserve(max_words - local_words.len());
                }
                local_cnts.resize(ctx.num_chunks, 0);
                local_blks.resize(ctx.num_blocks, 0);

                let w_ptr = local_words.as_mut_ptr();
                let c_ptr = local_cnts.as_mut_ptr();
                let mut wpos = 0usize;
                let mut c = ctx.num_chunks;

                for seg in ctx.segs.iter().rev() {
                    let slice: &[[u16; LANES]] = match *seg {
                        AlignedSegIdx::Strip {
                            strip_idx,
                            elem_offset,
                            chunk_count,
                        } => {
                            ctx.strips[strip_idx][elem_offset..elem_offset + chunk_count * LANES]
                                .as_chunks::<LANES>()
                                .0
                        }
                        AlignedSegIdx::Boundary(bi) => std::slice::from_ref(&ctx.boundaries[bi]),
                    };
                    for chunk in slice.iter().rev() {
                        c -= 1;
                        let s3 = active[(chunk[l3] as usize) & 511];
                        let s2 = active[(chunk[l2] as usize) & 511];
                        let s1 = active[(chunk[l1] as usize) & 511];
                        let s0 = active[(chunk[l0] as usize) & 511];
                        let n3 = (x3 >> 16) >= s3.x_max_hi;
                        let n2 = (x2 >> 16) >= s2.x_max_hi;
                        let n1 = (x1 >> 16) >= s1.x_max_hi;
                        let n0 = (x0 >> 16) >= s0.x_max_hi;
                        unsafe {
                            *w_ptr.add(wpos) = x3 as u16;
                            wpos += usize::from(n3);
                            *w_ptr.add(wpos) = x2 as u16;
                            wpos += usize::from(n2);
                            *w_ptr.add(wpos) = x1 as u16;
                            wpos += usize::from(n1);
                            *w_ptr.add(wpos) = x0 as u16;
                            wpos += usize::from(n0);
                            *c_ptr.add(c) =
                                u8::from(n0) + u8::from(n1) + u8::from(n2) + u8::from(n3);
                        }
                        let y3 = if n3 { x3 >> 16 } else { x3 };
                        let y2 = if n2 { x2 >> 16 } else { x2 };
                        let y1 = if n1 { x1 >> 16 } else { x1 };
                        let y0 = if n0 { x0 >> 16 } else { x0 };
                        let q3 = ((((y3 as u64) << 1) as u128 * s3.rcp as u128) >> 64) as u32;
                        let q2 = ((((y2 as u64) << 1) as u128 * s2.rcp as u128) >> 64) as u32;
                        let q1 = ((((y1 as u64) << 1) as u128 * s1.rcp as u128) >> 64) as u32;
                        let q0 = ((((y0 as u64) << 1) as u128 * s0.rcp as u128) >> 64) as u32;
                        x3 = (q3 << PROB_BITS) + (y3 - q3 * s3.freq as u32) + s3.cum as u32;
                        x2 = (q2 << PROB_BITS) + (y2 - q2 * s2.freq as u32) + s2.cum as u32;
                        x1 = (q1 << PROB_BITS) + (y1 - q1 * s1.freq as u32) + s1.cum as u32;
                        x0 = (q0 << PROB_BITS) + (y0 - q0 * s0.freq as u32) + s0.cum as u32;
                    }
                }
                debug_assert_eq!(c, 0);
                unsafe {
                    local_words.set_len(wpos);
                }
                for (blk, slot) in local_blks.iter_mut().enumerate() {
                    let cs = blk * PAR_RANS_BLK_CHUNKS;
                    let ce = (cs + PAR_RANS_BLK_CHUNKS).min(ctx.num_chunks);
                    *slot = local_cnts[cs..ce].iter().map(|&v| v as u32).sum();
                }

                *words_slot = local_words;
                *cnts_slot = local_cnts;
                *blk_slot = local_blks;
                unsafe {
                    *ctx.final_states_ptr.add(g) = [x0, x1, x2, x3];
                }
            }

            let enc_ctx = LaneEncodeCtx {
                num_chunks,
                num_blocks,
                init_states: &states,
                active_512,
                strips,
                segs: &self.segs_scratch,
                boundaries: &self.boundary_chunks,
                words_ptr: self.par_words.as_mut_ptr(),
                cnts_ptr: self.par_chunk_cnts.as_mut_ptr(),
                blk_cnts_ptr: self.par_blk_cnts.as_mut_ptr(),
                final_states_ptr: final_states.as_mut_ptr(),
            };
            dispatch(
                PAR_RANS_GROUPS,
                (&enc_ctx as *const LaneEncodeCtx<'_>).cast(),
                run_lane_group,
            );
        }

        for (g, fg) in final_states.iter().enumerate() {
            states[g * 4..g * 4 + 4].copy_from_slice(fg);
        }
        let aligned_words: usize = self.par_words.iter().map(Vec::len).sum();
        let total_words = aligned_words + tail_word_cnt;

        if total_words == 0 && states.iter().all(|&s| s == RANS_L) {
            out.push(0);
            return;
        }
        if total_words < 64 {
            let mut st = RANS_L;
            self.words.clear();
            for &strip in strips.iter().rev() {
                for &sym_id in strip.iter().rev() {
                    let s = active_512[(sym_id as usize) & 511];
                    st = rans_step_fast(st, s, &mut self.words);
                }
            }
            out.push(1);
            out.extend_from_slice(&st.to_le_bytes());
            let word_count = self.words.len() as u32;
            out.extend_from_slice(&word_count.to_le_bytes());
            append_words_rev_le(&self.words, out);
            return;
        }

        out.push(LANES as u8);
        for &st in &states {
            out.extend_from_slice(&st.to_le_bytes());
        }
        out.extend_from_slice(&(total_words as u32).to_le_bytes());
        let out_words_base = out.len();
        out.resize(out_words_base + total_words * 2, 0);

        // 4. Pass 2: Parallel block-segmented forward-order scatter into `out`!
        self.par_blk_out_off.clear();
        self.par_blk_out_off.resize(num_blocks, 0);
        let mut running_off = 0usize;
        for blk in 0..num_blocks {
            self.par_blk_out_off[blk] = running_off;
            for blk_g in &self.par_blk_cnts {
                running_off += blk_g[blk] as usize;
            }
        }
        debug_assert_eq!(running_off, aligned_words);

        let n_scatter = num_blocks.clamp(1, PAR_RANS_GROUPS);
        let blks_per_worker = num_blocks.div_ceil(n_scatter);
        {
            struct ScatterCtx<'a> {
                num_chunks: usize,
                num_blocks: usize,
                blks_per_worker: usize,
                par_words: &'a [Vec<u16>; PAR_RANS_GROUPS],
                par_cnts: &'a [Vec<u8>; PAR_RANS_GROUPS],
                par_blks: &'a [Vec<u32>; PAR_RANS_GROUPS],
                blk_out_off: &'a [usize],
                dst_base: *mut u8,
            }

            fn run_scatter(raw: *const (), t: usize) {
                let ctx = unsafe { &*(raw as *const ScatterCtx<'_>) };
                let b_start = (t * ctx.blks_per_worker).min(ctx.num_blocks);
                let b_end = ((t + 1) * ctx.blks_per_worker).min(ctx.num_blocks);
                if b_start >= b_end {
                    return;
                }
                let mut r_cur = [0usize; PAR_RANS_GROUPS];
                for (g, slot) in r_cur.iter_mut().enumerate() {
                    let prior: usize = ctx.par_blks[g][..b_start].iter().map(|&v| v as usize).sum();
                    *slot = ctx.par_words[g].len() - prior;
                }
                let mut dst_ptr = unsafe { ctx.dst_base.add(ctx.blk_out_off[b_start] * 2) };
                let c_start = b_start * PAR_RANS_BLK_CHUNKS;
                let c_end = (b_end * PAR_RANS_BLK_CHUNKS).min(ctx.num_chunks);
                for c in c_start..c_end {
                    for g in 0..PAR_RANS_GROUPS {
                        let cnt = unsafe { *ctx.par_cnts[g].get_unchecked(c) } as usize;
                        if cnt != 0 {
                            let mut cur = r_cur[g];
                            let w_slice = ctx.par_words[g].as_ptr();
                            for _ in 0..cnt {
                                cur -= 1;
                                let b = unsafe { (*w_slice.add(cur)).to_le_bytes() };
                                unsafe {
                                    *dst_ptr = b[0];
                                    *dst_ptr.add(1) = b[1];
                                    dst_ptr = dst_ptr.add(2);
                                }
                            }
                            r_cur[g] = cur;
                        }
                    }
                }
            }

            let sc_ctx = ScatterCtx {
                num_chunks,
                num_blocks,
                blks_per_worker,
                par_words: &self.par_words,
                par_cnts: &self.par_chunk_cnts,
                par_blks: &self.par_blk_cnts,
                blk_out_off: &self.par_blk_out_off,
                dst_base: unsafe { out.as_mut_ptr().add(out_words_base) },
            };
            if n_scatter == 1 {
                run_scatter((&sc_ctx as *const ScatterCtx<'_>).cast(), 0);
            } else {
                dispatch(
                    n_scatter,
                    (&sc_ctx as *const ScatterCtx<'_>).cast(),
                    run_scatter,
                );
            }
        }

        // Write reversed tail renorm words at the very end (`aligned_words..total_words`).
        if tail_word_cnt > 0 {
            let tail_dst = &mut out[out_words_base + aligned_words * 2..];
            for (i, &w) in tail_words[..tail_word_cnt].iter().rev().enumerate() {
                let b = w.to_le_bytes();
                tail_dst[i * 2] = b[0];
                tail_dst[i * 2 + 1] = b[1];
            }
        }
    }
}

/// Zero-alloc, flat L1-hot, branchless reciprocal-multiply 32-lane interleaved static-table rANS encoder.
///
/// Produces output **100% byte-identical** to `encode_tokens`, while avoiding per-frame
/// `SymbolTable` / 8 KiB decode-LUT allocations and packing all per-symbol encode tables
/// into a single contiguous L1-resident array.
pub struct FastRansEncoder {
    alphabet_sizes: Vec<usize>,
    ctx_offsets: Vec<usize>,
    priors_f: Vec<u16>,
    default_f: Vec<u16>,
    counts: Vec<u64>,
    active_syms: Vec<ActiveSym>,
    sym_mask: usize,
    scratch: RansPayloadScratch,
    rd_lut_dirty: bool,
}

impl FastRansEncoder {
    pub fn new(alphabet_sizes: &[usize], default_model: &RansModel) -> Self {
        assert_eq!(alphabet_sizes.len(), default_model.tables.len());
        let mut ctx_offsets = Vec::with_capacity(alphabet_sizes.len());
        let mut total_syms = 0usize;
        for &n in alphabet_sizes {
            ctx_offsets.push(total_syms);
            total_syms += n;
        }
        let mut default_f = Vec::with_capacity(total_syms);
        for (c, &n) in alphabet_sizes.iter().enumerate() {
            assert_eq!(default_model.tables[c].freqs.len(), n);
            default_f.extend_from_slice(&default_model.tables[c].freqs);
        }
        let padded_syms = total_syms.max(512).next_power_of_two();
        Self {
            alphabet_sizes: alphabet_sizes.to_vec(),
            ctx_offsets,
            priors_f: default_f.clone(),
            default_f,
            counts: vec![0u64; total_syms],
            active_syms: vec![ActiveSym::default(); padded_syms],
            sym_mask: padded_syms - 1,
            scratch: RansPayloadScratch::new(),
            rd_lut_dirty: true,
        }
    }

    pub fn reset(&mut self) {
        self.priors_f.copy_from_slice(&self.default_f);
        self.rd_lut_dirty = true;
    }

    /// Compute the Laplace-smoothed R-D model for the upcoming frame and write
    /// `(ctx_offsets, sym_bits)` directly into caller-provided persistent buffers
    /// (zero heap alloc, skipped when priors did not change). Returns `true` when updated.
    pub fn fill_rd_cost_lut(&mut self, ctx_offsets: &mut [u16], sym_bits: &mut [f32]) -> bool {
        if !self.rd_lut_dirty {
            return false;
        }
        let bits_lut = &math_luts().bits_f32;
        let mut counts = [0u64; 64];
        let mut freqs = [0u16; 64];
        for (c, &n) in self.alphabet_sizes.iter().enumerate() {
            let off = self.ctx_offsets[c];
            ctx_offsets[c] = off as u16;
            debug_assert!(n <= 64);
            let cur_f = &self.priors_f[off..off + n];
            let fb_f = &self.default_f[off..off + n];
            let cur_singleton = freqs_is_singleton(cur_f);
            for i in 0..n {
                let cf = cur_f[i] as u64;
                let ff = fb_f[i] as u64;
                let blended = if cur_singleton {
                    (cf + ff * 3) / 4
                } else {
                    (cf * 4 + ff) / 5
                };
                counts[i] = blended.max(8);
            }
            normalize_counts_to_freqs(&counts[..n], &mut freqs[..n]);
            for i in 0..n {
                let f = freqs[i] as usize;
                sym_bits[off + i] = bits_lut[f];
            }
        }
        self.rd_lut_dirty = false;
        true
    }

    fn build_active_tables_and_header(&mut self, out: &mut Vec<u8>) -> bool {
        let num_ctx = self.alphabet_sizes.len();
        let mask_bytes = num_ctx.div_ceil(8);
        let mask_start = out.len();
        out.resize(mask_start + mask_bytes, 0u8);

        let mut any_singleton = false;
        let mut custom_f = [0u16; 256];
        for c in 0..num_ctx {
            let off = self.ctx_offsets[c];
            let n = self.alphabet_sizes[c];
            let hist = &self.counts[off..off + n];
            let total: u64 = hist.iter().sum();
            if total == 0 {
                continue;
            }
            normalize_counts_to_freqs(hist, &mut custom_f[..n]);
            let cf = &custom_f[..n];
            let custom_bits = freqs_payload_bits(cf, hist) + (freqs_serialized_len(cf) * 8) as f64;
            let pf = &self.priors_f[off..off + n];
            let prior_bits = if freqs_covers(pf, hist) {
                freqs_payload_bits(pf, hist)
            } else {
                f64::INFINITY
            };
            let use_custom = custom_bits + 0.5 < prior_bits;
            if use_custom {
                out[mask_start + (c >> 3)] |= 1 << (c & 7);
                serialize_freqs(cf, out);
                if !freqs_is_singleton(cf) {
                    self.priors_f[off..off + n].copy_from_slice(cf);
                    self.rd_lut_dirty = true;
                }
            }
            let active_f: &[u16] = if use_custom {
                cf
            } else {
                &self.priors_f[off..off + n]
            };
            let mut acc = 0u32;
            for i in 0..n {
                let f = active_f[i];
                let f32 = f as u32;
                if hist[i] > 0 && f32 == PROB_SCALE {
                    any_singleton = true;
                }
                let rcp = if hist[i] > 0 && f32 > 0 {
                    RCP_LUT[f32 as usize]
                } else {
                    0
                };
                self.active_syms[off + i] = ActiveSym {
                    rcp,
                    x_max_hi: f32 << 4,
                    freq: f,
                    cum: acc as u16,
                };
                acc += f32;
            }
        }
        any_singleton
    }

    /// Prepares and writes the per-frame custom probability-table header into `out`, updates
    /// `self.priors_f` / `self.rd_lut_dirty` for Frame `N + 1`, and snapshots the 512-entry
    /// `ActiveSym` table so `RansPayloadScratch` can finish the 32-lane rANS payload asynchronously.
    #[cfg(target_os = "macos")]
    pub(crate) fn prepare_tables_and_header(
        &mut self,
        counts: &[u64],
        out: &mut Vec<u8>,
        out_active_512: &mut [ActiveSym; 512],
    ) -> usize {
        debug_assert_eq!(counts.len(), self.counts.len());
        debug_assert_eq!(self.sym_mask, 511);
        self.counts.copy_from_slice(counts);
        let _any_singleton = self.build_active_tables_and_header(out);
        out_active_512.copy_from_slice(&self.active_syms[..512]);
        self.sym_mask
    }

    /// Encode pre-flattened symbol indices (`ctx_offsets[ctx] + sym`) with a caller-supplied
    /// histogram (avoiding a separate histogram pass and halving token bandwidth).
    pub fn encode_flat_into(&mut self, flat_syms: &[u16], counts: &[u64], out: &mut Vec<u8>) {
        self.encode_flat_strips_into(&[flat_syms], counts, out);
    }

    /// Zero-copy encode over logically concatenated pre-flattened symbol strips (`strips[0] || strips[1] || ...`),
    /// producing output **100% byte-identical** to concatenating all strips and calling `encode_flat_into`.
    pub fn encode_flat_strips_into(
        &mut self,
        strips: &[&[u16]],
        counts: &[u64],
        out: &mut Vec<u8>,
    ) {
        debug_assert_eq!(counts.len(), self.counts.len());
        self.counts.copy_from_slice(counts);
        let _any_singleton = self.build_active_tables_and_header(out);
        self.scratch
            .encode_strips_with_active(&self.active_syms, self.sym_mask, strips, out);
    }

    /// Parallel 8-worker × 4-lane zero-copy rANS encoder over logically concatenated strips,
    /// producing output **100% byte-identical** to `encode_flat_strips_into`.
    pub fn encode_flat_strips_parallel_into(
        &mut self,
        strips: &[&[u16]],
        counts: &[u64],
        out: &mut Vec<u8>,
        dispatch: impl FnMut(usize, *const (), fn(*const (), usize)),
    ) {
        let total_len: usize = strips.iter().map(|s| s.len()).sum();
        if total_len < 65_536 || self.sym_mask != 511 {
            self.encode_flat_strips_into(strips, counts, out);
            return;
        }

        debug_assert_eq!(counts.len(), self.counts.len());
        self.counts.copy_from_slice(counts);
        let _any_singleton = self.build_active_tables_and_header(out);
        let active_512: &[ActiveSym; 512] = self.active_syms[..512].try_into().unwrap();
        self.scratch.encode_strips_parallel_with_active(
            active_512,
            self.sym_mask,
            strips,
            out,
            dispatch,
        );
    }

    /// Encode `tokens` into `out` (appending to `out`, leaving prefix intact) and update
    /// internal `priors` identically to `encode_tokens`.
    pub fn encode_into(&mut self, tokens: &[Token], out: &mut Vec<u8>) {
        self.counts.fill(0);
        {
            let ctx_off = &self.ctx_offsets;
            let counts = &mut self.counts;
            for &t in tokens {
                let idx = ctx_off[t.ctx as usize] + t.sym as usize;
                counts[idx] += 1;
            }
        }

        let any_singleton = self.build_active_tables_and_header(out);

        if tokens.is_empty() {
            out.push(0);
            return;
        }

        let active_lanes = if tokens.len() < LANES * 8 { 1 } else { LANES };
        let mut states = [RANS_L; LANES];
        self.scratch.words.clear();
        if self.scratch.words.capacity() < tokens.len() / 2 + 64 {
            self.scratch.words.reserve(tokens.len() / 2 + 64);
        }

        let ctx_off = &self.ctx_offsets;
        let active_syms = &self.active_syms;
        let sym_mask = self.sym_mask;
        let words = &mut self.scratch.words;
        let mut wbuf = [0u16; 1024];

        if active_lanes == 1 {
            let mut st = RANS_L;
            for tok in tokens.iter().rev() {
                let s = active_syms[(ctx_off[tok.ctx as usize] + tok.sym as usize) & sym_mask];
                if s.freq == PROB_SCALE as u16 {
                    continue;
                }
                st = rans_step_fast(st, s, words);
            }
            states[0] = st;
        } else {
            let full_len = tokens.len() & !(LANES - 1);
            for idx in (full_len..tokens.len()).rev() {
                let lane = idx & (LANES - 1);
                let tok = tokens[idx];
                let s = active_syms[(ctx_off[tok.ctx as usize] + tok.sym as usize) & sym_mask];
                if s.freq == PROB_SCALE as u16 {
                    continue;
                }
                states[lane] = rans_step_fast(states[lane], s, words);
            }
            let mut rem = &tokens[..full_len];
            while !rem.is_empty() {
                let take = rem.len().min(1024);
                let split = rem.len() - take;
                let block = &rem[split..];
                rem = &rem[..split];
                let mut wpos = 0usize;
                for chunk in block.as_chunks::<LANES>().0.iter().rev() {
                    for lane in (0..LANES).rev() {
                        let tok = chunk[lane];
                        let s =
                            active_syms[(ctx_off[tok.ctx as usize] + tok.sym as usize) & sym_mask];
                        if any_singleton && s.freq == PROB_SCALE as u16 {
                            continue;
                        }
                        let x = states[lane];
                        let need = (x >> 16) >= s.x_max_hi;
                        wbuf[wpos & 1023] = x as u16;
                        wpos += usize::from(need);
                        let x = if need { x >> 16 } else { x };
                        let q = ((((x as u64) << 1) as u128 * s.rcp as u128) >> 64) as u32;
                        let r = x - q * s.freq as u32;
                        states[lane] = (q << PROB_BITS) + r + s.cum as u32;
                    }
                }
                words.extend_from_slice(&wbuf[..wpos]);
            }
        }

        if words.is_empty() && states[..active_lanes].iter().all(|&s| s == RANS_L) {
            out.push(0);
            return;
        }

        if active_lanes == LANES && words.len() < 64 {
            let mut st = RANS_L;
            words.clear();
            for tok in tokens.iter().rev() {
                let s = active_syms[(ctx_off[tok.ctx as usize] + tok.sym as usize) & sym_mask];
                if s.freq == PROB_SCALE as u16 {
                    continue;
                }
                st = rans_step_fast(st, s, words);
            }
            out.push(1);
            out.extend_from_slice(&st.to_le_bytes());
            let word_count = words.len() as u32;
            out.extend_from_slice(&word_count.to_le_bytes());
            append_words_rev_le(words, out);
            return;
        }

        out.push(active_lanes as u8);
        for &st in &states[..active_lanes] {
            out.extend_from_slice(&st.to_le_bytes());
        }
        let word_count = words.len() as u32;
        out.extend_from_slice(&word_count.to_le_bytes());
        append_words_rev_le(words, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_rans_reciprocal_exact_for_all_freqs() {
        for f in 1u32..=PROB_SCALE {
            let rcp = (1u128 << 63).div_ceil(f as u128) as u64;
            let x_max_hi = f << 4;
            let x_max_u64 = (f as u64) << 20;
            let samples: [u32; 11] = [
                0u32,
                1,
                f.saturating_sub(1),
                f,
                f + 1,
                RANS_L,
                (x_max_u64 / 2).min(u32::MAX as u64) as u32,
                x_max_u64.saturating_sub(f as u64).min(u32::MAX as u64) as u32,
                x_max_u64.saturating_sub(2).min(u32::MAX as u64) as u32,
                x_max_u64.saturating_sub(1).min(u32::MAX as u64) as u32,
                u32::MAX,
            ];
            for &x in &samples {
                let need = (x >> 16) >= x_max_hi;
                assert_eq!(need, (x as u64) >= x_max_u64, "need mismatch f={f} x={x}");
                if need {
                    continue;
                }
                let q = ((((x as u64) << 1) as u128 * rcp as u128) >> 64) as u32;
                assert_eq!(q, x / f, "mismatch for f={f}, x={x}");
                if f == PROB_SCALE {
                    let r = x - q * f;
                    assert_eq!((q << PROB_BITS) + r, x);
                }
            }
        }
    }

    #[test]
    fn fast_rans_encoder_matches_reference_byte_exact() {
        let sizes = [2, 8, 16, 33, 64];
        let mut ctx_off = [0usize; 5];
        let mut total_syms = 0usize;
        for (c, &n) in sizes.iter().enumerate() {
            ctx_off[c] = total_syms;
            total_syms += n;
        }
        let priors = RansModel::uniform(&sizes);
        let mut fast = FastRansEncoder::new(&sizes, &priors);
        let mut fast_flat = FastRansEncoder::new(&sizes, &priors);
        let mut fast_strips = FastRansEncoder::new(&sizes, &priors);
        let mut fast_par = FastRansEncoder::new(&sizes, &priors);
        let mut ref_priors = priors.clone();
        let mut rng = 0xCAFE_BABE_1234_5678u64;

        for frame in 0..9 {
            let ntok = match frame {
                0 => 25_000,
                1 => 40,
                2 => 0,
                3 => 300,     // singleton
                4 => 400,     // 32-lane -> <64 words fallback to 1-lane
                5 => 2048,    // exact multiple of 1024
                6 => 1025,    // 1024 + 1 tail
                7 => 100_013, // >= 65_536 parallel 8x4-lane + unaligned tail + multi-block scatter!
                _ => 4_000,
            };
            let mut tokens = Vec::with_capacity(ntok);
            let mut flat = Vec::with_capacity(ntok);
            let mut counts = vec![0u64; total_syms];
            for i in 0..ntok {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let (ctx, sym) = if frame == 3 {
                    (0u16, 1u8)
                } else if frame == 4 {
                    // Skewed heavily so <64 renorm words are produced.
                    (0u16, u8::from(i % 100 == 0))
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
                let fid = ctx_off[ctx as usize] + sym as usize;
                flat.push(fid as u16);
                counts[fid] += 1;
            }
            let (expected, _, next_p) = encode_tokens(&tokens, &sizes, &ref_priors);
            let mut got = Vec::new();
            fast.encode_into(&tokens, &mut got);
            assert_eq!(got, expected, "encode_into frame {frame} mismatch");
            let mut got_flat = Vec::new();
            fast_flat.encode_flat_into(&flat, &counts, &mut got_flat);
            assert_eq!(
                got_flat, expected,
                "encode_flat_into frame {frame} mismatch"
            );
            // Exercise unaligned multi-strip cuts + empty strips in `encode_flat_strips_into`.
            let c1 = (flat.len() / 7).min(flat.len());
            let c2 = (c1 + 13).min(flat.len());
            let c3 = (flat.len() * 3 / 5).max(c2).min(flat.len());
            let strips: [&[u16]; 5] = [&flat[..c1], &[], &flat[c1..c2], &flat[c2..c3], &flat[c3..]];
            let mut got_strips = Vec::new();
            fast_strips.encode_flat_strips_into(&strips, &counts, &mut got_strips);
            assert_eq!(
                got_strips, expected,
                "encode_flat_strips_into frame {frame} mismatch"
            );
            let mut got_par = Vec::new();
            fast_par.encode_flat_strips_parallel_into(
                &strips,
                &counts,
                &mut got_par,
                |n, ctx, f| {
                    for t in 0..n {
                        f(ctx, t);
                    }
                },
            );
            assert_eq!(
                got_par, expected,
                "encode_flat_strips_parallel_into frame {frame} mismatch"
            );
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
