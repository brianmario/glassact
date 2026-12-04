//! Canonical prefix-code (Huffman) tables for VP8L (RFC 9649 §3.5.2.3).
//!
//! Uses a fixed 256-entry inline root table (provably bounds-check-free via `u8`
//! masking) plus dynamically sized 2nd-level subtables with exact single-pass
//! Kraft-sum validation (immune to CVE-2023-4863 table overflows).

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::{Error, Result};

pub const MAX_ALLOWED_CODE_LENGTH: usize = 15;
pub const NUM_CODE_LENGTH_CODES: usize = 19;
pub const ROOT_BITS: u32 = 8;
pub const LENGTHS_TABLE_BITS: u32 = 7;
pub const PACKED_BITS: u32 = 6;
pub const PACKED_SIZE: usize = 1 << PACKED_BITS;

const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] =
    [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Entry in a 2-level canonical Huffman lookup table.
///
/// - If `bits <= root_bits`: direct hit — `value` is the decoded symbol, consume `bits`.
/// - If `bits > root_bits`: pointer to a 2nd-level subtable starting at `subtables[value]`,
///   indexed by the next `bits - root_bits` bits after skipping `root_bits`.
#[derive(Clone, Copy, Default)]
pub struct HuffEntry {
    pub bits: u8,
    pub value: u16,
}

#[derive(Clone, Copy, Default)]
enum FastHuff {
    #[default]
    Table,
    Single(u16),
    Two(u16, u16),
}

#[derive(Default)]
pub struct HuffTable {
    root_bits: u32,
    root_mask: u8,
    min_bits: u32,
    max_bits: u32,
    entries: Vec<HuffEntry>,
    fast: FastHuff,
}

impl HuffTable {
    #[inline(always)]
    pub fn single_symbol(&self) -> Option<u16> {
        match self.fast {
            FastHuff::Single(s) => Some(s),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn min_bits(&self) -> u32 {
        self.min_bits
    }

    #[inline(always)]
    pub fn max_bits(&self) -> u32 {
        self.max_bits
    }

    #[inline]
    pub fn set_single(&mut self, sym: u16) {
        self.root_bits = 0;
        self.root_mask = 0;
        self.min_bits = 0;
        self.max_bits = 0;
        self.fast = FastHuff::Single(sym);
    }

    #[inline]
    pub fn set_two(&mut self, sym0: u16, sym1: u16) {
        self.root_bits = 1;
        self.root_mask = 1;
        self.min_bits = 1;
        self.max_bits = 1;
        self.fast = FastHuff::Two(sym0, sym1);
    }

    /// Convenience wrapper for tests; hot paths use `build_with_scratch`.
    pub fn build(&mut self, root_bits: u32, code_lengths: &[u8]) -> Result<()> {
        let mut sorted = Vec::new();
        self.build_with_scratch(root_bits, code_lengths, &mut sorted)
    }

    /// Builds a 2-level canonical prefix-code table from `code_lengths`, reusing
    /// `sorted_scratch` to avoid per-build stack zeroing.
    pub fn build_with_scratch(
        &mut self,
        root_bits: u32,
        code_lengths: &[u8],
        sorted_scratch: &mut Vec<u16>,
    ) -> Result<()> {
        debug_assert!((1..=ROOT_BITS).contains(&root_bits));
        let alphabet_size = code_lengths.len();
        if alphabet_size == 0 || alphabet_size > 4096 {
            return Err(Error::InvalidBitstream);
        }

        let mut count = [0usize; MAX_ALLOWED_CODE_LENGTH + 1];
        for &len in code_lengths {
            let l = len as usize;
            if l > MAX_ALLOWED_CODE_LENGTH {
                return Err(Error::InvalidBitstream);
            }
            count[l] += 1;
        }
        if count[0] == alphabet_size {
            return Err(Error::InvalidBitstream);
        }

        let mut offset = [0usize; MAX_ALLOWED_CODE_LENGTH + 1];
        let mut min_len = 0usize;
        let mut max_len = 0usize;
        let mut kraft: u32 = 0;
        for len in 1..=MAX_ALLOWED_CODE_LENGTH {
            let c = count[len];
            if c > 0 {
                if min_len == 0 {
                    min_len = len;
                }
                max_len = len;
                kraft += (c as u32) << (MAX_ALLOWED_CODE_LENGTH - len);
            }
            if len < MAX_ALLOWED_CODE_LENGTH {
                offset[len + 1] = offset[len] + c;
            }
        }
        let total_symbols = offset[MAX_ALLOWED_CODE_LENGTH] + count[MAX_ALLOWED_CODE_LENGTH];
        if total_symbols == 0 || total_symbols > 2560 {
            return Err(Error::InvalidBitstream);
        }

        // Fast-path degenerate 1-symbol tree (consumes 0 bits; Kraft sum may be < 1).
        if total_symbols == 1 {
            let sym = code_lengths
                .iter()
                .position(|&l| l > 0)
                .ok_or(Error::InvalidBitstream)?;
            self.set_single(sym as u16);
            return Ok(());
        }

        // Strict canonical completeness: exact Kraft sum == 1 guarantees neither
        // over-subscription at any prefix level nor under-subscription at the end.
        if kraft != (1u32 << MAX_ALLOWED_CODE_LENGTH) {
            return Err(Error::InvalidBitstream);
        }

        // Fast-path 2-symbol canonical tree (always lengths [1, 1], sorted ascending).
        if total_symbols == 2 {
            let mut it = code_lengths.iter().enumerate().filter(|&(_, &l)| l > 0);
            let s0 = it.next().ok_or(Error::InvalidBitstream)?.0 as u16;
            let s1 = it.next().ok_or(Error::InvalidBitstream)?.0 as u16;
            self.set_two(s0, s1);
            return Ok(());
        }

        // Grow scratch lazily without zero-filling previously initialized slots.
        if sorted_scratch.len() < total_symbols {
            sorted_scratch.resize(total_symbols, 0);
        }
        let sorted = &mut sorted_scratch[..total_symbols];
        let mut next_off = offset;
        for (sym, &len) in code_lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                let idx = next_off[l];
                sorted[idx] = sym as u16;
                next_off[l] = idx + 1;
            }
        }

        // Shrink root table to `2^max_len` for short codes so small tables touch
        // only 4..128 entries instead of all 256.
        let eff_root_bits = root_bits.min(max_len as u32);
        let root_size = 1usize << eff_root_bits;
        self.root_bits = eff_root_bits;
        self.root_mask = (root_size - 1) as u8;
        self.min_bits = min_len as u32;
        self.max_bits = max_len as u32;
        self.fast = FastHuff::Table;

        self.entries.clear();
        self.entries.resize(root_size, HuffEntry::default());

        let mut sym_idx = 0usize;
        let mut key: u32 = 0;
        let mut step = 2usize;
        for (len, cnt) in count.iter_mut().enumerate().take(eff_root_bits as usize + 1).skip(1) {
            while *cnt > 0 {
                *cnt -= 1;
                let entry = HuffEntry {
                    bits: len as u8,
                    value: sorted[sym_idx],
                };
                sym_idx += 1;
                replicate(&mut self.entries[..root_size], key as usize, step, entry);
                key = next_key(key, len as u32);
            }
            step <<= 1;
        }

        // Populate 2nd-level subtables only when codes exceed `eff_root_bits`.
        if max_len > eff_root_bits as usize {
            let mask = (root_size - 1) as u32;
            let mut low: u32 = u32::MAX;
            let mut table_base = 0usize;
            let mut table_size = 0usize;
            step = 2;
            for len in (eff_root_bits as usize + 1)..=max_len {
                while count[len] > 0 {
                    if (key & mask) != low {
                        table_base = self.entries.len();
                        if table_base > u16::MAX as usize {
                            return Err(Error::InvalidBitstream);
                        }
                        let sub_bits = next_table_bit_size(&count, len, eff_root_bits as usize);
                        table_size = 1usize << sub_bits;
                        self.entries.resize(table_base + table_size, HuffEntry::default());
                        low = key & mask;
                        self.entries[low as usize] = HuffEntry {
                            bits: (sub_bits + eff_root_bits as usize) as u8,
                            value: table_base as u16,
                        };
                    }
                    count[len] -= 1;
                    let entry = HuffEntry {
                        bits: (len - eff_root_bits as usize) as u8,
                        value: sorted[sym_idx],
                    };
                    sym_idx += 1;
                    replicate(
                        &mut self.entries[table_base..table_base + table_size],
                        (key >> eff_root_bits) as usize,
                        step,
                        entry,
                    );
                    key = next_key(key, len as u32);
                }
                step <<= 1;
            }
        }

        Ok(())
    }

    /// Peeks a short symbol (`<= PACKED_BITS` bits) from `bits` without touching a `BitReader`.
    #[inline]
    fn peek_short(&self, bits: u32) -> Option<(u16, u32)> {
        match self.fast {
            FastHuff::Single(s) => Some((s, 0)),
            FastHuff::Two(s0, s1) => Some((if (bits & 1) == 0 { s0 } else { s1 }, 1)),
            FastHuff::Table => {
                let entry = self.entries[(bits as u8 & self.root_mask) as usize];
                let eb = entry.bits as u32;
                if eb <= self.root_bits && eb <= PACKED_BITS {
                    Some((entry.value, eb))
                } else {
                    None
                }
            }
        }
    }

    /// Decodes one symbol from `br`, refilling first if needed.
    #[inline(always)]
    pub fn read_symbol(&self, br: &mut BitReader<'_>) -> u16 {
        match self.fast {
            FastHuff::Single(sym) => sym,
            FastHuff::Two(s0, s1) => {
                if br.read_bit() == 0 {
                    s0
                } else {
                    s1
                }
            }
            FastHuff::Table => {
                br.fill();
                let idx = (br.peek_byte_prefilled() & self.root_mask) as usize;
                let entry = self.entries[idx];
                let eb = entry.bits as u32;
                if eb <= self.root_bits {
                    br.consume_prefilled(eb);
                    entry.value
                } else {
                    let bits = br.peek_15_prefilled();
                    self.read_symbol_slow(br, bits, entry)
                }
            }
        }
    }

    /// Decodes one symbol assuming caller has already ensured at least `self.max_bits`
    /// (up to 15) are available in `br` via `fill()`.
    #[inline(always)]
    pub fn read_symbol_prefilled(&self, br: &mut BitReader<'_>) -> u16 {
        match self.fast {
            FastHuff::Single(sym) => sym,
            FastHuff::Two(s0, s1) => {
                if br.read_bit_prefilled() == 0 {
                    s0
                } else {
                    s1
                }
            }
            FastHuff::Table => {
                let idx = (br.peek_byte_prefilled() & self.root_mask) as usize;
                let entry = self.entries[idx];
                let eb = entry.bits as u32;
                if eb <= self.root_bits {
                    br.consume_prefilled(eb);
                    entry.value
                } else {
                    let bits = br.peek_15_prefilled();
                    self.read_symbol_slow(br, bits, entry)
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn read_symbol_slow(&self, br: &mut BitReader<'_>, bits: u32, entry: HuffEntry) -> u16 {
        let sub_bits = (entry.bits as u32) - self.root_bits;
        let sub_base = entry.value as usize;
        let sub_idx = ((bits >> self.root_bits) & ((1u32 << sub_bits) - 1)) as usize;
        let sub_entry = self.entries[sub_base + sub_idx];
        br.consume_prefilled(self.root_bits + sub_entry.bits as u32);
        sub_entry.value
    }
}

#[inline]
fn next_key(key: u32, len: u32) -> u32 {
    let mut step = 1u32 << (len - 1);
    while (key & step) != 0 {
        step >>= 1;
    }
    if step != 0 { (key & (step - 1)) + step } else { 0 }
}

#[inline]
fn replicate(table: &mut [HuffEntry], start: usize, step: usize, entry: HuffEntry) {
    let mut idx = start;
    while idx < table.len() {
        table[idx] = entry;
        idx += step;
    }
}

fn next_table_bit_size(count: &[usize; MAX_ALLOWED_CODE_LENGTH + 1], mut len: usize, root_bits: usize) -> usize {
    let mut left: isize = 1 << (len - root_bits);
    while len < MAX_ALLOWED_CODE_LENGTH {
        left -= count[len] as isize;
        if left <= 0 {
            break;
        }
        len += 1;
        left <<= 1;
    }
    len - root_bits
}

/// Reads one VP8L canonical prefix code (simple or normal) for `alphabet_size` symbols.
pub fn read_huffman_code(
    br: &mut BitReader<'_>,
    alphabet_size: usize,
    code_lengths_scratch: &mut Vec<u8>,
    sorted_scratch: &mut Vec<u16>,
    level1_scratch: &mut HuffTable,
    out: &mut HuffTable,
) -> Result<()> {
    let simple_code = br.read_bit();
    if simple_code != 0 {
        let num_symbols = br.read_bit() + 1;
        let first_is_8bit = br.read_bit();
        let sym0 = br.read_bits(if first_is_8bit == 0 { 1 } else { 8 }) as usize;
        if sym0 >= alphabet_size {
            return Err(Error::InvalidBitstream);
        }
        if num_symbols == 1 {
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            out.set_single(sym0 as u16);
            return Ok(());
        }
        let sym1 = br.read_bits(8) as usize;
        if sym1 >= alphabet_size {
            return Err(Error::InvalidBitstream);
        }
        if br.is_eos() {
            return Err(Error::Truncated);
        }
        // Canonical prefix code matching libwebp (`ReadHuffmanCode` sets
        // `code_lengths[sym0] = 1; code_lengths[sym1] = 1`): identical symbols
        // collapse to a 0-bit singleton, distinct symbols sort ascending
        // (`min -> bit 0`, `max -> bit 1`).
        if sym0 == sym1 {
            out.set_single(sym0 as u16);
        } else if sym0 < sym1 {
            out.set_two(sym0 as u16, sym1 as u16);
        } else {
            out.set_two(sym1 as u16, sym0 as u16);
        }
        return Ok(());
    }
    code_lengths_scratch.clear();
    code_lengths_scratch.resize(alphabet_size, 0);
    {
        let mut cl_lengths = [0u8; NUM_CODE_LENGTH_CODES];
        let num_codes = (br.read_bits(4) + 4) as usize;
        for &slot in &CODE_LENGTH_CODE_ORDER[..num_codes] {
            cl_lengths[slot] = br.read_bits(3) as u8;
        }
        if br.is_eos() {
            return Err(Error::Truncated);
        }
        level1_scratch.build_with_scratch(LENGTHS_TABLE_BITS, &cl_lengths, sorted_scratch)?;

        let mut max_symbol = if br.read_bit() != 0 {
            let length_nbits = 2 + 2 * br.read_bits(3);
            let m = (2 + br.read_bits(length_nbits)) as usize;
            if m > alphabet_size {
                return Err(Error::InvalidBitstream);
            }
            m
        } else {
            alphabet_size
        };

        let mut symbol = 0usize;
        let mut prev_code_len: u8 = 8; // DEFAULT_CODE_LENGTH in RFC 9649
        while symbol < alphabet_size {
            if max_symbol == 0 {
                break;
            }
            max_symbol -= 1;
            let code_len = level1_scratch.read_symbol(br);
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            if code_len < 16 {
                code_lengths_scratch[symbol] = code_len as u8;
                symbol += 1;
                if code_len != 0 {
                    prev_code_len = code_len as u8;
                }
            } else {
                let (repeat, val) = match code_len {
                    16 => (br.read_bits(2) as usize + 3, prev_code_len),
                    17 => (br.read_bits(3) as usize + 3, 0),
                    18 => (br.read_bits(7) as usize + 11, 0),
                    _ => return Err(Error::InvalidBitstream),
                };
                if symbol + repeat > alphabet_size {
                    return Err(Error::InvalidBitstream);
                }
                code_lengths_scratch[symbol..symbol + repeat].fill(val);
                symbol += repeat;
            }
        }
    }

    if br.is_eos() {
        return Err(Error::Truncated);
    }
    out.build_with_scratch(ROOT_BITS, code_lengths_scratch, sorted_scratch)
}

/// Entry in the 6-bit 64-entry packed literal/symbol lookup table.
#[derive(Clone, Copy, Default)]
pub struct PackedEntry {
    /// - `0`: fallback to individual channel tables.
    /// - `1..=6`: non-literal green symbol (`value` >= 256), consume `bits`.
    /// - `0x80 | len` (`len` in `0..=6`): complete ARGB literal in `value`, consume `len`.
    pub bits: u8,
    pub value: u32,
}

/// Group of 5 prefix-code tables plus precomputed fast-path metadata for one VP8L group.
pub struct HTreeGroup {
    pub green: HuffTable,
    pub red: HuffTable,
    pub blue: HuffTable,
    pub alpha: HuffTable,
    pub dist: HuffTable,
    /// `Some((a << 24) | (r << 16) | b)` when R, B, and A are all single-symbol.
    pub trivial_arb: Option<u32>,
    /// `Some(argb)` when G (< 256), R, B, and A are all single-symbol (0 bits/pixel!).
    pub trivial_code: Option<u32>,
    /// True when `green + red + blue + alpha` max code lengths <= 56 (1 refill per literal).
    pub one_fill_literal: bool,
    /// True when `packed` contains useful 6-bit direct literal/non-literal entries.
    pub use_packed: bool,
    pub packed: [PackedEntry; PACKED_SIZE],
}

impl Default for HTreeGroup {
    fn default() -> Self {
        Self {
            green: HuffTable::default(),
            red: HuffTable::default(),
            blue: HuffTable::default(),
            alpha: HuffTable::default(),
            dist: HuffTable::default(),
            trivial_arb: None,
            trivial_code: None,
            one_fill_literal: false,
            use_packed: false,
            packed: [PackedEntry::default(); PACKED_SIZE],
        }
    }
}

impl HTreeGroup {
    /// Precomputes trivial-literal, trivial-code, single-refill, and optional
    /// 6-bit packed literal table metadata after reading all 5 trees.
    pub fn prepare(&mut self, build_packed: bool) {
        self.trivial_arb = match (
            self.red.single_symbol(),
            self.blue.single_symbol(),
            self.alpha.single_symbol(),
        ) {
            (Some(r), Some(b), Some(a)) => Some(((a as u32) << 24) | ((r as u32) << 16) | (b as u32)),
            _ => None,
        };
        self.trivial_code = match (self.trivial_arb, self.green.single_symbol()) {
            (Some(arb), Some(g)) if (g as usize) < 256 => Some(arb | ((g as u32) << 8)),
            _ => None,
        };
        self.one_fill_literal =
            self.green.max_bits() + self.red.max_bits() + self.blue.max_bits() + self.alpha.max_bits() <= 32;
        self.use_packed = false;

        if !build_packed || self.trivial_arb.is_some() {
            return;
        }
        let min_sum = self.green.min_bits() + self.red.min_bits() + self.blue.min_bits() + self.alpha.min_bits();
        if min_sum > PACKED_BITS {
            return;
        }
        let mut hits = 0usize;
        for (pattern, slot) in self.packed.iter_mut().enumerate() {
            let bits = pattern as u32;
            let Some((g_sym, g_len)) = self.green.peek_short(bits) else {
                *slot = PackedEntry::default();
                continue;
            };
            if g_sym >= 256 {
                if g_len > 0 {
                    *slot = PackedEntry {
                        bits: g_len as u8,
                        value: g_sym as u32,
                    };
                    hits += 1;
                } else {
                    *slot = PackedEntry::default();
                }
                continue;
            }
            let Some((r_sym, r_len)) = self.red.peek_short(bits >> g_len) else {
                *slot = PackedEntry::default();
                continue;
            };
            let gr_len = g_len + r_len;
            if gr_len > PACKED_BITS {
                *slot = PackedEntry::default();
                continue;
            }
            let Some((b_sym, b_len)) = self.blue.peek_short(bits >> gr_len) else {
                *slot = PackedEntry::default();
                continue;
            };
            let grb_len = gr_len + b_len;
            if grb_len > PACKED_BITS {
                *slot = PackedEntry::default();
                continue;
            }
            let Some((a_sym, a_len)) = self.alpha.peek_short(bits >> grb_len) else {
                *slot = PackedEntry::default();
                continue;
            };
            let total_len = grb_len + a_len;
            if total_len > PACKED_BITS {
                *slot = PackedEntry::default();
                continue;
            }
            let argb = ((a_sym as u32) << 24) | ((r_sym as u32) << 16) | ((g_sym as u32) << 8) | (b_sym as u32);
            *slot = PackedEntry {
                bits: 0x80 | (total_len as u8),
                value: argb,
            };
            hits += 1;
        }
        self.use_packed = hits >= 24;
    }
}
