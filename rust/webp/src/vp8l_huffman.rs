//! Canonical prefix-code (Huffman) tables for VP8L (RFC 9649 §3.5.2.3).
//!
//! Uses a packed `u32` 2-level lookup table with exact single-pass Kraft-sum
//! validation (immune to CVE-2023-4863 table overflows):
//! - Direct hit (`len <= root_bits`, bit 31 = 0): `((len as u32) << 16) | (sym as u32)`
//! - 2nd-level redirect (`len > root_bits`, bit 31 = 1):
//!   `0x8000_0000 | ((sub_mask as u32) << 16) | (sub_base as u32)`
//! - Subtable entry: `((total_len as u32) << 16) | (sym as u32)`

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::{Error, Result};

pub const MAX_ALLOWED_CODE_LENGTH: usize = 15;
pub const NUM_CODE_LENGTH_CODES: usize = 19;
pub const ROOT_BITS: u32 = 9;
pub const ROOT_SIZE: usize = 1 << ROOT_BITS;
pub const ROOT_MASK: usize = ROOT_SIZE - 1;
pub const LENGTHS_TABLE_BITS: u32 = 7;
pub const PACKED_BITS: u32 = 7;
pub const PACKED_SIZE: usize = 1 << PACKED_BITS;
pub const PACKED_MASK: u64 = (PACKED_SIZE - 1) as u64;
pub const PACKED_DRAIN_LIMIT: u32 = 64 - PACKED_BITS;

const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] =
    [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const REDIRECT_FLAG: u32 = 0x8000_0000;

#[inline(always)]
const fn pack_direct(bits: u32, sym: u16) -> u32 {
    (bits << 16) | (sym as u32)
}

#[inline(always)]
const fn pack_redirect(sub_mask: u32, sub_base: u16) -> u32 {
    REDIRECT_FLAG | (sub_mask << 16) | (sub_base as u32)
}

/// Pure 2nd-level subtable lookup, inlined so 9+ bit codes on high-entropy photo
/// tiles never pay call overhead or clobber caller-saved registers.
#[inline(always)]
pub fn lookup_subtable(entries: &[u32], entry: u32, buf: u64, root_bits: u32) -> (u16, u32) {
    let sub_mask = ((entry >> 16) & 0x7FFF) as usize;
    let sub_base = (entry & 0xFFFF) as usize;
    let sub_idx = ((buf >> root_bits) as usize) & sub_mask;
    let sub_entry = entries[sub_base + sub_idx];
    ((sub_entry & 0xFFFF) as u16, sub_entry >> 16)
}

/// Decodes one symbol from a full `ROOT_SIZE`-entry root slice (`root_bits == ROOT_BITS`)
/// using a register-cached `buf`, returning `(symbol, bits_consumed)` and shifting `buf`.
#[inline(always)]
pub fn decode_fast_root_n(root: &[u32; ROOT_SIZE], entries: &[u32], buf: &mut u64) -> (u16, u32) {
    let entry = root[(*buf as usize) & ROOT_MASK];
    if (entry as i32) >= 0 {
        let eb = entry >> 16;
        *buf >>= eb;
        ((entry & 0xFFFF) as u16, eb)
    } else {
        let (sym, eb) = lookup_subtable(entries, entry, *buf, ROOT_BITS);
        *buf >>= eb;
        (sym, eb)
    }
}

/// Packed `u64` lookup encoding:
/// - bit 63 == 0: complete ARGB literal in bits `0..32`, total bit length (`1..=PACKED_BITS`) in bits `32..63`
///   so `(entry >> 32)` is directly the shift/bit count with zero masking.
/// - `PACKED_MISS` (bit 63 == 1, low 63 bits == 0): miss (fall back to channel root tables).
/// - bit 63 == 1, low 63 bits != 0: non-literal green symbol (`>= 256`) in bits `0..16`,
///   bit length (`1..=PACKED_BITS`) in bits `32..40`.
pub const PACKED_NONLIT_FLAG: u64 = 1u64 << 63;
pub const PACKED_MISS: u64 = PACKED_NONLIT_FLAG;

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
    root_mask: u16,
    min_bits: u32,
    max_bits: u32,
    entries: Vec<u32>,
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

    /// Returns the backing `entries` slice when `root_bits == ROOT_BITS` and at least `ROOT_SIZE`
    /// entries are populated (caller derives `&[u32; ROOT_SIZE]` internally via `first_chunk` so
    /// root and subtable share a single pointer register).
    #[inline(always)]
    pub fn fast_entries(&self) -> Option<&[u32]> {
        if self.root_bits == ROOT_BITS && self.entries.len() >= ROOT_SIZE {
            Some(self.entries.as_slice())
        } else {
            None
        }
    }

    /// Returns a fixed `ROOT_SIZE`-entry root slice plus backing storage when `root_bits == ROOT_BITS`.
    #[inline(always)]
    pub fn as_fast_root(&self) -> Option<(&[u32; ROOT_SIZE], &[u32])> {
        if self.root_bits == ROOT_BITS {
            self.entries
                .first_chunk::<ROOT_SIZE>()
                .map(|root| (root, self.entries.as_slice()))
        } else {
            None
        }
    }

    /// Expands `Single`, `Two`, or short (`eff_root_bits < ROOT_BITS`) tables to a full
    /// `ROOT_SIZE`-entry root table so single-group hot loops can index `&[u32; ROOT_SIZE]`
    /// directly with zero bounds checks or enum dispatch. Preserves `self.fast`.
    pub fn ensure_fast_root(&mut self) {
        if self.root_bits == ROOT_BITS && self.entries.len() >= ROOT_SIZE {
            return;
        }
        match self.fast {
            FastHuff::Single(sym) => {
                if self.entries.len() < ROOT_SIZE {
                    self.entries.resize(ROOT_SIZE, 0);
                }
                self.entries.truncate(ROOT_SIZE);
                self.entries[..ROOT_SIZE].fill(pack_direct(0, sym));
            }
            FastHuff::Two(s0, s1) => {
                if self.entries.len() < ROOT_SIZE {
                    self.entries.resize(ROOT_SIZE, 0);
                }
                self.entries.truncate(ROOT_SIZE);
                let e0 = pack_direct(1, s0);
                let e1 = pack_direct(1, s1);
                for pair in self.entries[..ROOT_SIZE].as_chunks_mut::<2>().0 {
                    pair[0] = e0;
                    pair[1] = e1;
                }
            }
            FastHuff::Table => {
                let mut cur_size = 1usize << self.root_bits;
                debug_assert!(cur_size > 0 && cur_size < ROOT_SIZE && self.entries.len() == cur_size);
                if self.entries.len() < ROOT_SIZE {
                    self.entries.resize(ROOT_SIZE, 0);
                }
                while cur_size < ROOT_SIZE {
                    self.entries.copy_within(0..cur_size, cur_size);
                    cur_size <<= 1;
                }
            }
        }
        self.root_bits = ROOT_BITS;
        self.root_mask = ROOT_MASK as u16;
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

        let mut count = [0u16; MAX_ALLOWED_CODE_LENGTH + 1];
        for &len in code_lengths {
            let l = len as usize;
            if l > MAX_ALLOWED_CODE_LENGTH {
                return Err(Error::InvalidBitstream);
            }
            count[l] += 1;
        }
        if count[0] as usize == alphabet_size {
            return Err(Error::InvalidBitstream);
        }

        let mut offset = [0u16; MAX_ALLOWED_CODE_LENGTH + 1];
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
        let total_symbols = (offset[MAX_ALLOWED_CODE_LENGTH] + count[MAX_ALLOWED_CODE_LENGTH]) as usize;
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
        // over-subscription at any prefix level nor under-subscription at the end,
        // and guarantees every root and subtable slot is written below.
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
            if len > 0 {
                let l = (len as usize) & 15;
                let idx = next_off[l] as usize;
                if idx < sorted.len() {
                    sorted[idx] = sym as u16;
                }
                next_off[l] = (idx + 1) as u16;
            }
        }

        // Shrink root table to `2^max_len` for short codes so small tables touch
        // only 4..128 entries instead of all 512.
        let eff_root_bits = root_bits.min(max_len as u32);
        let root_size = 1usize << eff_root_bits;
        let root_mask_usize = root_size - 1;
        self.root_bits = eff_root_bits;
        self.root_mask = root_mask_usize as u16;
        self.min_bits = min_len as u32;
        self.max_bits = max_len as u32;
        self.fast = FastHuff::Table;

        // Reuse existing entries allocation without redundant zero-fill:
        // Kraft completeness guarantees every slot in `0..root_size` is overwritten.
        if self.entries.len() < root_size {
            self.entries.resize(root_size, 0);
        }
        self.entries.truncate(root_size);

        // Build root table via in-place power-of-two doubling: each root symbol is written
        // once (single `rbit` key) and replicated across remaining slots via sequential
        // SIMD `copy_within`, avoiding strided scatter loops completely.
        let mut sym_idx = 0usize;
        let mut code: u32 = 0;
        if min_len <= eff_root_bits as usize {
            let root = &mut self.entries[..root_size];
            let mut cur_size = 1usize << min_len;
            let mut len = min_len;
            while len <= eff_root_bits as usize {
                let cnt = count[len] as usize;
                if cnt > 0 {
                    let inc = 1u32 << (32 - len);
                    let bits_hi = (len as u32) << 16;
                    for &sym in &sorted[sym_idx..sym_idx + cnt] {
                        let key = (code.reverse_bits() as usize) & root_mask_usize;
                        root[key] = bits_hi | (sym as u32);
                        code = code.wrapping_add(inc);
                    }
                    sym_idx += cnt;
                    count[len] = 0;
                }
                if cur_size < root_size {
                    root.copy_within(0..cur_size, cur_size);
                    cur_size <<= 1;
                }
                len += 1;
            }
        }

        // Populate 2nd-level subtables only when codes exceed `eff_root_bits`.
        if max_len > eff_root_bits as usize {
            let mask = root_mask_usize as u32;
            let mut low: u32 = u32::MAX;
            let mut table_base = 0usize;
            let mut table_size = 0usize;
            let mut step = 2usize;
            for len in (eff_root_bits as usize + 1)..=max_len {
                let inc = 1u32 << (32 - len);
                let total_bits_hi = (len as u32) << 16;
                let mut rem = count[len] as usize;
                while rem > 0 {
                    let key = code.reverse_bits();
                    if (key & mask) != low {
                        table_base = self.entries.len();
                        if table_base > u16::MAX as usize {
                            return Err(Error::InvalidBitstream);
                        }
                        count[len] = rem as u16;
                        let sub_bits = next_table_bit_size(&count, len, eff_root_bits as usize);
                        table_size = 1usize << sub_bits;
                        self.entries.resize(table_base + table_size, 0);
                        low = key & mask;
                        self.entries[low as usize] = pack_redirect((table_size - 1) as u32, table_base as u16);
                    }
                    rem -= 1;
                    let entry = total_bits_hi | (sorted[sym_idx] as u32);
                    sym_idx += 1;
                    replicate(
                        &mut self.entries[table_base..table_base + table_size],
                        (key >> eff_root_bits) as usize,
                        step,
                        entry,
                    );
                    code = code.wrapping_add(inc);
                }
                count[len] = 0;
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
                let entry = self.entries[(bits as u16 & self.root_mask) as usize];
                if (entry as i32) >= 0 {
                    let eb = entry >> 16;
                    if eb <= PACKED_BITS {
                        return Some(((entry & 0xFFFF) as u16, eb));
                    }
                }
                None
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
                let idx = ((br.buf() as u16) & self.root_mask) as usize;
                let entry = self.entries[idx];
                if (entry as i32) >= 0 {
                    br.consume_prefilled(entry >> 16);
                    (entry & 0xFFFF) as u16
                } else {
                    let (sym, eb) = lookup_subtable(&self.entries, entry, br.buf(), self.root_bits);
                    br.consume_prefilled(eb);
                    sym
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
                let idx = ((br.buf() as u16) & self.root_mask) as usize;
                let entry = self.entries[idx];
                if (entry as i32) >= 0 {
                    br.consume_prefilled(entry >> 16);
                    (entry & 0xFFFF) as u16
                } else {
                    let (sym, eb) = lookup_subtable(&self.entries, entry, br.buf(), self.root_bits);
                    br.consume_prefilled(eb);
                    sym
                }
            }
        }
    }

    /// Decodes one symbol directly from a fresh 57..64-bit register `buf`, returning
    /// `(symbol, bits_consumed)` and shifting `buf` right by `bits_consumed`.
    #[inline(always)]
    pub fn decode_cached_n(&self, buf: &mut u64) -> (u16, u32) {
        match self.fast {
            FastHuff::Single(sym) => (sym, 0),
            FastHuff::Two(s0, s1) => {
                let b = (*buf as u32) & 1;
                *buf >>= 1;
                (if b == 0 { s0 } else { s1 }, 1)
            }
            FastHuff::Table => {
                let idx = ((*buf as u16) & self.root_mask) as usize;
                let entry = self.entries[idx];
                if (entry as i32) >= 0 {
                    let eb = entry >> 16;
                    *buf >>= eb;
                    ((entry & 0xFFFF) as u16, eb)
                } else {
                    let (sym, eb) = lookup_subtable(&self.entries, entry, *buf, self.root_bits);
                    *buf >>= eb;
                    (sym, eb)
                }
            }
        }
    }
}

#[inline(always)]
fn replicate(table: &mut [u32], start: usize, step: usize, entry: u32) {
    let mut idx = start;
    while idx < table.len() {
        table[idx] = entry;
        idx += step;
    }
}

fn next_table_bit_size(count: &[u16; MAX_ALLOWED_CODE_LENGTH + 1], mut len: usize, root_bits: usize) -> usize {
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
    // Grow scratch lazily without zero-filling: we write every slot in `0..symbol` below
    // and pass only `&code_lengths_scratch[..symbol]` to `build_with_scratch`.
    if code_lengths_scratch.len() < alphabet_size {
        code_lengths_scratch.resize(alphabet_size, 0);
    }
    let written_symbols = {
        let mut cl_lengths = [0u8; NUM_CODE_LENGTH_CODES];
        br.fill();
        let num_codes = (br.read_bits_prefilled(4) + 4) as usize;
        // Read up to 19 * 3 = 57 bits with at most 2 `fill()` calls.
        let mut i = 0usize;
        while i < num_codes {
            br.fill();
            let batch_end = (i + 9).min(num_codes);
            while i < batch_end {
                cl_lengths[CODE_LENGTH_CODE_ORDER[i]] = br.read_bits_prefilled(3) as u8;
                i += 1;
            }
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

        let cl_out = &mut code_lengths_scratch[..alphabet_size];
        let mut symbol = 0usize;
        let mut prev_code_len: u8 = 8; // DEFAULT_CODE_LENGTH in RFC 9649
        while symbol < alphabet_size && max_symbol > 0 {
            max_symbol -= 1;
            br.fill();
            // `level1_scratch` has max_len <= 7 and repeat extra bits <= 7 (total <= 14 <= 32).
            let code_len = level1_scratch.read_symbol_prefilled(br);
            if code_len < 16 {
                cl_out[symbol] = code_len as u8;
                symbol += 1;
                if code_len != 0 {
                    prev_code_len = code_len as u8;
                }
            } else {
                let (repeat, val) = match code_len {
                    16 => (br.read_bits_prefilled(2) as usize + 3, prev_code_len),
                    17 => (br.read_bits_prefilled(3) as usize + 3, 0),
                    18 => (br.read_bits_prefilled(7) as usize + 11, 0),
                    _ => return Err(Error::InvalidBitstream),
                };
                if symbol + repeat > alphabet_size {
                    return Err(Error::InvalidBitstream);
                }
                cl_out[symbol..symbol + repeat].fill(val);
                symbol += repeat;
            }
            if br.is_eos() {
                return Err(Error::Truncated);
            }
        }
        symbol
    };

    if br.is_eos() {
        return Err(Error::Truncated);
    }
    out.build_with_scratch(ROOT_BITS, &code_lengths_scratch[..written_symbols], sorted_scratch)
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
    /// True when `green + red + blue + alpha` max code lengths <= 56 (1 56-bit refill per literal).
    pub one_fill_literal: bool,
    /// True when `packed` contains useful `PACKED_BITS`-bit direct literal/non-literal entries.
    pub use_packed: bool,
    /// Single-load `u64` packed lookup table (see `PACKED_NONLIT_FLAG` / `PACKED_MISS`).
    pub packed: [u64; PACKED_SIZE],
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
            packed: [PACKED_MISS; PACKED_SIZE],
        }
    }
}

impl HTreeGroup {
    /// Precomputes trivial-literal, trivial-code, single-refill, and optional
    /// `PACKED_BITS`-bit packed literal table metadata after reading all 5 trees.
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
            self.green.max_bits() + self.red.max_bits() + self.blue.max_bits() + self.alpha.max_bits() <= 56;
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
                *slot = PACKED_MISS;
                continue;
            };
            if g_sym >= 256 {
                if g_len > 0 {
                    *slot = PACKED_NONLIT_FLAG | ((g_len as u64) << 32) | (g_sym as u64);
                    hits += 1;
                } else {
                    *slot = PACKED_MISS;
                }
                continue;
            }
            let Some((r_sym, r_len)) = self.red.peek_short(bits >> g_len) else {
                *slot = PACKED_MISS;
                continue;
            };
            let gr_len = g_len + r_len;
            if gr_len > PACKED_BITS {
                *slot = PACKED_MISS;
                continue;
            }
            let Some((b_sym, b_len)) = self.blue.peek_short(bits >> gr_len) else {
                *slot = PACKED_MISS;
                continue;
            };
            let grb_len = gr_len + b_len;
            if grb_len > PACKED_BITS {
                *slot = PACKED_MISS;
                continue;
            }
            let Some((a_sym, a_len)) = self.alpha.peek_short(bits >> grb_len) else {
                *slot = PACKED_MISS;
                continue;
            };
            let total_len = grb_len + a_len;
            if total_len > PACKED_BITS {
                *slot = PACKED_MISS;
                continue;
            }
            let argb = ((a_sym as u32) << 24) | ((r_sym as u32) << 16) | ((g_sym as u32) << 8) | (b_sym as u32);
            *slot = ((total_len as u64) << 32) | (argb as u64);
            hits += 1;
        }
        self.use_packed = hits >= (PACKED_SIZE * 3) / 8;
    }
}
