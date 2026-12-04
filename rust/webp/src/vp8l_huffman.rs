//! Canonical prefix-code (Huffman) tables for VP8L (RFC 9649 §3.5.2.3).
//!
//! Uses dynamically sized 2-level lookup tables in safe Rust with exact canonical
//! Kraft-sum validation (immune to CVE-2023-4863 table overflows).

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::{Error, Result};

pub const MAX_ALLOWED_CODE_LENGTH: usize = 15;
pub const NUM_CODE_LENGTH_CODES: usize = 19;
pub const ROOT_BITS: u32 = 8;
pub const LENGTHS_TABLE_BITS: u32 = 7;

const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Entry in a 2-level canonical Huffman lookup table.
///
/// - If `bits <= root_bits`: direct hit — `value` is the decoded symbol, consume `bits`.
/// - If `bits > root_bits`: pointer to a 2nd-level table at `entry_index + value`,
///   indexed by the next `bits - root_bits` bits after skipping `root_bits`.
#[derive(Clone, Copy, Default)]
pub struct HuffEntry {
    pub bits: u8,
    pub value: u16,
}

#[derive(Default)]
pub struct HuffTable {
    root_bits: u32,
    entries: Vec<HuffEntry>,
    /// Fast path for 1-symbol trees (0 bits consumed).
    single_symbol: Option<u16>,
}

impl HuffTable {
    #[inline]
    pub fn single_symbol(&self) -> Option<u16> {
        self.single_symbol
    }

    /// Builds a 2-level canonical prefix-code table from `code_lengths`.
    /// Validates strict canonical fullness (exact Kraft sum) or a single-symbol tree.
    pub fn build(&mut self, root_bits: u32, code_lengths: &[u8]) -> Result<()> {
        debug_assert!(root_bits >= 1 && root_bits <= MAX_ALLOWED_CODE_LENGTH as u32);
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
        offset[1] = 0;
        for len in 1..MAX_ALLOWED_CODE_LENGTH {
            if count[len] > (1usize << len) {
                return Err(Error::InvalidBitstream);
            }
            offset[len + 1] = offset[len] + count[len];
        }
        let total_symbols = offset[MAX_ALLOWED_CODE_LENGTH] + count[MAX_ALLOWED_CODE_LENGTH];
        if total_symbols == 0 || count[MAX_ALLOWED_CODE_LENGTH] > (1usize << MAX_ALLOWED_CODE_LENGTH)
        {
            return Err(Error::InvalidBitstream);
        }

        // Sort active symbols by (code_length, symbol).
        let mut sorted = [0u16; 2560];
        if total_symbols > sorted.len() {
            return Err(Error::InvalidBitstream);
        }
        let mut next_off = offset;
        for (sym, &len) in code_lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                let idx = next_off[l];
                if idx >= total_symbols {
                    return Err(Error::InvalidBitstream);
                }
                sorted[idx] = sym as u16;
                next_off[l] = idx + 1;
            }
        }

        self.root_bits = root_bits;
        let root_size = 1usize << root_bits;

        // Special case: single symbol consumes 0 bits.
        if total_symbols == 1 {
            let sym = sorted[0];
            self.single_symbol = Some(sym);
            self.entries.clear();
            self.entries.resize(
                root_size,
                HuffEntry {
                    bits: 0,
                    value: sym,
                },
            );
            return Ok(());
        }
        self.single_symbol = None;

        // Pass 1: validate canonical completeness and compute exact table size.
        let mut count_check = count;
        let mut num_open: isize = 1;
        let mut num_nodes: isize = 1;
        let mut key: u32 = 0;
        let mask = (root_size - 1) as u32;
        let mut low: u32 = u32::MAX;
        let mut total_size = root_size;

        for (len, cnt) in count_check
            .iter_mut()
            .enumerate()
            .take(root_bits as usize + 1)
            .skip(1)
        {
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= *cnt as isize;
            if num_open < 0 {
                return Err(Error::InvalidBitstream);
            }
            while *cnt > 0 {
                *cnt -= 1;
                key = next_key(key, len as u32);
            }
        }
        for len in (root_bits as usize + 1)..=MAX_ALLOWED_CODE_LENGTH {
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= count_check[len] as isize;
            if num_open < 0 {
                return Err(Error::InvalidBitstream);
            }
            while count_check[len] > 0 {
                if (key & mask) != low {
                    let sub_bits = next_table_bit_size(&count_check, len, root_bits as usize);
                    total_size += 1usize << sub_bits;
                    low = key & mask;
                }
                count_check[len] -= 1;
                key = next_key(key, len as u32);
            }
        }
        // Tree must be strictly complete (exact Kraft sum == 1).
        if num_nodes != 2 * (total_symbols as isize) - 1 {
            return Err(Error::InvalidBitstream);
        }

        // Pass 2: populate root and 2nd-level subtables in `self.entries`.
        self.entries.clear();
        self.entries.resize(total_size, HuffEntry::default());

        let mut sym_idx = 0usize;
        let mut key: u32 = 0;
        let mut step = 2usize;
        for (len, cnt) in count
            .iter_mut()
            .enumerate()
            .take(root_bits as usize + 1)
            .skip(1)
        {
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

        let mut table_base = 0usize;
        let mut table_size = root_size;
        let mut low: u32 = u32::MAX;
        step = 2;
        for len in (root_bits as usize + 1)..=MAX_ALLOWED_CODE_LENGTH {
            while count[len] > 0 {
                if (key & mask) != low {
                    table_base += table_size;
                    let sub_bits = next_table_bit_size(&count, len, root_bits as usize);
                    table_size = 1usize << sub_bits;
                    low = key & mask;
                    self.entries[low as usize] = HuffEntry {
                        bits: (sub_bits + root_bits as usize) as u8,
                        value: (table_base - low as usize) as u16,
                    };
                }
                count[len] -= 1;
                let entry = HuffEntry {
                    bits: (len - root_bits as usize) as u8,
                    value: sorted[sym_idx],
                };
                sym_idx += 1;
                replicate(
                    &mut self.entries[table_base..table_base + table_size],
                    (key >> root_bits) as usize,
                    step,
                    entry,
                );
                key = next_key(key, len as u32);
            }
            step <<= 1;
        }

        Ok(())
    }

    /// Decodes one symbol from `br`.
    #[inline]
    pub fn read_symbol(&self, br: &mut BitReader<'_>) -> u16 {
        if let Some(sym) = self.single_symbol {
            return sym;
        }
        br.fill();
        let bits = br.peek_15_prefilled();
        let root_mask = (1u32 << self.root_bits) - 1;
        let idx = (bits & root_mask) as usize;
        let entry = self.entries[idx];
        let eb = entry.bits as u32;
        if eb <= self.root_bits {
            br.consume(eb);
            entry.value
        } else {
            let sub_bits = eb - self.root_bits;
            let sub_base = idx + entry.value as usize;
            let sub_idx = ((bits >> self.root_bits) & ((1u32 << sub_bits) - 1)) as usize;
            let sub_entry = self.entries[sub_base + sub_idx];
            br.consume(self.root_bits + sub_entry.bits as u32);
            sub_entry.value
        }
    }
}

#[inline]
fn next_key(mut key: u32, len: u32) -> u32 {
    let mut step = 1u32 << (len - 1);
    while (key & step) != 0 {
        step >>= 1;
    }
    if step != 0 {
        (key & (step - 1)) + step
    } else {
        key = 0;
        key
    }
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
    level1_scratch: &mut HuffTable,
    out: &mut HuffTable,
) -> Result<()> {
    code_lengths_scratch.clear();
    code_lengths_scratch.resize(alphabet_size, 0);

    let simple_code = br.read_bit();
    if simple_code != 0 {
        let num_symbols = br.read_bit() + 1;
        let first_is_8bit = br.read_bit();
        let sym0 = br.read_bits(if first_is_8bit == 0 { 1 } else { 8 }) as usize;
        if sym0 >= alphabet_size {
            return Err(Error::InvalidBitstream);
        }
        code_lengths_scratch[sym0] = 1;
        if num_symbols == 2 {
            let sym1 = br.read_bits(8) as usize;
            if sym1 >= alphabet_size {
                return Err(Error::InvalidBitstream);
            }
            code_lengths_scratch[sym1] = 1;
        }
    } else {
        let mut cl_lengths = [0u8; NUM_CODE_LENGTH_CODES];
        let num_codes = (br.read_bits(4) + 4) as usize;
        for &slot in &CODE_LENGTH_CODE_ORDER[..num_codes] {
            cl_lengths[slot] = br.read_bits(3) as u8;
        }
        if br.is_eos() {
            return Err(Error::Truncated);
        }
        level1_scratch.build(LENGTHS_TABLE_BITS, &cl_lengths)?;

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
                for slot in &mut code_lengths_scratch[symbol..symbol + repeat] {
                    *slot = val;
                }
                symbol += repeat;
            }
        }
    }

    if br.is_eos() {
        return Err(Error::Truncated);
    }
    out.build(ROOT_BITS, code_lengths_scratch)
}

/// Group of 5 prefix-code tables for one VP8L meta-Huffman group.
#[derive(Default)]
pub struct HTreeGroup {
    pub green: HuffTable,
    pub red: HuffTable,
    pub blue: HuffTable,
    pub alpha: HuffTable,
    pub dist: HuffTable,
}
