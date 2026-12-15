//! VP8 boolean arithmetic decoder (RFC 6386 §7.3).
//!
//! Right-aligned 64-bit shift register matching `libwebp`'s `VP8BitReader` layout:
//! decouples `value` updates from `range`'s `leading_zeros` renormalization chain,
//! refills 7 bytes via a single safe `first_chunk::<8>()` big-endian load, and uses
//! a branchless `read_signed` path.

#![forbid(unsafe_code)]

/// RFC 6386 §7.3 boolean entropy decoder, bounds-checked against truncated partitions.
#[derive(Clone, Copy)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    /// Right-aligned bit shift register; active 8-bit window lives at `value >> bits`.
    value: u64,
    /// Current interval range minus 1 (`127..=254`, initialized to `254`).
    range: u32,
    /// Bit position of the active window's LSB (`-8..=56`).
    bits: i32,
    eof: bool,
}

impl<'a> BoolDecoder<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            value: 0,
            range: 254,
            bits: -8,
            eof: false,
        };
        d.load_bytes();
        d
    }

    #[inline(always)]
    pub fn is_eof(&self) -> bool {
        self.eof
    }

    #[inline(always)]
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    #[inline(always)]
    pub(crate) fn parts(&self) -> (usize, u64, u32, i32) {
        (self.pos, self.value, self.range, self.bits)
    }

    #[inline(always)]
    pub(crate) fn restore(&mut self, pos: usize, value: u64, range: u32, bits: i32) {
        self.pos = pos;
        self.value = value;
        self.range = range;
        self.bits = bits;
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn load_bytes_tail_cold(&mut self) {
        self.load_bytes_tail();
    }

    #[inline(always)]
    fn load_bytes(&mut self) {
        if let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>()) {
            // Single 64-bit big-endian load of 7 bytes (56 bits).
            let word = u64::from_be_bytes(*chunk) >> 8;
            self.value = word | (self.value << 56);
            self.pos += 7;
            self.bits += 56;
        } else {
            self.load_bytes_tail();
        }
    }

    #[cold]
    #[inline(never)]
    fn load_bytes_tail(&mut self) {
        while self.bits < 0 {
            if self.pos < self.data.len() {
                self.value = (self.value << 8) | (self.data[self.pos] as u64);
                self.pos += 1;
                self.bits += 8;
            } else {
                // Partition exhausted: pad 8 zero bits and latch EOF.
                self.value <<= 8;
                self.bits += 8;
                self.eof = true;
            }
        }
        while self.bits <= 48 && self.pos < self.data.len() {
            self.value = (self.value << 8) | (self.data[self.pos] as u64);
            self.pos += 1;
            self.bits += 8;
        }
    }

    /// Reads one boolean with probability `prob / 256` of being `0`.
    #[inline(always)]
    pub fn read_bool(&mut self, prob: u8) -> bool {
        let mut range = self.range;
        if self.bits < 0 {
            self.load_bytes();
        }
        let pos = self.bits as u32;
        let split = (range * (prob as u32)) >> 8;
        let val = (self.value >> pos) as u32;
        let bit = val > split;
        if bit {
            range -= split;
            self.value -= ((split + 1) as u64) << pos;
        } else {
            range = split + 1;
        }
        // Single-instruction renormalization back into [128, 255]; `self.value` is NOT shifted!
        let shift = range.leading_zeros() - 24;
        range <<= shift;
        self.bits -= shift as i32;
        self.range = range - 1;
        bit
    }

    /// Reads one equiprobable bit (`prob = 128`).
    #[inline(always)]
    pub fn read_flag(&mut self) -> bool {
        self.read_bool(128)
    }

    /// Reads an `n`-bit unsigned literal MSB-first (`prob = 128`).
    #[inline]
    pub fn read_literal(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | (self.read_bool(128) as u32);
        }
        v
    }

    /// Reads an `n`-bit signed magnitude literal (magnitude then sign bit).
    #[inline]
    pub fn read_signed_literal(&mut self, n: u32) -> i32 {
        let mag = self.read_literal(n) as i32;
        if self.read_flag() { -mag } else { mag }
    }

    /// Branchless equiprobable sign bit for a decoded positive coefficient `v`.
    /// For every state after the first bit of a partition (`range <= 253`),
    /// renormalization is always exactly 1 bit with zero branches and zero `clz`.
    #[inline(always)]
    pub fn read_signed(&mut self, v: i32) -> i32 {
        if self.bits < 0 {
            self.load_bytes();
        }
        if self.range < 254 {
            let pos = self.bits as u32;
            let split = self.range >> 1;
            let val = (self.value >> pos) as u32;
            let mask = (split.wrapping_sub(val) as i32) >> 31; // -1 if val > split else 0
            self.bits -= 1;
            self.range = self.range.wrapping_add(mask as u32) | 1;
            self.value -= (((split + 1) & (mask as u32)) as u64) << pos;
            (v ^ mask) - mask
        } else if self.read_flag() {
            -v
        } else {
            v
        }
    }
}
