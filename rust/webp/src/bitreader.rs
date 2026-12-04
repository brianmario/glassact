//! LSB-first bit reader for VP8L lossless bitstreams (RFC 9649 §3).
//!
//! Strictly bounds-checked: reading past EOF latches `eos = true` and yields
//! zero bits without panicking or over-reading.

#![forbid(unsafe_code)]

/// Maximum bits guaranteed available in the bit buffer after `fill()` (unless near EOF).
pub const MAX_READ_BITS: u32 = 24;

pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    eos: bool,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
            eos: false,
        };
        r.fill();
        r
    }

    /// True if any read attempted to consume bits beyond the end of the slice.
    #[inline]
    pub fn is_eos(&self) -> bool {
        self.eos
    }

    /// Refills the 64-bit shift register so at least 33..64 bits are available
    /// whenever enough bytes remain in `data`.
    #[inline]
    pub fn fill(&mut self) {
        while self.bits <= 32 && self.pos + 4 <= self.data.len() {
            let v = u32::from_le_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            self.buf |= (v as u64) << self.bits;
            self.pos += 4;
            self.bits += 32;
        }
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    /// Peeks the next `n` bits (up to 32) without advancing. Bits past EOF read as 0.
    #[inline]
    pub fn peek_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if self.bits < n {
            self.fill();
        }
        if n == 0 {
            return 0;
        }
        (self.buf as u32) & ((1u64 << n) - 1) as u32
    }

    /// Peeks up to 15 bits without calling `fill()` (caller already ensured `fill()`).
    #[inline]
    pub fn peek_15_prefilled(&self) -> u32 {
        (self.buf as u32) & 0x7FFF
    }

    /// Advances by `n` bits; marks `eos` if fewer than `n` bits were actually left.
    #[inline]
    pub fn consume(&mut self, n: u32) {
        if n == 0 {
            return;
        }
        if self.bits < n {
            self.fill();
        }
        if self.bits >= n {
            self.buf >>= n;
            self.bits -= n;
        } else {
            self.buf = 0;
            self.bits = 0;
            self.eos = true;
        }
    }

    /// Reads `n` bits (`0..=24`) LSB-first and advances.
    #[inline]
    pub fn read_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= MAX_READ_BITS);
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill();
        }
        let val = (self.buf as u32) & ((1u32 << n) - 1);
        if self.bits >= n {
            self.buf >>= n;
            self.bits -= n;
        } else {
            self.buf = 0;
            self.bits = 0;
            self.eos = true;
        }
        val
    }

    /// Reads a single bit (0 or 1).
    #[inline]
    pub fn read_bit(&mut self) -> u32 {
        self.read_bits(1)
    }
}
