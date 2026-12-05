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
    #[inline(always)]
    pub fn is_eos(&self) -> bool {
        self.eos
    }

    /// Number of valid bits currently buffered in the 64-bit shift register.
    #[inline(always)]
    pub fn bits_available(&self) -> u32 {
        self.bits
    }

    /// Refills the 64-bit shift register so at least 32..63 bits are available
    /// whenever enough bytes remain in `data`.
    #[inline(always)]
    pub fn fill(&mut self) {
        if self.bits >= 32 {
            return;
        }
        if let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>()) {
            let word = u64::from_le_bytes(*chunk);
            self.buf |= word << self.bits;
            let bytes_read = (63 - self.bits) >> 3;
            self.pos += bytes_read as usize;
            self.bits += bytes_read << 3;
        } else {
            self.fill_tail();
        }
    }

    #[cold]
    #[inline(never)]
    fn fill_tail(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    /// Peeks the next `n` bits (up to 32) without advancing. Bits past EOF read as 0.
    #[inline(always)]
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
    #[inline(always)]
    pub fn peek_15_prefilled(&self) -> u32 {
        (self.buf as u32) & 0x7FFF
    }

    /// Peeks the low byte without calling `fill()`.
    #[inline(always)]
    pub fn peek_byte_prefilled(&self) -> u8 {
        self.buf as u8
    }

    /// Consumes `n` bits after the caller has already invoked `fill()`.
    #[inline(always)]
    pub fn consume_prefilled(&mut self, n: u32) {
        if self.bits >= n {
            self.buf >>= n;
            self.bits -= n;
        } else {
            self.set_eos();
        }
    }

    #[cold]
    #[inline(never)]
    fn set_eos(&mut self) {
        self.buf = 0;
        self.bits = 0;
        self.eos = true;
    }

    /// Advances by `n` bits; marks `eos` if fewer than `n` bits were actually left.
    #[inline(always)]
    pub fn consume(&mut self, n: u32) {
        if n == 0 {
            return;
        }
        if self.bits < n {
            self.fill();
        }
        self.consume_prefilled(n);
    }

    /// Reads `n` bits (`0..=24`) LSB-first and advances.
    #[inline(always)]
    pub fn read_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= MAX_READ_BITS);
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill();
        }
        let val = (self.buf as u32) & ((1u32 << n) - 1);
        self.consume_prefilled(n);
        val
    }

    /// Reads a single bit (0 or 1).
    #[inline(always)]
    pub fn read_bit(&mut self) -> u32 {
        if self.bits == 0 {
            self.fill();
        }
        let val = (self.buf as u32) & 1;
        self.consume_prefilled(1);
        val
    }

    /// Backing byte slice for register-cached hot loops.
    #[inline(always)]
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Current 64-bit shift register contents (prefilled).
    #[inline(always)]
    pub(crate) fn buf(&self) -> u64 {
        self.buf
    }

    /// Exact bit offset from the start of `data` of the next unread bit.
    #[inline(always)]
    pub(crate) fn bit_pos(&self) -> usize {
        self.pos * 8 - (self.bits as usize)
    }

    /// Resynchronizes the reader to an exact bit offset produced by a register-cached loop.
    #[inline]
    pub(crate) fn seek_bit_pos(&mut self, bit_pos: usize) {
        let byte_pos = bit_pos >> 3;
        let bit_off = (bit_pos & 7) as u32;
        if byte_pos >= self.data.len() {
            self.pos = self.data.len();
            self.buf = 0;
            self.bits = 0;
            if bit_pos > self.data.len() * 8 {
                self.eos = true;
            }
            return;
        }
        self.pos = byte_pos;
        self.buf = 0;
        self.bits = 0;
        self.fill();
        if bit_off > 0 {
            self.consume_prefilled(bit_off);
        }
    }

    /// Reads `n` bits (`1..=24`) assuming the caller already called `fill()`.
    #[inline(always)]
    pub fn read_bits_prefilled(&mut self, n: u32) -> u32 {
        debug_assert!((1..=MAX_READ_BITS).contains(&n));
        let val = (self.buf as u32) & ((1u32 << n) - 1);
        self.consume_prefilled(n);
        val
    }

    /// Reads a single bit assuming caller already ensured `bits >= 1` (or EOF).
    #[inline(always)]
    pub fn read_bit_prefilled(&mut self) -> u32 {
        let val = (self.buf as u32) & 1;
        self.consume_prefilled(1);
        val
    }
}
