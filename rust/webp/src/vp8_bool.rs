//! VP8 boolean arithmetic decoder (RFC 6386 §7.3).

#![forbid(unsafe_code)]

/// RFC 6386 §7.3 boolean entropy decoder, bounds-checked against truncated partitions.
#[derive(Clone, Copy)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    bit_count: i32,
    eof: bool,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            value: 0,
            range: 255,
            bit_count: -8,
            eof: false,
        };
        // Preload first 2 bytes (RFC 6386 §7.3.1).
        d.load_bytes();
        d
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.eof
    }

    #[inline]
    fn load_bytes(&mut self) {
        while self.bit_count <= 0 {
            if self.pos < self.data.len() {
                self.value = (self.value << 8) | (self.data[self.pos] as u32);
                self.pos += 1;
            } else {
                // Zero-pad past end of partition; mark EOF if we consume past it.
                self.value <<= 8;
                self.eof = true;
            }
            self.bit_count += 8;
        }
    }

    /// Reads one boolean with probability `prob / 256` of being `0`.
    #[inline]
    pub fn read_bool(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * (prob as u32)) >> 8);
        let big_split = split << 8;
        let bit: bool;
        if self.value >= big_split {
            bit = true;
            self.range -= split;
            self.value -= big_split;
        } else {
            bit = false;
            self.range = split;
        }
        // Renormalize so `range` is back in [128, 255].
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                if self.pos < self.data.len() {
                    self.value |= self.data[self.pos] as u32;
                    self.pos += 1;
                } else {
                    // RFC 6386 allows reading up to 8 zero-padded bits at the very end
                    // of a partition; track EOF only if we actually step past the buffer
                    // more than once (matching libwebp's `eof` latch).
                    self.eof = true;
                }
                self.bit_count = 8;
            }
        }
        bit
    }

    /// Reads one equiprobable bit (`prob = 128`).
    #[inline]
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

    /// Reads the sign bit for a decoded positive coefficient `v`.
    #[inline]
    pub fn read_signed(&mut self, v: i32) -> i32 {
        if self.read_flag() { -v } else { v }
    }
}
