//! VP8 boolean arithmetic encoder (RFC 6386 §7.2).
//!
//! Exact dual of `vp8_bool::BoolDecoder`, using safe Rust (`#![forbid(unsafe_code)]`)
//! with carry propagation via run-length `0xFF` buffering and zero steady-state
//! heap allocations across frames.

#![forbid(unsafe_code)]

/// RFC 6386 §7.2 boolean arithmetic encoder.
#[derive(Default)]
pub struct BoolEncoder {
    /// Active range minus 1 (`127..=254`, initialized to `254`).
    pub(crate) range: u32,
    /// Pending low-value shift register.
    pub(crate) low: u32,
    /// Bit counter (`-16..=-1` in steady state; flush a byte whenever `>= 0`).
    pub(crate) nb_bits: i32,
    /// Number of buffered `0xFF` bytes awaiting carry resolution.
    pub(crate) run: usize,
    /// Output bytes (reused across frames).
    pub(crate) buf: Vec<u8>,
}

impl BoolEncoder {
    pub fn new() -> Self {
        let mut enc = Self::default();
        enc.reset();
        enc
    }

    /// Resets encoder state while retaining allocated output capacity.
    pub fn reset(&mut self) {
        self.range = 254;
        self.low = 0;
        self.nb_bits = -16;
        self.run = 0;
        self.buf.clear();
    }

    /// Ensures output buffer capacity without reallocating if already large enough.
    pub fn reserve(&mut self, additional: usize) {
        self.buf.reserve(additional);
    }

    /// Encodes one boolean with probability `prob / 256` of being `false` (`0`).
    /// Branchless on both `bit` and normalization (`shift == 0` is a no-op when `range >= 127`).
    #[inline(always)]
    pub fn put_bit(&mut self, bit: bool, prob: u8) {
        let split = (self.range * u32::from(prob)) >> 8;
        let sp1 = split + 1;
        if bit {
            self.low += sp1;
            self.range -= sp1;
        } else {
            self.range = split;
        }
        let actual = self.range + 1;
        let shift = actual.leading_zeros() - 24;
        self.range = (actual << shift) - 1;
        self.low <<= shift;
        self.nb_bits += shift as i32;
        if self.nb_bits >= 0 {
            self.flush_byte();
        }
    }

    /// Encodes an equiprobable boolean (`prob = 128`) without multiply or normalization branch.
    #[inline(always)]
    pub fn put_flag(&mut self, bit: bool) {
        let split = self.range >> 1;
        let sp1 = split + 1;
        if bit {
            self.low += sp1;
            self.range -= sp1;
        } else {
            self.range = split;
        }
        let actual = self.range + 1;
        let shift = actual.leading_zeros() - 24;
        self.range = (actual << shift) - 1;
        self.low <<= shift;
        self.nb_bits += shift as i32;
        if self.nb_bits >= 0 {
            self.flush_byte();
        }
    }

    /// Encodes an `n`-bit unsigned literal MSB-first (`prob = 128`).
    #[inline]
    pub fn put_bits(&mut self, val: u32, n: u32) {
        let mut shift = n;
        while shift > 0 {
            shift -= 1;
            self.put_flag(((val >> shift) & 1) != 0);
        }
    }

    /// Encodes an `n`-bit signed magnitude literal (magnitude MSB-first, then sign bit).
    #[inline]
    pub fn put_signed_bits(&mut self, val: i32, n: u32) {
        let mag = val.unsigned_abs();
        self.put_bits(mag, n);
        self.put_flag(val < 0);
    }

    #[inline(always)]
    fn flush_byte(&mut self) {
        let s = (16 + self.nb_bits) as u32;
        let carry = (self.low >> (s + 8)) != 0;
        let byte = ((self.low >> s) & 0xFF) as u8;
        self.low &= (1u32 << s) - 1;
        self.nb_bits -= 8;
        if !carry && byte != 0xFF && self.run == 0 {
            self.buf.push(byte);
        } else {
            self.run = emit_byte_slow(&mut self.buf, self.run, carry, byte);
        }
    }

    /// Flushes all pending arithmetic-coder bits and returns the completed partition slice.
    pub fn finish(&mut self) -> &[u8] {
        // Flush every pending bit in `self.low` (`24 + nb_bits` bits = 1..3 bytes)
        // by feeding equiprobable zero bits until the exact number of bytes have been
        // emitted through `flush_byte` (preserving full carry propagation).
        let total_bits = 24 + self.nb_bits;
        let bytes_to_flush = (((total_bits + 7) / 8).max(1)) as usize;
        let target = self.buf.len() + self.run + bytes_to_flush;
        while self.buf.len() + self.run < target {
            self.put_flag(false);
        }
        if self.run > 0 {
            self.buf.resize(self.buf.len() + self.run, 0xFF);
            self.run = 0;
        }
        &self.buf
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

/// Rare carry / `0xFF`-run handler taking `run` by value so callers keep `run` in a CPU register.
#[cold]
#[inline(never)]
pub(crate) fn emit_byte_slow(buf: &mut Vec<u8>, mut run: usize, carry: bool, byte: u8) -> usize {
    if carry {
        if let Some(last) = buf.last_mut() {
            *last = last.wrapping_add(1);
        }
        if run > 0 {
            buf.resize(buf.len() + run, 0x00);
            run = 0;
        }
    }
    if byte == 0xFF {
        run += 1;
    } else {
        if run > 0 {
            buf.resize(buf.len() + run, 0xFF);
            run = 0;
        }
        buf.push(byte);
    }
    run
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8_bool::BoolDecoder;

    #[test]
    fn roundtrip_extremes_and_random_streams() {
        let mut enc = BoolEncoder::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Test various lengths including 0, 1, 2, 7, 8, 9, 15, 16, 17, 24, 25, 100, 500
        // and extreme probabilities that force long 0xFF carry chains.
        let lengths = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 63, 64, 127, 256, 1024];
        for &len in &lengths {
            for mode in 0..4 {
                enc.reset();
                let mut seq = Vec::with_capacity(len);
                for i in 0..len {
                    let r = next_u64();
                    let (bit, prob) = match mode {
                        0 => ((r & 1) != 0, 128u8),
                        1 => ((r & 1) != 0, ((r >> 8) % 255 + 1) as u8),
                        2 => (i % 17 != 0, 255u8), // heavy 1s at prob=255 -> stresses carry chains
                        _ => (i % 19 == 0, 1u8),   // heavy 0s at prob=1 -> stresses huge shifts
                    };
                    seq.push((bit, prob));
                    enc.put_bit(bit, prob);
                }
                let bytes = enc.finish();
                let mut dec = BoolDecoder::new(bytes);
                for (i, &(expected, prob)) in seq.iter().enumerate() {
                    let got = dec.read_bool(prob);
                    assert_eq!(got, expected, "len={len} mode={mode} bit={i} prob={prob}");
                }
                assert!(!dec.is_eof(), "len={len} mode={mode} hit EOF");
            }
        }
    }

    #[test]
    fn roundtrip_literals_and_signed() {
        let mut enc = BoolEncoder::new();
        enc.put_bits(0x5A, 8);
        enc.put_bits(127, 7);
        enc.put_bits(0, 6);
        enc.put_signed_bits(-7, 4);
        enc.put_signed_bits(7, 4);
        enc.put_signed_bits(0, 4);
        enc.put_signed_bits(-63, 6);
        let bytes = enc.finish();

        let mut dec = BoolDecoder::new(bytes);
        assert_eq!(dec.read_literal(8), 0x5A);
        assert_eq!(dec.read_literal(7), 127);
        assert_eq!(dec.read_literal(6), 0);
        assert_eq!(dec.read_signed_literal(4), -7);
        assert_eq!(dec.read_signed_literal(4), 7);
        assert_eq!(dec.read_signed_literal(4), 0);
        assert_eq!(dec.read_signed_literal(6), -63);
        assert!(!dec.is_eof());
    }
}
