//! Fast LSB-first bitstream writer and RIFF/`VP8L` container framing (RFC 9649).

#![forbid(unsafe_code)]

use crate::{Error, Result};

/// RIFF (12B) + `VP8L` chunk header (8B) prefix length.
pub const RIFF_VP8L_HEADER_LEN: usize = 20;

/// Reusable LSB-first bit writer backed by a grow-only `Vec<u8>` (INV-7).
///
/// Maintains invariant `self.bits < 32` after every call so up to 32 bits can be
/// inserted into the 64-bit accumulator without overflow, and flushes 4 bytes at
/// a time via little-endian `u32` stores.
#[derive(Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
    riff_finalized: bool,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets for writing raw VP8L payload bits (no RIFF header).
    #[inline]
    pub fn reset_raw(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.bits = 0;
        self.riff_finalized = false;
    }

    /// Resets and reserves the 20-byte RIFF/`WEBP`/`VP8L` header so encoded bits
    /// stream directly into the final container buffer without an extra copy.
    #[inline]
    pub fn reset_riff_vp8l(&mut self) {
        self.buf.clear();
        self.buf.resize(RIFF_VP8L_HEADER_LEN, 0);
        self.acc = 0;
        self.bits = 0;
        self.riff_finalized = false;
    }

    /// Ensures the backing buffer has at least `additional` bytes of capacity.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if self.buf.capacity() < self.buf.len() + additional {
            self.buf.reserve(additional);
        }
    }

    /// Total number of bits written so far (excluding the RIFF header if present).
    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.buf.len() * 8 + self.bits as usize
    }

    /// Writes `n` low bits of `val` (`0 <= n <= 32`) in LSB-first order.
    #[inline(always)]
    pub fn put_bits(&mut self, val: u32, n: u32) {
        debug_assert!(n <= 32);
        debug_assert!(self.bits < 32);
        self.acc |= (val as u64) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    /// Writes `n` low bits of `val` (`0 <= n <= 56`) in LSB-first order.
    /// Useful when combining multiple Huffman codes into a single `u64` write.
    #[inline(always)]
    pub fn put_bits64(&mut self, val: u64, n: u32) {
        debug_assert!(n <= 56);
        debug_assert!(self.bits < 32);
        if self.bits + n <= 64 {
            self.acc |= val << self.bits;
            self.bits += n;
            if self.bits >= 32 {
                self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
                self.acc >>= 32;
                self.bits -= 32;
                if self.bits >= 32 {
                    self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
                    self.acc >>= 32;
                    self.bits -= 32;
                }
            }
        } else {
            let lo_bits = 32 - self.bits;
            self.acc |= (val & ((1u64 << lo_bits) - 1)) << self.bits;
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc = val >> lo_bits;
            self.bits = n - lo_bits;
            if self.bits >= 32 {
                self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
                self.acc >>= 32;
                self.bits -= 32;
            }
        }
    }

    /// Flushes remaining buffered bits (0-padded to a byte boundary) and returns raw bytes.
    pub fn finish_raw(&mut self) -> &[u8] {
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc = 0;
            self.bits = 0;
        }
        &self.buf
    }

    /// Flushes remaining bits, patches the 20-byte RIFF/`WEBP`/`VP8L` header (including
    /// the RFC 9649 odd-size pad byte when needed), and returns the complete WebP bytes.
    /// Idempotent if called again before the next `reset_*`.
    pub fn finish_riff_vp8l(&mut self) -> Result<&[u8]> {
        if self.riff_finalized {
            return Ok(&self.buf);
        }
        let _ = self.finish_raw();
        if self.buf.len() < RIFF_VP8L_HEADER_LEN {
            return Err(Error::InvalidBitstream);
        }
        let payload_len = self.buf.len() - RIFF_VP8L_HEADER_LEN;
        let pad = payload_len & 1;
        if pad == 1 {
            self.buf.push(0);
        }
        let riff_size = (4 + 8 + payload_len + pad) as u32;
        self.buf[0..4].copy_from_slice(b"RIFF");
        self.buf[4..8].copy_from_slice(&riff_size.to_le_bytes());
        self.buf[8..12].copy_from_slice(b"WEBP");
        self.buf[12..16].copy_from_slice(b"VP8L");
        self.buf[16..20].copy_from_slice(&(payload_len as u32).to_le_bytes());
        self.riff_finalized = true;
        Ok(&self.buf)
    }
}
