//! RFC 6716 §4.1 and §5.1 bit-exact range coder (decoder + encoder) with
//! backward-packed raw bits and 1/8-bit `tell_frac` tracking.

#![forbid(unsafe_code)]

use crate::math::ec_ilog;

/// Fractional bit resolution (`BITRES = 3` -> 1/8-bit units).
pub const BITRES: usize = 3;

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1u32 << EC_SYM_BITS) - 1;
const EC_CODE_SHIFT: u32 = EC_CODE_BITS - EC_SYM_BITS - 1; // 23
const EC_CODE_TOP: u32 = 1u32 << (EC_CODE_BITS - 1); // 0x8000_0000
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS; // 0x0080_0000
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;

/// Exact 64-bit ceiling reciprocals `ceil(2^64 / d)` for `d in 2..=256`.
/// For any `x: u32` and `d in 2..=256`, `((x as u128 * UDIV256_RECIP[d] as u128) >> 64) as u32 == x / d`.
const UDIV256_RECIP: [u64; 257] = {
    let mut t = [0u64; 257];
    let mut d = 2usize;
    while d <= 256 {
        t[d] = (1u128 << 64).div_ceil(d as u128) as u64;
        d += 1;
    }
    t
};

#[inline(always)]
fn udiv_le_256(x: u32, d: u32) -> u32 {
    debug_assert!((2..=256).contains(&d));
    (((x as u128) * (UDIV256_RECIP[d as usize] as u128)) >> 64) as u32
} // 7
const EC_UINT_BITS: u32 = 8;
const EC_WINDOW_SIZE: u32 = 32;

/// RFC 6716 §4.1 range decoder over a borrowed frame buffer.
#[derive(Clone)]
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    storage: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}

impl<'a> RangeDecoder<'a> {
    /// Initializes a range decoder over `buf` (RFC 6716 §4.1.1).
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1 - ((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS) as i32,
            offs: 0,
            rng: 1u32 << EC_CODE_EXTRA,
            val: 0,
            ext: 0,
            rem: 0,
            error: false,
        };
        let b0 = dec.read_byte() as i32;
        dec.rem = b0;
        dec.val = dec.rng - 1 - ((b0 as u32) >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    #[inline]
    pub fn storage(&self) -> usize {
        self.storage
    }

    /// Shrinks effective storage (used by Hybrid redundancy framing in RFC 6716 §4.5.1.3).
    #[inline]
    pub fn shrink_storage(&mut self, new_storage: usize) {
        self.storage = new_storage.min(self.buf.len());
    }

    #[inline]
    pub fn rng(&self) -> u32 {
        self.rng
    }

    #[inline]
    pub fn error(&self) -> bool {
        self.error
    }

    #[inline]
    pub fn set_nbits_total(&mut self, nbits_total: i32) {
        self.nbits_total = nbits_total;
    }

    #[inline]
    pub fn nbits_total(&self) -> i32 {
        self.nbits_total
    }

    #[inline]
    fn read_byte(&mut self) -> u8 {
        if self.offs < self.storage {
            let b = self.buf[self.offs];
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u8 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs]
        } else {
            0
        }
    }

    #[inline(always)]
    fn normalize(&mut self) {
        if self.rng <= EC_CODE_BOT {
            self.normalize_cold();
        }
    }

    #[cold]
    #[inline(never)]
    fn normalize_cold(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS as i32;
            self.rng <<= EC_SYM_BITS;
            let prev_rem = self.rem as u32;
            let next = self.read_byte() as u32;
            self.rem = next as i32;
            let sym = ((prev_rem << EC_SYM_BITS) | next) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.val = ((self.val << EC_SYM_BITS).wrapping_add(EC_SYM_MAX & !sym)) & (EC_CODE_TOP - 1);
        }
    }

    /// Whole-bit upper bound on bits consumed so far (`ec_tell`, RFC 6716 §4.1.6.1).
    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng) as i32
    }

    /// Fractional (1/8-bit) upper bound on bits consumed so far (`ec_tell_frac`, RFC 6716 §4.1.6.2).
    #[inline]
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        debug_assert!(ft > 0);
        self.ext = self.rng / ft;
        let s = self.val / self.ext;
        ft - (s + 1).min(ft)
    }

    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        self.ext = self.rng >> bits;
        let s = self.val / self.ext;
        let ft = 1u32 << bits;
        ft - (s + 1).min(ft)
    }

    #[inline]
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let s = self.ext.wrapping_mul(ft - fh);
        self.val = self.val.wrapping_sub(s);
        self.rng = if fl > 0 {
            self.ext.wrapping_mul(fh - fl)
        } else {
            self.rng.wrapping_sub(s)
        };
        self.normalize();
    }

    /// Decodes a binary symbol with `P(1) = 1 / 2^logp` (`ec_dec_bit_logp`).
    #[inline]
    pub fn dec_bit_logp(&mut self, logp: u32) -> i32 {
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = d < s;
        if !ret {
            self.val = d - s;
        }
        self.rng = if ret { s } else { r - s };
        self.normalize();
        i32::from(ret)
    }

    /// Decodes a binary symbol from a 2-entry `[p0, 0]` iCDF table with `ftb = 8`.
    #[inline(always)]
    pub fn dec_bit_prob(&mut self, p0: u8) -> usize {
        let r = self.rng;
        let d = self.val;
        let s = (r >> 8).wrapping_mul(p0 as u32);
        if d >= s {
            self.val = d - s;
            self.rng = r - s;
            self.normalize();
            0
        } else {
            self.rng = s;
            self.normalize();
            1
        }
    }

    /// Decodes a symbol from an inverse CDF table (`ec_dec_icdf`).
    #[inline]
    pub fn dec_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let mut s = self.rng;
        let d = self.val;
        let r = s >> ftb;
        let mut ret = 0usize;
        let mut t = s;
        for (idx, &v) in icdf.iter().enumerate() {
            t = s;
            s = r.wrapping_mul(v as u32);
            if d >= s {
                ret = idx;
                break;
            }
        }
        self.val = d - s;
        self.rng = t - s;
        self.normalize();
        ret
    }

    /// Reads `bits` raw bits packed backwards from the end of the frame (`ec_dec_bits`).
    #[inline]
    pub fn dec_bits(&mut self, bits: u32) -> u32 {
        debug_assert!(bits > 0 && bits <= 25);
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if available < bits {
            loop {
                window |= (self.read_byte_from_end() as u32) << available;
                available += EC_SYM_BITS;
                if available > EC_WINDOW_SIZE - EC_SYM_BITS {
                    break;
                }
            }
        }
        let ret = window & ((1u32 << bits) - 1);
        window >>= bits;
        available -= bits;
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits as i32;
        ret
    }

    /// Decodes a uniform integer in `0..ft` (`ec_dec_uint`, RFC 6716 §4.1.5).
    #[inline]
    pub fn dec_uint(&mut self, ft: u32) -> u32 {
        debug_assert!(ft > 1);
        let ft_m1 = ft - 1;
        let ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS {
            let extra = ftb - EC_UINT_BITS;
            let top_ft = (ft_m1 >> extra) + 1;
            let ext = udiv_le_256(self.rng, top_ft);
            self.ext = ext;
            let s = top_ft - (self.val / ext + 1).min(top_ft);
            self.update(s, s + 1, top_ft);
            let t = (s << extra) | self.dec_bits(extra);
            if t <= ft_m1 {
                t
            } else {
                self.error = true;
                ft_m1
            }
        } else {
            let ext = udiv_le_256(self.rng, ft);
            self.ext = ext;
            let s = ft - (self.val / ext + 1).min(ft);
            self.update(s, s + 1, ft);
            s
        }
    }
}

/// Snapshot of range encoder state (excluding output bytes) for two-pass coarse energy trials.
#[derive(Clone, Copy)]
pub struct RangeEncoderState {
    storage: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}

impl RangeEncoderState {
    #[inline(always)]
    pub fn range_bytes(&self) -> usize {
        self.offs
    }
}

/// RFC 6716 §5.1 range encoder writing into a caller-supplied output slice.
pub struct RangeEncoder<'a> {
    buf: &'a mut [u8],
    storage: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}

impl<'a> RangeEncoder<'a> {
    pub fn new(buf: &'a mut [u8], size: usize) -> Self {
        let storage = size.min(buf.len());
        Self {
            buf,
            storage,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1) as i32,
            offs: 0,
            rng: EC_CODE_TOP,
            val: 0,
            ext: 0,
            rem: -1,
            error: false,
        }
    }

    #[inline]
    pub fn snapshot(&self) -> RangeEncoderState {
        RangeEncoderState {
            storage: self.storage,
            end_offs: self.end_offs,
            end_window: self.end_window,
            nend_bits: self.nend_bits,
            nbits_total: self.nbits_total,
            offs: self.offs,
            rng: self.rng,
            val: self.val,
            ext: self.ext,
            rem: self.rem,
            error: self.error,
        }
    }

    #[inline]
    pub fn restore(&mut self, state: RangeEncoderState) {
        self.storage = state.storage;
        self.end_offs = state.end_offs;
        self.end_window = state.end_window;
        self.nend_bits = state.nend_bits;
        self.nbits_total = state.nbits_total;
        self.offs = state.offs;
        self.rng = state.rng;
        self.val = state.val;
        self.ext = state.ext;
        self.rem = state.rem;
        self.error = state.error;
    }

    #[inline]
    pub fn range_bytes(&self) -> usize {
        self.offs
    }

    #[inline]
    pub fn buffer(&self) -> &[u8] {
        &self.buf[..self.storage]
    }

    #[inline]
    pub fn buffer_mut(&mut self) -> &mut [u8] {
        &mut self.buf[..self.storage]
    }

    #[inline]
    pub fn storage(&self) -> usize {
        self.storage
    }

    #[inline]
    pub fn rng(&self) -> u32 {
        self.rng
    }

    #[inline]
    pub fn error(&self) -> bool {
        self.error
    }

    #[inline]
    pub fn nbits_total(&self) -> i32 {
        self.nbits_total
    }

    #[inline]
    pub fn set_nbits_total(&mut self, nbits_total: i32) {
        self.nbits_total = nbits_total;
    }

    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng) as i32
    }

    #[inline]
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    #[inline]
    fn write_byte(&mut self, value: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        self.buf[self.offs] = value as u8;
        self.offs += 1;
        false
    }

    #[inline]
    fn write_byte_at_end(&mut self, value: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        self.end_offs += 1;
        self.buf[self.storage - self.end_offs] = value as u8;
        false
    }

    #[inline]
    fn carry_out(&mut self, c: i32) {
        if c as u32 != EC_SYM_MAX {
            let carry = (c >> EC_SYM_BITS) as u32;
            if self.rem >= 0 {
                self.error |= self.write_byte((self.rem as u32).wrapping_add(carry));
            }
            if self.ext > 0 {
                let sym = (EC_SYM_MAX + carry) & EC_SYM_MAX;
                while self.ext > 0 {
                    self.error |= self.write_byte(sym);
                    self.ext -= 1;
                }
            }
            self.rem = (c as u32 & EC_SYM_MAX) as i32;
        } else {
            self.ext += 1;
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS as i32;
        }
    }

    #[inline]
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        debug_assert!(fl < fh && fh <= ft);
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r.wrapping_mul(ft - fl));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft - fh));
        }
        self.normalize();
    }

    #[inline]
    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        let ft = 1u32 << bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r.wrapping_mul(ft - fl));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft - fh));
        }
        self.normalize();
    }

    #[inline]
    pub fn enc_bit_logp(&mut self, val: i32, logp: u32) {
        let r = self.rng;
        let l = self.val;
        let s = r >> logp;
        let r_sub = r - s;
        if val != 0 {
            self.val = l.wrapping_add(r_sub);
            self.rng = s;
        } else {
            self.rng = r_sub;
        }
        self.normalize();
    }

    #[inline]
    pub fn enc_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            let prev = icdf[s - 1] as u32;
            let cur = icdf[s] as u32;
            self.val = self.val.wrapping_add(self.rng - r.wrapping_mul(prev));
            self.rng = r.wrapping_mul(prev - cur);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(icdf[0] as u32));
        }
        self.normalize();
    }

    #[inline]
    pub fn enc_bits(&mut self, fl: u32, bits: u32) {
        debug_assert!(bits > 0 && bits <= 25);
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits > EC_WINDOW_SIZE {
            loop {
                self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS;
                if used < EC_SYM_BITS {
                    break;
                }
            }
        }
        window |= fl << used;
        used += bits;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    #[inline]
    fn encode_unit_le_256(&mut self, fl: u32, ft: u32) {
        let r = udiv_le_256(self.rng, ft);
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r.wrapping_mul(ft - fl));
            self.rng = r;
        } else {
            self.rng -= r.wrapping_mul(ft - 1);
        }
        self.normalize();
    }

    #[inline]
    pub fn enc_uint(&mut self, fl: u32, ft: u32) {
        debug_assert!(ft > 1 && fl < ft);
        let ft_m1 = ft - 1;
        let ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS {
            let extra = ftb - EC_UINT_BITS;
            let top_ft = (ft_m1 >> extra) + 1;
            let top_fl = fl >> extra;
            self.encode_unit_le_256(top_fl, top_ft);
            self.enc_bits(fl & ((1u32 << extra) - 1), extra);
        } else {
            self.encode_unit_le_256(fl, ft);
        }
    }

    /// Shrinks the target frame size, moving any already-written raw-bit bytes down (`ec_enc_shrink`).
    #[inline]
    pub fn shrink(&mut self, new_size: usize) {
        debug_assert!(new_size <= self.storage);
        if new_size >= self.storage {
            return;
        }
        if self.offs + self.end_offs > new_size {
            self.error = true;
            return;
        }
        let src_start = self.storage - self.end_offs;
        let dst_start = new_size - self.end_offs;
        self.buf.copy_within(src_start..self.storage, dst_start);
        self.storage = new_size;
    }

    /// Finalizes the range coder and merges trailing raw bits (`ec_enc_done`, RFC 6716 §5.1.5).
    pub fn done(&mut self) {
        let mut l = (EC_CODE_BITS - ec_ilog(self.rng)) as i32;
        let mut msk = (EC_CODE_TOP - 1) >> (l as u32);
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS as i32;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS {
            self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        if !self.error {
            let clear_end = self.storage.saturating_sub(self.end_offs);
            if self.offs < clear_end {
                self.buf[self.offs..clear_end].fill(0);
            }
            if used > 0 {
                if self.end_offs >= self.storage {
                    self.error = true;
                } else {
                    let rem_bits = (-l) as u32;
                    if self.offs + self.end_offs >= self.storage && rem_bits < used {
                        window &= (1u32 << rem_bits) - 1;
                        self.error = true;
                    }
                    self.buf[self.storage - self.end_offs - 1] |= window as u8;
                }
            }
        }
    }
}

const TELL_FRAC_CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];

#[inline(always)]
fn tell_frac_impl(nbits_total: i32, rng: u32) -> i32 {
    let l = ec_ilog(rng);
    let r = rng >> (l - 16);
    let b = (r >> 12) - 8;
    let frac = b + u32::from(r > TELL_FRAC_CORRECTION[b as usize]);
    (nbits_total << BITRES) - ((l << BITRES) + frac) as i32
}

/// Shared trait so bit allocation (`compute_allocation`) and band coding
/// (`quant_all_bands`) can share exact encoder/decoder range-coder operations.
pub enum EntropyCoder<'a, 'b> {
    Encode(&'a mut RangeEncoder<'b>),
    Decode(&'a mut RangeDecoder<'b>),
}

impl EntropyCoder<'_, '_> {
    #[inline]
    pub fn is_encode(&self) -> bool {
        matches!(self, Self::Encode(_))
    }

    #[inline]
    pub fn tell_frac(&self) -> i32 {
        match self {
            Self::Encode(e) => e.tell_frac(),
            Self::Decode(d) => d.tell_frac(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_mixed_symbols_and_raw_bits_matches_rng() {
        let mut buf = [0u8; 256];
        let icdf: [u8; 4] = [25, 23, 2, 0];
        let enc_rng;
        let enc_tell;
        let enc_tell_frac;
        {
            let mut enc = RangeEncoder::new(&mut buf, 128);
            assert_eq!(enc.tell(), 1);
            enc.enc_bit_logp(0, 15);
            enc.enc_bit_logp(1, 1);
            enc.enc_uint(5, 6);
            enc.enc_bits(0x13, 5);
            enc.enc_icdf(2, &icdf, 5);
            enc.enc_uint(123_456, 500_000);
            enc.enc_bits(0b101011, 6);
            enc.encode(3, 7, 19);
            enc.shrink(64);
            enc_rng = enc.rng();
            enc_tell = enc.tell();
            enc_tell_frac = enc.tell_frac();
            enc.done();
            assert!(!enc.error());
        }

        let mut dec = RangeDecoder::new(&buf[..64]);
        assert_eq!(dec.tell(), 1);
        assert_eq!(dec.dec_bit_logp(15), 0);
        assert_eq!(dec.dec_bit_logp(1), 1);
        assert_eq!(dec.dec_uint(6), 5);
        assert_eq!(dec.dec_bits(5), 0x13);
        assert_eq!(dec.dec_icdf(&icdf, 5), 2);
        assert_eq!(dec.dec_uint(500_000), 123_456);
        assert_eq!(dec.dec_bits(6), 0b101011);
        let sym = dec.decode(19);
        assert!((3..7).contains(&sym));
        dec.update(3, 7, 19);
        assert_eq!(dec.rng(), enc_rng);
        assert_eq!(dec.tell(), enc_tell);
        assert_eq!(dec.tell_frac(), enc_tell_frac);
        assert!(!dec.error());
    }

    #[test]
    fn tell_frac_table_and_udiv_recip_are_exact() {
        for r in 32768u32..=65535u32 {
            let rng = r << 15;
            let mut l = ec_ilog(rng) as i32;
            let mut rr = rng >> ((l - 16) as u32);
            for _ in 0..BITRES {
                rr = (rr * rr) >> 15;
                let b = (rr >> 16) as i32;
                l = (l << 1) | b;
                rr >>= b as u32;
            }
            let expected = (100 << BITRES) - l;
            assert_eq!(tell_frac_impl(100, rng), expected, "tell_frac mismatch r={r}");
        }
        for d in 2u32..=256u32 {
            for &x in &[
                0u32,
                1,
                d - 1,
                d,
                d + 1,
                0x7FFF_FFFF,
                0x8000_0000,
                u32::MAX - 1,
                u32::MAX,
            ] {
                assert_eq!(udiv_le_256(x, d), x / d, "udiv_le_256 mismatch x={x} d={d}");
            }
        }
    }
}
