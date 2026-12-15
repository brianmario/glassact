//! RFC 6716 §4.3.2.1 Laplace-distribution entropy coder for CELT coarse energy.

#![forbid(unsafe_code)]

use crate::entcode::{RangeDecoder, RangeEncoder};

const LAPLACE_LOG_MINP: u32 = 0;
const LAPLACE_MINP: u32 = 1 << LAPLACE_LOG_MINP;
const LAPLACE_NMIN: u32 = 16;

#[inline]
const fn laplace_get_freq1(fs0: u32, decay: u32) -> u32 {
    let ft = 32768 - LAPLACE_MINP * (2 * LAPLACE_NMIN) - fs0;
    (ft * (16384 - decay)) >> 15
}

/// Encodes a signed coarse-energy prediction residual using the RFC 6716 Laplace model.
/// Saturates `*value` if outside representable tail range, matching `ec_laplace_encode`.
pub fn laplace_encode(enc: &mut RangeEncoder<'_>, value: &mut i32, mut fs: u32, decay: u32) {
    let mut fl = 0u32;
    let mut val = *value;
    if val != 0 {
        let s: i32 = if val < 0 { -1 } else { 0 };
        val = (val + s) ^ s;
        fl = fs;
        fs = laplace_get_freq1(fs, decay);
        let mut i = 1i32;
        while fs > 0 && i < val {
            fs *= 2;
            fl += fs + 2 * LAPLACE_MINP;
            fs = (fs * decay) >> 15;
            i += 1;
        }
        if fs == 0 {
            let mut ndi_max = ((32768 - fl + LAPLACE_MINP - 1) >> LAPLACE_LOG_MINP) as i32;
            ndi_max = (ndi_max - s) >> 1;
            let di = (val - i).min(ndi_max - 1);
            fl = fl.wrapping_add(((2 * di + 1 + s) as u32) * LAPLACE_MINP);
            fs = LAPLACE_MINP.min(32768 - fl);
            *value = (i + di + s) ^ s;
        } else {
            fs += LAPLACE_MINP;
            fl += fs & !(s as u32);
        }
        debug_assert!(fl + fs <= 32768);
        debug_assert!(fs > 0);
    }
    enc.encode_bin(fl, fl + fs, 15);
}

/// Decodes a signed coarse-energy prediction residual (`ec_laplace_decode`).
pub fn laplace_decode(dec: &mut RangeDecoder<'_>, mut fs: u32, decay: u32) -> i32 {
    let mut val = 0i32;
    let fm = dec.decode_bin(15);
    let mut fl = 0u32;
    if fm >= fs {
        val += 1;
        fl = fs;
        fs = laplace_get_freq1(fs, decay) + LAPLACE_MINP;
        while fs > LAPLACE_MINP && fm >= fl + 2 * fs {
            fs *= 2;
            fl += fs;
            fs = ((fs - 2 * LAPLACE_MINP) * decay) >> 15;
            fs += LAPLACE_MINP;
            val += 1;
        }
        if fs <= LAPLACE_MINP {
            let di = ((fm - fl) >> (LAPLACE_LOG_MINP + 1)) as i32;
            val += di;
            fl += (2 * di as u32) * LAPLACE_MINP;
        }
        if fm < fl + fs {
            val = -val;
        } else {
            fl += fs;
        }
    }
    debug_assert!(fl < 32768 && fs > 0 && fl <= fm && fm < (fl + fs).min(32768));
    dec.update(fl, (fl + fs).min(32768), 32768);
    val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laplace_roundtrip_wide_range() {
        let mut buf = [0u8; 512];
        let values = [0, 1, -1, 2, -2, 5, -7, 15, -16, 30, -30, 0, 1, -3];
        let params = [
            (61u32 << 7, 90u32 << 6),
            (177u32 << 7, 10u32 << 6),
            (21u32 << 7, 178u32 << 6),
        ];
        let mut encoded = Vec::new();
        let enc_rng;
        {
            let mut enc = RangeEncoder::new(&mut buf, 512);
            for (idx, &v) in values.iter().enumerate() {
                let (fs, decay) = params[idx % params.len()];
                let mut val = v;
                laplace_encode(&mut enc, &mut val, fs, decay);
                encoded.push(val);
            }
            enc_rng = enc.rng();
            enc.done();
        }
        let mut dec = RangeDecoder::new(&buf);
        for (idx, &expected) in encoded.iter().enumerate() {
            let (fs, decay) = params[idx % params.len()];
            assert_eq!(laplace_decode(&mut dec, fs, decay), expected);
        }
        assert_eq!(dec.rng(), enc_rng);
    }
}
