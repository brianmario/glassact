//! RFC 6716 §4.3.3 bit-exact CELT bit allocation (`compute_allocation`,
//! `bits2pulses`, `pulses2bits`, `init_caps`).

#![forbid(unsafe_code)]

use crate::entcode::{BITRES, EntropyCoder};
use crate::tables::{
    BAND_ALLOCATION, CACHE_BITS50, CACHE_CAPS50, CACHE_INDEX50, EBANDS, LOG_N, NB_ALLOC_VECTORS, NB_EBANDS,
};

pub const LOG_MAX_PSEUDO: usize = 6;
pub const MAX_FINE_BITS: i32 = 8;
pub const FINE_OFFSET: i32 = 21;
pub const QTHETA_OFFSET: i32 = 4;
pub const QTHETA_OFFSET_TWOPHASE: i32 = 16;

const ALLOC_STEPS: usize = 6;

const LOG2_FRAC_TABLE: [i32; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

/// Converts pseudo-pulse index `i` to actual PVQ pulse count `K` (`get_pulses`).
#[inline]
pub const fn get_pulses(i: i32) -> i32 {
    if i < 8 { i } else { (8 + (i & 7)) << ((i >> 3) - 1) }
}

const NUM_BITS2PULSES_ROWS: usize = 23;

struct Bits2PulsesTables {
    /// Maps `((lm + 1) * NB_EBANDS + band)` -> compact row index in `0..23`.
    row_for_slot: [u8; 5 * NB_EBANDS],
    /// Direct lookup `table[row][bits.clamp(0, 256)]` matching RFC 6716 `bits2pulses`.
    table: [[u8; 257]; NUM_BITS2PULSES_ROWS],
}

const fn bits2pulses_slow(idx: usize, mut bits: i32) -> u8 {
    let mut lo = 0usize;
    let mut hi = CACHE_BITS50[idx] as usize;
    bits -= 1;
    let mut step = 0usize;
    while step < LOG_MAX_PSEUDO {
        let mid = (lo + hi + 1) >> 1;
        if (CACHE_BITS50[idx + mid] as i32) >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
        step += 1;
    }
    let lo_bits = if lo == 0 { -1 } else { CACHE_BITS50[idx + lo] as i32 };
    if bits - lo_bits <= (CACHE_BITS50[idx + hi] as i32) - bits {
        lo as u8
    } else {
        hi as u8
    }
}

const fn build_bits2pulses_tables() -> Bits2PulsesTables {
    let mut unique_idx = [usize::MAX; NUM_BITS2PULSES_ROWS];
    let mut count = 0usize;
    let mut row_for_slot = [0u8; 5 * NB_EBANDS];
    let mut table = [[0u8; 257]; NUM_BITS2PULSES_ROWS];

    let mut slot = 0usize;
    while slot < 5 * NB_EBANDS {
        let raw = CACHE_INDEX50[slot];
        if raw >= 0 {
            let idx = raw as usize;
            let mut found = usize::MAX;
            let mut r = 0usize;
            while r < count {
                if unique_idx[r] == idx {
                    found = r;
                    break;
                }
                r += 1;
            }
            let row = if found != usize::MAX {
                found
            } else {
                let r = count;
                unique_idx[r] = idx;
                let mut b = 0usize;
                while b <= 256 {
                    table[r][b] = bits2pulses_slow(idx, b as i32);
                    b += 1;
                }
                count += 1;
                r
            };
            row_for_slot[slot] = row as u8;
        }
        slot += 1;
    }
    assert!(count == NUM_BITS2PULSES_ROWS);
    Bits2PulsesTables { row_for_slot, table }
}

static BITS2PULSES_TABLES: Bits2PulsesTables = build_bits2pulses_tables();

/// Finds nearest cached pseudo-pulse count for a given 1/8-bit allocation (`bits2pulses`).
#[inline(always)]
pub fn bits2pulses(band: usize, lm: i32, bits: i32) -> i32 {
    let slot = ((lm + 1) as usize) * NB_EBANDS + band;
    let row = BITS2PULSES_TABLES.row_for_slot[slot] as usize;
    BITS2PULSES_TABLES.table[row][bits.clamp(0, 256) as usize] as i32
}

/// Returns the cached 1/8-bit cost of coding `pulses` pseudo-pulses in `(band, lm)` (`pulses2bits`).
#[inline]
pub fn pulses2bits(band: usize, lm: i32, pulses: i32) -> i32 {
    if pulses == 0 {
        return 0;
    }
    let idx = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + band] as usize;
    (CACHE_BITS50[idx + pulses as usize] as i32) + 1
}

/// Computes maximum usable 1/8-bit allocation per band (`init_caps`, RFC 6716 §4.3.3).
pub fn init_caps(cap: &mut [i32; NB_EBANDS], lm: usize, channels: usize) {
    let base = NB_EBANDS * (2 * lm + channels - 1);
    for (i, slot) in cap.iter_mut().enumerate() {
        let n = (EBANDS[i + 1] - EBANDS[i]) << lm;
        *slot = (((CACHE_CAPS50[base + i] as i32) + 64) * (channels as i32) * (n as i32)) >> 2;
    }
}

/// Outputs of `compute_allocation`.
pub struct AllocationOutput<'a> {
    pub intensity: &'a mut usize,
    pub dual_stereo: &'a mut i32,
    pub balance: &'a mut i32,
    pub pulses: &'a mut [i32; NB_EBANDS],
    pub ebits: &'a mut [i32; NB_EBANDS],
    pub fine_priority: &'a mut [i32; NB_EBANDS],
}

/// RFC 6716 §4.3.3 bit-exact allocation shared identically by encoder and decoder.
#[allow(clippy::too_many_arguments)]
pub fn compute_allocation(
    start: usize,
    end: usize,
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    total_in: i32,
    channels: usize,
    lm: usize,
    ec: &mut EntropyCoder<'_, '_>,
    prev: usize,
    out: AllocationOutput<'_>,
) -> usize {
    let c = channels as i32;
    let mut total = total_in.max(0);
    let mut skip_start = start;

    let skip_rsv = if total >= (1 << BITRES) { 1 << BITRES } else { 0 };
    total -= skip_rsv;

    let mut intensity_rsv = 0i32;
    let mut dual_stereo_rsv = 0i32;
    if channels == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start];
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1 << BITRES) { 1 << BITRES } else { 0 };
            total -= dual_stereo_rsv;
        }
    }

    let mut bits1 = [0i32; NB_EBANDS];
    let mut bits2 = [0i32; NB_EBANDS];
    let mut thresh = [0i32; NB_EBANDS];
    let mut trim_offset = [0i32; NB_EBANDS];

    for j in start..end {
        let n0 = (EBANDS[j + 1] - EBANDS[j]) as i32;
        thresh[j] = (c << BITRES).max((3 * n0) << (lm + BITRES) >> 4);
        trim_offset[j] = (c * n0 * (alloc_trim - 5 - lm as i32) * ((end - j - 1) as i32) * (1 << (lm + BITRES))) >> 6;
        if (n0 << lm) == 1 {
            trim_offset[j] -= c << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = (NB_ALLOC_VECTORS as i32) - 1;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n0 = (EBANDS[j + 1] - EBANDS[j]) as i32;
            let mut bitsj = (c * n0 * (BAND_ALLOCATION[mid as usize][j] as i32)) << lm >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= (c << BITRES) {
                psum += c << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_idx = lo as usize;
    let lo_idx = (lo - 1) as usize;

    for j in start..end {
        let n0 = (EBANDS[j + 1] - EBANDS[j]) as i32;
        let mut bits1j = (c * n0 * (BAND_ALLOCATION[lo_idx][j] as i32)) << lm >> 2;
        let mut bits2j = if hi_idx >= NB_ALLOC_VECTORS {
            cap[j]
        } else {
            (c * n0 * (BAND_ALLOCATION[hi_idx][j] as i32)) << lm >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j]).max(0);
        }
        if lo_idx > 0 {
            bits1j += offsets[j];
        }
        bits2j += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j] = bits1j;
        bits2[j] = bits2j;
    }

    interp_bits2pulses(
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        skip_rsv,
        intensity_rsv,
        dual_stereo_rsv,
        channels,
        lm,
        ec,
        prev,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn interp_bits2pulses(
    start: usize,
    end: usize,
    skip_start: usize,
    bits1: &[i32; NB_EBANDS],
    bits2: &[i32; NB_EBANDS],
    thresh: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    mut total: i32,
    skip_rsv: i32,
    mut intensity_rsv: i32,
    mut dual_stereo_rsv: i32,
    channels: usize,
    lm: usize,
    ec: &mut EntropyCoder<'_, '_>,
    prev: usize,
    out: AllocationOutput<'_>,
) -> usize {
    let c = channels as i32;
    let alloc_floor = c << BITRES;
    let stereo = usize::from(channels > 1);
    let log_m = (lm as i32) << BITRES;

    let mut lo = 0i32;
    let mut hi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut psum = 0i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((lo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        out.pulses[j] = tmp;
        psum += tmp;
    }

    // Band skipping backwards from `end`.
    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let span = (EBANDS[coded_bands] - EBANDS[start]) as i32;
        let mut left = total - psum;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - ((EBANDS[j] - EBANDS[start]) as i32)).max(0);
        let band_width = (EBANDS[coded_bands] - EBANDS[j]) as i32;
        let mut band_bits = out.pulses[j] + percoeff * band_width + rem;

        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            let keep = match ec {
                EntropyCoder::Encode(enc) => {
                    let mult = if j < prev { 7 } else { 9 };
                    if band_bits > ((mult * band_width) << (lm + BITRES) >> 4) {
                        enc.enc_bit_logp(1, 1);
                        true
                    } else {
                        enc.enc_bit_logp(0, 1);
                        false
                    }
                }
                EntropyCoder::Decode(dec) => dec.dec_bit_logp(1) != 0,
            };
            if keep {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= out.pulses[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start];
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            out.pulses[j] = alloc_floor;
        } else {
            out.pulses[j] = 0;
        }
        coded_bands -= 1;
    }

    debug_assert!(coded_bands > start);
    if intensity_rsv > 0 {
        match ec {
            EntropyCoder::Encode(enc) => {
                *out.intensity = (*out.intensity).min(coded_bands);
                enc.enc_uint((*out.intensity - start) as u32, (coded_bands + 1 - start) as u32);
            }
            EntropyCoder::Decode(dec) => {
                *out.intensity = start + dec.dec_uint((coded_bands + 1 - start) as u32) as usize;
            }
        }
    } else {
        *out.intensity = 0;
    }

    if *out.intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        match ec {
            EntropyCoder::Encode(enc) => enc.enc_bit_logp(*out.dual_stereo, 1),
            EntropyCoder::Decode(dec) => *out.dual_stereo = dec.dec_bit_logp(1),
        }
    } else {
        *out.dual_stereo = 0;
    }

    // Allocate remaining bits across coded bands.
    let span = (EBANDS[coded_bands] - EBANDS[start]) as i32;
    let mut left = total - psum;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in start..coded_bands {
        out.pulses[j] += percoeff * ((EBANDS[j + 1] - EBANDS[j]) as i32);
    }
    for j in start..coded_bands {
        let tmp = left.min((EBANDS[j + 1] - EBANDS[j]) as i32);
        out.pulses[j] += tmp;
        left -= tmp;
    }

    // Split per-band allocation between fine energy (`ebits`) and PVQ shape (`pulses`).
    let mut balance = 0i32;
    for j in start..coded_bands {
        let n0 = (EBANDS[j + 1] - EBANDS[j]) as i32;
        let n = n0 << lm;
        out.pulses[j] += balance;
        let mut excess;

        if n > 1 {
            excess = (out.pulses[j] - cap[j]).max(0);
            out.pulses[j] -= excess;

            let extra_dof = i32::from(channels == 2 && n > 2 && *out.dual_stereo == 0 && j < *out.intensity);
            let den = c * n + extra_dof;
            let nc_log_n = den * (LOG_N[j] + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if out.pulses[j] + offset < ((den * 2) << BITRES) {
                offset += nc_log_n >> 2;
            } else if out.pulses[j] + offset < ((den * 3) << BITRES) {
                offset += nc_log_n >> 3;
            }

            let mut eb = ((out.pulses[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if c * eb > (out.pulses[j] >> BITRES) {
                eb = out.pulses[j] >> stereo >> BITRES;
            }
            eb = eb.min(MAX_FINE_BITS);
            out.ebits[j] = eb;
            out.fine_priority[j] = i32::from(eb * (den << BITRES) >= out.pulses[j] + offset);
            out.pulses[j] -= (c * eb) << BITRES;
        } else {
            excess = (out.pulses[j] - (c << BITRES)).max(0);
            out.pulses[j] -= excess;
            out.ebits[j] = 0;
            out.fine_priority[j] = 1;
        }

        if excess > 0 {
            let extra_fine = (excess >> (stereo + BITRES)).min(MAX_FINE_BITS - out.ebits[j]);
            out.ebits[j] += extra_fine;
            let extra_bits = (extra_fine * c) << BITRES;
            out.fine_priority[j] = i32::from(extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    *out.balance = balance;

    // Skipped bands use all their remaining bits for fine energy.
    for j in coded_bands..end {
        out.ebits[j] = out.pulses[j] >> stereo >> BITRES;
        out.pulses[j] = 0;
        out.fine_priority[j] = i32::from(out.ebits[j] < 1);
    }

    coded_bands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits2pulses_table_matches_binary_search() {
        for lm in -1..=3 {
            for band in 0..NB_EBANDS {
                let raw = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + band];
                if raw < 0 {
                    continue;
                }
                let idx = raw as usize;
                for bits in -32..=320 {
                    assert_eq!(
                        bits2pulses(band, lm, bits),
                        bits2pulses_slow(idx, bits) as i32,
                        "bits2pulses mismatch band={band} lm={lm} bits={bits}"
                    );
                }
            }
        }
    }
}
