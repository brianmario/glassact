//! RFC 6716 §4.3.2 & §5.3.3 (plus RFC 8251 §8 energy cap) CELT coarse/fine/finalise
//! band energy quantization and decoding.

#![forbid(unsafe_code)]

use crate::entcode::{RangeDecoder, RangeEncoder};
use crate::laplace::{laplace_decode, laplace_encode};
use crate::math::{celt_exp2, celt_log2};
use crate::rate::MAX_FINE_BITS;
use crate::tables::{BETA_COEF, BETA_INTRA, E_MEANS, E_PROB_MODEL, NB_EBANDS, PRED_COEF, SMALL_ENERGY_ICDF};

/// Converts linear band amplitudes `band_e` to mean-removed log2 band energies (`amp2Log2`).
pub fn amp2_log2(eff_end: usize, end: usize, band_e: &[f32], band_log_e: &mut [f32], channels: usize) {
    for c in 0..channels {
        let base = c * NB_EBANDS;
        for i in 0..eff_end {
            band_log_e[base + i] = celt_log2(band_e[base + i]) - E_MEANS[i];
        }
        for i in eff_end..end {
            band_log_e[base + i] = -14.0;
        }
    }
}

/// Converts log2 band energies to linear amplitudes (`log2Amp`) with RFC 8251 §8 upper cap.
pub fn log2_amp(start: usize, end: usize, e_bands: &mut [f32], old_ebands: &[f32], channels: usize) {
    for c in 0..channels {
        let base = c * NB_EBANDS;
        for i in 0..start {
            e_bands[base + i] = 0.0;
        }
        for i in start..end {
            // RFC 8251 §8: cap log-energy at 32.0 so hostile bitstreams cannot overflow float32.
            let lg = (old_ebands[base + i] + E_MEANS[i]).min(32.0);
            e_bands[base + i] = celt_exp2(lg);
        }
        for i in end..NB_EBANDS {
            e_bands[base + i] = 0.0;
        }
    }
}

fn loss_distortion(e_bands: &[f32], old_ebands: &[f32], start: usize, end: usize, channels: usize) -> f32 {
    let mut dist = 0.0f32;
    for c in 0..channels {
        let base = c * NB_EBANDS;
        for i in start..end {
            let d = e_bands[base + i] - old_ebands[base + i];
            dist += d * d;
        }
    }
    dist.min(200.0)
}

#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy_impl(
    start: usize,
    end: usize,
    e_bands: &[f32],
    old_ebands: &mut [f32],
    budget: i32,
    mut tell: i32,
    prob_model: &[u8; 42],
    error: &mut [f32],
    enc: &mut RangeEncoder<'_>,
    channels: usize,
    lm: usize,
    intra: bool,
    max_decay: f32,
) -> i32 {
    let mut badness = 0i32;
    let mut prev = [0.0f32; 2];

    if tell + 3 <= budget {
        enc.enc_bit_logp(i32::from(intra), 3);
    }
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };

    for i in start..end {
        for (c, prev_c) in prev.iter_mut().enumerate().take(channels) {
            let idx = i + c * NB_EBANDS;
            let x = e_bands[idx];
            let old_e = (-9.0_f32).max(old_ebands[idx]);
            let f = x - coef * old_e - *prev_c;
            let mut qi = (0.5 + f).floor() as i32;
            let decay_bound = (-28.0_f32).max(old_ebands[idx]) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            tell = enc.tell();
            let bits_left = budget - tell - 3 * (channels as i32) * ((end - i) as i32);
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                laplace_encode(
                    enc,
                    &mut qi,
                    (prob_model[pi] as u32) << 7,
                    (prob_model[pi + 1] as u32) << 6,
                );
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                let sym = ((2 * qi) ^ -i32::from(qi < 0)) as usize;
                enc.enc_icdf(sym, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.enc_bit_logp(-qi, 1);
            } else {
                qi = -1;
            }
            error[idx] = f - qi as f32;
            badness += (qi0 - qi).abs();
            let q = qi as f32;
            old_ebands[idx] = coef * old_e + *prev_c + q;
            *prev_c = *prev_c + q - beta * q;
        }
    }
    badness
}

/// Encodes coarse band energies with optional two-pass intra vs inter selection (`quant_coarse_energy`).
#[allow(clippy::too_many_arguments)]
pub fn quant_coarse_energy(
    start: usize,
    end: usize,
    eff_end: usize,
    e_bands: &[f32],
    old_ebands: &mut [f32],
    budget: i32,
    error: &mut [f32],
    enc: &mut RangeEncoder<'_>,
    channels: usize,
    lm: usize,
    nb_available_bytes: i32,
    force_intra: bool,
    delayed_intra: &mut f32,
    mut two_pass: bool,
    loss_rate: i32,
) {
    let mut intra = force_intra
        || (!two_pass
            && *delayed_intra > (2 * channels * (end - start)) as f32
            && nb_available_bytes > ((end - start) * channels) as i32);
    let intra_bias = ((budget as f32) * (*delayed_intra) * (loss_rate as f32) / ((channels * 512) as f32)) as i32;
    let new_distortion = loss_distortion(e_bands, old_ebands, start, eff_end, channels);

    let tell = enc.tell();
    if tell + 3 > budget {
        two_pass = false;
        intra = false;
    }

    let max_decay = 16.0_f32.min(0.125 * (nb_available_bytes as f32));
    let enc_start_state = enc.snapshot();

    let mut old_ebands_intra = [0.0f32; 2 * NB_EBANDS];
    let mut error_intra = [0.0f32; 2 * NB_EBANDS];
    let n_eb = channels * NB_EBANDS;
    old_ebands_intra[..n_eb].copy_from_slice(&old_ebands[..n_eb]);

    let mut badness1 = 0i32;
    if two_pass || intra {
        badness1 = quant_coarse_energy_impl(
            start,
            end,
            e_bands,
            &mut old_ebands_intra[..n_eb],
            budget,
            tell,
            &E_PROB_MODEL[lm][1],
            &mut error_intra[..n_eb],
            enc,
            channels,
            lm,
            true,
            max_decay,
        );
    }

    if !intra {
        let tell_intra = enc.tell_frac();
        let enc_intra_state = enc.snapshot();
        let nstart_bytes = enc_start_state.range_bytes();
        let nintra_bytes = enc.range_bytes();
        let intra_len = nintra_bytes.saturating_sub(nstart_bytes);
        let mut intra_bits = [0u8; 160];
        let mut intra_bits_overflow = [0u8; 0];
        let saved_in_small = intra_len <= intra_bits.len();
        if intra_len > 0 && saved_in_small {
            intra_bits[..intra_len].copy_from_slice(&enc.buffer()[nstart_bytes..nintra_bytes]);
        }
        let _ = &mut intra_bits_overflow;

        enc.restore(enc_start_state);

        let badness2 = quant_coarse_energy_impl(
            start,
            end,
            e_bands,
            old_ebands,
            budget,
            tell,
            &E_PROB_MODEL[lm][0],
            error,
            enc,
            channels,
            lm,
            false,
            max_decay,
        );

        if two_pass && (badness1 < badness2 || (badness1 == badness2 && enc.tell_frac() + intra_bias > tell_intra)) {
            if saved_in_small {
                enc.restore(enc_intra_state);
                if intra_len > 0 {
                    enc.buffer_mut()[nstart_bytes..nintra_bytes].copy_from_slice(&intra_bits[..intra_len]);
                }
                old_ebands[..n_eb].copy_from_slice(&old_ebands_intra[..n_eb]);
                error[..n_eb].copy_from_slice(&error_intra[..n_eb]);
            } else {
                // Extremely rare >160-byte coarse-energy fallback: re-encode intra cleanly.
                enc.restore(enc_start_state);
                let _ = quant_coarse_energy_impl(
                    start,
                    end,
                    e_bands,
                    old_ebands,
                    budget,
                    tell,
                    &E_PROB_MODEL[lm][1],
                    error,
                    enc,
                    channels,
                    lm,
                    true,
                    max_decay,
                );
            }
            intra = true;
        }
    } else {
        old_ebands[..n_eb].copy_from_slice(&old_ebands_intra[..n_eb]);
        error[..n_eb].copy_from_slice(&error_intra[..n_eb]);
    }

    if intra {
        *delayed_intra = new_distortion;
    } else {
        let p = PRED_COEF[lm];
        *delayed_intra = p * p * (*delayed_intra) + new_distortion;
    }
}

/// Encodes fine band energies (`quant_fine_energy`).
#[allow(clippy::too_many_arguments)]
pub fn quant_fine_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    enc: &mut RangeEncoder<'_>,
    channels: usize,
) {
    for (i, &fq) in fine_quant.iter().enumerate().take(end).skip(start) {
        if fq <= 0 {
            continue;
        }
        let frac = 1i32 << fq;
        for c in 0..channels {
            let idx = i + c * NB_EBANDS;
            let q2 = (((error[idx] + 0.5) * (frac as f32)).floor() as i32).clamp(0, frac - 1);
            enc.enc_bits(q2 as u32, fq as u32);
            let offset = (q2 as f32 + 0.5) * ((1 << (14 - fq)) as f32) * (1.0 / 16384.0) - 0.5;
            old_ebands[idx] += offset;
            error[idx] -= offset;
        }
    }
}

/// Encodes final remaining fine energy bits (`quant_energy_finalise`).
#[allow(clippy::too_many_arguments)]
pub fn quant_energy_finalise(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    error: &[f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    enc: &mut RangeEncoder<'_>,
    channels: usize,
) {
    let c_i32 = channels as i32;
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c_i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for c in 0..channels {
                let idx = i + c * NB_EBANDS;
                let q2 = i32::from(error[idx] >= 0.0);
                enc.enc_bits(q2 as u32, 1);
                let offset = (q2 as f32 - 0.5) * ((1 << (14 - fine_quant[i] - 1)) as f32) * (1.0 / 16384.0);
                old_ebands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

/// Decodes coarse band energies (`unquant_coarse_energy`, RFC 6716 §4.3.2.1).
#[allow(clippy::too_many_arguments)]
pub fn unquant_coarse_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    intra: bool,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
    lm: usize,
) {
    let prob_model = &E_PROB_MODEL[lm][usize::from(intra)];
    let mut prev = [0.0f32; 2];
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let budget = (dec.storage() * 8) as i32;

    for i in start..end {
        for (c, prev_c) in prev.iter_mut().enumerate().take(channels) {
            let idx = i + c * NB_EBANDS;
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                laplace_decode(dec, (prob_model[pi] as u32) << 7, (prob_model[pi + 1] as u32) << 6)
            } else if budget - tell >= 2 {
                let sym = dec.dec_icdf(&SMALL_ENERGY_ICDF, 2) as i32;
                (sym >> 1) ^ -(sym & 1)
            } else if budget - tell >= 1 {
                -dec.dec_bit_logp(1)
            } else {
                -1
            };
            let q = qi as f32;
            old_ebands[idx] = (-9.0_f32).max(old_ebands[idx]);
            old_ebands[idx] = coef * old_ebands[idx] + *prev_c + q;
            *prev_c = *prev_c + q - beta * q;
        }
    }
}

/// Decodes fine band energies (`unquant_fine_energy`, RFC 6716 §4.3.2.2).
pub fn unquant_fine_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    for (i, &fq) in fine_quant.iter().enumerate().take(end).skip(start) {
        if fq <= 0 {
            continue;
        }
        for c in 0..channels {
            let idx = i + c * NB_EBANDS;
            let q2 = dec.dec_bits(fq as u32) as i32;
            let offset = (q2 as f32 + 0.5) * ((1 << (14 - fq)) as f32) * (1.0 / 16384.0) - 0.5;
            old_ebands[idx] += offset;
        }
    }
}

/// Decodes final remaining fine energy bits (`unquant_energy_finalise`, RFC 6716 §4.3.2.2).
#[allow(clippy::too_many_arguments)]
pub fn unquant_energy_finalise(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    let c_i32 = channels as i32;
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c_i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for c in 0..channels {
                let idx = i + c * NB_EBANDS;
                let q2 = dec.dec_bits(1) as i32;
                let offset = (q2 as f32 - 0.5) * ((1 << (14 - fine_quant[i] - 1)) as f32) * (1.0 / 16384.0);
                old_ebands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}
