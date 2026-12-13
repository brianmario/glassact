//! RFC 6716 §4.2 + RFC 8251 §5 SILK fixed-point upsampler (8/12/16 kHz -> 48 kHz).
//!
//! For all three SILK internal rates (8, 12, and 16 kHz) targeting 48 kHz API output,
//! RFC 6716 selects `silk_resampler_private_IIR_FIR`: a 2x allpass upsampler
//! (`resampler_private_up2_HQ`) followed by 8-tap polyphase FIR interpolation (`FIR_12`),
//! preceded by the per-rate alignment delay buffer (`delay_matrix_dec`).

#![forbid(unsafe_code)]

use crate::silk::math::{rshift_round, sat16, smlabb, smlawb, smulbb, smulwb, smulww};
use crate::silk::tables::{RESAMPLER_FRAC_FIR_12, RESAMPLER_UP2_HQ_0, RESAMPLER_UP2_HQ_1};

const RESAMPLER_ORDER_FIR_12: usize = 8;
const RESAMPLER_MAX_BATCH_SIZE_MS: usize = 10;
const RESAMPLER_MAX_IN_KHZ: usize = 16;
const RESAMPLER_MAX_BATCH_IN: usize = RESAMPLER_MAX_BATCH_SIZE_MS * RESAMPLER_MAX_IN_KHZ; // 160

#[derive(Clone)]
pub struct SilkResampler {
    s_iir: [i32; 6],
    s_fir: [i16; RESAMPLER_ORDER_FIR_12],
    delay_buf: [i16; RESAMPLER_MAX_IN_KHZ],
    batch_size: usize,
    inv_ratio_q16: i32,
    fs_in_khz: usize,
    fs_out_khz: usize,
    input_delay: usize,
}

impl Default for SilkResampler {
    fn default() -> Self {
        Self {
            s_iir: [0; 6],
            s_fir: [0; RESAMPLER_ORDER_FIR_12],
            delay_buf: [0; RESAMPLER_MAX_IN_KHZ],
            batch_size: 160,
            inv_ratio_q16: 43691,
            fs_in_khz: 16,
            fs_out_khz: 48,
            input_delay: 7,
        }
    }
}

impl SilkResampler {
    /// Initializes/resets resampler state for `fs_in_khz in {8, 12, 16}` -> 48 kHz (`silk_resampler_init`).
    pub fn init_to_48k(&mut self, fs_in_khz: usize) {
        self.s_iir = [0; 6];
        self.s_fir = [0; RESAMPLER_ORDER_FIR_12];
        self.delay_buf = [0; RESAMPLER_MAX_IN_KHZ];
        self.fs_in_khz = fs_in_khz;
        self.fs_out_khz = 48;
        self.batch_size = fs_in_khz * RESAMPLER_MAX_BATCH_SIZE_MS;
        self.input_delay = match fs_in_khz {
            8 => 0,
            12 => 4,
            _ => 7, // 16 kHz
        };

        let fs_in_hz = (fs_in_khz as i32) * 1000;
        let fs_out_hz = 48_000i32;
        let mut inv_ratio_q16 = ((fs_in_hz << 15) / fs_out_hz) << 2;
        while smulww(inv_ratio_q16, fs_out_hz) < (fs_in_hz << 1) {
            inv_ratio_q16 += 1;
        }
        self.inv_ratio_q16 = inv_ratio_q16;
    }

    /// Resamples `input` (`in_len` samples at `fs_in_khz`) into `out` (`in_len * 48 / fs_in_khz` samples at 48 kHz).
    pub fn resample(&mut self, out: &mut [i16], input: &[i16]) {
        let in_len = input.len();
        debug_assert!(in_len >= self.fs_in_khz);
        debug_assert!(self.input_delay <= self.fs_in_khz);

        let n_samples = self.fs_in_khz - self.input_delay;
        self.delay_buf[self.input_delay..self.fs_in_khz].copy_from_slice(&input[..n_samples]);

        let delay_len = self.fs_in_khz;
        let mut delay_copy = [0i16; RESAMPLER_MAX_IN_KHZ];
        delay_copy[..delay_len].copy_from_slice(&self.delay_buf[..delay_len]);

        let out_first = self.private_iir_fir(out, &delay_copy[..delay_len]);
        debug_assert_eq!(out_first, self.fs_out_khz);
        if in_len > self.fs_in_khz {
            let _ = self.private_iir_fir(
                &mut out[self.fs_out_khz..],
                &input[n_samples..n_samples + (in_len - self.fs_in_khz)],
            );
        }

        if self.input_delay > 0 {
            self.delay_buf[..self.input_delay].copy_from_slice(&input[in_len - self.input_delay..in_len]);
        }
    }

    fn private_iir_fir(&mut self, out: &mut [i16], mut input: &[i16]) -> usize {
        // RFC 8251 §5: buffer holds `2 * max_batch_in + RESAMPLER_ORDER_FIR_12` i16 samples.
        let mut buf = [0i16; 2 * RESAMPLER_MAX_BATCH_IN + RESAMPLER_ORDER_FIR_12];
        buf[..RESAMPLER_ORDER_FIR_12].copy_from_slice(&self.s_fir);

        let mut out_pos = 0usize;
        let index_increment_q16 = self.inv_ratio_q16;
        let mut last_n_in = 0usize;

        while !input.is_empty() {
            let n_in = input.len().min(self.batch_size);
            last_n_in = n_in;

            up2_hq(&mut self.s_iir, &mut buf[RESAMPLER_ORDER_FIR_12..], &input[..n_in]);
            let max_index_q16 = (n_in as i32) << 17;
            out_pos += iir_fir_interpol(&mut out[out_pos..], &buf, max_index_q16, index_increment_q16);
            input = &input[n_in..];

            if !input.is_empty() {
                let tail = n_in << 1;
                buf.copy_within(tail..tail + RESAMPLER_ORDER_FIR_12, 0);
            }
        }

        let tail = last_n_in << 1;
        self.s_fir.copy_from_slice(&buf[tail..tail + RESAMPLER_ORDER_FIR_12]);
        out_pos
    }
}

fn up2_hq(s: &mut [i32; 6], out: &mut [i16], input: &[i16]) {
    for (k, &sample) in input.iter().enumerate() {
        let in32 = (((sample as i32) as u32) << 10) as i32;

        // Even output sample: 3 allpass sections.
        let mut y = in32.wrapping_sub(s[0]);
        let mut x = smulwb(y, RESAMPLER_UP2_HQ_0[0] as i32);
        let out32_1 = s[0].wrapping_add(x);
        s[0] = in32.wrapping_add(x);

        y = out32_1.wrapping_sub(s[1]);
        x = smulwb(y, RESAMPLER_UP2_HQ_0[1] as i32);
        let out32_2 = s[1].wrapping_add(x);
        s[1] = out32_1.wrapping_add(x);

        y = out32_2.wrapping_sub(s[2]);
        x = smlawb(y, y, RESAMPLER_UP2_HQ_0[2] as i32);
        let out32_even = s[2].wrapping_add(x);
        s[2] = out32_2.wrapping_add(x);

        out[2 * k] = sat16(rshift_round(out32_even, 10));

        // Odd output sample: 3 allpass sections.
        y = in32.wrapping_sub(s[3]);
        x = smulwb(y, RESAMPLER_UP2_HQ_1[0] as i32);
        let out32_1 = s[3].wrapping_add(x);
        s[3] = in32.wrapping_add(x);

        y = out32_1.wrapping_sub(s[4]);
        x = smulwb(y, RESAMPLER_UP2_HQ_1[1] as i32);
        let out32_2 = s[4].wrapping_add(x);
        s[4] = out32_1.wrapping_add(x);

        y = out32_2.wrapping_sub(s[5]);
        x = smlawb(y, y, RESAMPLER_UP2_HQ_1[2] as i32);
        let out32_odd = s[5].wrapping_add(x);
        s[5] = out32_2.wrapping_add(x);

        out[2 * k + 1] = sat16(rshift_round(out32_odd, 10));
    }
}

fn iir_fir_interpol(out: &mut [i16], buf: &[i16], max_index_q16: i32, index_increment_q16: i32) -> usize {
    let mut count = 0usize;
    let mut index_q16 = 0i32;
    while index_q16 < max_index_q16 {
        let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
        let b = &buf[(index_q16 >> 16) as usize..];
        let f_lo = &RESAMPLER_FRAC_FIR_12[table_index];
        let f_hi = &RESAMPLER_FRAC_FIR_12[11 - table_index];

        let mut res_q15 = smulbb(b[0] as i32, f_lo[0] as i32);
        res_q15 = smlabb(res_q15, b[1] as i32, f_lo[1] as i32);
        res_q15 = smlabb(res_q15, b[2] as i32, f_lo[2] as i32);
        res_q15 = smlabb(res_q15, b[3] as i32, f_lo[3] as i32);
        res_q15 = smlabb(res_q15, b[4] as i32, f_hi[3] as i32);
        res_q15 = smlabb(res_q15, b[5] as i32, f_hi[2] as i32);
        res_q15 = smlabb(res_q15, b[6] as i32, f_hi[1] as i32);
        res_q15 = smlabb(res_q15, b[7] as i32, f_hi[0] as i32);

        out[count] = sat16(rshift_round(res_q15, 15));
        count += 1;
        index_q16 += index_increment_q16;
    }
    count
}
