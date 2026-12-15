//! RFC 6716 §4.2 + RFC 8251 §5 SILK fixed-point upsampler (8/12/16 kHz -> 48 kHz).
//!
//! For all three SILK internal rates (8, 12, and 16 kHz) targeting 48 kHz API output,
//! RFC 6716 selects `silk_resampler_private_IIR_FIR`: a 2x allpass upsampler
//! (`resampler_private_up2_HQ`) followed by 8-tap polyphase FIR interpolation (`FIR_12`),
//! preceded by the per-rate alignment delay buffer (`delay_matrix_dec`).

#![forbid(unsafe_code)]

use crate::silk::math::{rshift_round, sat16, smlawb, smulwb, smulww};
use crate::silk::tables::{RESAMPLER_UP2_HQ_0, RESAMPLER_UP2_HQ_1};

const RESAMPLER_ORDER_FIR_12: usize = 8;
const RESAMPLER_MAX_BATCH_SIZE_MS: usize = 10;
const RESAMPLER_MAX_IN_KHZ: usize = 16;
const RESAMPLER_MAX_BATCH_IN: usize = RESAMPLER_MAX_BATCH_SIZE_MS * RESAMPLER_MAX_IN_KHZ; // 160

#[derive(Clone)]
pub struct SilkResampler {
    s_iir: [i32; 6],
    s_fir: [i16; RESAMPLER_ORDER_FIR_12],
    delay_buf: [i16; RESAMPLER_MAX_IN_KHZ],
    scratch_buf: [i16; 2 * RESAMPLER_MAX_BATCH_IN + RESAMPLER_ORDER_FIR_12],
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
            scratch_buf: [0; 2 * RESAMPLER_MAX_BATCH_IN + RESAMPLER_ORDER_FIR_12],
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
        let buf = &mut self.scratch_buf;
        buf[..RESAMPLER_ORDER_FIR_12].copy_from_slice(&self.s_fir);

        let mut out_pos = 0usize;
        let index_increment_q16 = self.inv_ratio_q16;
        let mut last_n_in = 0usize;

        while !input.is_empty() {
            let n_in = input.len().min(self.batch_size);
            last_n_in = n_in;

            up2_hq(
                &mut self.s_iir,
                &mut buf[RESAMPLER_ORDER_FIR_12..RESAMPLER_ORDER_FIR_12 + 2 * n_in],
                &input[..n_in],
            );
            let max_index_q16 = (n_in as i32) << 17;
            out_pos += crate::simd::silk_resampler_fir12(&mut out[out_pos..], buf, max_index_q16, index_increment_q16);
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
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    let c0_0 = RESAMPLER_UP2_HQ_0[0] as i32;
    let c0_1 = RESAMPLER_UP2_HQ_0[1] as i32;
    let c0_2 = RESAMPLER_UP2_HQ_0[2] as i32;
    let c1_0 = RESAMPLER_UP2_HQ_1[0] as i32;
    let c1_1 = RESAMPLER_UP2_HQ_1[1] as i32;
    let c1_2 = RESAMPLER_UP2_HQ_1[2] as i32;

    for (pair, &sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.iter()) {
        let in32 = (((sample as i32) as u32) << 10) as i32;

        // Even output sample: 3 allpass sections.
        let y0 = in32.wrapping_sub(s0);
        let x0 = smulwb(y0, c0_0);
        let o0_1 = s0.wrapping_add(x0);
        s0 = in32.wrapping_add(x0);

        let y1 = o0_1.wrapping_sub(s1);
        let x1 = smulwb(y1, c0_1);
        let o0_2 = s1.wrapping_add(x1);
        s1 = o0_1.wrapping_add(x1);

        let y2 = o0_2.wrapping_sub(s2);
        let x2 = smlawb(y2, y2, c0_2);
        let out32_even = s2.wrapping_add(x2);
        s2 = o0_2.wrapping_add(x2);

        // Odd output sample: 3 independent allpass sections (executes concurrently with Even).
        let z0 = in32.wrapping_sub(s3);
        let w0 = smulwb(z0, c1_0);
        let o1_1 = s3.wrapping_add(w0);
        s3 = in32.wrapping_add(w0);

        let z1 = o1_1.wrapping_sub(s4);
        let w1 = smulwb(z1, c1_1);
        let o1_2 = s4.wrapping_add(w1);
        s4 = o1_1.wrapping_add(w1);

        let z2 = o1_2.wrapping_sub(s5);
        let w2 = smlawb(z2, z2, c1_2);
        let out32_odd = s5.wrapping_add(w2);
        s5 = o1_2.wrapping_add(w2);

        pair[0] = sat16(rshift_round(out32_even, 10));
        pair[1] = sat16(rshift_round(out32_odd, 10));
    }

    s[0] = s0;
    s[1] = s1;
    s[2] = s2;
    s[3] = s3;
    s[4] = s4;
    s[5] = s5;
}
