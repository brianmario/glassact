//! RFC 6716 §4.2 + RFC 8251 SILK decoder (`dec_API.c`, `init_decoder.c`, `decoder_set_fs.c`,
//! `decode_frame.c`, `decode_indices.c`, `decode_pulses.c`, `decode_parameters.c`, `decode_core.c`,
//! `shell_coder.c`, `code_signs.c`, `gain_quant.c`, `decode_pitch.c`, `stereo_decode_pred.c`,
//! `stereo_MS_to_LR.c`).

#![forbid(unsafe_code)]

use crate::entcode::RangeDecoder;
use crate::silk::math::{
    bwexpander, div32_var_q, inverse32_var_q, log2lin, lpc_analysis_filter, rshift_round, sat16, silk_rand, smlabb,
    smlawb, smulbb, smulwb, smulww,
};
use crate::silk::nlsf::{nlsf_decode, nlsf_unpack, nlsf2a};
use crate::silk::plc::{SilkCngState, SilkPlcState, cng_reset, plc_reset, silk_cng, silk_plc, silk_plc_glue_frames};
use crate::silk::resampler::SilkResampler;
use crate::silk::tables::{
    BWE_AFTER_LOSS_Q16, CB_LAGS_STAGE2, CB_LAGS_STAGE2_10_MS, CB_LAGS_STAGE3, CB_LAGS_STAGE3_10_MS, CODE_CONDITIONALLY,
    CODE_INDEPENDENTLY, CODE_INDEPENDENTLY_NO_LTP_SCALING, DELTA_GAIN_ICDF, GAIN_ICDF, LBRR_FLAGS_ICDF_PTR,
    LOG2_SHELL_CODEC_FRAME_LENGTH, LSB_ICDF, LTP_GAIN_ICDF_PTRS, LTP_MEM_LENGTH_MS, LTP_ORDER, LTP_PER_INDEX_ICDF,
    LTP_SCALE_ICDF, LTP_SCALES_TABLE_Q14, LTP_VQ_PTRS_Q7, MAX_API_FS_KHZ, MAX_DELTA_GAIN_QUANT, MAX_FRAME_LENGTH,
    MAX_FRAME_LENGTH_MS, MAX_FRAMES_PER_PACKET, MAX_FS_KHZ, MAX_LPC_ORDER, MAX_NB_SHELL_BLOCKS, MAX_NB_SUBFR,
    MAX_PULSES, MAX_QGAIN_DB, MAX_SUB_FRAME_LENGTH, MIN_DELTA_GAIN_QUANT, MIN_LPC_ORDER, MIN_QGAIN_DB, N_LEVELS_QGAIN,
    N_RATE_LEVELS, NLSF_CB_NB_MB, NLSF_CB_WB, NLSF_EXT_ICDF, NLSF_INTERPOLATION_FACTOR_ICDF, NLSF_QUANT_MAX_AMPLITUDE,
    NlsfCodebook, PE_MAX_LAG_MS, PE_MIN_LAG_MS, PITCH_CONTOUR_10_MS_ICDF, PITCH_CONTOUR_10_MS_NB_ICDF,
    PITCH_CONTOUR_ICDF, PITCH_CONTOUR_NB_ICDF, PITCH_DELTA_ICDF, PITCH_LAG_ICDF, PULSES_PER_BLOCK_ICDF,
    QUANT_LEVEL_ADJUST_Q10, QUANTIZATION_OFFSETS_Q10, RATE_LEVELS_ICDF, SHELL_CODE_TABLE_OFFSETS, SHELL_CODE_TABLE0,
    SHELL_CODE_TABLE1, SHELL_CODE_TABLE2, SHELL_CODE_TABLE3, SHELL_CODEC_FRAME_LENGTH, SIGN_ICDF, STEREO_INTERP_LEN_MS,
    STEREO_ONLY_CODE_MID_ICDF, STEREO_PRED_JOINT_ICDF, STEREO_PRED_QUANT_Q13, STEREO_QUANT_SUB_STEPS,
    SUB_FRAME_LENGTH_MS, TYPE_NO_VOICE_ACTIVITY, TYPE_OFFSET_NO_VAD_ICDF, TYPE_OFFSET_VAD_ICDF, TYPE_VOICED,
    UNIFORM3_ICDF, UNIFORM4_ICDF, UNIFORM5_ICDF, UNIFORM6_ICDF, UNIFORM8_ICDF,
};
use crate::{Error, Result};

const GAIN_OFFSET: i32 = (MIN_QGAIN_DB * 128) / 6 + 16 * 128;
const GAIN_INV_SCALE_Q16: i32 = (65536 * (((MAX_QGAIN_DB - MIN_QGAIN_DB) * 128) / 6)) / (N_LEVELS_QGAIN - 1);

pub const FLAG_DECODE_NORMAL: i32 = 0;
pub const FLAG_PACKET_LOST: i32 = 1;
pub const FLAG_DECODE_LBRR: i32 = 2;

#[derive(Clone, Default)]
pub struct SideInfoIndices {
    pub gains_indices: [i8; MAX_NB_SUBFR],
    pub ltp_index: [i8; MAX_NB_SUBFR],
    pub nlsf_indices: [i8; MAX_LPC_ORDER + 1],
    pub lag_index: i16,
    pub contour_index: i8,
    pub signal_type: i32,
    pub quant_offset_type: i32,
    pub nlsf_interp_coef_q2: i8,
    pub per_index: i8,
    pub ltp_scale_index: i8,
    pub seed: i8,
}

#[derive(Clone)]
pub struct SilkDecoderControl {
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub gains_q16: [i32; MAX_NB_SUBFR],
    pub pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    pub ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale_q14: i32,
}

impl Default for SilkDecoderControl {
    fn default() -> Self {
        Self {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        }
    }
}

#[derive(Clone, Default)]
struct StereoDecState {
    pred_prev_q13: [i16; 2],
    s_mid: [i16; 2],
    s_side: [i16; 2],
}

#[derive(Clone)]
pub struct SilkChannelState {
    pub prev_gain_q16: i32,
    pub exc_q14: [i32; MAX_FRAME_LENGTH],
    pub s_lpc_q14_buf: [i32; MAX_LPC_ORDER],
    pub out_buf: [i16; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
    pub lag_prev: i32,
    pub last_gain_index: i8,
    pub fs_khz: usize,
    pub fs_api_hz: usize,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub lpc_order: usize,
    pub prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub first_frame_after_reset: bool,
    pub pitch_lag_low_bits_icdf: &'static [u8],
    pub pitch_contour_icdf: &'static [u8],
    pub n_frames_decoded: usize,
    pub n_frames_per_packet: usize,
    pub ec_prev_signal_type: i32,
    pub ec_prev_lag_index: i16,
    pub vad_flags: [i32; MAX_FRAMES_PER_PACKET],
    pub lbrr_flag: i32,
    pub lbrr_flags: [i32; MAX_FRAMES_PER_PACKET],
    pub resampler: SilkResampler,
    pub nlsf_cb: &'static NlsfCodebook,
    pub indices: SideInfoIndices,
    pub cng: SilkCngState,
    pub loss_cnt: usize,
    pub prev_signal_type: i32,
    pub plc: SilkPlcState,
}

impl Default for SilkChannelState {
    fn default() -> Self {
        let mut st = Self {
            prev_gain_q16: 65536,
            exc_q14: [0; MAX_FRAME_LENGTH],
            s_lpc_q14_buf: [0; MAX_LPC_ORDER],
            out_buf: [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
            lag_prev: 0,
            last_gain_index: 0,
            fs_khz: 0,
            fs_api_hz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 0,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            first_frame_after_reset: true,
            pitch_lag_low_bits_icdf: &UNIFORM8_ICDF,
            pitch_contour_icdf: &PITCH_CONTOUR_ICDF,
            n_frames_decoded: 0,
            n_frames_per_packet: 0,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            vad_flags: [0; MAX_FRAMES_PER_PACKET],
            lbrr_flag: 0,
            lbrr_flags: [0; MAX_FRAMES_PER_PACKET],
            resampler: SilkResampler::default(),
            nlsf_cb: &NLSF_CB_WB,
            indices: SideInfoIndices::default(),
            cng: SilkCngState::default(),
            loss_cnt: 0,
            prev_signal_type: TYPE_NO_VOICE_ACTIVITY,
            plc: SilkPlcState::default(),
        };
        st.init();
        st
    }
}

impl SilkChannelState {
    pub fn init(&mut self) {
        self.prev_gain_q16 = 65536;
        self.exc_q14.fill(0);
        self.s_lpc_q14_buf.fill(0);
        self.out_buf.fill(0);
        self.lag_prev = 0;
        self.last_gain_index = 0;
        self.fs_khz = 0;
        self.fs_api_hz = 0;
        self.nb_subfr = 0;
        self.frame_length = 0;
        self.subfr_length = 0;
        self.ltp_mem_length = 0;
        self.lpc_order = 0;
        self.prev_nlsf_q15.fill(0);
        self.first_frame_after_reset = true;
        self.pitch_lag_low_bits_icdf = &UNIFORM8_ICDF;
        self.pitch_contour_icdf = &PITCH_CONTOUR_ICDF;
        self.n_frames_decoded = 0;
        self.n_frames_per_packet = 0;
        self.ec_prev_signal_type = 0;
        self.ec_prev_lag_index = 0;
        self.vad_flags = [0; MAX_FRAMES_PER_PACKET];
        self.lbrr_flag = 0;
        self.lbrr_flags = [0; MAX_FRAMES_PER_PACKET];
        self.resampler = SilkResampler::default();
        self.nlsf_cb = &NLSF_CB_WB;
        self.indices = SideInfoIndices::default();
        self.cng = SilkCngState::default();
        self.loss_cnt = 0;
        self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        self.plc = SilkPlcState::default();

        cng_reset(self);
        plc_reset(self);
    }

    fn set_fs(&mut self, fs_khz: usize, fs_api_hz: usize) {
        debug_assert!(fs_khz == 8 || fs_khz == 12 || fs_khz == 16);
        debug_assert!(self.nb_subfr == MAX_NB_SUBFR || self.nb_subfr == MAX_NB_SUBFR / 2);

        self.subfr_length = SUB_FRAME_LENGTH_MS * fs_khz;
        let frame_length = self.nb_subfr * self.subfr_length;

        if self.fs_khz != fs_khz || self.fs_api_hz != fs_api_hz {
            self.resampler.init_to_48k(fs_khz);
            self.fs_api_hz = fs_api_hz;
        }

        if self.fs_khz != fs_khz || frame_length != self.frame_length {
            self.pitch_contour_icdf = if fs_khz == 8 {
                if self.nb_subfr == MAX_NB_SUBFR {
                    &PITCH_CONTOUR_NB_ICDF
                } else {
                    &PITCH_CONTOUR_10_MS_NB_ICDF
                }
            } else if self.nb_subfr == MAX_NB_SUBFR {
                &PITCH_CONTOUR_ICDF
            } else {
                &PITCH_CONTOUR_10_MS_ICDF
            };

            if self.fs_khz != fs_khz {
                self.ltp_mem_length = LTP_MEM_LENGTH_MS * fs_khz;
                if fs_khz == 8 || fs_khz == 12 {
                    self.lpc_order = MIN_LPC_ORDER;
                    self.nlsf_cb = &NLSF_CB_NB_MB;
                } else {
                    self.lpc_order = MAX_LPC_ORDER;
                    self.nlsf_cb = &NLSF_CB_WB;
                }
                self.pitch_lag_low_bits_icdf = match fs_khz {
                    16 => &UNIFORM8_ICDF,
                    12 => &UNIFORM6_ICDF,
                    _ => &UNIFORM4_ICDF,
                };
                self.first_frame_after_reset = true;
                self.lag_prev = 100;
                self.last_gain_index = 10;
                self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
                self.out_buf.fill(0);
                self.s_lpc_q14_buf.fill(0);
            }

            self.fs_khz = fs_khz;
            self.frame_length = frame_length;
        }
    }
}

/// Control structure passed into `SilkDecoder::decode` (`silk_DecControlStruct`).
#[derive(Clone, Copy, Debug)]
pub struct SilkDecControl {
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub api_sample_rate: usize,
    pub internal_sample_rate: usize,
    pub payload_size_ms: usize,
    pub prev_pitch_lag: i32,
}

impl SilkDecControl {
    pub fn new(n_channels_api: usize) -> Self {
        Self {
            n_channels_api,
            n_channels_internal: n_channels_api,
            api_sample_rate: 48_000,
            internal_sample_rate: 16_000,
            payload_size_ms: 10,
            prev_pitch_lag: 0,
        }
    }
}

/// Complete 1- or 2-channel RFC 6716 / RFC 8251 SILK decoder (`silk_decoder`).
pub struct SilkDecoder {
    channel_state: [SilkChannelState; 2],
    stereo: StereoDecState,
    n_channels_api: usize,
    n_channels_internal: usize,
    prev_decode_only_middle: i32,
}

impl Default for SilkDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SilkDecoder {
    pub fn new() -> Self {
        let mut dec = Self {
            channel_state: [SilkChannelState::default(), SilkChannelState::default()],
            stereo: StereoDecState::default(),
            n_channels_api: 0,
            n_channels_internal: 0,
            prev_decode_only_middle: 0,
        };
        dec.reset();
        dec
    }

    /// Resets all SILK decoder state (`silk_InitDecoder` + RFC 8251 §3 stereo state reset).
    pub fn reset(&mut self) {
        self.channel_state[0].init();
        self.channel_state[1].init();
        // RFC 8251 §3: zero stereo predictor/delay state and `prev_decode_only_middle` on reset.
        self.stereo = StereoDecState::default();
        self.prev_decode_only_middle = 0;
        self.n_channels_api = 0;
        self.n_channels_internal = 0;
    }

    /// Decodes one 10 ms or 20 ms SILK sub-packet (called 1, 2, or 3 times for 10/20/40/60 ms packets),
    /// resamples to 48 kHz, and writes interleaved `i16` samples into `samples_out`.
    /// Returns the number of 48 kHz samples per channel produced.
    pub fn decode(
        &mut self,
        control: &mut SilkDecControl,
        lost_flag: i32,
        new_packet_flag: bool,
        dec: Option<&mut RangeDecoder<'_>>,
        samples_out: &mut [i16],
    ) -> Result<usize> {
        let mut dec = dec;
        if new_packet_flag {
            for ch in self.channel_state.iter_mut().take(control.n_channels_internal) {
                ch.n_frames_decoded = 0;
            }
        }

        // Mono -> Stereo transition in bitstream: init state of second channel.
        if control.n_channels_internal > self.n_channels_internal {
            self.channel_state[1].init();
        }

        let stereo_to_mono = control.n_channels_internal == 1
            && self.n_channels_internal == 2
            && control.internal_sample_rate == 1000 * self.channel_state[0].fs_khz;

        if self.channel_state[0].n_frames_decoded == 0 {
            let (n_frames_per_packet, nb_subfr) = match control.payload_size_ms {
                0 | 10 => (1, 2),
                20 => (1, 4),
                40 => (2, 4),
                60 => (3, 4),
                _ => return Err(Error::InvalidPacket),
            };
            let fs_khz_dec = match control.internal_sample_rate {
                8000 => 8,
                12000 => 12,
                16000 => 16,
                _ => return Err(Error::InvalidArgument),
            };
            for ch in self.channel_state.iter_mut().take(control.n_channels_internal) {
                ch.n_frames_per_packet = n_frames_per_packet;
                ch.nb_subfr = nb_subfr;
                ch.set_fs(fs_khz_dec, control.api_sample_rate);
            }
        }

        if control.n_channels_api == 2
            && control.n_channels_internal == 2
            && (self.n_channels_api <= 1 || self.n_channels_internal <= 1)
        {
            self.stereo.pred_prev_q13 = [0; 2];
            self.stereo.s_side = [0; 2];
            self.channel_state[1].resampler = self.channel_state[0].resampler.clone();
        }
        self.n_channels_api = control.n_channels_api;
        self.n_channels_internal = control.n_channels_internal;

        if control.api_sample_rate != MAX_API_FS_KHZ * 1000 {
            return Err(Error::InvalidArgument);
        }

        let mut ms_pred_q13 = [0i32; 2];
        let mut decode_only_middle = 0i32;

        if lost_flag != FLAG_PACKET_LOST && self.channel_state[0].n_frames_decoded == 0 {
            let rd = dec.as_deref_mut().ok_or(Error::InvalidPacket)?;
            for ch in self.channel_state.iter_mut().take(control.n_channels_internal) {
                for i in 0..ch.n_frames_per_packet {
                    ch.vad_flags[i] = rd.dec_bit_logp(1);
                }
                ch.lbrr_flag = rd.dec_bit_logp(1);
            }
            for ch in self.channel_state.iter_mut().take(control.n_channels_internal) {
                ch.lbrr_flags = [0; MAX_FRAMES_PER_PACKET];
                if ch.lbrr_flag != 0 {
                    if ch.n_frames_per_packet == 1 {
                        ch.lbrr_flags[0] = 1;
                    } else {
                        let sym = rd.dec_icdf(LBRR_FLAGS_ICDF_PTR[ch.n_frames_per_packet - 2], 8) + 1;
                        for i in 0..ch.n_frames_per_packet {
                            ch.lbrr_flags[i] = ((sym >> i) & 1) as i32;
                        }
                    }
                }
            }

            if lost_flag == FLAG_DECODE_NORMAL {
                // Skip all LBRR payloads in normal decoding mode.
                let n_fpp = self.channel_state[0].n_frames_per_packet;
                let mut pulses = [0i32; MAX_FRAME_LENGTH];
                for i in 0..n_fpp {
                    for n in 0..control.n_channels_internal {
                        if self.channel_state[n].lbrr_flags[i] != 0 {
                            if control.n_channels_internal == 2 && n == 0 {
                                stereo_decode_pred(rd, &mut ms_pred_q13);
                                if self.channel_state[1].lbrr_flags[i] == 0 {
                                    decode_only_middle = stereo_decode_mid_only(rd);
                                }
                            }
                            let cond_coding = if i > 0 && self.channel_state[n].lbrr_flags[i - 1] != 0 {
                                CODE_CONDITIONALLY
                            } else {
                                CODE_INDEPENDENTLY
                            };
                            decode_indices(&mut self.channel_state[n], rd, i, true, cond_coding);
                            decode_pulses(
                                rd,
                                &mut pulses,
                                self.channel_state[n].indices.signal_type,
                                self.channel_state[n].indices.quant_offset_type,
                                self.channel_state[n].frame_length,
                            );
                        }
                    }
                }
            }
        }

        // Stereo MS predictor & mid-only flag.
        if control.n_channels_internal == 2 {
            let f_idx = self.channel_state[0].n_frames_decoded;
            if lost_flag == FLAG_DECODE_NORMAL
                || (lost_flag == FLAG_DECODE_LBRR && self.channel_state[0].lbrr_flags[f_idx] == 1)
            {
                let rd = dec.as_deref_mut().ok_or(Error::InvalidPacket)?;
                stereo_decode_pred(rd, &mut ms_pred_q13);
                if (lost_flag == FLAG_DECODE_NORMAL && self.channel_state[1].vad_flags[f_idx] == 0)
                    || (lost_flag == FLAG_DECODE_LBRR && self.channel_state[1].lbrr_flags[f_idx] == 0)
                {
                    decode_only_middle = stereo_decode_mid_only(rd);
                } else {
                    decode_only_middle = 0;
                }
            } else {
                ms_pred_q13[0] = self.stereo.pred_prev_q13[0] as i32;
                ms_pred_q13[1] = self.stereo.pred_prev_q13[1] as i32;
            }
        }

        // Reset side channel decoder prediction memory for first frame with side coding.
        if control.n_channels_internal == 2 && decode_only_middle == 0 && self.prev_decode_only_middle == 1 {
            let ch1 = &mut self.channel_state[1];
            ch1.out_buf.fill(0);
            ch1.s_lpc_q14_buf.fill(0);
            ch1.lag_prev = 100;
            ch1.last_gain_index = 10;
            ch1.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            ch1.first_frame_after_reset = true;
        }

        let has_side = if lost_flag == FLAG_DECODE_NORMAL {
            decode_only_middle == 0
        } else {
            self.prev_decode_only_middle == 0
                || (control.n_channels_internal == 2
                    && lost_flag == FLAG_DECODE_LBRR
                    && self.channel_state[1].lbrr_flags[self.channel_state[1].n_frames_decoded] == 1)
        };

        let mut samples_out1_tmp = [[0i16; MAX_FS_KHZ * MAX_FRAME_LENGTH_MS + 2]; 2];
        let mut n_samples_out_dec = 0usize;

        for n in 0..control.n_channels_internal {
            if n == 0 || has_side {
                let frame_index = self.channel_state[0].n_frames_decoded as isize - n as isize;
                let cond_coding = if frame_index <= 0 {
                    CODE_INDEPENDENTLY
                } else if lost_flag == FLAG_DECODE_LBRR {
                    if self.channel_state[n].lbrr_flags[(frame_index - 1) as usize] != 0 {
                        CODE_CONDITIONALLY
                    } else {
                        CODE_INDEPENDENTLY
                    }
                } else if n > 0 && self.prev_decode_only_middle != 0 {
                    CODE_INDEPENDENTLY_NO_LTP_SCALING
                } else {
                    CODE_CONDITIONALLY
                };
                n_samples_out_dec = decode_frame(
                    &mut self.channel_state[n],
                    dec.as_deref_mut(),
                    &mut samples_out1_tmp[n][2..],
                    lost_flag,
                    cond_coding,
                )?;
            } else {
                samples_out1_tmp[n][2..2 + n_samples_out_dec].fill(0);
            }
            self.channel_state[n].n_frames_decoded += 1;
        }

        let fs_khz = self.channel_state[0].fs_khz;
        if control.n_channels_api == 2 && control.n_channels_internal == 2 {
            let (s0, s1) = samples_out1_tmp.split_at_mut(1);
            stereo_ms_to_lr(
                &mut self.stereo,
                &mut s0[0],
                &mut s1[0],
                &ms_pred_q13,
                fs_khz,
                n_samples_out_dec,
            );
        } else {
            samples_out1_tmp[0][..2].copy_from_slice(&self.stereo.s_mid);
            self.stereo
                .s_mid
                .copy_from_slice(&samples_out1_tmp[0][n_samples_out_dec..n_samples_out_dec + 2]);
        }

        let n_samples_out = (n_samples_out_dec * control.api_sample_rate) / (fs_khz * 1000);
        if samples_out.len() < n_samples_out * control.n_channels_api {
            return Err(Error::BufferTooSmall);
        }

        let mut samples_out2_tmp = [0i16; MAX_API_FS_KHZ * MAX_FRAME_LENGTH_MS];
        let min_ch = control.n_channels_api.min(control.n_channels_internal);
        for n in 0..min_ch {
            if control.n_channels_api == 2 {
                self.channel_state[n].resampler.resample(
                    &mut samples_out2_tmp[..n_samples_out],
                    &samples_out1_tmp[n][1..1 + n_samples_out_dec],
                );
                for i in 0..n_samples_out {
                    samples_out[n + 2 * i] = samples_out2_tmp[i];
                }
            } else {
                self.channel_state[n].resampler.resample(
                    &mut samples_out[..n_samples_out],
                    &samples_out1_tmp[n][1..1 + n_samples_out_dec],
                );
            }
        }

        if control.n_channels_api == 2 && control.n_channels_internal == 1 {
            if stereo_to_mono {
                self.channel_state[1].resampler.resample(
                    &mut samples_out2_tmp[..n_samples_out],
                    &samples_out1_tmp[0][1..1 + n_samples_out_dec],
                );
                for i in 0..n_samples_out {
                    samples_out[1 + 2 * i] = samples_out2_tmp[i];
                }
            } else {
                for i in 0..n_samples_out {
                    samples_out[1 + 2 * i] = samples_out[2 * i];
                }
            }
        }

        // Export pitch lag measured at 48 kHz.
        if self.channel_state[0].prev_signal_type == TYPE_VOICED {
            let mult = match fs_khz {
                8 => 6,
                12 => 4,
                _ => 3,
            };
            control.prev_pitch_lag = self.channel_state[0].lag_prev * mult;
        } else {
            control.prev_pitch_lag = 0;
        }

        if lost_flag == FLAG_PACKET_LOST {
            for ch in self.channel_state.iter_mut().take(self.n_channels_internal) {
                ch.last_gain_index = 10;
            }
        } else {
            self.prev_decode_only_middle = decode_only_middle;
        }

        Ok(n_samples_out)
    }
}

fn stereo_decode_pred(rd: &mut RangeDecoder<'_>, pred_q13: &mut [i32; 2]) {
    let n = rd.dec_icdf(&STEREO_PRED_JOINT_ICDF, 8);
    let mut ix = [[0usize; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];
    for row in &mut ix {
        row[0] = rd.dec_icdf(&UNIFORM3_ICDF, 8);
        row[1] = rd.dec_icdf(&UNIFORM5_ICDF, 8);
    }

    // SILK_FIX_CONST(0.5 / STEREO_QUANT_SUB_STEPS, 16) = (int)(0.1 * 65536 + 0.5) = 6554
    const SUB_STEP_Q16: i32 = 6554;
    const _: () = assert!(STEREO_QUANT_SUB_STEPS == 5);

    for n in 0..2 {
        ix[n][0] += 3 * ix[n][2];
        let low_q13 = STEREO_PRED_QUANT_Q13[ix[n][0]] as i32;
        let step_q13 = smulwb((STEREO_PRED_QUANT_Q13[ix[n][0] + 1] as i32) - low_q13, SUB_STEP_Q16);
        pred_q13[n] = smlabb(low_q13, step_q13, (2 * ix[n][1] + 1) as i32);
    }
    pred_q13[0] -= pred_q13[1];
}

fn stereo_decode_mid_only(rd: &mut RangeDecoder<'_>) -> i32 {
    rd.dec_icdf(&STEREO_ONLY_CODE_MID_ICDF, 8) as i32
}

fn stereo_ms_to_lr(
    state: &mut StereoDecState,
    x1: &mut [i16],
    x2: &mut [i16],
    pred_q13: &[i32; 2],
    fs_khz: usize,
    frame_length: usize,
) {
    x1[..2].copy_from_slice(&state.s_mid);
    x2[..2].copy_from_slice(&state.s_side);
    state.s_mid.copy_from_slice(&x1[frame_length..frame_length + 2]);
    state.s_side.copy_from_slice(&x2[frame_length..frame_length + 2]);

    let interp_len = STEREO_INTERP_LEN_MS * fs_khz;
    let mut pred0_q13 = state.pred_prev_q13[0] as i32;
    let mut pred1_q13 = state.pred_prev_q13[1] as i32;
    let denom_q16 = (1i32 << 16) / (interp_len as i32);
    let delta0_q13 = rshift_round(smulbb(pred_q13[0] - pred0_q13, denom_q16), 16);
    let delta1_q13 = rshift_round(smulbb(pred_q13[1] - pred1_q13, denom_q16), 16);

    for n in 0..interp_len {
        pred0_q13 += delta0_q13;
        pred1_q13 += delta1_q13;
        let mid_sum = (x1[n] as i32) + (x1[n + 2] as i32) + ((x1[n + 1] as i32) << 1);
        let sum = ((mid_sum as u32) << 9) as i32;
        let sum = smlawb((x2[n + 1] as i32) << 8, sum, pred0_q13);
        let sum = smlawb(sum, (x1[n + 1] as i32) << 11, pred1_q13);
        x2[n + 1] = sat16(rshift_round(sum, 8));
    }

    pred0_q13 = pred_q13[0];
    pred1_q13 = pred_q13[1];
    for n in interp_len..frame_length {
        let mid_sum = (x1[n] as i32) + (x1[n + 2] as i32) + ((x1[n + 1] as i32) << 1);
        let sum = ((mid_sum as u32) << 9) as i32;
        let sum = smlawb((x2[n + 1] as i32) << 8, sum, pred0_q13);
        let sum = smlawb(sum, (x1[n + 1] as i32) << 11, pred1_q13);
        x2[n + 1] = sat16(rshift_round(sum, 8));
    }

    state.pred_prev_q13[0] = pred_q13[0] as i16;
    state.pred_prev_q13[1] = pred_q13[1] as i16;

    for n in 0..frame_length {
        let sum = (x1[n + 1] as i32) + (x2[n + 1] as i32);
        let diff = (x1[n + 1] as i32) - (x2[n + 1] as i32);
        x1[n + 1] = sat16(sum);
        x2[n + 1] = sat16(diff);
    }
}

fn decode_frame(
    dec: &mut SilkChannelState,
    rd: Option<&mut RangeDecoder<'_>>,
    p_out: &mut [i16],
    lost_flag: i32,
    cond_coding: i32,
) -> Result<usize> {
    let mut ctrl = SilkDecoderControl::default();
    let l = dec.frame_length;
    debug_assert!(l > 0 && l <= MAX_FRAME_LENGTH);

    if lost_flag == FLAG_DECODE_NORMAL || (lost_flag == FLAG_DECODE_LBRR && dec.lbrr_flags[dec.n_frames_decoded] == 1) {
        let rd = rd.ok_or(Error::InvalidPacket)?;
        let mut pulses = [0i32; MAX_FRAME_LENGTH];

        decode_indices(
            dec,
            rd,
            dec.n_frames_decoded,
            lost_flag != FLAG_DECODE_NORMAL,
            cond_coding,
        );
        decode_pulses(
            rd,
            &mut pulses,
            dec.indices.signal_type,
            dec.indices.quant_offset_type,
            dec.frame_length,
        );
        decode_parameters(dec, &mut ctrl, cond_coding);
        decode_core(dec, &mut ctrl, p_out, &pulses);
        silk_plc(dec, &mut ctrl, p_out, false);

        dec.loss_cnt = 0;
        dec.prev_signal_type = dec.indices.signal_type;
        dec.first_frame_after_reset = false;
    } else {
        silk_plc(dec, &mut ctrl, p_out, true);
    }

    // Update output history buffer.
    let mv_len = dec.ltp_mem_length - dec.frame_length;
    dec.out_buf.copy_within(dec.frame_length..dec.frame_length + mv_len, 0);
    dec.out_buf[mv_len..mv_len + dec.frame_length].copy_from_slice(&p_out[..dec.frame_length]);

    // Smoothly connect concealed and good frames + apply comfort noise.
    silk_plc_glue_frames(dec, p_out, l);
    silk_cng(dec, &ctrl, p_out, l);

    dec.lag_prev = ctrl.pitch_l[dec.nb_subfr - 1];
    Ok(l)
}

fn decode_indices(
    dec: &mut SilkChannelState,
    rd: &mut RangeDecoder<'_>,
    frame_index: usize,
    decode_lbrr: bool,
    cond_coding: i32,
) {
    let ix = if decode_lbrr || dec.vad_flags[frame_index] != 0 {
        rd.dec_icdf(&TYPE_OFFSET_VAD_ICDF, 8) as i32 + 2
    } else {
        rd.dec_icdf(&TYPE_OFFSET_NO_VAD_ICDF, 8) as i32
    };
    dec.indices.signal_type = ix >> 1;
    dec.indices.quant_offset_type = ix & 1;

    // Gains.
    if cond_coding == CODE_CONDITIONALLY {
        dec.indices.gains_indices[0] = rd.dec_icdf(&DELTA_GAIN_ICDF, 8) as i8;
    } else {
        let msb = rd.dec_icdf(&GAIN_ICDF[dec.indices.signal_type as usize], 8) << 3;
        let lsb = rd.dec_icdf(&UNIFORM8_ICDF, 8);
        dec.indices.gains_indices[0] = (msb + lsb) as i8;
    }
    for i in 1..dec.nb_subfr {
        dec.indices.gains_indices[i] = rd.dec_icdf(&DELTA_GAIN_ICDF, 8) as i8;
    }

    // NLSF indices.
    let cb = dec.nlsf_cb;
    let cb1_offset = ((dec.indices.signal_type >> 1) as usize) * cb.n_vectors;
    dec.indices.nlsf_indices[0] = rd.dec_icdf(&cb.cb1_icdf[cb1_offset..], 8) as i8;

    let mut ec_ix = [0i16; MAX_LPC_ORDER];
    let mut pred_q8 = [0u8; MAX_LPC_ORDER];
    nlsf_unpack(&mut ec_ix, &mut pred_q8, cb, dec.indices.nlsf_indices[0] as usize);

    for i in 0..cb.order {
        let mut v = rd.dec_icdf(&cb.ec_icdf[ec_ix[i] as usize..], 8) as i32;
        if v == 0 {
            v -= rd.dec_icdf(&NLSF_EXT_ICDF, 8) as i32;
        } else if v == 2 * NLSF_QUANT_MAX_AMPLITUDE {
            v += rd.dec_icdf(&NLSF_EXT_ICDF, 8) as i32;
        }
        dec.indices.nlsf_indices[i + 1] = (v - NLSF_QUANT_MAX_AMPLITUDE) as i8;
    }

    // NLSF interpolation factor.
    if dec.nb_subfr == MAX_NB_SUBFR {
        dec.indices.nlsf_interp_coef_q2 = rd.dec_icdf(&NLSF_INTERPOLATION_FACTOR_ICDF, 8) as i8;
    } else {
        dec.indices.nlsf_interp_coef_q2 = 4;
    }

    if dec.indices.signal_type == TYPE_VOICED {
        let mut decode_absolute_lag = true;
        if cond_coding == CODE_CONDITIONALLY && dec.ec_prev_signal_type == TYPE_VOICED {
            let delta = rd.dec_icdf(&PITCH_DELTA_ICDF, 8) as i16;
            if delta > 0 {
                dec.indices.lag_index = dec.ec_prev_lag_index.wrapping_add(delta - 9);
                decode_absolute_lag = false;
            }
        }
        if decode_absolute_lag {
            let hi = (rd.dec_icdf(&PITCH_LAG_ICDF, 8) as i16) * ((dec.fs_khz >> 1) as i16);
            let lo = rd.dec_icdf(dec.pitch_lag_low_bits_icdf, 8) as i16;
            dec.indices.lag_index = hi + lo;
        }
        dec.ec_prev_lag_index = dec.indices.lag_index;

        dec.indices.contour_index = rd.dec_icdf(dec.pitch_contour_icdf, 8) as i8;
        dec.indices.per_index = rd.dec_icdf(&LTP_PER_INDEX_ICDF, 8) as i8;
        let ltp_icdf = LTP_GAIN_ICDF_PTRS[dec.indices.per_index as usize];
        for k in 0..dec.nb_subfr {
            dec.indices.ltp_index[k] = rd.dec_icdf(ltp_icdf, 8) as i8;
        }

        if cond_coding == CODE_INDEPENDENTLY {
            dec.indices.ltp_scale_index = rd.dec_icdf(&LTP_SCALE_ICDF, 8) as i8;
        } else {
            dec.indices.ltp_scale_index = 0;
        }
    }

    dec.ec_prev_signal_type = dec.indices.signal_type;
    dec.indices.seed = rd.dec_icdf(&UNIFORM4_ICDF, 8) as i8;
}

#[inline]
fn decode_split(rd: &mut RangeDecoder<'_>, p: i32, shell_table: &[u8; 152]) -> (i32, i32) {
    if p > 0 {
        let offs = SHELL_CODE_TABLE_OFFSETS[p as usize] as usize;
        let child1 = rd.dec_icdf(&shell_table[offs..], 8) as i32;
        (child1, p - child1)
    } else {
        (0, 0)
    }
}

fn shell_decoder(pulses0: &mut [i32], rd: &mut RangeDecoder<'_>, pulses4: i32) {
    let (p3_0, p3_1) = decode_split(rd, pulses4, &SHELL_CODE_TABLE3);

    let (p2_0, p2_1) = decode_split(rd, p3_0, &SHELL_CODE_TABLE2);

    let (p1_0, p1_1) = decode_split(rd, p2_0, &SHELL_CODE_TABLE1);
    let (a, b) = decode_split(rd, p1_0, &SHELL_CODE_TABLE0);
    pulses0[0] = a;
    pulses0[1] = b;
    let (a, b) = decode_split(rd, p1_1, &SHELL_CODE_TABLE0);
    pulses0[2] = a;
    pulses0[3] = b;

    let (p1_2, p1_3) = decode_split(rd, p2_1, &SHELL_CODE_TABLE1);
    let (a, b) = decode_split(rd, p1_2, &SHELL_CODE_TABLE0);
    pulses0[4] = a;
    pulses0[5] = b;
    let (a, b) = decode_split(rd, p1_3, &SHELL_CODE_TABLE0);
    pulses0[6] = a;
    pulses0[7] = b;

    let (p2_2, p2_3) = decode_split(rd, p3_1, &SHELL_CODE_TABLE2);

    let (p1_4, p1_5) = decode_split(rd, p2_2, &SHELL_CODE_TABLE1);
    let (a, b) = decode_split(rd, p1_4, &SHELL_CODE_TABLE0);
    pulses0[8] = a;
    pulses0[9] = b;
    let (a, b) = decode_split(rd, p1_5, &SHELL_CODE_TABLE0);
    pulses0[10] = a;
    pulses0[11] = b;

    let (p1_6, p1_7) = decode_split(rd, p2_3, &SHELL_CODE_TABLE1);
    let (a, b) = decode_split(rd, p1_6, &SHELL_CODE_TABLE0);
    pulses0[12] = a;
    pulses0[13] = b;
    let (a, b) = decode_split(rd, p1_7, &SHELL_CODE_TABLE0);
    pulses0[14] = a;
    pulses0[15] = b;
}

fn decode_signs(
    rd: &mut RangeDecoder<'_>,
    pulses: &mut [i32; MAX_FRAME_LENGTH],
    length: usize,
    signal_type: i32,
    quant_offset_type: i32,
    sum_pulses: &[i32; MAX_NB_SHELL_BLOCKS],
) {
    let base = 7 * (quant_offset_type + (signal_type << 1)) as usize;
    let icdf_ptr = &SIGN_ICDF[base..];
    let n_blocks = (length + SHELL_CODEC_FRAME_LENGTH / 2) >> LOG2_SHELL_CODEC_FRAME_LENGTH;
    let mut icdf = [0u8; 2];

    for (i, &p) in sum_pulses.iter().take(n_blocks).enumerate() {
        if p > 0 {
            icdf[0] = icdf_ptr[(p & 0x1F).min(6) as usize];
            let block = &mut pulses[i * SHELL_CODEC_FRAME_LENGTH..(i + 1) * SHELL_CODEC_FRAME_LENGTH];
            for q in block.iter_mut() {
                if *q > 0 {
                    let sign_bit = rd.dec_icdf(&icdf, 8) as i32;
                    *q *= (sign_bit << 1) - 1;
                }
            }
        }
    }
}

fn decode_pulses(
    rd: &mut RangeDecoder<'_>,
    pulses: &mut [i32; MAX_FRAME_LENGTH],
    signal_type: i32,
    quant_offset_type: i32,
    frame_length: usize,
) {
    let rate_level_index = rd.dec_icdf(&RATE_LEVELS_ICDF[(signal_type >> 1) as usize], 8);

    let mut iter = frame_length >> LOG2_SHELL_CODEC_FRAME_LENGTH;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        iter += 1;
    }

    let mut sum_pulses = [0i32; MAX_NB_SHELL_BLOCKS];
    let mut n_lshifts = [0usize; MAX_NB_SHELL_BLOCKS];
    let cdf_ptr = &PULSES_PER_BLOCK_ICDF[rate_level_index];

    for i in 0..iter {
        n_lshifts[i] = 0;
        sum_pulses[i] = rd.dec_icdf(cdf_ptr, 8) as i32;
        while sum_pulses[i] == (MAX_PULSES as i32) + 1 {
            n_lshifts[i] += 1;
            let shift_table = usize::from(n_lshifts[i] == 10);
            sum_pulses[i] = rd.dec_icdf(&PULSES_PER_BLOCK_ICDF[N_RATE_LEVELS - 1][shift_table..], 8) as i32;
        }
    }

    for (i, &sp) in sum_pulses.iter().enumerate().take(iter) {
        let off = i * SHELL_CODEC_FRAME_LENGTH;
        if sp > 0 {
            shell_decoder(&mut pulses[off..off + SHELL_CODEC_FRAME_LENGTH], rd, sp);
        } else {
            pulses[off..off + SHELL_CODEC_FRAME_LENGTH].fill(0);
        }
    }

    for i in 0..iter {
        let n_ls = n_lshifts[i];
        if n_ls > 0 {
            let off = i * SHELL_CODEC_FRAME_LENGTH;
            for q in &mut pulses[off..off + SHELL_CODEC_FRAME_LENGTH] {
                let mut abs_q = *q;
                for _ in 0..n_ls {
                    abs_q = (abs_q << 1) + rd.dec_icdf(&LSB_ICDF, 8) as i32;
                }
                *q = abs_q;
            }
            sum_pulses[i] |= (n_ls as i32) << 5;
        }
    }

    decode_signs(rd, pulses, frame_length, signal_type, quant_offset_type, &sum_pulses);
}

fn gains_dequant(
    gain_q16: &mut [i32; MAX_NB_SUBFR],
    ind: &[i8; MAX_NB_SUBFR],
    prev_ind: &mut i8,
    conditional: bool,
    nb_subfr: usize,
) {
    let mut prev = *prev_ind as i32;
    for k in 0..nb_subfr {
        if k == 0 && !conditional {
            prev = (ind[k] as i32).max(prev - 16);
        } else {
            let ind_tmp = (ind[k] as i32) + MIN_DELTA_GAIN_QUANT;
            let double_step = 2 * MAX_DELTA_GAIN_QUANT - N_LEVELS_QGAIN + prev;
            if ind_tmp > double_step {
                prev += (ind_tmp << 1) - double_step;
            } else {
                prev += ind_tmp;
            }
        }
        prev = prev.clamp(0, N_LEVELS_QGAIN - 1);
        gain_q16[k] = log2lin((smulwb(GAIN_INV_SCALE_Q16, prev) + GAIN_OFFSET).min(3967));
    }
    *prev_ind = prev as i8;
}

fn decode_pitch(
    lag_index: i16,
    contour_index: i8,
    pitch_lags: &mut [i32; MAX_NB_SUBFR],
    fs_khz: usize,
    nb_subfr: usize,
) {
    let min_lag = PE_MIN_LAG_MS * (fs_khz as i32);
    let max_lag = PE_MAX_LAG_MS * (fs_khz as i32);
    let lag = min_lag + (lag_index as i32);
    let c_idx = contour_index as usize;

    for (k, slot) in pitch_lags.iter_mut().take(nb_subfr).enumerate() {
        let offset = if fs_khz == 8 {
            if nb_subfr == MAX_NB_SUBFR {
                CB_LAGS_STAGE2[k][c_idx]
            } else {
                CB_LAGS_STAGE2_10_MS[k][c_idx]
            }
        } else if nb_subfr == MAX_NB_SUBFR {
            CB_LAGS_STAGE3[k][c_idx]
        } else {
            CB_LAGS_STAGE3_10_MS[k][c_idx]
        };
        *slot = (lag + (offset as i32)).clamp(min_lag, max_lag);
    }
}

fn decode_parameters(dec: &mut SilkChannelState, ctrl: &mut SilkDecoderControl, cond_coding: i32) {
    gains_dequant(
        &mut ctrl.gains_q16,
        &dec.indices.gains_indices,
        &mut dec.last_gain_index,
        cond_coding == CODE_CONDITIONALLY,
        dec.nb_subfr,
    );

    let mut p_nlsf_q15 = [0i16; MAX_LPC_ORDER];
    nlsf_decode(&mut p_nlsf_q15, &dec.indices.nlsf_indices, dec.nlsf_cb);
    nlsf2a(&mut ctrl.pred_coef_q12[1], &p_nlsf_q15, dec.lpc_order);

    if dec.first_frame_after_reset {
        dec.indices.nlsf_interp_coef_q2 = 4;
    }

    if dec.indices.nlsf_interp_coef_q2 < 4 {
        let interp = dec.indices.nlsf_interp_coef_q2 as i32;
        let mut p_nlsf0_q15 = [0i16; MAX_LPC_ORDER];
        for i in 0..dec.lpc_order {
            let diff = (p_nlsf_q15[i] as i32) - (dec.prev_nlsf_q15[i] as i32);
            p_nlsf0_q15[i] = ((dec.prev_nlsf_q15[i] as i32) + ((interp * diff) >> 2)) as i16;
        }
        nlsf2a(&mut ctrl.pred_coef_q12[0], &p_nlsf0_q15, dec.lpc_order);
    } else {
        ctrl.pred_coef_q12[0] = ctrl.pred_coef_q12[1];
    }

    dec.prev_nlsf_q15[..dec.lpc_order].copy_from_slice(&p_nlsf_q15[..dec.lpc_order]);

    if dec.loss_cnt != 0 {
        bwexpander(&mut ctrl.pred_coef_q12[0][..dec.lpc_order], BWE_AFTER_LOSS_Q16);
        bwexpander(&mut ctrl.pred_coef_q12[1][..dec.lpc_order], BWE_AFTER_LOSS_Q16);
    }

    if dec.indices.signal_type == TYPE_VOICED {
        decode_pitch(
            dec.indices.lag_index,
            dec.indices.contour_index,
            &mut ctrl.pitch_l,
            dec.fs_khz,
            dec.nb_subfr,
        );

        let cbk = LTP_VQ_PTRS_Q7[dec.indices.per_index as usize];
        for k in 0..dec.nb_subfr {
            let row = cbk[dec.indices.ltp_index[k] as usize];
            for i in 0..LTP_ORDER {
                ctrl.ltp_coef_q14[k * LTP_ORDER + i] = (row[i] as i16) << 7;
            }
        }
        ctrl.ltp_scale_q14 = LTP_SCALES_TABLE_Q14[dec.indices.ltp_scale_index as usize] as i32;
    } else {
        ctrl.pitch_l = [0; MAX_NB_SUBFR];
        ctrl.ltp_coef_q14 = [0; LTP_ORDER * MAX_NB_SUBFR];
        dec.indices.per_index = 0;
        ctrl.ltp_scale_q14 = 0;
    }
}

fn decode_core(
    dec: &mut SilkChannelState,
    ctrl: &mut SilkDecoderControl,
    xq: &mut [i16],
    pulses: &[i32; MAX_FRAME_LENGTH],
) {
    let offset_q10 = QUANTIZATION_OFFSETS_Q10[(dec.indices.signal_type >> 1) as usize]
        [dec.indices.quant_offset_type as usize] as i32;
    let nlsf_interp_flag = dec.indices.nlsf_interp_coef_q2 < 4;

    // Reconstruct excitation signal (Q14).
    let mut rand_seed = dec.indices.seed as i32;
    for i in 0..dec.frame_length {
        rand_seed = silk_rand(rand_seed);
        let mut exc = ((pulses[i] as u32) << 14) as i32;
        if exc > 0 {
            exc = exc.wrapping_sub(QUANT_LEVEL_ADJUST_Q10 << 4);
        } else if exc < 0 {
            exc = exc.wrapping_add(QUANT_LEVEL_ADJUST_Q10 << 4);
        }
        exc = exc.wrapping_add(offset_q10 << 4);
        if rand_seed < 0 {
            exc = exc.wrapping_neg();
        }
        dec.exc_q14[i] = exc;
        rand_seed = rand_seed.wrapping_add(pulses[i]);
    }

    let mut s_lpc_q14 = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];
    s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&dec.s_lpc_q14_buf);

    let mut s_ltp = [0i16; MAX_FRAME_LENGTH];
    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let mut s_ltp_buf_idx = dec.ltp_mem_length;
    let mut lag = 0usize;

    for k in 0..dec.nb_subfr {
        let a_q12 = ctrl.pred_coef_q12[k >> 1];
        let mut b_q14 = [0i16; LTP_ORDER];
        b_q14.copy_from_slice(&ctrl.ltp_coef_q14[k * LTP_ORDER..(k + 1) * LTP_ORDER]);

        let mut signal_type = dec.indices.signal_type;
        let gain_q10 = ctrl.gains_q16[k] >> 6;
        let mut inv_gain_q31 = inverse32_var_q(ctrl.gains_q16[k], 47);

        let gain_adj_q16 = if ctrl.gains_q16[k] != dec.prev_gain_q16 {
            let adj = div32_var_q(dec.prev_gain_q16, ctrl.gains_q16[k], 16);
            for slot in &mut s_lpc_q14[..MAX_LPC_ORDER] {
                *slot = smulww(adj, *slot);
            }
            adj
        } else {
            1i32 << 16
        };
        dec.prev_gain_q16 = ctrl.gains_q16[k];

        // Avoid abrupt transition from voiced PLC to unvoiced normal decoding.
        if dec.loss_cnt != 0
            && dec.prev_signal_type == TYPE_VOICED
            && dec.indices.signal_type != TYPE_VOICED
            && k < MAX_NB_SUBFR / 2
        {
            b_q14 = [0; LTP_ORDER];
            b_q14[LTP_ORDER / 2] = 4096; // SILK_FIX_CONST(0.25, 14)
            ctrl.ltp_coef_q14[k * LTP_ORDER..(k + 1) * LTP_ORDER].copy_from_slice(&b_q14);
            signal_type = TYPE_VOICED;
            ctrl.pitch_l[k] = dec.lag_prev;
        }

        if signal_type == TYPE_VOICED {
            lag = ctrl.pitch_l[k] as usize;
            if k == 0 || (k == 2 && nlsf_interp_flag) {
                let start_idx = dec.ltp_mem_length - lag - dec.lpc_order - LTP_ORDER / 2;
                if k == 2 {
                    dec.out_buf[dec.ltp_mem_length..dec.ltp_mem_length + 2 * dec.subfr_length]
                        .copy_from_slice(&xq[..2 * dec.subfr_length]);
                }
                let out_off = start_idx + k * dec.subfr_length;
                lpc_analysis_filter(
                    &mut s_ltp[start_idx..dec.ltp_mem_length],
                    &dec.out_buf[out_off..out_off + (dec.ltp_mem_length - start_idx)],
                    &a_q12,
                    dec.ltp_mem_length - start_idx,
                    dec.lpc_order,
                );
                if k == 0 {
                    inv_gain_q31 = ((smulwb(inv_gain_q31, ctrl.ltp_scale_q14) as u32) << 2) as i32;
                }
                for i in 0..(lag + LTP_ORDER / 2) {
                    s_ltp_q15[s_ltp_buf_idx - i - 1] = smulwb(inv_gain_q31, s_ltp[dec.ltp_mem_length - i - 1] as i32);
                }
            } else if gain_adj_q16 != (1i32 << 16) {
                for i in 0..(lag + LTP_ORDER / 2) {
                    s_ltp_q15[s_ltp_buf_idx - i - 1] = smulww(gain_adj_q16, s_ltp_q15[s_ltp_buf_idx - i - 1]);
                }
            }
        }

        let exc_base = k * dec.subfr_length;
        let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];
        if signal_type == TYPE_VOICED {
            let pred_base = s_ltp_buf_idx - lag + LTP_ORDER / 2;
            for (i, res_slot) in res_q14.iter_mut().enumerate().take(dec.subfr_length) {
                let pred_lag_idx = pred_base + i;
                let mut ltp_pred_q13 = 2i32;
                ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag_idx], b_q14[0] as i32);
                ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag_idx - 1], b_q14[1] as i32);
                ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag_idx - 2], b_q14[2] as i32);
                ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag_idx - 3], b_q14[3] as i32);
                ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag_idx - 4], b_q14[4] as i32);

                *res_slot = dec.exc_q14[exc_base + i].wrapping_add(((ltp_pred_q13 as u32) << 1) as i32);
                s_ltp_q15[s_ltp_buf_idx] = ((*res_slot as u32) << 1) as i32;
                s_ltp_buf_idx += 1;
            }
        } else {
            res_q14[..dec.subfr_length].copy_from_slice(&dec.exc_q14[exc_base..exc_base + dec.subfr_length]);
        }

        let pxq = &mut xq[exc_base..exc_base + dec.subfr_length];
        for i in 0..dec.subfr_length {
            let p = MAX_LPC_ORDER + i;
            let mut lpc_pred_q10 = (dec.lpc_order >> 1) as i32;
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 1], a_q12[0] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 2], a_q12[1] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 3], a_q12[2] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 4], a_q12[3] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 5], a_q12[4] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 6], a_q12[5] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 7], a_q12[6] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 8], a_q12[7] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 9], a_q12[8] as i32);
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 10], a_q12[9] as i32);
            if dec.lpc_order == 16 {
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 11], a_q12[10] as i32);
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 12], a_q12[11] as i32);
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 13], a_q12[12] as i32);
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 14], a_q12[13] as i32);
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 15], a_q12[14] as i32);
                lpc_pred_q10 = smlawb(lpc_pred_q10, s_lpc_q14[p - 16], a_q12[15] as i32);
            }

            s_lpc_q14[p] = res_q14[i].wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
            pxq[i] = sat16(rshift_round(smulww(s_lpc_q14[p], gain_q10), 8));
        }

        s_lpc_q14.copy_within(dec.subfr_length..dec.subfr_length + MAX_LPC_ORDER, 0);
    }

    dec.s_lpc_q14_buf.copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
}
