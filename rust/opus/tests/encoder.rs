use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use glassact_opus::{Bandwidth, CeltDecoder, CeltEncoder, CeltFrameSize, Error};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x >> 40) as i32) as f32 / 8_388_608.0
    }
}

fn fill_signal(rng: &mut Rng, kind: usize, frame_idx: usize, frame_size: usize, channels: usize, pcm: &mut [f32]) {
    let fs = 48_000.0f64;
    let pi2 = std::f64::consts::TAU;
    for i in 0..frame_size {
        let t = (frame_idx * frame_size + i) as f64;
        let (s0, s1) = match kind {
            // Harmonic tonal stereo (exercises pitch prefilter, spreading, MS stereo)
            0 => (
                0.35 * (pi2 * 220.0 * t / fs).sin()
                    + 0.20 * (pi2 * 440.0 * t / fs).sin()
                    + 0.12 * (pi2 * 660.0 * t / fs).sin()
                    + 0.08 * (pi2 * 1320.0 * t / fs).sin()
                    + 0.04 * (pi2 * 5200.0 * t / fs).sin(),
                0.30 * (pi2 * 220.0 * t / fs + 0.2).sin()
                    + 0.18 * (pi2 * 440.0 * t / fs + 0.5).sin()
                    + 0.14 * (pi2 * 990.0 * t / fs).sin()
                    + 0.06 * (pi2 * 8100.0 * t / fs).sin(),
            ),
            // Sharp percussive transients + silence bursts (exercises shortBlocks, anti_collapse, TF)
            1 => {
                if (frame_idx % 5) == 2 && i >= frame_size / 3 && i < frame_size / 3 + 24 {
                    let env = (-0.15 * ((i - frame_size / 3) as f64)).exp();
                    (
                        0.85 * env * ((pi2 * 1500.0 * t / fs).sin() + 0.5 * rng.next_f32() as f64),
                        -0.80 * env * ((pi2 * 2300.0 * t / fs).sin() + 0.5 * rng.next_f32() as f64),
                    )
                } else if frame_idx.is_multiple_of(5) {
                    (0.0, 0.0)
                } else {
                    (0.15 * (pi2 * 330.0 * t / fs).sin(), 0.15 * (pi2 * 550.0 * t / fs).sin())
                }
            }
            // Uncorrelated wideband noise + sweeps (exercises dual_stereo, dynalloc, folding)
            2 => (
                0.25 * rng.next_f32() as f64
                    + 0.30 * (pi2 * (300.0 + 150.0 * (pi2 * 2.0 * t / fs).sin()) * t / fs).sin(),
                0.25 * rng.next_f32() as f64
                    + 0.30 * (pi2 * (4200.0 + 1800.0 * (pi2 * 3.0 * t / fs).sin()) * t / fs).cos(),
            ),
            // Silence -> loud -> silence (exercises VBR 3-byte silence frames)
            3 => {
                if (5..15).contains(&frame_idx) {
                    (
                        0.45 * (pi2 * 500.0 * t / fs).sin() + 0.2 * (pi2 * 1500.0 * t / fs).sin(),
                        0.40 * (pi2 * 900.0 * t / fs).sin() + 0.15 * (pi2 * 3500.0 * t / fs).sin(),
                    )
                } else {
                    (0.0, 0.0)
                }
            }
            // High-frequency narrowband tonal spikes (exercises dynalloc boost + intensity stereo)
            _ => (
                0.5 * (pi2 * 6000.0 * t / fs).sin()
                    + 0.3 * (pi2 * 14000.0 * t / fs).sin()
                    + 0.02 * rng.next_f32() as f64,
                0.5 * (pi2 * 6000.0 * t / fs + std::f64::consts::PI).sin()
                    + 0.3 * (pi2 * 14000.0 * t / fs).sin()
                    + 0.02 * rng.next_f32() as f64,
            ),
        };
        if channels == 1 {
            pcm[i] = s0 as f32;
        } else {
            pcm[2 * i] = s0 as f32;
            pcm[2 * i + 1] = s1 as f32;
        }
    }
}

#[derive(Clone, Copy)]
struct EncCase {
    channels: usize,
    force_channels: Option<usize>,
    frame_size: CeltFrameSize,
    bitrate: u32,
    bandwidth: Bandwidth,
    vbr: bool,
    constrained_vbr: bool,
    complexity: u32,
    loss_perc: u32,
    signal_kind: usize,
    num_frames: usize,
    min_snr_db: f64,
}

const MATRIX: &[EncCase] = &[
    // Glass Act production config: 48 kHz stereo, 10 ms, 96 kbit/s CVBR, FB
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 40,
        min_snr_db: 22.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 1,
        num_frames: 40,
        min_snr_db: 15.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 2,
        num_frames: 35,
        min_snr_db: 6.5,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 3,
        num_frames: 30,
        min_snr_db: 20.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 4,
        num_frames: 35,
        min_snr_db: 14.0,
    },
    // All other frame sizes: 2.5 ms, 5 ms, 20 ms stereo
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms2_5,
        bitrate: 128_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 40,
        min_snr_db: 18.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms5,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 1,
        num_frames: 40,
        min_snr_db: 12.5,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms20,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 35,
        min_snr_db: 22.5,
    },
    // Mono across all 4 frame sizes
    EncCase {
        channels: 1,
        force_channels: None,
        frame_size: CeltFrameSize::Ms2_5,
        bitrate: 64_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 18.0,
    },
    EncCase {
        channels: 1,
        force_channels: None,
        frame_size: CeltFrameSize::Ms5,
        bitrate: 64_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 1,
        num_frames: 30,
        min_snr_db: 14.0,
    },
    EncCase {
        channels: 1,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 64_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 22.0,
    },
    EncCase {
        channels: 1,
        force_channels: None,
        frame_size: CeltFrameSize::Ms20,
        bitrate: 64_000,
        bandwidth: Bandwidth::Fullband,
        vbr: false,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 2,
        num_frames: 30,
        min_snr_db: 7.0,
    },
    // CBR high bitrates (256k, 510k -> split bands, dual stereo) & low bitrates (24k, 16k -> intensity, folding)
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 256_000,
        bandwidth: Bandwidth::Fullband,
        vbr: false,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 2,
        num_frames: 30,
        min_snr_db: 11.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms20,
        bitrate: 510_000,
        bandwidth: Bandwidth::Fullband,
        vbr: false,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 2,
        num_frames: 25,
        min_snr_db: 12.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 24_000,
        bandwidth: Bandwidth::Fullband,
        vbr: false,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 3.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms20,
        bitrate: 16_000,
        bandwidth: Bandwidth::Wideband,
        vbr: false,
        constrained_vbr: false,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 8.0,
    },
    // Bandwidths (SWB, NB), complexity levels (0, 3, 5), packet loss perc, forced mono downmix
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 48_000,
        bandwidth: Bandwidth::Superwideband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 4,
        num_frames: 30,
        min_snr_db: 4.5,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 32_000,
        bandwidth: Bandwidth::Narrowband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 10.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: false,
        complexity: 0,
        loss_perc: 0,
        signal_kind: 1,
        num_frames: 30,
        min_snr_db: 12.0,
    },
    EncCase {
        channels: 2,
        force_channels: None,
        frame_size: CeltFrameSize::Ms10,
        bitrate: 96_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 5,
        loss_perc: 10,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 20.0,
    },
    EncCase {
        channels: 2,
        force_channels: Some(1),
        frame_size: CeltFrameSize::Ms10,
        bitrate: 64_000,
        bandwidth: Bandwidth::Fullband,
        vbr: true,
        constrained_vbr: true,
        complexity: 10,
        loss_perc: 0,
        signal_kind: 0,
        num_frames: 30,
        min_snr_db: 2.0,
    },
];

#[test]
fn encoder_self_loopback_matrix_and_optional_oracle_dump() {
    let mut oracle_writer = std::env::var("OPUS_ENC_ORACLE_OUT").ok().map(|p| {
        let mut w = BufWriter::new(File::create(&p).expect("create OPUS_ENC_ORACLE_OUT"));
        w.write_all(&(MATRIX.len() as u32).to_le_bytes()).unwrap();
        w
    });

    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mut pkt = [0u8; 1276];
    let mut low_snrs = Vec::new();

    for (ci, tc) in MATRIX.iter().enumerate() {
        let mut enc = CeltEncoder::new(tc.channels).unwrap();
        enc.set_bitrate(tc.bitrate).unwrap();
        enc.set_bandwidth(tc.bandwidth);
        enc.set_vbr(tc.vbr);
        enc.set_vbr_constraint(tc.constrained_vbr);
        enc.set_complexity(tc.complexity).unwrap();
        enc.set_packet_loss_perc(tc.loss_perc).unwrap();
        enc.set_force_channels(tc.force_channels).unwrap();

        let mut dec = CeltDecoder::new(tc.channels).unwrap();
        let n = tc.frame_size.samples_48k();
        let lookahead = enc.lookahead();

        if let Some(w) = oracle_writer.as_mut() {
            w.write_all(&(tc.channels as u32).to_le_bytes()).unwrap();
            w.write_all(&(n as u32).to_le_bytes()).unwrap();
            w.write_all(&(tc.num_frames as u32).to_le_bytes()).unwrap();
            w.write_all(&(lookahead as u32).to_le_bytes()).unwrap();
        }

        let mut all_in = vec![0.0f32; tc.num_frames * n * tc.channels];
        let mut all_out = vec![0.0f32; tc.num_frames * n * tc.channels];
        let mut total_bytes = 0usize;

        for fi in 0..tc.num_frames {
            let in_slice = &mut all_in[fi * n * tc.channels..(fi + 1) * n * tc.channels];
            fill_signal(&mut rng, tc.signal_kind, fi, n, tc.channels, in_slice);

            let pkt_len = enc
                .encode_packet(in_slice, tc.frame_size, &mut pkt)
                .unwrap_or_else(|e| panic!("case {ci} frame {fi} encode failed: {e:?}"));
            assert!(
                (3..=1276).contains(&pkt_len),
                "case {ci} frame {fi} bad pkt_len={pkt_len}"
            );
            total_bytes += pkt_len;
            let enc_range = enc.final_range();

            if let Some(w) = oracle_writer.as_mut() {
                w.write_all(&(pkt_len as u32).to_le_bytes()).unwrap();
                w.write_all(&enc_range.to_le_bytes()).unwrap();
                w.write_all(&pkt[..pkt_len]).unwrap();
                for &s in in_slice.iter() {
                    w.write_all(&s.to_le_bytes()).unwrap();
                }
            }

            let out_slice = &mut all_out[fi * n * tc.channels..(fi + 1) * n * tc.channels];
            let decoded = dec
                .decode_packet(Some(&pkt[..pkt_len]), out_slice, n)
                .unwrap_or_else(|e| panic!("case {ci} frame {fi} decode failed: {e:?}"));
            assert_eq!(decoded, n);
            assert_eq!(
                dec.final_range(),
                enc_range,
                "case {ci} frame {fi} range mismatch: enc=0x{enc_range:08x} dec=0x{:08x}",
                dec.final_range()
            );
            assert!(out_slice.iter().all(|v| v.is_finite()));
        }

        // Measure waveform SNR aligned by encoder lookahead (120 samples).
        let lag = lookahead * tc.channels;
        let start = (2 * n + lookahead) * tc.channels;
        let mut sig_e = 0.0f64;
        let mut err_e = 0.0f64;
        for s in start..all_in.len() {
            let r = all_in[s - lag] as f64;
            let d = all_out[s] as f64;
            sig_e += r * r;
            err_e += (r - d) * (r - d);
        }
        let snr = if err_e > 0.0 && sig_e > 0.0 {
            10.0 * (sig_e / err_e).log10()
        } else {
            999.0
        };
        let avg_kbps = (total_bytes as f64) * 8.0 * 48_000.0 / ((tc.num_frames * n) as f64 * 1000.0);
        eprintln!(
            "self-case {ci:2}: ch={} N={n:3} br={:6} avg={avg_kbps:6.1}k SNR={snr:5.2} dB",
            tc.channels, tc.bitrate
        );
        if snr < tc.min_snr_db {
            low_snrs.push(format!("case {ci}: {snr:.2} dB < {:.2} dB", tc.min_snr_db));
        }
    }

    if let Some(mut w) = oracle_writer {
        w.flush().unwrap();
    }
    assert!(low_snrs.is_empty(), "SNR regressions: {low_snrs:?}");
}

#[test]
fn vbr_silence_drains_overlap_to_three_byte_frames_and_recovers() {
    let mut enc = CeltEncoder::new(2).unwrap();
    enc.set_bitrate(96_000).unwrap();
    enc.set_vbr(true);
    enc.set_vbr_constraint(true);

    let mut dec = CeltDecoder::new(2).unwrap();
    let n = CeltFrameSize::Ms10.samples_48k();
    let mut pkt = [0u8; 1276];
    let mut out = vec![0.0f32; n * 2];

    let zeros = vec![0.0f32; n * 2];
    let mut tone = vec![0.0f32; n * 2];
    for i in 0..n {
        let t = i as f64 / 48_000.0;
        tone[2 * i] = (0.4 * (std::f64::consts::TAU * 500.0 * t).sin()) as f32;
        tone[2 * i + 1] = (0.4 * (std::f64::consts::TAU * 900.0 * t).sin()) as f32;
    }

    // Leading silence emits 3-byte frame immediately.
    let len0 = enc.encode_packet(&zeros, CeltFrameSize::Ms10, &mut pkt).unwrap();
    assert_eq!(len0, 3);
    assert_eq!(pkt[0], 0xF4);
    assert_eq!(dec.decode_packet(Some(&pkt[..len0]), &mut out, n).unwrap(), n);
    assert_eq!(dec.final_range(), enc.final_range());

    // 10 frames of tone -> full-sized packets (~100-130 bytes).
    for _ in 0..10 {
        let len = enc.encode_packet(&tone, CeltFrameSize::Ms10, &mut pkt).unwrap();
        assert!(len > 40, "expected active frame > 40 B, got {len}");
        assert_eq!(dec.decode_packet(Some(&pkt[..len]), &mut out, n).unwrap(), n);
        assert_eq!(dec.final_range(), enc.final_range());
    }

    // Transition to zeros: first frame drains overlap, subsequent frames shrink to 3 bytes (INV-10).
    let mut silent_sizes = Vec::new();
    for _ in 0..20 {
        let len = enc.encode_packet(&zeros, CeltFrameSize::Ms10, &mut pkt).unwrap();
        silent_sizes.push(len);
        assert_eq!(dec.decode_packet(Some(&pkt[..len]), &mut out, n).unwrap(), n);
        assert_eq!(dec.final_range(), enc.final_range());
    }
    assert_eq!(
        *silent_sizes.last().unwrap(),
        3,
        "hangover must shrink to 3-byte silence frame: {silent_sizes:?}"
    );
    assert!(
        silent_sizes[2..].iter().all(|&s| s == 3),
        "expected 3-byte frames by frame 2 of silence, got {silent_sizes:?}"
    );

    // Sound resumes cleanly with accurate tone recovery.
    for _ in 0..5 {
        let len = enc.encode_packet(&tone, CeltFrameSize::Ms10, &mut pkt).unwrap();
        assert!(len > 40);
        assert_eq!(dec.decode_packet(Some(&pkt[..len]), &mut out, n).unwrap(), n);
        assert_eq!(dec.final_range(), enc.final_range());
    }
    let rms = (out.iter().map(|&v| v * v).sum::<f32>() / out.len() as f32).sqrt();
    assert!(rms > 0.2, "recovered tone RMS too low: {rms}");
}

#[test]
fn encoder_handles_nan_inf_clipping_reset_and_invalid_args() {
    assert_eq!(CeltEncoder::new(0).err(), Some(Error::InvalidArgument));
    assert_eq!(CeltEncoder::new(3).err(), Some(Error::InvalidArgument));

    let mut enc = CeltEncoder::new(2).unwrap();
    assert_eq!(enc.set_bitrate(100), Err(Error::InvalidArgument));
    assert_eq!(enc.set_complexity(11), Err(Error::InvalidArgument));
    assert_eq!(enc.set_packet_loss_perc(101), Err(Error::InvalidArgument));
    assert_eq!(enc.set_force_channels(Some(0)), Err(Error::InvalidArgument));
    assert_eq!(enc.set_force_channels(Some(3)), Err(Error::InvalidArgument));

    let n = 480usize;
    let mut bad_pcm = vec![0.0f32; n * 2];
    for (i, slot) in bad_pcm.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 1e9,
            _ => -1e9,
        };
    }
    let mut pkt1 = [0u8; 1276];
    let mut pkt2 = [0u8; 1276];
    assert_eq!(
        enc.encode_packet(&bad_pcm[..10], CeltFrameSize::Ms10, &mut pkt1),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        enc.encode_packet(&bad_pcm, CeltFrameSize::Ms10, &mut pkt1[..2]),
        Err(Error::BufferTooSmall)
    );

    // Encode hostile PCM, decode, verify finite output and deterministic reset.
    let len1 = enc.encode_packet(&bad_pcm, CeltFrameSize::Ms10, &mut pkt1).unwrap();
    let r1 = enc.final_range();
    let mut dec = CeltDecoder::new(2).unwrap();
    let mut out = vec![0.0f32; n * 2];
    assert_eq!(dec.decode_packet(Some(&pkt1[..len1]), &mut out, n).unwrap(), n);
    assert_eq!(dec.final_range(), r1);
    assert!(out.iter().all(|v| v.is_finite()));

    // Advance state, then reset and confirm bit-exact reproducibility.
    let _ = enc.encode_packet(&bad_pcm, CeltFrameSize::Ms10, &mut pkt2).unwrap();
    enc.reset();
    let len2 = enc.encode_packet(&bad_pcm, CeltFrameSize::Ms10, &mut pkt2).unwrap();
    assert_eq!(len1, len2);
    assert_eq!(enc.final_range(), r1);
    assert_eq!(&pkt1[..len1], &pkt2[..len2]);
}

#[test]
fn bench_10ms_stereo_encode_when_requested() {
    if std::env::var("OPUS_BENCH").is_err() {
        return;
    }
    let mut enc = CeltEncoder::new(2).unwrap();
    enc.set_bitrate(96_000).unwrap();
    enc.set_vbr(true);
    enc.set_vbr_constraint(true);
    enc.set_complexity(10).unwrap();

    let n = 480usize;
    let mut rng = Rng::new(42);
    let mut frames = vec![vec![0.0f32; n * 2]; 100];
    for (i, f) in frames.iter_mut().enumerate() {
        fill_signal(&mut rng, i % 3, i, n, 2, f);
    }
    let mut pkt = [0u8; 1276];
    // Warmup
    for f in &frames {
        let _ = enc.encode_packet(f, CeltFrameSize::Ms10, &mut pkt).unwrap();
    }
    let iters = 2000usize;
    let t0 = Instant::now();
    let mut sum_bytes = 0usize;
    for i in 0..iters {
        sum_bytes += enc
            .encode_packet(&frames[i % frames.len()], CeltFrameSize::Ms10, &mut pkt)
            .unwrap();
    }
    let dt = t0.elapsed();
    let us_per_frame = dt.as_secs_f64() * 1e6 / (iters as f64);
    eprintln!(
        "rust/opus 10ms stereo 96k CVBR ({}): {us_per_frame:.2} us/frame ({:.1}x realtime, avg {:.1} B/frame)",
        std::env::consts::ARCH,
        10_000.0 / us_per_frame,
        sum_bytes as f64 / iters as f64
    );
}
