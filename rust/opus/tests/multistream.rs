use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use glassact_opus::{
    Bandwidth, CeltFrameSize, Error, OpusMultistreamDecoder, OpusMultistreamEncoder, SurroundLayout,
    validate_multistream_packet,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) as u32
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as i32 - (1 << 23)) as f32 / (1 << 23) as f32
    }
}

fn fill_surround_signal(
    rng: &mut Rng,
    layout: SurroundLayout,
    kind: usize,
    frame_idx: usize,
    frame_size: usize,
    pcm: &mut [f32],
) {
    let ch = layout.channels();
    let fs = 48_000.0f64;
    let pi2 = std::f64::consts::TAU;
    // Distinct per-channel frequencies in Vorbis order:
    // 5.1: [FL, FC, FR, RL, RR, LFE]
    // 7.1: [FL, FC, FR, SL, SR, RL, RR, LFE]
    let freqs_51 = [330.0, 523.25, 440.0, 659.25, 783.99, 65.0];
    let freqs_71 = [330.0, 523.25, 440.0, 587.33, 698.46, 880.0, 987.77, 65.0];
    let freqs: &[f64] = match layout {
        SurroundLayout::Stereo => &[440.0, 660.0],
        SurroundLayout::Surround51 => &freqs_51,
        SurroundLayout::Surround71 => &freqs_71,
    };

    for i in 0..frame_size {
        let t = (frame_idx * frame_size + i) as f64;
        for c in 0..ch {
            let is_lfe = matches!(
                (layout, c),
                (SurroundLayout::Surround51, 5) | (SurroundLayout::Surround71, 7)
            );
            let s = match kind {
                // Multi-channel distinct harmonic tones (LFE gets pure 55+85 Hz sub-bass).
                0 => {
                    if is_lfe {
                        0.45 * (pi2 * 55.0 * t / fs).sin() + 0.25 * (pi2 * 85.0 * t / fs).sin()
                    } else {
                        let f = freqs[c];
                        0.35 * (pi2 * f * t / fs).sin()
                            + 0.18 * (pi2 * 2.0 * f * t / fs).sin()
                            + 0.08 * (pi2 * 3.0 * f * t / fs).sin()
                    }
                }
                // Transients + silence bursts across channels.
                1 => {
                    if (frame_idx % 5) == 2 && i >= frame_size / 3 && i < frame_size / 3 + 24 {
                        let env = (-0.15 * ((i - frame_size / 3) as f64)).exp();
                        if is_lfe {
                            0.7 * env * (pi2 * 70.0 * t / fs).sin()
                        } else {
                            0.75 * env * ((pi2 * (freqs[c] * 2.0) * t / fs).sin() + 0.3 * rng.next_f32() as f64)
                        }
                    } else if frame_idx.is_multiple_of(5) {
                        0.0
                    } else {
                        0.15 * (pi2 * freqs[c] * t / fs).sin()
                    }
                }
                // Silence -> active -> silence (exercises VBR silence frame collapse on all substreams).
                2 => {
                    if (6..16).contains(&frame_idx) {
                        0.4 * (pi2 * freqs[c] * t / fs).sin()
                    } else {
                        0.0
                    }
                }
                // Wideband + stereo correlated surround bed.
                _ => {
                    if is_lfe {
                        0.4 * (pi2 * 60.0 * t / fs).sin()
                    } else {
                        0.25 * (pi2 * freqs[c] * t / fs).sin() + 0.15 * rng.next_f32() as f64
                    }
                }
            };
            pcm[i * ch + c] = s as f32;
        }
    }
}

fn channel_snr_db(reference: &[f32], decoded: &[f32], channels: usize, ch: usize, lag: usize) -> f64 {
    let total_frames = reference.len() / channels;
    let skip = lag + 480; // skip 10 ms warmup + lookahead
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for i in skip..total_frames {
        let r = reference[(i - lag) * channels + ch] as f64;
        let d = decoded[i * channels + ch] as f64;
        sig += r * r;
        let e = r - d;
        err += e * e;
    }
    if err <= 1e-18 {
        100.0
    } else {
        10.0 * (sig / err).log10()
    }
}

#[test]
fn surround_51_and_71_quality_isolation_and_vbr_silence() {
    let mut rng = Rng::new(0x5171_0001);
    for (layout, bitrate, min_snr_db) in [
        (SurroundLayout::Surround51, 256_000u32, 22.0),
        (SurroundLayout::Surround71, 450_000u32, 22.0),
    ] {
        let ch = layout.channels();
        let mut enc = OpusMultistreamEncoder::new_surround(layout).unwrap();
        enc.set_bitrate(bitrate).unwrap();
        let mut dec = OpusMultistreamDecoder::new_surround(layout).unwrap();

        let frames = 30usize;
        let mut all_in = vec![0.0f32; frames * 480 * ch];
        let mut all_out = vec![0.0f32; frames * 480 * ch];
        let mut pkt = [0u8; 1190];
        let mut max_pkt = 0usize;

        for f in 0..frames {
            let in_slice = &mut all_in[f * 480 * ch..(f + 1) * 480 * ch];
            let out_slice = &mut all_out[f * 480 * ch..(f + 1) * 480 * ch];
            fill_surround_signal(&mut rng, layout, 0, f, 480, in_slice);
            let len = enc.encode_packet(in_slice, CeltFrameSize::Ms10, &mut pkt).unwrap();
            assert!(len <= 1190, "packet exceeded AudioDatagram payload limit: {len}");
            max_pkt = max_pkt.max(len);
            assert!(validate_multistream_packet(&pkt[..len], layout.streams(), Some(480)));
            let n = dec.decode_packet(Some(&pkt[..len]), out_slice, 480).unwrap();
            assert_eq!(n, 480);
            if enc.final_range() != dec.final_range() {
                panic!(
                    "layout={layout:?} f={f} len={len} enc_rng=0x{:08x} dec_rng=0x{:08x}",
                    enc.final_range(),
                    dec.final_range()
                );
            }
        }

        let lag = enc.lookahead();
        for c in 0..ch {
            let snr = channel_snr_db(&all_in, &all_out, ch, c, lag);
            assert!(
                snr >= min_snr_db,
                "layout={layout:?} ch={c} SNR={snr:.2} dB < {min_snr_db:.1} dB (max_pkt={max_pkt})"
            );
        }

        // Verify channel isolation: feeding signal ONLY to one channel produces silence on all others.
        for active_ch in 0..ch {
            enc.reset();
            dec.reset();
            let mut single_in = vec![0.0f32; 480 * ch];
            let mut single_out = vec![0.0f32; 480 * ch];
            let freq = if active_ch == ch - 1 { 75.0 } else { 440.0 };
            for f in 0..8 {
                single_in.fill(0.0);
                for i in 0..480 {
                    let t = (f * 480 + i) as f64 / 48_000.0;
                    single_in[i * ch + active_ch] = (0.5 * (std::f64::consts::TAU * freq * t).sin()) as f32;
                }
                let len = enc.encode_packet(&single_in, CeltFrameSize::Ms10, &mut pkt).unwrap();
                let n = dec.decode_packet(Some(&pkt[..len]), &mut single_out, 480).unwrap();
                assert_eq!(n, 480);
            }
            let active_rms = (single_out
                .iter()
                .skip(active_ch)
                .step_by(ch)
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / 480.0)
                .sqrt();
            assert!(
                active_rms > 0.25,
                "layout={layout:?} ch={active_ch} active_rms={active_rms:.4}"
            );
            for other in 0..ch {
                if other == active_ch {
                    continue;
                }
                let leak_rms = (single_out
                    .iter()
                    .skip(other)
                    .step_by(ch)
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    / 480.0)
                    .sqrt();
                assert!(
                    leak_rms < 1e-3,
                    "layout={layout:?} active={active_ch} leaked into ch={other}: rms={leak_rms:.6}"
                );
            }
        }

        // Verify VBR silence collapse across all substreams.
        enc.reset();
        let zeros = vec![0.0f32; 480 * ch];
        let mut last_len = 0usize;
        for _ in 0..6 {
            last_len = enc.encode_packet(&zeros, CeltFrameSize::Ms10, &mut pkt).unwrap();
        }
        // Each self-delimiting silent stream = 4 B (TOC + len=2 + 2 B), last = 3 B.
        let expected_silent_len = (layout.streams() - 1) * 4 + 3;
        assert_eq!(last_len, expected_silent_len);
    }
}

#[test]
fn surround_51_and_71_5ms_quality_isolation_and_vbr_silence() {
    let mut rng = Rng::new(0x5171_0005);
    for (layout, bitrate, min_snr_db) in [
        (SurroundLayout::Surround51, 256_000u32, 18.0),
        (SurroundLayout::Surround71, 450_000u32, 18.0),
    ] {
        let ch = layout.channels();
        let mut enc = OpusMultistreamEncoder::new_surround(layout).unwrap();
        enc.set_bitrate(bitrate).unwrap();
        let mut dec = OpusMultistreamDecoder::new_surround(layout).unwrap();

        let frames = 60usize; // 300 ms at 5 ms/frame
        let frame_samples = 240usize;
        let mut all_in = vec![0.0f32; frames * frame_samples * ch];
        let mut all_out = vec![0.0f32; frames * frame_samples * ch];
        let mut pkt = [0u8; 1180];
        let mut max_pkt = 0usize;

        for f in 0..frames {
            let in_slice = &mut all_in[f * frame_samples * ch..(f + 1) * frame_samples * ch];
            let out_slice = &mut all_out[f * frame_samples * ch..(f + 1) * frame_samples * ch];
            fill_surround_signal(&mut rng, layout, 0, f, frame_samples, in_slice);
            let len = enc.encode_packet(in_slice, CeltFrameSize::Ms5, &mut pkt).unwrap();
            assert!(len <= 1180, "5ms packet exceeded AudioExtendedDatagram limit: {len}");
            max_pkt = max_pkt.max(len);
            assert!(validate_multistream_packet(&pkt[..len], layout.streams(), Some(240)));
            assert!(!validate_multistream_packet(&pkt[..len], layout.streams(), Some(480)));
            let n = dec.decode_packet(Some(&pkt[..len]), out_slice, 240).unwrap();
            assert_eq!(n, 240);
            if enc.final_range() != dec.final_range() {
                panic!(
                    "layout={layout:?} f={f} len={len} enc_rng=0x{:08x} dec_rng=0x{:08x}",
                    enc.final_range(),
                    dec.final_range()
                );
            }
        }

        let lag = enc.lookahead();
        for c in 0..ch {
            let snr = channel_snr_db(&all_in, &all_out, ch, c, lag);
            let floor = if c == ch - 1 { 13.0 } else { min_snr_db };
            assert!(
                snr >= floor,
                "5ms layout={layout:?} ch={c} SNR={snr:.2} dB < {floor:.1} dB (max_pkt={max_pkt})"
            );
        }

        // Verify 5 ms PLC produces finite samples without panicking.
        let mut plc_out = vec![0.0f32; 240 * ch];
        for _ in 0..6 {
            let n = dec.decode_packet(None, &mut plc_out, 240).unwrap();
            assert_eq!(n, 240);
            assert!(plc_out.iter().all(|v| v.is_finite()));
        }

        // Verify VBR silence collapse at 5 ms across all substreams.
        enc.reset();
        let zeros = vec![0.0f32; 240 * ch];
        let mut last_len = 0usize;
        for _ in 0..10 {
            last_len = enc.encode_packet(&zeros, CeltFrameSize::Ms5, &mut pkt).unwrap();
        }
        let expected_silent_len = (layout.streams() - 1) * 4 + 3;
        assert_eq!(last_len, expected_silent_len);
    }
}

#[test]
fn multistream_fuzz_and_adversarial_packets_never_panic() {
    let mut rng = Rng::new(0xBAD0_5171);
    let mut dec51 = OpusMultistreamDecoder::new_surround(SurroundLayout::Surround51).unwrap();
    let mut dec71 = OpusMultistreamDecoder::new_surround(SurroundLayout::Surround71).unwrap();
    let mut pcm51 = vec![0.0f32; 480 * 6];
    let mut pcm71 = vec![0.0f32; 480 * 8];
    let mut buf = [0u8; 256];

    for iter in 0..5_000 {
        let len = (rng.next_u32() as usize) % (buf.len() + 1);
        for b in &mut buf[..len] {
            *b = (rng.next_u32() & 0xFF) as u8;
        }
        let pkt = &buf[..len];
        let _ = validate_multistream_packet(pkt, 4, Some(480));
        let _ = validate_multistream_packet(pkt, 5, Some(480));
        if let Ok(n) = dec51.decode_packet(Some(pkt), &mut pcm51, 480) {
            assert!(n <= 480);
            assert!(pcm51[..n * 6].iter().all(|v| v.is_finite()));
        }
        if let Ok(n) = dec71.decode_packet(Some(pkt), &mut pcm71, 480) {
            assert!(n <= 480);
            assert!(pcm71[..n * 8].iter().all(|v| v.is_finite()));
        }
        if iter % 500 == 0 {
            dec51.reset();
            dec71.reset();
        }
    }

    // BufferTooSmall and InvalidArgument checks.
    let mut enc = OpusMultistreamEncoder::new_surround(SurroundLayout::Surround51).unwrap();
    let pcm = vec![0.0f32; 480 * 6];
    let mut tiny = [0u8; 8];
    assert_eq!(
        enc.encode_packet(&pcm, CeltFrameSize::Ms10, &mut tiny),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        dec51.decode_packet(None, &mut pcm51[..100], 480),
        Err(Error::BufferTooSmall)
    );
}

#[test]
fn export_encoder_packets_for_libopus_oracle_when_requested() {
    let Ok(out_path) = std::env::var("OPUS_MS_ENC_ORACLE_OUT") else {
        return;
    };
    let mut w = BufWriter::new(File::create(&out_path).expect("create oracle out"));
    let mut rng = Rng::new(0x5171_E4C0);
    let cases = [
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms10,
            256_000u32,
            true,
            true,
            0usize,
            25usize,
        ),
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms10,
            256_000u32,
            true,
            true,
            1usize,
            25usize,
        ),
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms10,
            256_000u32,
            true,
            true,
            2usize,
            25usize,
        ),
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms10,
            320_000u32,
            false,
            false,
            3usize,
            25usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms10,
            384_000u32,
            true,
            true,
            0usize,
            25usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms10,
            384_000u32,
            true,
            true,
            1usize,
            25usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms10,
            384_000u32,
            true,
            true,
            2usize,
            25usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms10,
            450_000u32,
            false,
            false,
            3usize,
            25usize,
        ),
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms5,
            256_000u32,
            true,
            true,
            0usize,
            40usize,
        ),
        (
            SurroundLayout::Surround51,
            CeltFrameSize::Ms5,
            384_000u32,
            true,
            true,
            1usize,
            40usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms5,
            450_000u32,
            true,
            true,
            0usize,
            40usize,
        ),
        (
            SurroundLayout::Surround71,
            CeltFrameSize::Ms5,
            512_000u32,
            true,
            true,
            1usize,
            40usize,
        ),
    ];

    w.write_all(&(cases.len() as u32).to_le_bytes()).unwrap();
    let mut pkt = [0u8; 1190];
    for (layout, frame_size, bitrate, vbr, cvbr, kind, num_frames) in cases {
        let ch = layout.channels();
        let frame_samples = frame_size.samples_48k();
        let mut enc = OpusMultistreamEncoder::new_surround(layout).unwrap();
        enc.set_bitrate(bitrate).unwrap();
        enc.set_bandwidth(Bandwidth::Fullband);
        enc.set_vbr(vbr);
        enc.set_vbr_constraint(cvbr);

        w.write_all(&[ch as u8, layout.streams() as u8, layout.coupled_streams() as u8, 0u8])
            .unwrap();
        w.write_all(layout.mapping()).unwrap();
        w.write_all(&(frame_samples as u32).to_le_bytes()).unwrap();
        w.write_all(&(num_frames as u32).to_le_bytes()).unwrap();

        let mut pcm = vec![0.0f32; frame_samples * ch];
        for f in 0..num_frames {
            fill_surround_signal(&mut rng, layout, kind, f, frame_samples, &mut pcm);
            let len = enc.encode_packet(&pcm, frame_size, &mut pkt).unwrap();
            w.write_all(&(len as u32).to_le_bytes()).unwrap();
            w.write_all(&enc.final_range().to_le_bytes()).unwrap();
            w.write_all(&pkt[..len]).unwrap();
            for &s in &pcm {
                w.write_all(&s.to_le_bytes()).unwrap();
            }
        }
    }
    w.flush().unwrap();
}

#[test]
fn decode_libopus_multistream_oracle_when_provided() {
    let Ok(in_path) = std::env::var("OPUS_MS_DEC_ORACLE_IN") else {
        return;
    };
    let mut r = BufReader::new(File::open(&in_path).expect("open oracle in"));
    let read_u32 = |r: &mut BufReader<File>| -> u32 {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).unwrap();
        u32::from_le_bytes(b)
    };
    let num_cases = read_u32(&mut r) as usize;
    let mut total_frames = 0usize;
    let mut max_abs_diff = 0.0f32;
    for case_idx in 0..num_cases {
        let mut hdr = [0u8; 4];
        r.read_exact(&mut hdr).unwrap();
        let ch = hdr[0] as usize;
        let streams = hdr[1] as usize;
        let coupled = hdr[2] as usize;
        let mut mapping = vec![0u8; ch];
        r.read_exact(&mut mapping).unwrap();
        let frame_samples = read_u32(&mut r) as usize;
        let num_frames = read_u32(&mut r) as usize;

        let mut dec = OpusMultistreamDecoder::new(ch, streams, coupled, &mapping).unwrap();
        let mut pcm = vec![0.0f32; frame_samples * ch];
        let mut ref_pcm = vec![0.0f32; frame_samples * ch];

        let mut had_plc = false;
        for f in 0..num_frames {
            let pkt_len = read_u32(&mut r) as usize;
            let expected_rng = read_u32(&mut r);
            let mut pkt = vec![0u8; pkt_len];
            if pkt_len > 0 {
                r.read_exact(&mut pkt).unwrap();
                assert!(
                    validate_multistream_packet(&pkt, streams, Some(frame_samples)),
                    "case {case_idx} frame {f}: validator rejected valid libopus packet"
                );
            }
            for s in &mut ref_pcm {
                let mut b = [0u8; 4];
                r.read_exact(&mut b).unwrap();
                *s = f32::from_le_bytes(b);
            }
            let decoded = dec
                .decode_packet(if pkt_len == 0 { None } else { Some(&pkt) }, &mut pcm, frame_samples)
                .unwrap();
            assert_eq!(decoded, frame_samples);
            assert!(pcm.iter().all(|v| v.is_finite()));
            if pkt_len > 0 {
                assert_eq!(
                    dec.final_range(),
                    expected_rng,
                    "case {case_idx} frame {f}: range mismatch"
                );
                if !had_plc {
                    for (&a, &b) in pcm.iter().zip(ref_pcm.iter()) {
                        let d = (a - b).abs();
                        if d > max_abs_diff {
                            max_abs_diff = d;
                        }
                        assert!(
                            d < 2e-3,
                            "case {case_idx} frame {f}: PCM diff {d} (rust={a}, libopus={b})"
                        );
                    }
                }
            } else {
                had_plc = true;
            }
            total_frames += 1;
        }
    }
    eprintln!(
        "multistream decoder oracle: {num_cases} cases, {total_frames} frames, 0 range mismatches, max_abs_diff={max_abs_diff:.6}"
    );
}

#[test]
fn bench_multistream_when_requested() {
    if std::env::var("OPUS_BENCH").is_err() {
        return;
    }
    let mut rng = Rng::new(0x5171_BEEF);
    let frames = 1_000usize;
    for (name, layout, frame_size, bitrate) in [
        (
            "5.1 256k 10ms",
            SurroundLayout::Surround51,
            CeltFrameSize::Ms10,
            256_000u32,
        ),
        (
            "7.1 450k 10ms",
            SurroundLayout::Surround71,
            CeltFrameSize::Ms10,
            450_000u32,
        ),
        (
            "5.1 256k 5ms",
            SurroundLayout::Surround51,
            CeltFrameSize::Ms5,
            256_000u32,
        ),
        (
            "7.1 450k 5ms",
            SurroundLayout::Surround71,
            CeltFrameSize::Ms5,
            450_000u32,
        ),
    ] {
        let ch = layout.channels();
        let frame_samples = frame_size.samples_48k();
        let frame_ms = frame_samples as f64 / 48.0;
        let mut enc = OpusMultistreamEncoder::new_surround(layout).unwrap();
        enc.set_bitrate(bitrate).unwrap();
        let mut dec = OpusMultistreamDecoder::new_surround(layout).unwrap();
        let mut inputs = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut pcm = vec![0.0f32; frame_samples * ch];
            fill_surround_signal(&mut rng, layout, 0, f, frame_samples, &mut pcm);
            inputs.push(pcm);
        }
        let mut packets = Vec::with_capacity(frames);
        let mut pkt = [0u8; 1190];
        let mut total_bytes = 0usize;

        let t0 = Instant::now();
        for inp in &inputs {
            let len = enc.encode_packet(inp, frame_size, &mut pkt).unwrap();
            total_bytes += len;
            packets.push(pkt[..len].to_vec());
        }
        let enc_us = t0.elapsed().as_secs_f64() * 1e6 / (frames as f64);

        let mut out = vec![0.0f32; frame_samples * ch];
        let t1 = Instant::now();
        for p in &packets {
            let n = dec.decode_packet(Some(p), &mut out, frame_samples).unwrap();
            assert_eq!(n, frame_samples);
        }
        let dec_us = t1.elapsed().as_secs_f64() * 1e6 / (frames as f64);
        let avg_bytes = total_bytes as f64 / frames as f64;
        eprintln!(
            "rust/opus MS {name}: enc={enc_us:.1} µs/{frame_ms:.0}ms ({:.2}% RT)  dec={dec_us:.1} µs/{frame_ms:.0}ms ({:.2}% RT)  avg={avg_bytes:.1} B/pkt",
            enc_us / (frame_ms * 10.0),
            dec_us / (frame_ms * 10.0)
        );
    }
}
