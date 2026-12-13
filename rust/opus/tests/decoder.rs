use std::fs;
use std::io::{Cursor, Read};

use glassact_opus::{CeltDecoder, Error};

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

#[test]
fn differential_against_libopus_oracle_when_provided() {
    let Ok(path) = std::env::var("OPUS_ORACLE_FILE") else {
        return;
    };
    let data = fs::read(&path).expect("failed to read OPUS_ORACLE_FILE");
    let mut cur = Cursor::new(data.as_slice());
    let num_cases = read_u32(&mut cur);
    assert!(num_cases > 0);

    let mut total_frames = 0usize;
    let mut range_mismatches = 0usize;
    let mut worst_non_plc_snr = f64::INFINITY;

    for ci in 0..num_cases {
        let _enc_ch = read_u32(&mut cur) as usize;
        let dec_ch = read_u32(&mut cur) as usize;
        let frame_size = read_u32(&mut cur) as usize;
        let bitrate = read_u32(&mut cur);
        let num_frames = read_u32(&mut cur) as usize;

        let mut dec = CeltDecoder::new(dec_ch).unwrap();
        let mut out_pcm = vec![0.0f32; frame_size * dec_ch];
        let mut ref_pcm = vec![0.0f32; frame_size * dec_ch];
        let mut pkt = Vec::new();

        let mut sig_e = 0.0f64;
        let mut err_e = 0.0f64;
        let mut max_err = 0.0f32;
        let mut case_has_loss = false;
        let mut case_range_bad = 0usize;

        for fi in 0..num_frames {
            let pkt_len = read_u32(&mut cur) as usize;
            let expected_range = read_u32(&mut cur);
            pkt.resize(pkt_len, 0);
            if pkt_len > 0 {
                cur.read_exact(&mut pkt).unwrap();
            } else {
                case_has_loss = true;
            }
            let mut raw = vec![0u8; frame_size * dec_ch * 4];
            cur.read_exact(&mut raw).unwrap();
            let (chunks, _) = raw.as_chunks::<4>();
            for (slot, &chunk) in ref_pcm.iter_mut().zip(chunks) {
                *slot = f32::from_le_bytes(chunk);
            }

            let decoded = dec
                .decode_packet(if pkt_len > 0 { Some(&pkt) } else { None }, &mut out_pcm, frame_size)
                .unwrap_or_else(|e| panic!("case {ci} frame {fi} decode error: {e:?}"));
            assert_eq!(decoded, frame_size);

            let got_range = dec.final_range();
            if pkt_len > 0 && got_range != expected_range {
                if case_range_bad < 3 {
                    eprintln!(
                        "RANGE MISMATCH case={ci} frame={fi} pkt_len={pkt_len} toc=0x{:02x} got=0x{got_range:08x} expected=0x{expected_range:08x}",
                        pkt[0]
                    );
                }
                case_range_bad += 1;
                range_mismatches += 1;
            }

            for (&g, &r) in out_pcm.iter().zip(ref_pcm.iter()) {
                assert!(g.is_finite(), "non-finite output case={ci} frame={fi}");
                let d = (g - r) as f64;
                sig_e += (r as f64) * (r as f64);
                err_e += d * d;
                max_err = max_err.max((g - r).abs());
            }
            total_frames += 1;
        }

        let snr = if err_e > 0.0 && sig_e > 0.0 {
            10.0 * (sig_e / err_e).log10()
        } else {
            999.0
        };
        eprintln!(
            "case {ci:2}: dec_ch={dec_ch} N={frame_size:3} br={bitrate:6} frames={num_frames:2} loss={case_has_loss:<5} range_bad={case_range_bad} SNR={snr:6.2} dB max_err={max_err:.2e}"
        );
        if !case_has_loss {
            worst_non_plc_snr = worst_non_plc_snr.min(snr);
            if snr <= 50.0 {
                eprintln!(
                    "  LOW SNR case {ci}: first 6 got={:?} ref={:?}",
                    &out_pcm[..6],
                    &ref_pcm[..6]
                );
            }
        } else {
            eprintln!("  PLC case {ci}: SNR={snr:.2} dB");
        }
    }

    assert_eq!(
        range_mismatches, 0,
        "expected 0 OPUS_GET_FINAL_RANGE mismatches across {total_frames} frames"
    );
    assert!(
        worst_non_plc_snr > 50.0,
        "worst non-PLC SNR too low: {worst_non_plc_snr:.2} dB"
    );
    eprintln!(
        "ALL {num_cases} cases ({total_frames} frames) bit-exact range match! worst non-PLC SNR = {worst_non_plc_snr:.2} dB"
    );
}

#[test]
fn hostile_input_is_bounded_and_finite() {
    let mut dec = CeltDecoder::new(2).unwrap();
    let mut pcm = [42.0f32; 960 * 2 + 4];
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let mut next_u64 = || {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for i in 0..1024 {
        let len = (next_u64() % 1300) as usize;
        let mut pkt = vec![0u8; len];
        for b in &mut pkt {
            *b = next_u64() as u8;
        }
        // Force valid CELT TOC half the time to stress every CELT decoder path.
        if i % 2 == 0 && !pkt.is_empty() {
            let cfg = 16 + (next_u64() % 16) as u8;
            let stereo = ((next_u64() & 1) as u8) << 2;
            let code = (next_u64() & 3) as u8;
            pkt[0] = (cfg << 3) | stereo | code;
        }
        pcm[0] = 42.0;
        pcm[1] = 42.0;
        let end = pcm.len();
        pcm[end - 2] = 42.0;
        pcm[end - 1] = 42.0;
        if let Ok(n) = dec.decode_packet(Some(&pkt), &mut pcm[2..end - 2], 960) {
            assert!(n <= 960);
            assert!(pcm[2..2 + n * 2].iter().all(|v| v.is_finite()));
        }
        assert_eq!(pcm[0], 42.0);
        assert_eq!(pcm[1], 42.0);
        assert_eq!(pcm[end - 2], 42.0);
        assert_eq!(pcm[end - 1], 42.0);
    }

    // Rejects SILK and Hybrid TOCs cleanly in Stage 1.
    assert_eq!(
        dec.decode_packet(Some(&[0x00, 0x01, 0x02]), &mut pcm[..960], 480),
        Err(Error::UnsupportedMode)
    );
    assert_eq!(
        dec.decode_packet(Some(&[0x60, 0x01, 0x02]), &mut pcm[..960], 480),
        Err(Error::UnsupportedMode)
    );
}

#[test]
fn silence_and_multiframe_packets_decode_cleanly() {
    let mut dec = CeltDecoder::new(2).unwrap();
    let mut pcm = vec![0.0f32; 960 * 2];

    // Code 0: 10 ms FB stereo silence frame (TOC 0xF4, 2-byte silence payload).
    let code0 = [0xF4u8, 0xFF, 0xFE];
    let n = dec.decode_packet(Some(&code0), &mut pcm, 480).unwrap();
    assert_eq!(n, 480);
    assert!(pcm[..480 * 2].iter().all(|v| v.is_finite() && v.abs() < 1e-6));
    let r0 = dec.final_range();
    assert_ne!(r0, 0);

    // Code 1: 2 equal-sized 10 ms FB stereo silence frames -> 960 samples, XORed range.
    dec.reset();
    let code1 = [0xF5u8, 0xFF, 0xFE, 0xFF, 0xFE];
    let n = dec.decode_packet(Some(&code1), &mut pcm, 960).unwrap();
    assert_eq!(n, 960);
    assert!(pcm[..960 * 2].iter().all(|v| v.is_finite() && v.abs() < 1e-6));
    // Two identical independent range-decoded silence frames XOR to 0.
    assert_eq!(dec.final_range(), 0);

    // Code 2: 2 variable-sized 10 ms frames: 2-byte silence + 0-byte DTX frame.
    let code2 = [0xF6u8, 0x02, 0xFF, 0xFE];
    let n = dec.decode_packet(Some(&code2), &mut pcm, 960).unwrap();
    assert_eq!(n, 960);
    assert!(pcm[..960 * 2].iter().all(|v| v.is_finite()));
    assert_eq!(dec.final_range(), r0);

    // Code 3 CBR + padding: 3 x 2.5 ms FB stereo silence frames + 4 bytes zero padding.
    // TOC: config 28 (0xE0) | stereo (0x04) | code 3 (0x03) = 0xE7.
    // Frame count byte: VBR=0 | P=1 (0x40) | M=3 (0x03) = 0x43; padding len = 4.
    let code3_cbr_pad = [0xE7u8, 0x43, 0x04, 0xFF, 0xFE, 0xFF, 0xFE, 0xFF, 0xFE, 0, 0, 0, 0];
    let n = dec.decode_packet(Some(&code3_cbr_pad), &mut pcm, 480).unwrap();
    assert_eq!(n, 360);
    assert!(pcm[..360 * 2].iter().all(|v| v.is_finite()));

    // Code 3 VBR with embedded 0-byte DTX frame: 3 x 2.5 ms (sizes: 2, 0, 2).
    let code3_vbr_dtx = [0xE7u8, 0x83, 0x02, 0x00, 0xFF, 0xFE, 0xFF, 0xFE];
    let n = dec.decode_packet(Some(&code3_vbr_dtx), &mut pcm, 480).unwrap();
    assert_eq!(n, 360);
    assert!(pcm[..360 * 2].iter().all(|v| v.is_finite()));
}

#[test]
fn plc_transitions_from_pitch_lpc_to_comfort_noise_and_recovers() {
    let mut dec = CeltDecoder::new(2).unwrap();
    let mut pcm = vec![0.0f32; 960 * 2];

    // PLC before any packet returns exact silence.
    let n = dec.decode_packet(None, &mut pcm, 480).unwrap();
    assert_eq!(n, 480);
    assert!(pcm[..480 * 2].iter().all(|&v| v == 0.0));
    assert_eq!(dec.final_range(), 0);

    // Seed decoder with a valid non-silence 10 ms FB stereo CELT packet.
    let mut pkt = [0u8; 41];
    pkt[0] = 0xF4;
    for (i, b) in pkt[1..].iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(37)).wrapping_add(13);
    }
    let n = dec.decode_packet(Some(&pkt), &mut pcm, 480).unwrap();
    assert_eq!(n, 480);
    assert!(pcm[..480 * 2].iter().all(|v| v.is_finite()));
    assert_ne!(dec.final_range(), 0);

    // 8 consecutive lost packets: frames 0..5 use pitch+LPC PLC, frames 5..8 use comfort-noise PLC.
    for loss_idx in 0..8 {
        let n = dec.decode_packet(None, &mut pcm, 480).unwrap();
        assert_eq!(n, 480, "PLC frame {loss_idx}");
        assert!(
            pcm[..480 * 2].iter().all(|v| v.is_finite()),
            "non-finite PLC output at {loss_idx}"
        );
        assert_eq!(dec.final_range(), 0);
    }

    // Recovery on the next valid packet.
    let n = dec.decode_packet(Some(&pkt), &mut pcm, 480).unwrap();
    assert_eq!(n, 480);
    assert!(pcm[..480 * 2].iter().all(|v| v.is_finite()));
    assert_ne!(dec.final_range(), 0);
}

#[test]
fn reset_restores_bit_exact_state_and_errors_are_checked() {
    assert_eq!(CeltDecoder::new(0).err(), Some(Error::InvalidArgument));
    assert_eq!(CeltDecoder::new(3).err(), Some(Error::InvalidArgument));

    let mut dec = CeltDecoder::new(2).unwrap();
    let mut small = [0.0f32; 100];
    let silence = [0xF4u8, 0xFF, 0xFE];
    assert_eq!(
        dec.decode_packet(Some(&silence), &mut small, 480),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        dec.decode_packet(Some(&silence), &mut [0.0; 960], 240),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        dec.decode_packet(None, &mut [0.0; 960], 100),
        Err(Error::InvalidArgument)
    );
    assert_eq!(dec.decode_packet(None, &mut [0.0; 960], 0), Err(Error::InvalidArgument));
    assert_eq!(
        dec.decode_packet(None, &mut [0.0; 12000], 5880),
        Err(Error::InvalidArgument)
    );

    let mut pkt = [0u8; 33];
    pkt[0] = 0xF4;
    for (i, b) in pkt[1..].iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(53)).wrapping_add(7);
    }
    let mut run1 = vec![0.0f32; 480 * 2];
    let mut run2 = vec![0.0f32; 480 * 2];

    dec.reset();
    dec.decode_packet(Some(&pkt), &mut run1, 480).unwrap();
    let r1 = dec.final_range();
    // Advance state with another decode so reset actually has work to clear.
    dec.decode_packet(Some(&pkt), &mut run2, 480).unwrap();

    dec.reset();
    dec.decode_packet(Some(&pkt), &mut run2, 480).unwrap();
    let r2 = dec.final_range();

    assert_eq!(r1, r2);
    assert_eq!(run1, run2);
}
