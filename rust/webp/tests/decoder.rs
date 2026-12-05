use glassact_webp::bitreader::BitReader;
use glassact_webp::riff;
use glassact_webp::vp8_dsp;
use glassact_webp::vp8l_huffman::{HuffTable, ROOT_BITS};
use glassact_webp::vp8l_transforms::{self, Transform, TransformKind};
use glassact_webp::{Decoder, Error, Format, probe};

/// Minimal bit writer (LSB-first) for synthesizing exact RFC 9649 VP8L test bitstreams.
struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, n: u32) {
        self.acc |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
        }
        self.buf
    }
}

fn wrap_riff(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let pad = payload.len() & 1;
    let riff_size = (4 + 8 + payload.len() + pad) as u32;
    let mut out = Vec::with_capacity(12 + 8 + payload.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if pad == 1 {
        out.push(0);
    }
    out
}

/// Builds a valid solid-color VP8L image (using single-symbol Huffman codes for all 5 trees).
fn build_solid_vp8l(width: u32, height: u32, b: u8, g: u8, r: u8, a: u8) -> Vec<u8> {
    let mut bw = BitWriter::new();
    // Signature 0x2F
    bw.write_bits(0x2F, 8);
    // width-1 (14b), height-1 (14b), alpha_is_used (1b), version (3b = 0)
    bw.write_bits(width - 1, 14);
    bw.write_bits(height - 1, 14);
    bw.write_bits(u32::from(a != 255), 1);
    bw.write_bits(0, 3);
    // No transforms
    bw.write_bits(0, 1);
    // No color cache
    bw.write_bits(0, 1);
    // No meta-Huffman
    bw.write_bits(0, 1);

    // Helper: write a 1-symbol simple Huffman code (is_simple=1, num_symbols_minus_1=0, is_first_8bits=1, sym)
    let write_single = |bw: &mut BitWriter, sym: u32| {
        bw.write_bits(1, 1); // simple
        bw.write_bits(0, 1); // 1 symbol
        bw.write_bits(1, 1); // 8-bit symbol
        bw.write_bits(sym, 8);
    };
    write_single(&mut bw, u32::from(g)); // green
    write_single(&mut bw, u32::from(r)); // red
    write_single(&mut bw, u32::from(b)); // blue
    write_single(&mut bw, u32::from(a)); // alpha
    write_single(&mut bw, 0); // distance (unused)

    // With 0-bit single-symbol codes, all width*height pixels consume 0 payload bits!
    wrap_riff(b"VP8L", &bw.finish())
}

#[test]
fn solid_vp8l_probes_and_decodes_exact_bgra() {
    let webp = build_solid_vp8l(13, 7, 0x11, 0x22, 0x33, 0xCC);
    let f = probe(&webp).expect("probe should succeed");
    assert_eq!(f.width, 13);
    assert_eq!(f.height, 7);
    assert_eq!(f.format, Format::Lossless);
    assert!(f.has_alpha);
    assert!(!f.has_animation);

    let mut dec = Decoder::new();
    let mut out = vec![0xAA; 13 * 7 * 4];
    let written = dec
        .decode_lossless_bgra(&webp, 13, 7, &mut out)
        .expect("decode should succeed");
    assert_eq!(written, 13 * 7 * 4);
    for px in out.as_chunks::<4>().0 {
        assert_eq!(px, &[0x11, 0x22, 0x33, 0xCC]);
    }

    // Wrong expected dims must fail cleanly.
    assert_eq!(
        dec.decode_lossless_bgra(&webp, 14, 7, &mut vec![0; 14 * 7 * 4]),
        Err(Error::DimensionMismatch)
    );
    // Undersized dst must fail cleanly.
    assert_eq!(
        dec.decode_lossless_bgra(&webp, 13, 7, &mut vec![0; 13 * 7 * 4 - 1]),
        Err(Error::BufferTooSmall)
    );
}

#[test]
fn riff_rejects_malformed_and_animation_headers() {
    assert_eq!(riff::parse_container(&[]).err(), Some(Error::Truncated));
    assert_eq!(
        riff::parse_container(b"NOT_A_WEBP_FILE").err(),
        Some(Error::InvalidHeader)
    );
    // VP8X with animation flag set -> probe reports has_animation=true, decode rejects.
    let mut vp8x_body = [0u8; 10];
    vp8x_body[0] = 0x02; // ANIM bit
    vp8x_body[4..7].copy_from_slice(&[3, 0, 0]); // width = 4
    vp8x_body[7..10].copy_from_slice(&[3, 0, 0]); // height = 4
    let anim = wrap_riff(b"VP8X", &vp8x_body);
    let f = probe(&anim).expect("probe reports animated VP8X");
    assert!(f.has_animation);
    assert_eq!(f.width, 4);
    assert_eq!(f.height, 4);
    let mut dec = Decoder::new();
    assert_eq!(dec.decode_bgra(&anim, 4, 4, &mut [0u8; 64]), Err(Error::Unsupported));
}

#[test]
fn bitreader_bounds_and_width_edge_cases() {
    let bytes = [0b1010_0101u8, 0b1100_0011u8, 0xFF, 0x00];
    let mut br = BitReader::new(&bytes);
    assert_eq!(br.read_bits(0), 0);
    assert_eq!(br.read_bits(4), 0b0101);
    assert_eq!(br.read_bits(4), 0b1010);
    assert_eq!(br.read_bits(16), 0xFF00 | 0b1100_0011);
    assert_eq!(br.read_bits(8), 0x00);
    assert!(!br.is_eos());
    let _ = br.read_bits(1);
    assert!(br.is_eos());
}

#[test]
fn huffman_kraft_sum_validation() {
    // Valid 2-symbol tree: lengths [1, 1]
    let mut tbl = HuffTable::default();
    tbl.build(ROOT_BITS, &[1, 1]).expect("valid 2-symbol tree");
    let mut br = BitReader::new(&[0b0000_0010]);
    assert_eq!(tbl.read_symbol(&mut br), 0);
    assert_eq!(tbl.read_symbol(&mut br), 1);

    // Over-subscribed tree [1, 1, 1] must be rejected.
    let mut bad = HuffTable::default();
    assert_eq!(bad.build(ROOT_BITS, &[1, 1, 1]).err(), Some(Error::InvalidBitstream));
    // Under-subscribed tree [2, 2] must be rejected.
    assert_eq!(bad.build(ROOT_BITS, &[2, 2]).err(), Some(Error::InvalidBitstream));
    // Single symbol with length 1 is valid in RFC 9649 (degenerate single-symbol code).
    let mut single = HuffTable::default();
    single.build(ROOT_BITS, &[0, 0, 1, 0]).expect("single symbol");
    let mut br2 = BitReader::new(&[0]);
    assert_eq!(single.read_symbol(&mut br2), 2);
}

#[test]
fn simple_two_symbol_code_matches_libwebp_canonical_order_and_duplicates() {
    // Matching libwebp (`ReadHuffmanCode`): setting `code_lengths[sym0] = 1; code_lengths[sym1] = 1`
    // assigns bit 0 -> min(sym0, sym1) and bit 1 -> max(sym0, sym1).
    let mut bw = BitWriter::new();
    bw.write_bits(0x2F, 8); // VP8L signature
    bw.write_bits(3, 14); // width = 4
    bw.write_bits(0, 14); // height = 1
    bw.write_bits(0, 1); // no alpha
    bw.write_bits(0, 3); // version 0
    bw.write_bits(0, 1); // no transforms
    bw.write_bits(0, 1); // no color cache
    bw.write_bits(0, 1); // no meta-Huffman

    // Green: simple 2-symbol code with sym0 = 200, sym1 = 10 -> canonical: bit 0 = 10, bit 1 = 200.
    bw.write_bits(1, 1); // simple
    bw.write_bits(1, 1); // 2 symbols
    bw.write_bits(1, 1); // sym0 is 8-bit
    bw.write_bits(200, 8); // sym0
    bw.write_bits(10, 8); // sym1

    let write_single = |bw: &mut BitWriter, sym: u32| {
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(1, 1);
        bw.write_bits(sym, 8);
    };
    // Red: simple 2-symbol duplicate code (sym0 == sym1 == 30) -> collapses to 0-bit singleton.
    bw.write_bits(1, 1);
    bw.write_bits(1, 1);
    bw.write_bits(1, 1);
    bw.write_bits(30, 8);
    bw.write_bits(30, 8);

    write_single(&mut bw, 40); // blue
    write_single(&mut bw, 255); // alpha
    write_single(&mut bw, 0); // dist

    // 4 pixel bits: 0, 1, 1, 0 -> greens [10, 200, 200, 10]
    bw.write_bits(0b0110, 4);

    let webp = wrap_riff(b"VP8L", &bw.finish());
    let mut dec = Decoder::new();
    let mut out = [0u8; 4 * 4];
    let n = dec
        .decode_lossless_bgra(&webp, 4, 1, &mut out)
        .expect("decode should succeed");
    assert_eq!(n, 16);
    assert_eq!(out[0..4], [40, 10, 30, 255]);
    assert_eq!(out[4..8], [40, 200, 30, 255]);
    assert_eq!(out[8..12], [40, 200, 30, 255]);
    assert_eq!(out[12..16], [40, 10, 30, 255]);
}

#[test]
fn vp8l_subtract_green_and_color_indexing_round_trip() {
    // Subtract green inverse: R' = R + G, B' = B + G (mod 256).
    let mut pixels = vec![0xFF_10_20_30u32, 0x80_F0_30_E0u32];
    vp8l_transforms::inverse_subtract_green(&mut pixels);
    // Pixel 0: A=FF, R=10+20=30, G=20, B=30+20=50
    assert_eq!(pixels[0], 0xFF_30_20_50);
    // Pixel 1: A=80, R=(F0+30)&FF=20, G=30, B=(E0+30)&FF=10
    assert_eq!(pixels[1], 0x80_20_30_10);

    // Color indexing with 2-color palette (1-bit packing, 8 pixels per u32).
    let palette = vec![0xFF_11_22_33u32, 0xFF_AA_BB_CCu32];
    // Packed green byte 0b0101_0011 -> bits LSB first: 1,1,0,0,1,0,1,0
    let mut packed = vec![0xFF_00_53_00u32];
    let mut scratch = Vec::new();
    let t = Transform {
        kind: TransformKind::ColorIndexing,
        bits: 3, // 1-bit packing -> 8 pixels per u32
        xsize: 8,
        ysize: 1,
        data: palette.clone(),
    };
    vp8l_transforms::inverse_color_indexing(&t, &mut packed, &mut scratch);
    assert_eq!(
        packed,
        vec![
            palette[1], palette[1], palette[0], palette[0], palette[1], palette[0], palette[1], palette[0]
        ]
    );
}

#[test]
fn vp8_idct_dc_only_and_iwht_sanity() {
    // DC-only iDCT: input[0] = 64 -> every output sample += (64 + 4) >> 3 = 8.
    let mut coeffs = [0i16; 16];
    coeffs[0] = 64;
    let mut dst = [100u8; 4 * 8];
    vp8_dsp::inverse_dct4x4_add(&coeffs, &mut dst, 0, 8);
    for r in 0..4 {
        for c in 0..4 {
            assert_eq!(dst[r * 8 + c], 108);
        }
    }

    // DC-only iWHT: input[0] = 24 -> every block DC = (24 + 3) >> 3 = 3.
    let mut wht_in = [0i16; 16];
    wht_in[0] = 24;
    let mut y_coeffs = [0i16; 256];
    vp8_dsp::inverse_wht4x4(&wht_in, &mut y_coeffs);
    for blk in 0..16 {
        assert_eq!(y_coeffs[blk * 16], 3);
    }
}

#[test]
fn hostile_random_and_mutated_inputs_never_panic() {
    let seed_valid = build_solid_vp8l(16, 16, 10, 20, 30, 255);
    let mut dec = Decoder::new();
    let mut out = vec![0u8; 64 * 64 * 4];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // Pure garbage & header-prefixed mutations across 2,000 iterations.
    for i in 0..2000 {
        let mut buf = if i % 2 == 0 {
            seed_valid.clone()
        } else {
            let len = (next_u64() % 256) as usize;
            let mut b = vec![0u8; len];
            for byte in &mut b {
                *byte = (next_u64() & 0xFF) as u8;
            }
            if b.len() >= 16 {
                b[0..4].copy_from_slice(b"RIFF");
                b[8..12].copy_from_slice(b"WEBP");
                let tag = match i % 3 {
                    0 => b"VP8L",
                    1 => b"VP8 ",
                    _ => b"VP8X",
                };
                b[12..16].copy_from_slice(tag);
            }
            b
        };
        if !buf.is_empty() {
            let flips = 1 + (next_u64() % 4) as usize;
            for _ in 0..flips {
                let idx = (next_u64() as usize) % buf.len();
                buf[idx] ^= (next_u64() & 0xFF) as u8;
            }
            if next_u64().is_multiple_of(5) {
                let cut = (next_u64() as usize) % buf.len();
                buf.truncate(cut);
            }
        }
        let _ = probe(&buf);
        let _ = dec.decode_lossless_bgra(&buf, 16, 16, &mut out);
        let _ = dec.decode_bgra(&buf, 16, 16, &mut out);
    }
}

#[cfg(feature = "capi")]
#[test]
fn capi_handles_nulls_and_decodes_cleanly() {
    use glassact_webp::capi::*;
    let webp = build_solid_vp8l(4, 3, 5, 6, 7, 255);
    unsafe {
        assert_eq!(gwebp_probe(core::ptr::null(), 10, core::ptr::null_mut()), 0);
        let mut feat = GWebPFeatures {
            width: 0,
            height: 0,
            format: 0,
            has_alpha: 0,
            has_animation: 0,
            _pad: 0,
        };
        assert_eq!(gwebp_probe(webp.as_ptr(), webp.len(), &mut feat), 1);
        assert_eq!(feat.width, 4);
        assert_eq!(feat.height, 3);
        assert_eq!(feat.format, 2);

        let dec = gwebp_decoder_new();
        assert!(!dec.is_null());
        let mut dst = vec![0u8; 4 * 3 * 4];
        let n = gwebp_decode_bgra(dec, webp.as_ptr(), webp.len(), 4, 3, 1, dst.as_mut_ptr(), dst.len());
        assert_eq!(n, 4 * 3 * 4);
        for px in dst.as_chunks::<4>().0 {
            assert_eq!(px, &[5, 6, 7, 255]);
        }
        assert_eq!(
            gwebp_decode_bgra(
                core::ptr::null_mut(),
                webp.as_ptr(),
                webp.len(),
                4,
                3,
                1,
                dst.as_mut_ptr(),
                dst.len()
            ),
            0
        );
        gwebp_decoder_free(dec);
        gwebp_decoder_free(core::ptr::null_mut());
    }
}

#[test]
fn simd_vp8l_predictors_and_cross_color_match_scalar_bit_exact() {
    use glassact_webp::simd_vp8l;
    let mut state: u64 = 0x51A0_1234_5678_9ABC;
    let mut next_u32 = || -> u32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u32
    };

    for &len in &[1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33, 64, 67] {
        let base: Vec<u32> = (0..len).map(|_| next_u32()).collect();
        let a: Vec<u32> = (0..len).map(|_| next_u32()).collect();
        let b: Vec<u32> = (0..len).map(|_| next_u32()).collect();
        let left = next_u32();

        let mut s0 = base.clone();
        let mut r0 = base.clone();
        simd_vp8l::predictor_mode0(&mut s0);
        simd_vp8l::predictor_mode0_scalar(&mut r0);
        assert_eq!(s0, r0, "mode0 len={len}");

        let mut s1 = base.clone();
        let mut r1 = base.clone();
        let l1s = simd_vp8l::predictor_mode1(&mut s1, left);
        let l1r = simd_vp8l::predictor_mode1_scalar(&mut r1, left);
        assert_eq!((s1, l1s), (r1, l1r), "mode1 len={len}");

        let mut sa = base.clone();
        let mut ra = base.clone();
        simd_vp8l::predictor_add_slice(&mut sa, &a);
        simd_vp8l::predictor_add_slice_scalar(&mut ra, &a);
        assert_eq!(sa, ra, "add_slice len={len}");

        let mut sg = base.clone();
        let mut rg = base.clone();
        simd_vp8l::predictor_add_avg2(&mut sg, &a, &b);
        simd_vp8l::predictor_add_avg2_scalar(&mut rg, &a, &b);
        assert_eq!(sg, rg, "add_avg2 len={len}");

        let c: Vec<u32> = (0..len).map(|_| next_u32()).collect();

        let mut s5 = base.clone();
        let mut r5 = base.clone();
        let l5s = simd_vp8l::predictor_mode5(&mut s5, &a, &b, left);
        let l5r = simd_vp8l::predictor_mode5_scalar(&mut r5, &a, &b, left);
        assert_eq!((s5, l5s), (r5, l5r), "mode5 len={len}");

        let mut s6 = base.clone();
        let mut r6 = base.clone();
        let l6s = simd_vp8l::predictor_mode6(&mut s6, &a, left);
        let l6r = simd_vp8l::predictor_mode6_scalar(&mut r6, &a, left);
        assert_eq!((s6, l6s), (r6, l6r), "mode6 len={len}");

        let mut s7 = base.clone();
        let mut r7 = base.clone();
        let l7s = simd_vp8l::predictor_mode7(&mut s7, &a, left);
        let l7r = simd_vp8l::predictor_mode7_scalar(&mut r7, &a, left);
        assert_eq!((s7, l7s), (r7, l7r), "mode7 len={len}");

        let mut s10 = base.clone();
        let mut r10 = base.clone();
        let l10s = simd_vp8l::predictor_mode10(&mut s10, &a, &b, &c, left);
        let l10r = simd_vp8l::predictor_mode10_scalar(&mut r10, &a, &b, &c, left);
        assert_eq!((s10, l10s), (r10, l10r), "mode10 len={len}");

        let mut s11 = base.clone();
        let mut r11 = base.clone();
        let l11s = simd_vp8l::predictor_mode11(&mut s11, &a, &b, left);
        let l11r = simd_vp8l::predictor_mode11_scalar(&mut r11, &a, &b, left);
        assert_eq!((s11, l11s), (r11, l11r), "mode11 len={len}");

        let mut s12 = base.clone();
        let mut r12 = base.clone();
        let l12s = simd_vp8l::predictor_mode12(&mut s12, &a, &b, left);
        let l12r = simd_vp8l::predictor_mode12_scalar(&mut r12, &a, &b, left);
        assert_eq!((s12, l12s), (r12, l12r), "mode12 len={len}");

        let mut s13 = base.clone();
        let mut r13 = base.clone();
        let l13s = simd_vp8l::predictor_mode13(&mut s13, &a, &b, left);
        let l13r = simd_vp8l::predictor_mode13_scalar(&mut r13, &a, &b, left);
        assert_eq!((s13, l13s), (r13, l13r), "mode13 len={len}");

        let mut sg_s = base.clone();
        let mut sg_r = base.clone();
        simd_vp8l::subtract_green(&mut sg_s);
        simd_vp8l::subtract_green_scalar(&mut sg_r);
        assert_eq!(sg_s, sg_r, "subtract_green len={len}");
    }

    // Exhaustive cross-color check across all 256 green values x all 256 signed coefficients
    // (65,536 combinations) plus varied red/blue/r2b values.
    let mut simd_buf = vec![0u32; 256];
    let mut ref_buf = vec![0u32; 256];
    for c in -128i16..=127 {
        let coeff = c as i8;
        let g2b = c.wrapping_mul(3) as i8;
        let r2b = c.wrapping_mul(-5) as i8;
        for g in 0..256u32 {
            let px = (0xA5 << 24) | (((g * 7 + 13) & 0xFF) << 16) | (g << 8) | ((g * 11 + 3) & 0xFF);
            simd_buf[g as usize] = px;
            ref_buf[g as usize] = px;
        }
        simd_vp8l::cross_color_span(&mut simd_buf, coeff, g2b, r2b);
        simd_vp8l::cross_color_span_scalar(&mut ref_buf, coeff, g2b, r2b);
        assert_eq!(simd_buf, ref_buf, "cross_color coeff={coeff}");
    }
}

#[test]
fn simd_vp8_loopfilter_matches_scalar_bit_exact() {
    use glassact_webp::{simd_vp8_filter, vp8_loopfilter};
    let mut state: u64 = 0xF117_E200_CAFE_BABE;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u8
    };

    let stride = 32usize;
    let pos = 8 * stride + 8;
    for case in 0..120 {
        let mut base = vec![0u8; 32 * stride];
        let mut base_v = vec![0u8; 32 * stride];
        // Mix smooth, sharp, extreme 0/255, and threshold-hugging patterns.
        let spread = match case % 4 {
            0 => 255u8,
            1 => 16,
            2 => 6,
            _ => 64,
        };
        let mid = next_u8();
        for b in &mut base {
            *b = if spread == 255 {
                next_u8()
            } else {
                mid.wrapping_add(next_u8() % spread)
            };
        }
        for b in &mut base_v {
            *b = if spread == 255 {
                next_u8()
            } else {
                mid.wrapping_add(next_u8() % spread)
            };
        }
        let thresh = 4 + (case % 180);
        let ithresh = 1 + (case % 63);
        let hev = case % 3;

        // Horizontal simple
        let (mut s, mut r) = (base.clone(), base.clone());
        simd_vp8_filter::hfilter16_simple(&mut s, pos, stride, thresh);
        vp8_loopfilter::filter_loop_simple_scalar(&mut r, pos, stride, 1, 16, thresh);
        assert_eq!(s, r, "hfilter16_simple case={case}");

        // Vertical simple
        let (mut s, mut r) = (base.clone(), base.clone());
        simd_vp8_filter::vfilter16_simple(&mut s, pos, stride, thresh);
        vp8_loopfilter::filter_loop_simple_scalar(&mut r, pos, 1, stride, 16, thresh);
        assert_eq!(s, r, "vfilter16_simple case={case}");

        // Horizontal MB & sub
        for is_mb in [false, true] {
            let (mut s, mut r) = (base.clone(), base.clone());
            if is_mb {
                simd_vp8_filter::hfilter16_mb(&mut s, pos, stride, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_mb_scalar(&mut r, pos, stride, 1, 16, thresh, ithresh, hev);
            } else {
                simd_vp8_filter::hfilter16_sub(&mut s, pos, stride, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_sub_scalar(&mut r, pos, stride, 1, 16, thresh, ithresh, hev);
            }
            assert_eq!(s, r, "hfilter16 is_mb={is_mb} case={case}");

            let (mut s, mut r) = (base.clone(), base.clone());
            if is_mb {
                simd_vp8_filter::vfilter16_mb(&mut s, pos, stride, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_mb_scalar(&mut r, pos, 1, stride, 16, thresh, ithresh, hev);
            } else {
                simd_vp8_filter::vfilter16_sub(&mut s, pos, stride, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_sub_scalar(&mut r, pos, 1, stride, 16, thresh, ithresh, hev);
            }
            assert_eq!(s, r, "vfilter16 is_mb={is_mb} case={case}");

            // Paired U+V horizontal & vertical
            let (mut su, mut sv, mut ru, mut rv) = (base.clone(), base_v.clone(), base.clone(), base_v.clone());
            simd_vp8_filter::hfilter8uv(&mut su, &mut sv, pos, stride, thresh, ithresh, hev, is_mb);
            if is_mb {
                vp8_loopfilter::filter_loop_mb_scalar(&mut ru, pos, stride, 1, 8, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_mb_scalar(&mut rv, pos, stride, 1, 8, thresh, ithresh, hev);
            } else {
                vp8_loopfilter::filter_loop_sub_scalar(&mut ru, pos, stride, 1, 8, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_sub_scalar(&mut rv, pos, stride, 1, 8, thresh, ithresh, hev);
            }
            assert_eq!((su, sv), (ru, rv), "hfilter8uv is_mb={is_mb} case={case}");

            let (mut su, mut sv, mut ru, mut rv) = (base.clone(), base_v.clone(), base.clone(), base_v.clone());
            simd_vp8_filter::vfilter8uv(&mut su, &mut sv, pos, stride, thresh, ithresh, hev, is_mb);
            if is_mb {
                vp8_loopfilter::filter_loop_mb_scalar(&mut ru, pos, 1, stride, 8, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_mb_scalar(&mut rv, pos, 1, stride, 8, thresh, ithresh, hev);
            } else {
                vp8_loopfilter::filter_loop_sub_scalar(&mut ru, pos, 1, stride, 8, thresh, ithresh, hev);
                vp8_loopfilter::filter_loop_sub_scalar(&mut rv, pos, 1, stride, 8, thresh, ithresh, hev);
            }
            assert_eq!((su, sv), (ru, rv), "vfilter8uv is_mb={is_mb} case={case}");
        }

        // Fused 3-edge interior subblock filters (`hfilter16i_sub` & `vfilter16i_sub`)
        let (mut s, mut r) = (base.clone(), base.clone());
        simd_vp8_filter::hfilter16i_sub(&mut s, pos, stride, thresh, ithresh, hev);
        for k in 1..=3 {
            vp8_loopfilter::filter_loop_sub_scalar(&mut r, pos + k * 4 * stride, stride, 1, 16, thresh, ithresh, hev);
        }
        assert_eq!(s, r, "hfilter16i_sub case={case}");

        let (mut s, mut r) = (base.clone(), base.clone());
        simd_vp8_filter::vfilter16i_sub(&mut s, pos, stride, thresh, ithresh, hev);
        for k in 1..=3 {
            vp8_loopfilter::filter_loop_sub_scalar(&mut r, pos + k * 4, 1, stride, 16, thresh, ithresh, hev);
        }
        assert_eq!(s, r, "vfilter16i_sub case={case}");
    }
}

#[test]
fn simd_vp8_yuv_exhaustive_24bit_and_upsample_match_scalar() {
    use glassact_webp::{simd_vp8_yuv, vp8_yuv};

    // Exhaustive verification of ALL 256^3 = 16,777,216 (y, u, v) triples!
    let a = [0xFFu8; 8];
    let mut dst = [0u8; 32];
    for v in 0..=255u8 {
        let vv = [v; 8];
        for u in 0..=255u8 {
            let uu = [u; 8];
            for y_base in (0..256usize).step_by(8) {
                let yy = [
                    y_base as u8,
                    (y_base + 1) as u8,
                    (y_base + 2) as u8,
                    (y_base + 3) as u8,
                    (y_base + 4) as u8,
                    (y_base + 5) as u8,
                    (y_base + 6) as u8,
                    (y_base + 7) as u8,
                ];
                simd_vp8_yuv::yuv_to_bgra_8(&yy, &uu, &vv, &a, &mut dst);
                for k in 0..8 {
                    let expected = vp8_yuv::yuv_to_bgra_scalar(yy[k], u as u32, v as u32);
                    assert_eq!(
                        &dst[k * 4..k * 4 + 4],
                        &expected,
                        "YUV mismatch y={} u={} v={}",
                        yy[k],
                        u,
                        v
                    );
                }
            }
        }
    }

    // Full fancy upsample check across odd, even, narrow, and wide dimensions (opaque + alpha).
    let mut state: u64 = 0x700F_1234_ABCD_EF01;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u8
    };
    for &(w, h) in &[
        (1usize, 1usize),
        (2, 2),
        (3, 5),
        (15, 7),
        (16, 16),
        (17, 19),
        (33, 8),
        (64, 64),
        (99, 17),
    ] {
        let y_stride = w + 16;
        let uv_stride = w.div_ceil(2) + 16;
        let uv_h = h.div_ceil(2);
        let y: Vec<u8> = (0..h * y_stride).map(|_| next_u8()).collect();
        let u: Vec<u8> = (0..uv_h * uv_stride).map(|_| next_u8()).collect();
        let v: Vec<u8> = (0..uv_h * uv_stride).map(|_| next_u8()).collect();
        let alpha: Vec<u8> = (0..w * h).map(|_| next_u8()).collect();
        for with_alpha in [false, true] {
            let a_opt = if with_alpha { Some(alpha.as_slice()) } else { None };
            let mut s_out = vec![0xAAu8; w * h * 4];
            let mut r_out = vec![0x55u8; w * h * 4];
            vp8_yuv::yuv420_to_bgra_fancy(w, h, &y, y_stride, &u, &v, uv_stride, a_opt, &mut s_out);
            vp8_yuv::yuv420_to_bgra_fancy_scalar(w, h, &y, y_stride, &u, &v, uv_stride, a_opt, &mut r_out);
            assert_eq!(s_out, r_out, "upsample {w}x{h} alpha={with_alpha}");
        }
    }
}

#[test]
fn simd_vp8_dsp_matches_scalar_bit_exact() {
    use glassact_webp::{simd_vp8_dsp, vp8_dsp, vp8_tables};
    let mut state: u64 = 0xD5B0_CAFE_1234_5678;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // 1. iDCT4x4 and DC-only iDCT across random, sparse, and extreme hostile i16 inputs.
    let stride = 32usize;
    let offset = 2 * stride + 7;
    for case in 0..500 {
        let mut coeffs = [0i16; 16];
        for c in &mut coeffs {
            *c = match case % 5 {
                0 => (next_u64() as i16) >> 6,
                1 => next_u64() as i16,
                2 => {
                    if (next_u64() & 3) == 0 {
                        (next_u64() as i16) >> 4
                    } else {
                        0
                    }
                }
                3 => {
                    if (next_u64() & 1) == 0 {
                        i16::MAX
                    } else {
                        i16::MIN
                    }
                }
                _ => ((next_u64() % 33) as i16) - 16,
            };
        }
        let base: Vec<u8> = (0..10 * stride).map(|_| next_u64() as u8).collect();
        let mut dst_simd = base.clone();
        let mut dst_ref = base.clone();
        simd_vp8_dsp::inverse_dct4x4_add(&coeffs, &mut dst_simd, offset, stride);
        vp8_dsp::inverse_dct4x4_add_scalar(&coeffs, &mut dst_ref, offset, stride);
        assert_eq!(dst_simd, dst_ref, "idct4x4 case={case}");

        let dc = coeffs[0];
        let mut dc_simd = base.clone();
        let mut dc_ref = base;
        simd_vp8_dsp::inverse_dct4x4_dc_add(dc, &mut dc_simd, offset, stride);
        vp8_dsp::inverse_dct4x4_dc_add_scalar(dc, &mut dc_ref, offset, stride);
        assert_eq!(dc_simd, dc_ref, "idct4x4_dc case={case} dc={dc}");
    }

    // 2. 16x16 and 8x8 intra predictors across all 4 modes x 4 border combinations.
    let modes = [
        vp8_tables::DC_PRED,
        vp8_tables::V_PRED,
        vp8_tables::H_PRED,
        vp8_tables::TM_PRED,
    ];
    let p_stride = 48usize;
    let p_off = p_stride + 16;
    for case in 0..40 {
        let base: Vec<u8> = (0..20 * p_stride)
            .map(|_| match case % 4 {
                0 => next_u64() as u8,
                1 => {
                    if (next_u64() & 1) == 0 {
                        0
                    } else {
                        255
                    }
                }
                2 => 127 + ((next_u64() % 3) as u8),
                _ => (next_u64() & 0x3F) as u8,
            })
            .collect();
        for &mode in &modes {
            for has_top in [false, true] {
                for has_left in [false, true] {
                    let mut s16 = base.clone();
                    let mut r16 = base.clone();
                    simd_vp8_dsp::predict_16x16(mode, has_top, has_left, &mut s16, p_off, p_stride);
                    vp8_dsp::predict_16x16_scalar(mode, has_top, has_left, &mut r16, p_off, p_stride);
                    assert_eq!(
                        s16, r16,
                        "pred16x16 mode={mode} top={has_top} left={has_left} case={case}"
                    );

                    let mut s8 = base.clone();
                    let mut r8 = base.clone();
                    simd_vp8_dsp::predict_8x8(mode, has_top, has_left, &mut s8, p_off, p_stride);
                    vp8_dsp::predict_8x8_scalar(mode, has_top, has_left, &mut r8, p_off, p_stride);
                    assert_eq!(s8, r8, "pred8x8 mode={mode} top={has_top} left={has_left} case={case}");
                }
            }
        }
    }
}
