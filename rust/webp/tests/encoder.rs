use glassact_webp::vp8l_enc_transforms::sub_pixels;
use glassact_webp::vp8l_huffman_enc::{HuffEncScratch, compute_code_lengths};
use glassact_webp::vp8l_lz77::{distance_to_plane_code, prefix_encode};
use glassact_webp::vp8l_transforms::add_pixels;
use glassact_webp::{Decoder, Encoder, Format, probe};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn sub_pixels_is_exact_inverse_of_add_pixels() {
    let corners = [
        0x0000_0000u32,
        0xFFFF_FFFF,
        0x00FF_00FF,
        0xFF00_FF00,
        0x0101_0101,
        0xFEFE_FEFE,
        0x807F_00FF,
        0x7F80_FF00,
    ];
    for &a in &corners {
        for &b in &corners {
            let d = sub_pixels(a, b);
            assert_eq!(add_pixels(d, b), a, "a={a:#x} b={b:#x}");
        }
    }
    let mut state = 0x51A0_DEAD_BEEF_1234u64;
    for _ in 0..10_000 {
        let a = splitmix64(&mut state) as u32;
        let b = splitmix64(&mut state) as u32;
        assert_eq!(add_pixels(sub_pixels(a, b), b), a);
    }
}

#[test]
fn length_limited_huffman_kraft_exact_on_fibonacci_and_random() {
    let mut scratch = HuffEncScratch::default();
    // Fibonacci weights force unconstrained Huffman depth > 15 (and > 7).
    let mut fib = [0u32; 30];
    fib[0] = 1;
    fib[1] = 1;
    for i in 2..fib.len() {
        fib[i] = fib[i - 1].saturating_add(fib[i - 2]);
    }
    for &max_bits in &[7u32, 15u32] {
        let mut lens = vec![0u8; fib.len()];
        let n = compute_code_lengths(&fib, max_bits, &mut lens, &mut scratch);
        assert_eq!(n, fib.len());
        let mut kraft = 0u64;
        for &l in &lens {
            assert!((1..=max_bits as u8).contains(&l), "len={l} max={max_bits}");
            kraft += 1u64 << (max_bits - l as u32);
        }
        assert_eq!(kraft, 1u64 << max_bits, "Kraft sum mismatch for max_bits={max_bits}");
    }

    // Random skewed histograms up to 280 symbols.
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for case in 0..100 {
        let size = 3 + (case % 278);
        let mut freqs = vec![0u32; size];
        for f in &mut freqs {
            if (splitmix64(&mut state) & 3) != 0 {
                let shift = (splitmix64(&mut state) % 20) as u32;
                *f = 1 + ((splitmix64(&mut state) as u32) >> shift);
            }
        }
        let mut lens = vec![0u8; size];
        let n = compute_code_lengths(&freqs, 15, &mut lens, &mut scratch);
        if n >= 2 {
            let mut kraft = 0u64;
            for (&f, &l) in freqs.iter().zip(lens.iter()) {
                if f > 0 {
                    assert!((1..=15).contains(&l));
                    kraft += 1u64 << (15 - l as u32);
                } else {
                    assert_eq!(l, 0);
                }
            }
            assert_eq!(kraft, 1u64 << 15, "case={case}");
        }
    }
}

#[test]
fn prefix_encode_and_2d_distance_round_trip() {
    for val in 1..=4096usize {
        let (code, extra_bits, extra_val) = prefix_encode(val);
        let decoded = if code < 4 {
            code + 1
        } else {
            let eb = (code - 2) >> 1;
            assert_eq!(eb as u32, extra_bits);
            let offset = (2 + (code & 1)) << eb;
            offset + (extra_val as usize) + 1
        };
        assert_eq!(decoded, val, "prefix_encode val={val}");
    }

    // Verify 2D plane code encodes every (width, dist) validly.
    for width in [1usize, 2, 3, 7, 8, 16, 64, 512] {
        for dist in 1..=512usize {
            let pc = distance_to_plane_code(width, dist);
            assert!(pc >= 1);
            if pc > 120 {
                assert_eq!(pc - 120, dist);
            }
        }
    }
}

fn verify_roundtrip(enc: &mut Encoder, dec: &mut Decoder, bgra: &[u8], w: u32, h: u32, effort: u8, label: &str) {
    let mut encoded = vec![0u8; bgra.len() * 2 + 1024];
    let n = enc
        .encode_lossless_bgra(bgra, w, h, effort, &mut encoded)
        .unwrap_or_else(|e| panic!("encode failed on {label} {w}x{h} e={effort}: {e:?}"));
    let stream = &encoded[..n];

    let f = probe(stream).unwrap_or_else(|e| panic!("probe failed on {label} {w}x{h} e={effort}: {e:?}"));
    assert_eq!(f.width, w, "{label}");
    assert_eq!(f.height, h, "{label}");
    assert_eq!(f.format, Format::Lossless, "{label}");

    let mut decoded = vec![0xAAu8; bgra.len()];
    let dn = dec
        .decode_lossless_bgra(stream, w, h, &mut decoded)
        .unwrap_or_else(|e| panic!("decode failed on {label} {w}x{h} e={effort}: {e:?}"));
    assert_eq!(dn, bgra.len(), "{label}");
    assert_eq!(
        decoded, bgra,
        "pixel mismatch on {label} {w}x{h} e={effort} (encoded {n}B)"
    );
}

#[test]
fn vp8l_encoder_round_trips_all_content_types_dimensions_and_efforts() {
    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut state = 0xCAFE_BABE_1234_5678u64;

    // 1. Edge dimensions including 1x1, odd sizes, and 64x64.
    for &(w, h) in &[(1u32, 1u32), (1, 7), (7, 1), (2, 2), (3, 5), (17, 13), (64, 64)] {
        let total = (w * h) as usize;
        // Solid
        let mut solid = vec![0u8; total * 4];
        for px in solid.as_chunks_mut::<4>().0 {
            *px = [0x11, 0x22, 0x33, 0xFF];
        }
        // 2-color text-like pattern
        let mut two_color = vec![0u8; total * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let c = if ((x ^ y) & 3) == 0 {
                    [0xEE, 0xEE, 0xEE, 0xFF]
                } else {
                    [0x1E, 0x1E, 0x22, 0xFF]
                };
                two_color[(y * w as usize + x) * 4..(y * w as usize + x + 1) * 4].copy_from_slice(&c);
            }
        }
        // Smooth photo-like gradient + noise
        let mut grad = vec![0u8; total * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let n = (splitmix64(&mut state) & 7) as u8;
                let px = [
                    ((x * 4) as u8).wrapping_add(n),
                    ((y * 4) as u8).wrapping_add(n),
                    (((x + y) * 2) as u8).wrapping_add(n),
                    0xFF,
                ];
                grad[(y * w as usize + x) * 4..(y * w as usize + x + 1) * 4].copy_from_slice(&px);
            }
        }
        // Transparent exact = 1 preservation (non-zero RGB under alpha == 0!)
        let mut exact_alpha = vec![0u8; total * 4];
        for (i, px) in exact_alpha.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [
                (i * 13) as u8,
                (i * 29) as u8,
                (i * 53) as u8,
                if (i & 1) == 0 { 0 } else { (i * 7) as u8 },
            ];
        }

        for &effort in &[0u8, 1, 4, 6] {
            verify_roundtrip(&mut enc, &mut dec, &solid, w, h, effort, "solid");
            verify_roundtrip(&mut enc, &mut dec, &two_color, w, h, effort, "two_color");
            verify_roundtrip(&mut enc, &mut dec, &grad, w, h, effort, "grad");
            verify_roundtrip(&mut enc, &mut dec, &exact_alpha, w, h, effort, "exact_alpha");
        }
    }

    // 2. Palette sizes: 3, 4, 15, 16, 17, 64, 255, 256 colors on 64x64.
    for &k in &[3usize, 4, 15, 16, 17, 64, 255, 256] {
        let palette: Vec<[u8; 4]> = (0..k)
            .map(|i| {
                [
                    (i.wrapping_mul(37) & 0xFF) as u8,
                    (i.wrapping_mul(73) & 0xFF) as u8,
                    (i.wrapping_mul(113) & 0xFF) as u8,
                    0xFF,
                ]
            })
            .collect();
        let mut buf = vec![0u8; 64 * 64 * 4];
        for (i, px) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let idx = if (i & 7) < 5 { 0 } else { i % k };
            *px = palette[idx];
        }
        for &effort in &[0u8, 1, 4] {
            verify_roundtrip(&mut enc, &mut dec, &buf, 64, 64, effort, &format!("pal_{k}"));
        }
    }

    // 3. Large mixed stripe (256x128 = 32,768 px) exercising meta-Huffman clustering.
    let (sw, sh) = (256usize, 128usize);
    let mut stripe = vec![0u8; sw * sh * 4];
    for y in 0..sh {
        for x in 0..sw {
            let px = if x < 80 {
                // Solid UI sidebar
                [0x28, 0x28, 0x2B, 0xFF]
            } else if x < 160 {
                // High-contrast text region
                if ((x % 6) < 2) && ((y % 12) < 8) {
                    [0xF0, 0xF0, 0xF0, 0xFF]
                } else {
                    [0x18, 0x18, 0x1C, 0xFF]
                }
            } else {
                // Smooth textured photo region
                let r = splitmix64(&mut state);
                [
                    ((x * 3) as u8).wrapping_add((r & 15) as u8),
                    ((y * 2) as u8).wrapping_add(((r >> 4) & 15) as u8),
                    ((x + y) as u8).wrapping_add(((r >> 8) & 15) as u8),
                    0xFF,
                ]
            };
            stripe[(y * sw + x) * 4..(y * sw + x + 1) * 4].copy_from_slice(&px);
        }
    }
    for &effort in &[0u8, 1, 4] {
        verify_roundtrip(&mut enc, &mut dec, &stripe, sw as u32, sh as u32, effort, "meta_stripe");
    }

    // 4. Incompressible random noise (verifies uniform 8-bit Huffman / active_cl == 1 edge case).
    let mut noise = vec![0u8; 64 * 64 * 4];
    for b in &mut noise {
        *b = (splitmix64(&mut state) & 0xFF) as u8;
    }
    for &effort in &[0u8, 1, 4] {
        verify_roundtrip(&mut enc, &mut dec, &noise, 64, 64, effort, "noise");
    }
}

#[test]
fn simd_vp8l_encoder_kernels_match_scalar_bit_exact() {
    use glassact_webp::{simd_vp8l_enc, vp8l_enc_transforms};
    let mut state = 0xE1C0_DE51_CAFE_BABEu64;

    // 1. has_non_opaque_alpha & forward_subtract_green across edge lengths
    for &len in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 67] {
        let mut opaque: Vec<u32> = (0..len)
            .map(|_| (splitmix64(&mut state) as u32) | 0xFF00_0000)
            .collect();
        assert!(!simd_vp8l_enc::has_non_opaque_alpha(&opaque));
        assert!(!vp8l_enc_transforms::has_non_opaque_alpha_scalar(&opaque));
        opaque[len - 1] &= 0xFEFF_FFFF;
        assert!(simd_vp8l_enc::has_non_opaque_alpha(&opaque));
        assert!(vp8l_enc_transforms::has_non_opaque_alpha_scalar(&opaque));

        let mut sg_simd = opaque.clone();
        let mut sg_ref = opaque;
        simd_vp8l_enc::forward_subtract_green(&mut sg_simd);
        vp8l_enc_transforms::forward_subtract_green_scalar(&mut sg_ref);
        assert_eq!(sg_simd, sg_ref, "forward_subtract_green len={len}");
    }

    // 2. predictor_block_sads_14 & predictor_span_residuals across all 14 modes
    for &(w, h) in &[(4usize, 4usize), (7, 5), (16, 16), (33, 19), (64, 64)] {
        let mut img: Vec<u32> = (0..w * h).map(|_| splitmix64(&mut state) as u32).collect();
        // Inject corner 0x00/0x80/0xFF patterns so `-128` signed abs edge case is hit.
        for (i, px) in img.iter_mut().enumerate().take(w.min(16)) {
            *px = match i % 4 {
                0 => 0x0000_0000,
                1 => 0x8080_8080,
                2 => 0xFFFF_FFFF,
                _ => 0x7F80_01FE,
            };
        }
        let sads_simd = simd_vp8l_enc::predictor_block_sads_14(&img, w, 0, w, 0, h);
        let sads_ref = simd_vp8l_enc::predictor_block_sads_14_scalar(&img, w, 0, w, 0, h);
        assert_eq!(sads_simd, sads_ref, "predictor_block_sads_14 {w}x{h}");

        let sub_x0 = w / 4;
        let sub_x1 = (w * 3 / 4).max(sub_x0 + 1).min(w);
        let sub_y0 = h / 4;
        let sub_y1 = (h * 3 / 4).max(sub_y0 + 1).min(h);
        let sads_simd2 = simd_vp8l_enc::predictor_block_sads_14(&img, w, sub_x0, sub_x1, sub_y0, sub_y1);
        let sads_ref2 = simd_vp8l_enc::predictor_block_sads_14_scalar(&img, w, sub_x0, sub_x1, sub_y0, sub_y1);
        assert_eq!(sads_simd2, sads_ref2, "predictor_block_sads_14 sub {w}x{h}");

        if w >= 3 {
            let n = w - 2;
            let row = &img[w..2 * w];
            let upper = &img[0..w];
            for mode in 0..14u32 {
                let mut dst_simd = vec![0u32; n];
                let mut dst_ref = vec![0u32; n];
                simd_vp8l_enc::predictor_span_residuals(
                    mode,
                    &row[1..w - 1],
                    &row[0..w - 2],
                    &upper[0..w - 2],
                    &upper[1..w - 1],
                    &upper[2..w],
                    &mut dst_simd,
                );
                simd_vp8l_enc::predictor_span_residuals_scalar(
                    mode,
                    &row[1..w - 1],
                    &row[0..w - 2],
                    &upper[0..w - 2],
                    &upper[1..w - 1],
                    &upper[2..w],
                    &mut dst_ref,
                );
                assert_eq!(dst_simd, dst_ref, "predictor_span_residuals mode={mode} w={w}");
            }
        }
    }

    // 3. cross_color_stats_block & apply_cross_color_span across lengths & extreme signed values
    for &(w, h) in &[(1usize, 1usize), (7, 5), (16, 16), (25, 13), (32, 32), (65, 19)] {
        let mut img: Vec<u32> = (0..w * h).map(|_| splitmix64(&mut state) as u32).collect();
        let take_n = img.len().min(32);
        for (i, px) in img.iter_mut().enumerate().take(take_n) {
            *px = match i % 5 {
                0 => 0x8080_8080,
                1 => 0x7F7F_7F7F,
                2 => 0xFF00_807F,
                3 => 0x00FF_7F80,
                _ => *px,
            };
        }
        let st_simd = simd_vp8l_enc::cross_color_stats_block(&img, w, 0, w, 0, h);
        let st_ref = vp8l_enc_transforms::cross_color_stats_block_scalar(&img, w, 0, w, 0, h);
        assert_eq!(st_simd, st_ref, "cross_color_stats_block {w}x{h}");

        let sub_x0 = w / 3;
        let sub_x1 = (w * 2 / 3).max(sub_x0 + 1).min(w);
        let sub_y0 = h / 3;
        let sub_y1 = (h * 2 / 3).max(sub_y0 + 1).min(h);
        let st_simd2 = simd_vp8l_enc::cross_color_stats_block(&img, w, sub_x0, sub_x1, sub_y0, sub_y1);
        let st_ref2 = vp8l_enc_transforms::cross_color_stats_block_scalar(&img, w, sub_x0, sub_x1, sub_y0, sub_y1);
        assert_eq!(st_simd2, st_ref2, "cross_color_stats_block sub {w}x{h}");

        for &(g2r, g2b, r2b) in &[(-128i8, -128i8, -128i8), (127, -64, 33), (0, 32, -32), (-1, 1, 127)] {
            let mut a = img.clone();
            let mut b = img.clone();
            simd_vp8l_enc::apply_cross_color_span(&mut a, g2r, g2b, r2b);
            vp8l_enc_transforms::apply_cross_color_span_scalar(&mut b, g2r, g2b, r2b);
            assert_eq!(a, b, "apply_cross_color_span len={} ({g2r},{g2b},{r2b})", img.len());
        }
    }

    // 4. nearest_argb_l1 across lengths 1..=256 including exact ties
    for &len in &[1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 127, 255, 256] {
        let mut cands: Vec<u32> = (0..len).map(|_| splitmix64(&mut state) as u32).collect();
        let target = splitmix64(&mut state) as u32;
        if len >= 6 {
            // Inject duplicate tie at two indices to verify lowest-index tie-breaking.
            let tie = target ^ 0x0001_0000;
            cands[len - 2] = tie;
            cands[2] = tie;
        }
        assert_eq!(
            simd_vp8l_enc::nearest_argb_l1(target, &cands),
            vp8l_enc_transforms::nearest_argb_l1_scalar(target, &cands),
            "nearest_argb_l1 len={len}"
        );
    }
}

#[cfg(feature = "capi")]
#[test]
fn capi_encoder_round_trips_and_handles_nulls() {
    use glassact_webp::capi::*;
    let mut bgra = vec![0u8; 32 * 32 * 4];
    for (i, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *px = [(i & 0xFF) as u8, ((i * 3) & 0xFF) as u8, ((i * 7) & 0xFF) as u8, 0xFF];
    }
    unsafe {
        let enc = gwebp_encoder_new();
        assert!(!enc.is_null());
        let mut dst = vec![0u8; bgra.len() * 2];
        assert_eq!(
            gwebp_encode_lossless_bgra(
                core::ptr::null_mut(),
                bgra.as_ptr(),
                bgra.len(),
                32,
                32,
                4,
                dst.as_mut_ptr(),
                dst.len()
            ),
            0
        );
        let n = gwebp_encode_lossless_bgra(enc, bgra.as_ptr(), bgra.len(), 32, 32, 4, dst.as_mut_ptr(), dst.len());
        assert!(n > 20 && n < bgra.len());

        let dec = gwebp_decoder_new();
        let mut out = vec![0u8; bgra.len()];
        let dn = gwebp_decode_bgra(dec, dst.as_ptr(), n, 32, 32, 1, out.as_mut_ptr(), out.len());
        assert_eq!(dn, bgra.len());
        assert_eq!(out, bgra);

        gwebp_decoder_free(dec);
        gwebp_encoder_free(enc);
        gwebp_encoder_free(core::ptr::null_mut());
    }
}

#[test]
fn vp8_tight_predictors_match_decoder_bit_exact() {
    use glassact_webp::vp8_dsp::{predict_4x4, predict_8x8, predict_16x16};
    use glassact_webp::vp8_enc_dsp::{
        Neighbors4x4, predict_4x4_tight, predict_8x8_tight, predict_16x16_tight, predict_all_4x4,
    };
    use glassact_webp::vp8_tables::{DC_PRED, H_PRED, NUM_BMODES, TM_PRED, V_PRED};

    let mut state = 0x71E4_89AB_CDEF_0123u64;
    let mut next_u8 = || -> u8 { (splitmix64(&mut state) & 0xFF) as u8 };

    // 16x16
    for &mode in &[DC_PRED, V_PRED, H_PRED, TM_PRED] {
        for &has_top in &[false, true] {
            for &has_left in &[false, true] {
                let stride = 32;
                let offset = stride + 8;
                let mut plane = vec![0u8; 20 * stride];
                for b in &mut plane {
                    *b = next_u8();
                }
                let top: [u8; 16] = plane[offset - stride..offset - stride + 16].try_into().unwrap();
                let mut left = [0u8; 16];
                for r in 0..16 {
                    left[r] = plane[offset + r * stride - 1];
                }
                let tl = plane[offset - stride - 1];

                predict_16x16(mode, has_top, has_left, &mut plane, offset, stride);
                let mut tight = [0u8; 256];
                predict_16x16_tight(mode, has_top, has_left, &top, &left, tl, &mut tight);
                for r in 0..16 {
                    assert_eq!(
                        &plane[offset + r * stride..offset + r * stride + 16],
                        &tight[r * 16..r * 16 + 16],
                        "16x16 mismatch mode={mode} top={has_top} left={has_left} row={r}"
                    );
                }
            }
        }
    }

    // 8x8
    for &mode in &[DC_PRED, V_PRED, H_PRED, TM_PRED] {
        for &has_top in &[false, true] {
            for &has_left in &[false, true] {
                let stride = 24;
                let offset = stride + 8;
                let mut plane = vec![0u8; 12 * stride];
                for b in &mut plane {
                    *b = next_u8();
                }
                let top: [u8; 8] = plane[offset - stride..offset - stride + 8].try_into().unwrap();
                let mut left = [0u8; 8];
                for r in 0..8 {
                    left[r] = plane[offset + r * stride - 1];
                }
                let tl = plane[offset - stride - 1];

                predict_8x8(mode, has_top, has_left, &mut plane, offset, stride);
                let mut tight = [0u8; 64];
                predict_8x8_tight(mode, has_top, has_left, &top, &left, tl, &mut tight);
                for r in 0..8 {
                    assert_eq!(
                        &plane[offset + r * stride..offset + r * stride + 8],
                        &tight[r * 8..r * 8 + 8],
                        "8x8 mismatch mode={mode} top={has_top} left={has_left} row={r}"
                    );
                }
            }
        }
    }

    // 4x4 (all 10 modes)
    for mode in 0..NUM_BMODES as u8 {
        for _ in 0..20 {
            let stride = 16;
            let offset = stride + 4;
            let mut plane = vec![0u8; 8 * stride];
            for b in &mut plane {
                *b = next_u8();
            }
            let tr = [next_u8(), next_u8(), next_u8(), next_u8()];
            let nb = Neighbors4x4 {
                tl: plane[offset - stride - 1],
                top: plane[offset - stride..offset - stride + 4].try_into().unwrap(),
                tr,
                left: [
                    plane[offset - 1],
                    plane[offset + stride - 1],
                    plane[offset + 2 * stride - 1],
                    plane[offset + 3 * stride - 1],
                ],
            };
            predict_4x4(mode, &mut plane, offset, stride, tr);
            let mut tight = [0u8; 16];
            predict_4x4_tight(mode, &nb, &mut tight);
            let mut all = [[0u8; 16]; 10];
            predict_all_4x4(&nb, &mut all);
            assert_eq!(all[mode as usize], tight, "predict_all_4x4 mismatch mode={mode}");
            for r in 0..4 {
                assert_eq!(
                    &plane[offset + r * stride..offset + r * stride + 4],
                    &tight[r * 4..r * 4 + 4],
                    "4x4 mismatch mode={mode} row={r}"
                );
            }
        }
    }
}

fn psnr_bgra(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0u64;
    let mut count = 0u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = pa[c] as i64 - pb[c] as i64;
            sse += (d * d) as u64;
            count += 1;
        }
    }
    if sse == 0 {
        return 99.0;
    }
    let mse = sse as f64 / count as f64;
    10.0 * (255.0 * 255.0 / mse).log10()
}

#[test]
fn vp8_lossy_encoder_round_trips_all_sizes_contents_and_qualities() {
    use glassact_webp::{Error, Format};

    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut state = 0x2026_1204_8888_4242u64;

    let sizes: &[(u32, u32)] = &[
        (1, 1),
        (1, 17),
        (17, 1),
        (7, 9),
        (15, 15),
        (16, 16),
        (17, 17),
        (31, 33),
        (64, 64),
        (128, 64),
        (240, 136),
        (256, 128),
    ];

    for &(w, h) in sizes {
        let len = (w * h * 4) as usize;
        // Smooth gradient + crisp UI box + text-like high-contrast bars.
        let mut bgra = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let in_box = x >= w / 4 && x < (w * 3) / 4 && y >= h / 4 && y < (h * 3) / 4;
                if in_box && ((x ^ y) & 3) == 0 {
                    bgra[o] = 240;
                    bgra[o + 1] = 240;
                    bgra[o + 2] = 240;
                } else if in_box {
                    bgra[o] = 24;
                    bgra[o + 1] = 28;
                    bgra[o + 2] = 36;
                } else {
                    bgra[o] = ((x * 255) / w.max(1)) as u8;
                    bgra[o + 1] = ((y * 255) / h.max(1)) as u8;
                    bgra[o + 2] = (((x + y) * 180) / (w + h).max(1)) as u8;
                }
                bgra[o + 3] = 0xFF;
            }
        }

        let mut dst = vec![0u8; len * 2 + 4096];
        let mut out = vec![0u8; len];
        let mut prev_psnr = 0.0f64;

        for &q in &[20.0f32, 65.0, 90.0] {
            let n = enc
                .encode_lossy_bgra(&bgra, w, h, q, &mut dst)
                .unwrap_or_else(|e| panic!("encode failed {w}x{h} q={q}: {e:?}"));
            assert!(n >= 30 && (n & 1) == 0, "RIFF chunk must be even-sized, got {n}");

            let feat = probe(&dst[..n]).expect("probe failed");
            assert_eq!(feat.width, w);
            assert_eq!(feat.height, h);
            assert_eq!(feat.format, Format::Lossy);
            assert!(!feat.has_alpha);
            assert!(!feat.has_animation);

            // Lossless-only decode must reject VP8 lossy bitstreams (INV-1).
            assert!(dec.decode_lossless_bgra(&dst[..n], w, h, &mut out).is_err());

            // General decode must succeed cleanly.
            let dn = dec
                .decode_bgra(&dst[..n], w, h, &mut out)
                .unwrap_or_else(|e| panic!("decode failed {w}x{h} q={q}: {e:?}"));
            assert_eq!(dn, len);

            let psnr = psnr_bgra(&bgra, &out);
            if w >= 16 && h >= 16 {
                assert!(
                    psnr >= prev_psnr - 0.5,
                    "PSNR should not regress as quality rises: {w}x{h} q={q} psnr={psnr:.2} < prev={prev_psnr:.2}"
                );
                if q >= 90.0 {
                    assert!(psnr >= 32.0, "expected >= 32 dB at q=90 on {w}x{h}, got {psnr:.2} dB");
                }
            }
            prev_psnr = psnr;
        }
    }

    // Strided encode with padded row stride + solid image (exercises `use_skip_proba` path!).
    let (w, h, stride) = (128u32, 64u32, 128 * 4 + 48);
    let mut strided = vec![0xAAu8; stride * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let o = y * stride + x * 4;
            strided[o] = 60;
            strided[o + 1] = 120;
            strided[o + 2] = 200;
            strided[o + 3] = 0xFF;
        }
    }
    let mut dst = vec![0u8; 65536];
    let n = enc
        .encode_lossy_bgra_strided(&strided, w, h, stride, 75.0, &mut dst)
        .expect("strided solid encode failed");
    assert!(n < 512, "solid 128x64 should compress tightly via skip MBs, got {n} B");
    let mut out = vec![0u8; (w * h * 4) as usize];
    assert_eq!(dec.decode_bgra(&dst[..n], w, h, &mut out).unwrap(), out.len());
    // Solid flat color should round-trip with minimal error (just BT.601 YUV quantization).
    for px in out.as_chunks::<4>().0 {
        assert!((px[0] as i32 - 60).abs() <= 3);
        assert!((px[1] as i32 - 120).abs() <= 3);
        assert!((px[2] as i32 - 200).abs() <= 3);
        assert_eq!(px[3], 0xFF);
    }

    // Random noisy photo-like input at q=0, q=50, q=100 (exercises CAT5/CAT6 levels).
    let mut noise = vec![0u8; 64 * 64 * 4];
    for px in noise.as_chunks_mut::<4>().0 {
        let r = splitmix64(&mut state);
        px[0] = (r & 0xFF) as u8;
        px[1] = ((r >> 8) & 0xFF) as u8;
        px[2] = ((r >> 16) & 0xFF) as u8;
        px[3] = 0xFF;
    }
    let mut out64 = vec![0u8; 64 * 64 * 4];
    for &q in &[0.0f32, 50.0, 100.0] {
        let n = enc.encode_lossy_bgra(&noise, 64, 64, q, &mut dst).unwrap();
        assert_eq!(dec.decode_bgra(&dst[..n], 64, 64, &mut out64).unwrap(), out64.len());
    }

    // Error handling: buffer too small, bad dims, NaN quality, bad stride.
    assert_eq!(
        enc.encode_lossy_bgra(&noise, 64, 64, 75.0, &mut dst[..20]),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        enc.encode_lossy_bgra(&noise, 0, 64, 75.0, &mut dst),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(
        enc.encode_lossy_bgra(&noise, 64, 64, f32::NAN, &mut dst),
        Err(Error::InvalidHeader)
    );
    assert_eq!(
        enc.encode_lossy_bgra_strided(&noise, 64, 64, 64 * 4 - 4, 75.0, &mut dst),
        Err(Error::DimensionMismatch)
    );
}

#[test]
fn vp8_fast_lossy_tiles_round_trip_cleanly() {
    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut state = 0x51A7_BEEF_1234_5678u64;
    let mut dst = vec![0u8; 65536];

    for &(w, h) in &[(64u32, 64u32), (37, 64), (64, 19), (17, 23)] {
        let len = (w * h * 4) as usize;
        let mut bgra = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let jitter = (splitmix64(&mut state) & 15) as u8;
                bgra[o] = ((x * 3 + y * 2) as u8).wrapping_add(jitter);
                bgra[o + 1] = ((x * 2 + y * 4) as u8).wrapping_add(jitter >> 1);
                bgra[o + 2] = (220u8.wrapping_sub((x * 3) as u8)).wrapping_add(jitter >> 2);
                bgra[o + 3] = 0xFF;
            }
        }
        let mut out = vec![0u8; len];
        let mut out_full = vec![0u8; len];
        let psnr_of = |a_buf: &[u8], b_buf: &[u8]| -> f64 {
            let mut mse = 0.0f64;
            for (a, b) in a_buf.as_chunks::<4>().0.iter().zip(b_buf.as_chunks::<4>().0.iter()) {
                for ch in 0..3 {
                    let d = a[ch] as f64 - b[ch] as f64;
                    mse += d * d;
                }
                assert_eq!(b[3], 0xFF);
            }
            mse /= (w * h * 3) as f64;
            if mse == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 / mse).log10() }
        };
        for &q in &[50.0f32, 65.0, 80.0] {
            let nf = enc.encode_lossy_bgra(&bgra, w, h, q, &mut dst).unwrap();
            assert_eq!(dec.decode_bgra(&dst[..nf], w, h, &mut out_full).unwrap(), len);
            let psnr_full = psnr_of(&bgra, &out_full);

            let n = enc.encode_lossy_fast_bgra(&bgra, w, h, q, &mut dst).unwrap();
            assert!(n > 20 && n < len, "fast VP8 {w}x{h} q={q}: got {n} B");
            assert_eq!(dec.decode_bgra(&dst[..n], w, h, &mut out).unwrap(), len);
            let psnr_fast = psnr_of(&bgra, &out);
            assert!(
                psnr_fast >= psnr_full - 2.5,
                "fast VP8 {w}x{h} q={q} PSNR {psnr_fast:.2} dB vs full {psnr_full:.2} dB ({n} B vs {nf} B)"
            );
        }
    }

    #[cfg(feature = "capi")]
    {
        use glassact_webp::capi::*;
        let mut bgra = vec![0x80u8; 64 * 64 * 4];
        for (i, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [(i & 0xFF) as u8, ((i * 3) & 0xFF) as u8, ((i * 5) & 0xFF) as u8, 0xFF];
        }
        unsafe {
            let e = gwebp_encoder_new();
            let d = gwebp_decoder_new();
            let n = gwebp_encode_lossy_fast_bgra(e, bgra.as_ptr(), bgra.len(), 64, 64, 65.0, dst.as_mut_ptr(), dst.len());
            assert!(n > 20 && n < bgra.len());
            let mut out = vec![0u8; bgra.len()];
            assert_eq!(gwebp_decode_bgra(d, dst.as_ptr(), n, 64, 64, 0, out.as_mut_ptr(), out.len()), bgra.len());
            assert_eq!(
                gwebp_encode_lossy_fast_bgra(core::ptr::null_mut(), bgra.as_ptr(), bgra.len(), 64, 64, 65.0, dst.as_mut_ptr(), dst.len()),
                0
            );
            gwebp_decoder_free(d);
            gwebp_encoder_free(e);
        }
    }
}

#[test]
fn rgb10a2_bit_split_vp8l_round_trips_all_sizes_modes_and_efforts() {
    use glassact_webp::rgb10a2::{
        LSB_MODE_CONST, LSB_MODE_MSB_TOP2, LSB_MODE_PACKED6_RAW, Lsb6Kind, extract_rgb10a2_lsb6,
        extract_rgb10a2_msb8_bgra, packed6_byte_count,
    };

    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut state = 0x10B1_7A2C_9900_3311u64;

    let pack = |r: u32, g: u32, b: u32, a: u32| -> [u8; 4] {
        (((a & 3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)).to_le_bytes()
    };

    for &(w, h) in &[(1u32, 1u32), (7, 5), (17, 13), (64, 64), (128, 32)] {
        let pixels = (w * h) as usize;
        let byte_len = pixels * 4;
        let p6_len = packed6_byte_count(pixels);
        let mut msb_buf = vec![0u8; byte_len + 4096];
        let mut lsb_buf = vec![0u8; p6_len];
        let mut out = vec![0u8; byte_len];

        // 0 = msbTop2 (8-bit SDR promoted to 10-bit), 1 = const non-top2, 2 = true 10-bit + varying alpha
        for kind_idx in 0..3 {
            let mut src = vec![0u8; byte_len];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = y * w as usize + x;
                    let word = match kind_idx {
                        0 => {
                            let r8 = ((x * 5 + y * 3) & 0xFF) as u32;
                            let g8 = ((x * 7 + y * 2) & 0xFF) as u32;
                            let b8 = ((x * 3 + y * 11) & 0xFF) as u32;
                            pack((r8 << 2) | (r8 >> 6), (g8 << 2) | (g8 >> 6), (b8 << 2) | (b8 >> 6), 3)
                        }
                        1 => {
                            let r8 = ((x * 4 + 3) & 0xFF) as u32;
                            let g8 = ((y * 4 + 5) & 0xFF) as u32;
                            let b8 = (((x + y) * 2 + 7) & 0xFF) as u32;
                            pack((r8 << 2) | 1, (g8 << 2) | 2, (b8 << 2) | 3, 3)
                        }
                        _ => {
                            let r = ((x * 13 + y * 7 + (splitmix64(&mut state) as usize & 3)) & 0x3FF) as u32;
                            let g = ((x * 5 + y * 11 + (splitmix64(&mut state) as usize & 3)) & 0x3FF) as u32;
                            let b = ((x * 9 + y * 3 + (splitmix64(&mut state) as usize & 3)) & 0x3FF) as u32;
                            let a = ((x + y) & 3) as u32;
                            pack(r, g, b, a)
                        }
                    };
                    src[i * 4..i * 4 + 4].copy_from_slice(&word);
                }
            }

            for &effort in &[0u8, 1, 4] {
                let (msb_len, kind) = enc
                    .encode_lossless_rgb10a2_msb(&src, w, h, effort, &mut msb_buf, &mut lsb_buf)
                    .unwrap();
                assert!(msb_len > 20);
                if kind_idx == 0 {
                    assert_eq!(kind, Lsb6Kind::MsbTop2);
                } else if kind_idx == 1 {
                    assert_eq!(kind, Lsb6Kind::Const((1 << 4) | (2 << 2) | 3));
                }

                // Standalone extract_rgb10a2_lsb6 must match identically.
                let mut lsb_check = vec![0u8; p6_len];
                let kind2 = extract_rgb10a2_lsb6(&src, pixels, &mut lsb_check).unwrap();
                assert_eq!(kind2, kind);
                if matches!(kind, Lsb6Kind::Packed6(_)) {
                    assert_eq!(lsb_check, lsb_buf);
                }

                let (mode, lsb_slice): (u8, &[u8]) = match kind {
                    Lsb6Kind::MsbTop2 => (LSB_MODE_MSB_TOP2, &[]),
                    Lsb6Kind::Const(v) => {
                        lsb_check[0] = v;
                        (LSB_MODE_CONST, &lsb_check[..1])
                    }
                    Lsb6Kind::Packed6(len) => (LSB_MODE_PACKED6_RAW, &lsb_buf[..len]),
                };
                out.fill(0);
                let dn = dec
                    .decode_lossless_rgb10a2(&msb_buf[..msb_len], mode, lsb_slice, w, h, &mut out)
                    .unwrap();
                assert_eq!(dn, byte_len);
                assert_eq!(out, src, "rgb10a2 roundtrip mismatch {w}x{h} kind={kind_idx} e={effort}");
            }
        }
    }

    // Transient MSB8 lossy VP8 first-paint helper round-trip.
    let w = 64u32;
    let h = 64u32;
    let pixels = (w * h) as usize;
    let mut src10 = vec![0u8; pixels * 4];
    for y in 0..64 {
        for x in 0..64 {
            let v = (((x + y) * 8) & 0x3FF) as u32;
            src10[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4].copy_from_slice(&pack(v, v, v, 3));
        }
    }
    let mut msb_bgra = vec![0u8; pixels * 4];
    assert_eq!(extract_rgb10a2_msb8_bgra(&src10, pixels, &mut msb_bgra).unwrap(), pixels * 4);
    let mut vp8_out = vec![0u8; pixels * 4];
    let n = enc.encode_lossy_bgra(&msb_bgra, w, h, 90.0, &mut vp8_out).unwrap();
    let mut dec10 = vec![0u8; pixels * 4];
    assert_eq!(dec.decode_bgra_to_rgb10a2(&vp8_out[..n], w, h, &mut dec10).unwrap(), pixels * 4);
    for px in dec10.as_chunks::<4>().0 {
        let word = u32::from_le_bytes(*px);
        assert_eq!(word >> 30, 3, "expanded 10-bit lossy pixel must be opaque");
    }

    #[cfg(feature = "capi")]
    {
        use glassact_webp::capi::*;
        unsafe {
            let e = gwebp_encoder_new();
            let d = gwebp_decoder_new();
            let mut msb = vec![0u8; pixels * 4 + 4096];
            let mut lsb = vec![0u8; packed6_byte_count(pixels)];
            let mut mode = 0u8;
            let mut meta = 0usize;
            let n = gwebp_encode_lossless_rgb10a2_msb(
                e,
                src10.as_ptr(),
                src10.len(),
                w,
                h,
                1,
                msb.as_mut_ptr(),
                msb.len(),
                lsb.as_mut_ptr(),
                lsb.len(),
                &mut mode,
                &mut meta,
            );
            assert!(n > 20);
            let mut out = vec![0u8; pixels * 4];
            let const_byte = meta as u8;
            let (lsb_ptr, lsb_len) = match mode {
                LSB_MODE_MSB_TOP2 => (core::ptr::null(), 0),
                LSB_MODE_CONST => (&const_byte as *const u8, 1),
                _ => (lsb.as_ptr(), meta),
            };
            let dn = gwebp_decode_lossless_rgb10a2(
                d,
                msb.as_ptr(),
                n,
                mode,
                lsb_ptr,
                lsb_len,
                w,
                h,
                out.as_mut_ptr(),
                out.len(),
            );
            assert_eq!(dn, src10.len());
            assert_eq!(out, src10);
            // Null safety checks
            assert_eq!(
                gwebp_encode_lossless_rgb10a2_msb(
                    core::ptr::null_mut(),
                    src10.as_ptr(),
                    src10.len(),
                    w,
                    h,
                    1,
                    msb.as_mut_ptr(),
                    msb.len(),
                    lsb.as_mut_ptr(),
                    lsb.len(),
                    &mut mode,
                    &mut meta,
                ),
                0
            );
            assert_eq!(
                gwebp_decode_lossless_rgb10a2(
                    d,
                    msb.as_ptr(),
                    n,
                    LSB_MODE_PACKED6_RAW,
                    core::ptr::null(),
                    10,
                    w,
                    h,
                    out.as_mut_ptr(),
                    out.len(),
                ),
                0
            );
            gwebp_decoder_free(d);
            gwebp_encoder_free(e);
        }
    }
}
