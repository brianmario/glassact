//! CLI benchmark driver for the gated GPU-native screen codec CPU prototype.
//!
//! Reads a `.scap` trace directly (pure std-only Apple LZ4 decoder), encodes & decodes
//! N frames at each requested `q` (asserting 100% bit-exact encoder-vs-decoder agreement
//! on every frame!), scores BT.601 luma PSNR + 8x8 SSIM (matching `glassact-bench`'s
//! `lumaQuality`), and optionally scores SSIMULACRA2 via `/opt/homebrew/bin/ssimulacra2`
//! on every `K`th frame (`0, K, 2K, ...`).

use std::env;
use std::fs;
use std::process::Command;
use std::time::Instant;

use glassact_gpu_codec::color::score_bgra;
#[cfg(target_os = "macos")]
use glassact_gpu_codec::metal_decoder::MetalDecoderSession;
#[cfg(target_os = "macos")]
use glassact_gpu_codec::metal_encoder::MetalEncoderSession;
use glassact_gpu_codec::scap::{ScapReader, write_bgra_as_png};
use glassact_gpu_codec::{DecoderSession, EncoderConfig, EncoderSession, FrameModeBreakdown};

fn usage() -> ! {
    eprintln!(
        "usage: gpu-codec-bench --trace <file.scap> [--skip N] [--frames N] [--q Q1,Q2,...] \
         [--threads N] [--ssimulacra2-every K] [--metal-enc] [--metal-dec] [--metal] [--verify-cpu] \
         [--no-score] [--digest] [--dump-png <dir>] [--no-ibc] [--no-cache] [--no-palette] \
         [--no-checker] [--no-tx-skip] [--no-adaptive-chroma] [--no-filter] [--no-qpel] \
         [--no-golden] [--no-key-boost] [--clamp-420] [--clamp-lf] [--compact-sync] \
         [--high-churn-fast] [--per-frame]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut trace_path = String::new();
    let mut skip_frames = 0usize;
    let mut max_frames = 100usize;
    let mut qs: Vec<u8> = vec![12, 20, 28, 36];
    let mut ssimu2_every: Option<usize> = None;
    let mut per_frame = false;
    let mut metal_enc = false;
    let mut metal_dec = false;
    let mut verify_cpu = false;
    let mut no_score = false;
    let mut print_digest = false;
    let mut dump_png_dir: Option<String> = None;
    let mut base_cfg = EncoderConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trace" => {
                i += 1;
                trace_path = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--skip" => {
                i += 1;
                skip_frames = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--frames" => {
                i += 1;
                max_frames = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--q" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| usage());
                qs = raw
                    .split(',')
                    .map(|p| p.parse::<u8>().unwrap_or_else(|_| usage()))
                    .collect();
            }
            "--ssimulacra2-every" => {
                i += 1;
                ssimu2_every = Some(
                    args.get(i)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_else(|| usage()),
                );
            }
            "--threads" => {
                i += 1;
                base_cfg.threads = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--no-ibc" => base_cfg.enable_ibc = false,
            "--no-cache" => base_cfg.enable_patch_cache = false,
            "--no-palette" => base_cfg.enable_palette = false,
            "--no-checker" => base_cfg.enable_checkerboard = false,
            "--no-tx-skip" => base_cfg.enable_tx_skip = false,
            "--no-adaptive-chroma" => base_cfg.enable_adaptive_chroma = false,
            "--no-filter" => base_cfg.enable_postfilter = false,
            "--no-qpel" => base_cfg.enable_qpel = false,
            "--no-golden" => base_cfg.enable_golden = false,
            "--no-key-boost" => base_cfg.enable_key_boost = false,
            "--clamp-420" => base_cfg.clamp_chroma_420 = true,
            "--clamp-lf" => {
                base_cfg.clamp_chroma_420 = true;
                base_cfg.clamp_chroma_lf = true;
            }
            "--compact-sync" => base_cfg.compact_sync = true,
            "--high-churn-fast" => base_cfg.high_churn_fast = true,
            "--per-frame" => per_frame = true,
            "--metal-enc" => metal_enc = true,
            "--metal-dec" => metal_dec = true,
            "--metal" => {
                metal_enc = true;
                metal_dec = true;
            }
            "--verify-cpu" => verify_cpu = true,
            "--no-score" => no_score = true,
            "--digest" => print_digest = true,
            "--dump-png" => {
                i += 1;
                dump_png_dir = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            _ => usage(),
        }
        i += 1;
    }
    if trace_path.is_empty() {
        usage();
    }

    // Load all frames upfront so trace I/O is excluded from codec timing and reused across Q sweep.
    let mut reader = ScapReader::open(&trace_path).expect("open trace");
    let w = reader.header.width;
    let h = reader.header.height;
    let mut skip_buf = vec![0u8; w * h * 4];
    for _ in 0..skip_frames {
        if reader
            .read_frame(&mut skip_buf)
            .expect("skip scap frame")
            .is_none()
        {
            break;
        }
    }
    let mut frames_bgra: Vec<Vec<u8>> = Vec::with_capacity(max_frames);
    for _ in 0..max_frames {
        let mut buf = vec![0u8; w * h * 4];
        match reader.read_frame(&mut buf).expect("read scap frame") {
            Some(_) => frames_bgra.push(buf),
            None => break,
        }
    }
    let n = frames_bgra.len();
    assert!(n > 0, "empty trace");

    let ssimu2_bin = find_ssimulacra2();
    let tmp_dir = format!("/tmp/gsc-s2-{}", std::process::id());
    if ssimu2_every.is_some() && ssimu2_bin.is_some() {
        let _ = fs::create_dir_all(&tmp_dir);
    }

    for &q in &qs {
        let mut cfg = base_cfg.clone();
        cfg.q = q;
        let mut enc = EncoderSession::new(cfg.clone());
        let mut dec = DecoderSession::new(cfg.enable_patch_cache);
        #[cfg(target_os = "macos")]
        let mut gpu_enc_opt = if metal_enc {
            Some(MetalEncoderSession::new(cfg.clone()).expect("MetalEncoderSession::new"))
        } else {
            None
        };
        #[cfg(target_os = "macos")]
        let mut gpu_dec_opt = if metal_dec {
            Some(
                MetalDecoderSession::new(cfg.enable_patch_cache).expect("MetalDecoderSession::new"),
            )
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let _ = (metal_enc, metal_dec, verify_cpu);

        let mut total_bytes = 0usize;
        let mut key_bytes = 0usize;
        let mut psnr_sum = 0.0_f64;
        let mut psnr_finite = 0usize;
        let mut ssim_sum = 0.0_f64;
        let mut rgb_psnr_sum = 0.0_f64;
        let mut s2_scores: Vec<f64> = Vec::new();
        let mut enc_s = 0.0_f64;
        let mut dec_s = 0.0_f64;
        let mut menc_up_s = 0.0_f64;
        let mut menc_gpu_wall_s = 0.0_f64;
        let mut menc_gpu_exec_s = 0.0_f64;
        let mut menc_gmv_s = 0.0_f64;
        let mut menc_ser_s = 0.0_f64;
        let mut menc_cache_s = 0.0_f64;
        let mut menc_total_s = 0.0_f64;
        let mut menc_inter_s = 0.0_f64;
        let mut menc_inter_exec_s = 0.0_f64;
        let mut gpu_parse_s = 0.0_f64;
        let mut gpu_exec_s = 0.0_f64;
        let mut gpu_wall_s = 0.0_f64;
        let mut gpu_cache_s = 0.0_f64;
        let mut gpu_total_s = 0.0_f64;
        let mut gpu_inter_s = 0.0_f64;
        let mut gpu_inter_exec_s = 0.0_f64;
        let mut agg = FrameModeBreakdown::default();
        let mut stream_fnv: u64 = 0xcbf2_9ce4_8422_2325;

        for (fi, bgra) in frames_bgra.iter().enumerate() {
            let (bytes, breakdown, cpu_enc_recon) = {
                #[cfg(target_os = "macos")]
                if let Some(gpu_enc) = gpu_enc_opt.as_mut() {
                    let mres = gpu_enc
                        .encode_bgra(bgra, w, h, fi == 0)
                        .expect("metal encoder must succeed");
                    let mt = mres.timing;
                    menc_up_s += mt.upload_s;
                    menc_gpu_wall_s += mt.gpu_wall_s;
                    menc_gpu_exec_s += mt.gpu_exec_s;
                    menc_gmv_s += mt.cpu_gmv_s;
                    menc_ser_s += mt.cpu_serialize_s;
                    menc_cache_s += mt.cache_update_s;
                    menc_total_s += mt.total_s;
                    if fi > 0 {
                        menc_inter_s += mt.total_s;
                        menc_inter_exec_s += mt.gpu_exec_s;
                    }
                    enc_s += mt.total_s;
                    (mres.bytes, mres.breakdown, None)
                } else {
                    let t0 = Instant::now();
                    let res = enc.encode_bgra(bgra, w, h, fi == 0);
                    enc_s += t0.elapsed().as_secs_f64();
                    (res.bytes, res.breakdown, Some(res.recon))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let t0 = Instant::now();
                    let res = enc.encode_bgra(bgra, w, h, fi == 0);
                    enc_s += t0.elapsed().as_secs_f64();
                    (res.bytes, res.breakdown, Some(res.recon))
                }
            };

            let mut dec_bgra_owned: Vec<u8> = Vec::new();
            {
                #[cfg(target_os = "macos")]
                if let Some(gpu_dec) = gpu_dec_opt.as_mut() {
                    let (gbgra, gt) = gpu_dec
                        .decode_frame_bgra(&bytes)
                        .expect("metal decoder must succeed");
                    gpu_parse_s += gt.cpu_parse_s;
                    gpu_exec_s += gt.gpu_exec_s;
                    gpu_wall_s += gt.gpu_wall_s;
                    gpu_cache_s += gt.cache_update_s;
                    gpu_total_s += gt.total_s;
                    if fi > 0 {
                        gpu_inter_s += gt.total_s;
                        gpu_inter_exec_s += gt.gpu_exec_s;
                    }
                    dec_s += gt.total_s;
                    if verify_cpu {
                        let cpu_ycc = dec.decode_frame(&bytes).expect("cpu dec");
                        if let Some(gpu_enc) = gpu_enc_opt.as_ref() {
                            let enc_ycc = gpu_enc.recon_ycc();
                            assert_eq!(enc_ycc, cpu_ycc, "metal_enc!=cpu_dec at q={q} f={fi}");
                        } else if let Some(ref enc_ycc) = cpu_enc_recon {
                            assert_eq!(enc_ycc, &cpu_ycc, "enc!=cpu_dec at q={q} f={fi}");
                        }
                        let cpu_bgra = cpu_ycc.to_bgra();
                        assert_eq!(
                            gbgra,
                            &cpu_bgra[..],
                            "METAL DEC BGRA MISMATCH at q={q} f={fi}"
                        );
                    }
                    if !no_score {
                        let m = score_bgra(bgra, gbgra, w, h);
                        if per_frame {
                            let b = &breakdown;
                            println!(
                                "  f={fi:02}: {:6.1} KB · PSNR-Y {:5.2} · sb(s={} g={} m={} c={}) mb(s={} i={} n={}) b8(s={} i={} c={} k={} ibc={} ca={} p={}) · B(crs={:.1} mod={:.1} mv={:.1} y={:.1} c={:.1} oh={:.1}) gmvs={:?}",
                                bytes.len() as f64 / 1024.0,
                                m.luma_psnr,
                                b.sb32_skip,
                                b.sb32_golden,
                                b.sb32_global,
                                b.sb32_solid,
                                b.mb16_skip,
                                b.mb16_inter,
                                b.mb16_intra,
                                b.b8_skip,
                                b.b8_inter,
                                b.b8_intra_coarse,
                                b.b8_intra_checker,
                                b.b8_ibc,
                                b.b8_cache,
                                b.b8_palette,
                                b.bits_coarse / 8192.0,
                                b.bits_modes / 8192.0,
                                b.bits_mvs / 8192.0,
                                b.bits_luma / 8192.0,
                                b.bits_chroma / 8192.0,
                                b.bytes_overhead as f64 / 1024.0,
                                &b.global_mvs[..b.global_mvs.len().min(3)],
                            );
                        }
                        if m.luma_psnr.is_finite() {
                            psnr_sum += m.luma_psnr;
                            psnr_finite += 1;
                        }
                        if m.rgb_psnr.is_finite() {
                            rgb_psnr_sum += m.rgb_psnr;
                        }
                        ssim_sum += m.luma_ssim;
                        if let Some(dir) = dump_png_dir.as_deref() {
                            fs::create_dir_all(dir).expect("create dump-png dir");
                            if qs.first() == Some(&q) {
                                let ref_out = format!("{dir}/ref_f{fi:02}.png");
                                write_bgra_as_png(&ref_out, bgra, w, h)
                                    .expect("write ref dump png");
                            }
                            let dist_out = format!("{dir}/q{q:02}_f{fi:02}.png");
                            write_bgra_as_png(&dist_out, gbgra, w, h).expect("write dist dump png");
                        }

                        if let (Some(every), Some(bin)) = (ssimu2_every, ssimu2_bin.as_deref())
                            && fi % every == 0
                        {
                            let ref_p = format!("{tmp_dir}/ref-{fi}.png");
                            let dist_p = format!("{tmp_dir}/dist-{fi}.png");
                            write_bgra_as_png(&ref_p, bgra, w, h).expect("write ref png");
                            write_bgra_as_png(&dist_p, gbgra, w, h).expect("write dist png");
                            let out = Command::new(bin)
                                .args([&ref_p, &dist_p])
                                .output()
                                .expect("run ssimulacra2");
                            assert!(out.status.success(), "ssimulacra2 failed");
                            let txt = String::from_utf8_lossy(&out.stdout);
                            let score: f64 = txt.trim().parse().expect("parse ssimulacra2");
                            s2_scores.push(score);
                            let _ = fs::remove_file(&ref_p);
                            let _ = fs::remove_file(&dist_p);
                        }
                    }
                } else {
                    let t1 = Instant::now();
                    let decoded = dec.decode_frame(&bytes).expect("decoder must succeed");
                    dec_s += t1.elapsed().as_secs_f64();
                    let expected_recon = if let Some(gpu_enc) = gpu_enc_opt.as_ref() {
                        gpu_enc.recon_ycc()
                    } else {
                        cpu_enc_recon.unwrap()
                    };
                    if expected_recon != decoded {
                        let first_y = expected_recon
                            .y
                            .iter()
                            .zip(&decoded.y)
                            .position(|(a, b)| a != b);
                        let first_co = expected_recon
                            .co
                            .iter()
                            .zip(&decoded.co)
                            .position(|(a, b)| a != b);
                        let first_cg = expected_recon
                            .cg
                            .iter()
                            .zip(&decoded.cg)
                            .position(|(a, b)| a != b);
                        panic!(
                            "BIT-EXACT MISMATCH at q={q} frame={fi} (y={first_y:?}, co={first_co:?}, cg={first_cg:?})"
                        );
                    }
                    if !no_score {
                        dec_bgra_owned = decoded.to_bgra();
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let t1 = Instant::now();
                    let decoded = dec.decode_frame(&bytes).expect("decoder must succeed");
                    dec_s += t1.elapsed().as_secs_f64();
                    assert_eq!(cpu_enc_recon.unwrap(), decoded);
                    if !no_score {
                        dec_bgra_owned = decoded.to_bgra();
                    }
                }
            }

            if fi == 0 {
                key_bytes = bytes.len();
            }
            total_bytes += bytes.len();
            if print_digest {
                for &b in &(bytes.len() as u64).to_le_bytes() {
                    stream_fnv ^= b as u64;
                    stream_fnv = stream_fnv.wrapping_mul(0x0100_0000_01b3);
                }
                for &b in &bytes {
                    stream_fnv ^= b as u64;
                    stream_fnv = stream_fnv.wrapping_mul(0x0100_0000_01b3);
                }
            }
            add_breakdown(&mut agg, &breakdown);

            if !no_score && !dec_bgra_owned.is_empty() {
                let m = score_bgra(bgra, &dec_bgra_owned, w, h);
                if per_frame {
                    let b = &breakdown;
                    println!(
                        "  f={fi:02}: {:6.1} KB · PSNR-Y {:5.2} · sb(s={} g={} m={} c={}) mb(s={} i={} n={}) b8(s={} i={} c={} k={} ibc={} ca={} p={}) · B(crs={:.1} mod={:.1} mv={:.1} y={:.1} c={:.1} oh={:.1}) gmvs={:?}",
                        bytes.len() as f64 / 1024.0,
                        m.luma_psnr,
                        b.sb32_skip,
                        b.sb32_golden,
                        b.sb32_global,
                        b.sb32_solid,
                        b.mb16_skip,
                        b.mb16_inter,
                        b.mb16_intra,
                        b.b8_skip,
                        b.b8_inter,
                        b.b8_intra_coarse,
                        b.b8_intra_checker,
                        b.b8_ibc,
                        b.b8_cache,
                        b.b8_palette,
                        b.bits_coarse / 8192.0,
                        b.bits_modes / 8192.0,
                        b.bits_mvs / 8192.0,
                        b.bits_luma / 8192.0,
                        b.bits_chroma / 8192.0,
                        b.bytes_overhead as f64 / 1024.0,
                        &b.global_mvs[..b.global_mvs.len().min(3)],
                    );
                }
                if m.luma_psnr.is_finite() {
                    psnr_sum += m.luma_psnr;
                    psnr_finite += 1;
                }
                if m.rgb_psnr.is_finite() {
                    rgb_psnr_sum += m.rgb_psnr;
                }
                ssim_sum += m.luma_ssim;

                if let Some(dir) = dump_png_dir.as_deref() {
                    fs::create_dir_all(dir).expect("create dump-png dir");
                    if qs.first() == Some(&q) {
                        let ref_out = format!("{dir}/ref_f{fi:02}.png");
                        write_bgra_as_png(&ref_out, bgra, w, h).expect("write ref dump png");
                    }
                    let dist_out = format!("{dir}/q{q:02}_f{fi:02}.png");
                    write_bgra_as_png(&dist_out, &dec_bgra_owned, w, h)
                        .expect("write dist dump png");
                }

                if let (Some(every), Some(bin)) = (ssimu2_every, ssimu2_bin.as_deref())
                    && fi % every == 0
                {
                    let ref_p = format!("{tmp_dir}/ref-{fi}.png");
                    let dist_p = format!("{tmp_dir}/dist-{fi}.png");
                    write_bgra_as_png(&ref_p, bgra, w, h).expect("write ref png");
                    write_bgra_as_png(&dist_p, &dec_bgra_owned, w, h).expect("write dist png");
                    let out = Command::new(bin)
                        .args([&ref_p, &dist_p])
                        .output()
                        .expect("run ssimulacra2");
                    assert!(out.status.success(), "ssimulacra2 failed");
                    let txt = String::from_utf8_lossy(&out.stdout);
                    let score: f64 = txt.trim().parse().expect("parse ssimulacra2");
                    s2_scores.push(score);
                    let _ = fs::remove_file(&ref_p);
                    let _ = fs::remove_file(&dist_p);
                }
            }
        }

        let mean_psnr = if psnr_finite > 0 {
            psnr_sum / psnr_finite as f64
        } else {
            100.0
        };
        let mean_rgb = if psnr_finite > 0 {
            rgb_psnr_sum / psnr_finite as f64
        } else {
            100.0
        };
        let mean_ssim = ssim_sum / n as f64;
        let s2_str = if !s2_scores.is_empty() {
            let mean_s2 = s2_scores.iter().sum::<f64>() / s2_scores.len() as f64;
            let min_s2 = s2_scores.iter().copied().fold(f64::INFINITY, f64::min);
            format!(" · S2 {mean_s2:.2} (min {min_s2:.2})")
        } else {
            String::new()
        };
        let inter_bytes = total_bytes - key_bytes;
        println!(
            "q={q:2} (step={:3}): total {:8.1} KB (key {:6.1} KB, inter {:6.1} KB) · PSNR-Y {mean_psnr:.2} dB · RGB {mean_rgb:.2} dB · SSIM {mean_ssim:.4}{s2_str} · enc {:.2}s dec {:.2}s",
            cfg.qstep(),
            total_bytes as f64 / 1024.0,
            key_bytes as f64 / 1024.0,
            inter_bytes as f64 / 1024.0,
            enc_s,
            dec_s,
        );
        if metal_enc {
            let nf = n as f64;
            let n_inter = (n.saturating_sub(1)).max(1) as f64;
            println!(
                "     metal-enc: total {:.2} ms/f ({:.1} fps) · inter {:.2} ms/f ({:.1} fps, gpu {:.2} ms/f) · breakdown: up {:.2} + gpu_wall {:.2} (hw {:.2}) + gmv {:.2} + ser {:.2} + cache {:.2} ms/f{}",
                menc_total_s * 1000.0 / nf,
                nf / menc_total_s.max(1e-9),
                menc_inter_s * 1000.0 / n_inter,
                n_inter / menc_inter_s.max(1e-9),
                menc_inter_exec_s * 1000.0 / n_inter,
                menc_up_s * 1000.0 / nf,
                menc_gpu_wall_s * 1000.0 / nf,
                menc_gpu_exec_s * 1000.0 / nf,
                menc_gmv_s * 1000.0 / nf,
                menc_ser_s * 1000.0 / nf,
                menc_cache_s * 1000.0 / nf,
                if verify_cpu || !metal_dec {
                    " [bit-exact vs CPU verified]"
                } else {
                    ""
                },
            );
        }
        if metal_dec {
            let nf = n as f64;
            let n_inter = (n.saturating_sub(1)).max(1) as f64;
            println!(
                "     metal-dec: total {:.2} ms/f ({:.0} fps) · inter {:.2} ms/f ({:.0} fps, gpu {:.2} ms/f) · breakdown: parse {:.2} + gpu_wall {:.2} (hw {:.2}) + cache {:.2} ms/f{}",
                gpu_total_s * 1000.0 / nf,
                nf / gpu_total_s.max(1e-9),
                gpu_inter_s * 1000.0 / n_inter,
                n_inter / gpu_inter_s.max(1e-9),
                gpu_inter_exec_s * 1000.0 / n_inter,
                gpu_parse_s * 1000.0 / nf,
                gpu_wall_s * 1000.0 / nf,
                gpu_exec_s * 1000.0 / nf,
                gpu_cache_s * 1000.0 / nf,
                if verify_cpu {
                    " [bit-exact vs CPU verified]"
                } else {
                    ""
                },
            );
        }
        println!(
            "     modes: sb32(skip={} gold={} glob={} inter={} intra={} solid={}) mb16(skip={} inter={} intra={} solid={}) b8(skip={} inter={} coarse={} check={} ibc={} cache={} pal={}) chroma(0={} 420={} 444={})",
            agg.sb32_skip,
            agg.sb32_golden,
            agg.sb32_global,
            agg.sb32_inter,
            agg.sb32_intra,
            agg.sb32_solid,
            agg.mb16_skip,
            agg.mb16_inter,
            agg.mb16_intra,
            agg.mb16_solid,
            agg.b8_skip,
            agg.b8_inter,
            agg.b8_intra_coarse,
            agg.b8_intra_checker,
            agg.b8_ibc,
            agg.b8_cache,
            agg.b8_palette,
            agg.chroma_zero,
            agg.chroma_420,
            agg.chroma_444,
        );
        println!(
            "     bytes: coarse {:.1} KB · modes {:.1} KB · mvs {:.1} KB · luma {:.1} KB · chroma {:.1} KB · pal {:.1} KB · hdr/tbl {:.1} KB",
            agg.bits_coarse / 8192.0,
            agg.bits_modes / 8192.0,
            agg.bits_mvs / 8192.0,
            agg.bits_luma / 8192.0,
            agg.bits_chroma / 8192.0,
            agg.bits_pal / 8192.0,
            agg.bytes_overhead as f64 / 1024.0,
        );
        if print_digest {
            println!("     digest: 0x{stream_fnv:016x} ({n} frames, {total_bytes} bytes)");
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);
}

fn add_breakdown(dst: &mut FrameModeBreakdown, src: &FrameModeBreakdown) {
    dst.sb32_skip += src.sb32_skip;
    dst.sb32_golden += src.sb32_golden;
    dst.sb32_global += src.sb32_global;
    dst.sb32_inter += src.sb32_inter;
    dst.sb32_intra += src.sb32_intra;
    dst.sb32_solid += src.sb32_solid;
    dst.mb16_skip += src.mb16_skip;
    dst.mb16_inter += src.mb16_inter;
    dst.mb16_intra += src.mb16_intra;
    dst.mb16_solid += src.mb16_solid;
    dst.b8_skip += src.b8_skip;
    dst.b8_inter += src.b8_inter;
    dst.b8_intra_coarse += src.b8_intra_coarse;
    dst.b8_intra_checker += src.b8_intra_checker;
    dst.b8_ibc += src.b8_ibc;
    dst.b8_cache += src.b8_cache;
    dst.b8_palette += src.b8_palette;
    dst.chroma_zero += src.chroma_zero;
    dst.chroma_420 += src.chroma_420;
    dst.chroma_444 += src.chroma_444;
    dst.bits_coarse += src.bits_coarse;
    dst.bits_modes += src.bits_modes;
    dst.bits_mvs += src.bits_mvs;
    dst.bits_luma += src.bits_luma;
    dst.bits_chroma += src.bits_chroma;
    dst.bits_pal += src.bits_pal;
    dst.bytes_overhead += src.bytes_overhead;
}

fn find_ssimulacra2() -> Option<String> {
    for p in [
        "/opt/homebrew/bin/ssimulacra2",
        "/usr/local/bin/ssimulacra2",
    ] {
        if fs::metadata(p).is_ok() {
            return Some(p.to_string());
        }
    }
    None
}
