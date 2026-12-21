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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use glassact_gpu_codec::color::{
    TILE64_SIZE, Tile64Stats, score_bgra, score_tiles_64_detailed_cpu,
};
#[cfg(target_os = "macos")]
use glassact_gpu_codec::metal_decoder::MetalDecoderSession;
#[cfg(target_os = "macos")]
use glassact_gpu_codec::metal_encoder::MetalEncoderSession;
use glassact_gpu_codec::scap::{ScapReader, write_bgra_as_png};
use glassact_gpu_codec::{
    DecoderSession, EncoderConfig, EncoderSession, FrameModeBreakdown, ModeParserSession,
    YCoCgFrame, render_mode_overlay_bgra, render_tile64_error_heatmap_bgra,
};

fn usage() -> ! {
    eprintln!(
        "usage: gpu-codec-bench --trace <file.scap> [--skip N] [--frames N] [--q Q1,Q2,...] \
         [--threads N] [--ssimulacra2-every K] [--metal-enc] [--metal-dec] [--metal] [--verify-cpu] \
         [--no-score] [--digest] [--dump-png <dir>] [--dump-modes <dir>] [--compare-vp8l] \
         [--no-ibc] [--no-cache] [--no-palette] [--no-checker] [--no-tx-skip] \
         [--no-adaptive-chroma] [--no-filter] [--no-qpel] [--no-golden] [--no-key-boost] \
         [--clamp-420] [--clamp-lf] [--compact-sync] [--high-churn-fast] [--per-frame]"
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
    let mut dump_modes_dir: Option<String> = None;
    let mut compare_vp8l = false;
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
            "--effort" => {
                i += 1;
                base_cfg.effort = args
                    .get(i)
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or_else(|| usage())
                    .min(2);
            }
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
            "--dump-modes" => {
                i += 1;
                dump_modes_dir = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--compare-vp8l" => compare_vp8l = true,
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
    if (ssimu2_every.is_some() || compare_vp8l) && ssimu2_bin.is_some() {
        let _ = fs::create_dir_all(&tmp_dir);
    }

    if dump_modes_dir.is_some() {
        println!(
            "mode overlay legend: SkipZero=dim-gray · SkipGolden=gold · GlobalSkip=cyan · Inter=blue · Solid=violet · Palette=green · IBC=magenta · Cache=lime · IntraCoarse=orange · IntraChecker=red"
        );
        println!(
            "err64 heatmap legend: 0(exact)=clean-green · 1..24(Tier2 transparent)=teal · 25..48(Tier1C mild)=yellow · 49..96(Tier1B mod)=orange · >96(Tier1A severe)=crimson"
        );
    }

    let vp8l_baseline = if compare_vp8l {
        Some(compute_vp8l_baseline(&frames_bgra, w, h))
    } else {
        None
    };

    for &q in &qs {
        let mut cfg = base_cfg.clone();
        cfg.q = q;
        let mut enc = EncoderSession::new(cfg.clone());
        let mut dec = DecoderSession::new(cfg.enable_patch_cache);
        let mut mode_parser = dump_modes_dir.as_ref().map(|_| ModeParserSession::new());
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
        let mut final_recon_ycc: Option<YCoCgFrame> = None;
        let mut final_dec_bgra: Option<Vec<u8>> = None;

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
                    if let (Some(dir), Some(mp)) = (dump_modes_dir.as_deref(), mode_parser.as_mut())
                    {
                        let frame_ycc = if let Some(gpu_enc) = gpu_enc_opt.as_ref() {
                            gpu_enc.recon_ycc()
                        } else if let Some(ref enc_ycc) = cpu_enc_recon {
                            enc_ycc.clone()
                        } else {
                            YCoCgFrame::from_bgra(gbgra, w, h)
                        };
                        dump_mode_and_error_pngs(dir, mp, &bytes, bgra, gbgra, &frame_ycc, q, fi);
                    }
                    if compare_vp8l && fi + 1 == n {
                        final_recon_ycc = Some(if let Some(gpu_enc) = gpu_enc_opt.as_ref() {
                            gpu_enc.recon_ycc()
                        } else if let Some(ref enc_ycc) = cpu_enc_recon {
                            enc_ycc.clone()
                        } else {
                            YCoCgFrame::from_bgra(gbgra, w, h)
                        });
                        final_dec_bgra = Some(gbgra.to_vec());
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
                    if !no_score || dump_modes_dir.is_some() || (compare_vp8l && fi + 1 == n) {
                        dec_bgra_owned = decoded.to_bgra();
                    }
                    if let (Some(dir), Some(mp)) = (dump_modes_dir.as_deref(), mode_parser.as_mut())
                    {
                        dump_mode_and_error_pngs(
                            dir,
                            mp,
                            &bytes,
                            bgra,
                            &dec_bgra_owned,
                            &decoded,
                            q,
                            fi,
                        );
                    }
                    if compare_vp8l && fi + 1 == n {
                        final_recon_ycc = Some(decoded);
                        final_dec_bgra = Some(dec_bgra_owned.clone());
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let t1 = Instant::now();
                    let decoded = dec.decode_frame(&bytes).expect("decoder must succeed");
                    dec_s += t1.elapsed().as_secs_f64();
                    assert_eq!(cpu_enc_recon.unwrap(), decoded);
                    if !no_score || dump_modes_dir.is_some() || (compare_vp8l && fi + 1 == n) {
                        dec_bgra_owned = decoded.to_bgra();
                    }
                    if let (Some(dir), Some(mp)) = (dump_modes_dir.as_deref(), mode_parser.as_mut())
                    {
                        dump_mode_and_error_pngs(
                            dir,
                            mp,
                            &bytes,
                            bgra,
                            &dec_bgra_owned,
                            &decoded,
                            q,
                            fi,
                        );
                    }
                    if compare_vp8l && fi + 1 == n {
                        final_recon_ycc = Some(decoded);
                        final_dec_bgra = Some(dec_bgra_owned.clone());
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
        if let (Some(base), Some(recon_ycc), Some(dec_bgra)) = (
            vp8l_baseline.as_ref(),
            final_recon_ycc.as_ref(),
            final_dec_bgra.as_deref(),
        ) {
            report_vp8l_comparison(
                q,
                key_bytes,
                inter_bytes,
                total_bytes,
                base,
                frames_bgra.last().unwrap(),
                recon_ycc,
                dec_bgra,
                if no_score {
                    None
                } else {
                    ssimu2_bin.as_deref()
                },
                &tmp_dir,
            );
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[allow(clippy::too_many_arguments)]
fn dump_mode_and_error_pngs(
    dir: &str,
    mp: &mut ModeParserSession,
    bitstream: &[u8],
    src_bgra: &[u8],
    dec_bgra: &[u8],
    recon_ycc: &YCoCgFrame,
    q: u8,
    fi: usize,
) {
    fs::create_dir_all(dir).expect("create dump-modes dir");
    let map = mp
        .parse_frame_modes(bitstream)
        .expect("parse GSC4 frame modes");
    let mode_bgra = render_mode_overlay_bgra(dec_bgra, &map);
    let mode_path = format!("{dir}/modes_q{q:02}_f{fi:02}.png");
    write_bgra_as_png(&mode_path, &mode_bgra, map.width, map.height)
        .expect("write mode overlay png");

    let stats = score_tiles_64_detailed_cpu(src_bgra, map.width * 4, recon_ycc);
    let err_bgra = render_tile64_error_heatmap_bgra(dec_bgra, map.width, map.height, &stats);
    let err_path = format!("{dir}/err64_q{q:02}_f{fi:02}.png");
    write_bgra_as_png(&err_path, &err_bgra, map.width, map.height)
        .expect("write err64 heatmap png");
}

struct Vp8lBaseline {
    width: usize,
    height: usize,
    tcols: usize,
    trows: usize,
    ntiles: usize,
    key_e1_bytes: usize,
    key_e4_bytes: usize,
    inter_changed_e1_bytes: usize,
    inter_changed_tiles: usize,
    final_e1_per_tile: Vec<usize>,
    final_e4_total_bytes: usize,
    final_unrevealed_vs_f0: Vec<bool>,
}

fn extract_tile_bgra(
    frame_bgra: &[u8],
    width: usize,
    height: usize,
    tx: usize,
    ty: usize,
    out: &mut Vec<u8>,
) -> (usize, usize) {
    let x0 = tx * TILE64_SIZE;
    let y0 = ty * TILE64_SIZE;
    let tw = TILE64_SIZE.min(width - x0);
    let th = TILE64_SIZE.min(height - y0);
    out.resize(tw * th * 4, 0);
    for r in 0..th {
        let src_off = ((y0 + r) * width + x0) * 4;
        let dst_off = r * tw * 4;
        out[dst_off..dst_off + tw * 4].copy_from_slice(&frame_bgra[src_off..src_off + tw * 4]);
    }
    (tw, th)
}

#[cfg(feature = "bench-vp8l")]
fn compute_vp8l_baseline(frames_bgra: &[Vec<u8>], w: usize, h: usize) -> Vp8lBaseline {
    let t0 = Instant::now();
    let n = frames_bgra.len();
    let tcols = w.div_ceil(TILE64_SIZE);
    let trows = h.div_ceil(TILE64_SIZE);
    let ntiles = tcols * trows;

    // Parallelize per-frame lossless 64x64 VP8L tile encoding across 8 worker threads.
    let n_workers = 8usize.min(n.max(1));
    let next_fi = AtomicUsize::new(0);
    let mut frame_e1_totals = vec![0usize; n];
    let mut frame_changed_e1 = vec![0usize; n];
    let mut frame_changed_cnt = vec![0usize; n];

    let results: Vec<(usize, usize, usize, usize)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let next_ref = &next_fi;
            handles.push(s.spawn(move || {
                let mut enc = glassact_webp::Encoder::new();
                let mut tile_buf = Vec::with_capacity(TILE64_SIZE * TILE64_SIZE * 4);
                let mut prev_buf = Vec::with_capacity(TILE64_SIZE * TILE64_SIZE * 4);
                let mut dst = vec![0u8; TILE64_SIZE * TILE64_SIZE * 5 + 1024];
                let mut local = Vec::new();
                loop {
                    let fi = next_ref.fetch_add(1, Ordering::Relaxed);
                    if fi >= n {
                        break;
                    }
                    let mut full_e1 = 0usize;
                    let mut chg_e1 = 0usize;
                    let mut chg_cnt = 0usize;
                    for ty in 0..trows {
                        for tx in 0..tcols {
                            let (tw, th) =
                                extract_tile_bgra(&frames_bgra[fi], w, h, tx, ty, &mut tile_buf);
                            let raw_b = tw * th * 4;
                            let changed = if fi == 0 {
                                true
                            } else {
                                extract_tile_bgra(
                                    &frames_bgra[fi - 1],
                                    w,
                                    h,
                                    tx,
                                    ty,
                                    &mut prev_buf,
                                );
                                tile_buf != prev_buf
                            };
                            if fi == 0 || fi + 1 == n || changed {
                                let vp8l_b = enc
                                    .encode_lossless_bgra(
                                        &tile_buf, tw as u32, th as u32, 1, &mut dst,
                                    )
                                    .expect("vp8l e=1")
                                    .min(raw_b);
                                if fi == 0 || fi + 1 == n {
                                    full_e1 += vp8l_b;
                                }
                                if fi > 0 && changed {
                                    chg_e1 += vp8l_b;
                                    chg_cnt += 1;
                                }
                            }
                        }
                    }
                    local.push((fi, full_e1, chg_e1, chg_cnt));
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(n);
        for hnd in handles {
            all.extend(hnd.join().expect("vp8l worker"));
        }
        all
    });

    for (fi, full_e1, chg_e1, chg_cnt) in results {
        frame_e1_totals[fi] = full_e1;
        frame_changed_e1[fi] = chg_e1;
        frame_changed_cnt[fi] = chg_cnt;
    }

    // Exact per-tile e=1 & e=4 on f=0 and final frame f=n-1 (parallelized across tile rows).
    let next_row = AtomicUsize::new(0);
    let mut final_e1_per_tile = vec![0usize; ntiles];
    let mut final_unrevealed_vs_f0 = vec![true; ntiles];
    let row_workers = 8usize.min(trows.max(1));
    let (key_e4_bytes, final_e4_total_bytes) = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(row_workers);
        for _ in 0..row_workers {
            let row_ref = &next_row;
            handles.push(s.spawn(move || {
                let mut enc = glassact_webp::Encoder::new();
                let mut t0_buf = Vec::with_capacity(TILE64_SIZE * TILE64_SIZE * 4);
                let mut tf_buf = Vec::with_capacity(TILE64_SIZE * TILE64_SIZE * 4);
                let mut dst = vec![0u8; TILE64_SIZE * TILE64_SIZE * 5 + 1024];
                let mut k_e4 = 0usize;
                let mut f_e4 = 0usize;
                let mut rows_out = Vec::new();
                loop {
                    let ty = row_ref.fetch_add(1, Ordering::Relaxed);
                    if ty >= trows {
                        break;
                    }
                    let mut row_e1 = Vec::with_capacity(tcols);
                    let mut row_unrev = Vec::with_capacity(tcols);
                    for tx in 0..tcols {
                        let (tw, th) =
                            extract_tile_bgra(&frames_bgra[0], w, h, tx, ty, &mut t0_buf);
                        let raw_b = tw * th * 4;
                        k_e4 += enc
                            .encode_lossless_bgra(&t0_buf, tw as u32, th as u32, 4, &mut dst)
                            .expect("vp8l e=4 f=0")
                            .min(raw_b);
                        extract_tile_bgra(&frames_bgra[n - 1], w, h, tx, ty, &mut tf_buf);
                        let e1 = enc
                            .encode_lossless_bgra(&tf_buf, tw as u32, th as u32, 1, &mut dst)
                            .expect("vp8l e=1 final")
                            .min(raw_b);
                        let e4 = enc
                            .encode_lossless_bgra(&tf_buf, tw as u32, th as u32, 4, &mut dst)
                            .expect("vp8l e=4 final")
                            .min(raw_b);
                        f_e4 += e4;
                        let unrev = n == 1 || tf_buf != t0_buf;
                        row_e1.push(e1);
                        row_unrev.push(unrev);
                    }
                    rows_out.push((ty, row_e1, row_unrev));
                }
                (k_e4, f_e4, rows_out)
            }));
        }
        let mut ke4 = 0usize;
        let mut fe4 = 0usize;
        let mut all_rows = Vec::with_capacity(trows);
        for hnd in handles {
            let (k, f, r) = hnd.join().expect("vp8l row worker");
            ke4 += k;
            fe4 += f;
            all_rows.extend(r);
        }
        for (ty, row_e1, row_unrev) in all_rows {
            let base = ty * tcols;
            final_e1_per_tile[base..base + tcols].copy_from_slice(&row_e1);
            final_unrevealed_vs_f0[base..base + tcols].copy_from_slice(&row_unrev);
        }
        (ke4, fe4)
    });

    let key_e1_bytes = frame_e1_totals[0];
    let inter_changed_e1_bytes: usize = frame_changed_e1.iter().skip(1).sum();
    let inter_changed_tiles: usize = frame_changed_cnt.iter().skip(1).sum();
    let final_full_e1: usize = final_e1_per_tile.iter().sum();
    let unrev_cnt = final_unrevealed_vs_f0.iter().filter(|&&u| u).count();
    let unrev_e1: usize = final_e1_per_tile
        .iter()
        .zip(&final_unrevealed_vs_f0)
        .filter(|&(_, &u)| u)
        .map(|(&b, _)| b)
        .sum();
    let elapsed_s = t0.elapsed().as_secs_f64();

    println!(
        "vp8l lossless baseline ({tcols}x{trows} = {ntiles} 64x64 tiles, {n} frames, {:.2}s):\n\
         \x20    f=0 full-screen: e=1 {:7.1} KB · e=4 {:7.1} KB\n\
         \x20    f=1..{} changed: e=1 {:8.1} KB ({} tiles, {:.1} tiles/f)\n\
         \x20    f={} settle:     full e=1 {:7.1} KB (e=4 {:7.1} KB) · unrevealed-vs-f0 ({}/{ntiles} tiles) e=1 {:7.1} KB",
        elapsed_s,
        key_e1_bytes as f64 / 1024.0,
        key_e4_bytes as f64 / 1024.0,
        n.saturating_sub(1),
        inter_changed_e1_bytes as f64 / 1024.0,
        inter_changed_tiles,
        if n > 1 {
            inter_changed_tiles as f64 / (n - 1) as f64
        } else {
            0.0
        },
        n - 1,
        final_full_e1 as f64 / 1024.0,
        final_e4_total_bytes as f64 / 1024.0,
        unrev_cnt,
        unrev_e1 as f64 / 1024.0,
    );

    Vp8lBaseline {
        width: w,
        height: h,
        tcols,
        trows,
        ntiles,
        key_e1_bytes,
        key_e4_bytes,
        inter_changed_e1_bytes,
        inter_changed_tiles,
        final_e1_per_tile,
        final_e4_total_bytes,
        final_unrevealed_vs_f0,
    }
}

#[cfg(not(feature = "bench-vp8l"))]
fn compute_vp8l_baseline(_frames_bgra: &[Vec<u8>], _w: usize, _h: usize) -> Vp8lBaseline {
    panic!("rebuild gpu-codec-bench with default `bench-vp8l` feature enabled for --compare-vp8l");
}

#[allow(clippy::too_many_arguments)]
fn report_vp8l_comparison(
    q: u8,
    key_bytes: usize,
    inter_bytes: usize,
    total_bytes: usize,
    base: &Vp8lBaseline,
    final_src_bgra: &[u8],
    final_recon_ycc: &YCoCgFrame,
    final_dec_bgra: &[u8],
    ssimu2_bin: Option<&str>,
    tmp_dir: &str,
) {
    let vp8l_stream_e1 = base.key_e1_bytes + base.inter_changed_e1_bytes;
    let inter_ratio_str = if base.inter_changed_e1_bytes > 0 {
        format!(
            "{:.1}% of VP8L changed ({:.2}x smaller, {} tiles)",
            inter_bytes as f64 * 100.0 / base.inter_changed_e1_bytes as f64,
            base.inter_changed_e1_bytes as f64 / inter_bytes.max(1) as f64,
            base.inter_changed_tiles,
        )
    } else {
        "n/a (1 frame)".to_string()
    };
    println!(
        "     vs VP8L lossless: key {:.1}% of e=1 ({:.2}x smaller; {:.1}% of e=4) · inter {} · stream {:.1}% of e=1 ({:.2}x smaller)",
        key_bytes as f64 * 100.0 / base.key_e1_bytes.max(1) as f64,
        base.key_e1_bytes as f64 / key_bytes.max(1) as f64,
        key_bytes as f64 * 100.0 / base.key_e4_bytes.max(1) as f64,
        inter_ratio_str,
        total_bytes as f64 * 100.0 / vp8l_stream_e1.max(1) as f64,
        vp8l_stream_e1 as f64 / total_bytes.max(1) as f64,
    );

    let stats: Vec<Tile64Stats> =
        score_tiles_64_detailed_cpu(final_src_bgra, base.width * 4, final_recon_ycc);
    let exact_cnt = stats.iter().filter(|s| s.score == 0).count();
    let rgb_le1 = stats.iter().filter(|s| s.max_rgb_err <= 1).count();
    let rgb_le2 = stats.iter().filter(|s| s.max_rgb_err <= 2).count();
    let rgb_le4 = stats.iter().filter(|s| s.max_rgb_err <= 4).count();
    let mut sorted_scores: Vec<u16> = stats.iter().map(|s| s.score).collect();
    sorted_scores.sort_unstable();
    let pct = |p: f64| -> u16 {
        let idx = ((sorted_scores.len() as f64 * p) as usize).min(sorted_scores.len() - 1);
        sorted_scores[idx]
    };
    println!(
        "     final 64x64 tiles ({}): exact={} ({:.1}%) · max_rgb<=1: {} ({:.1}%) · <=2: {} ({:.1}%) · <=4: {} ({:.1}%) · score p50={} p75={} p90={} p95={} p99={} max={}",
        base.ntiles,
        exact_cnt,
        exact_cnt as f64 * 100.0 / base.ntiles as f64,
        rgb_le1,
        rgb_le1 as f64 * 100.0 / base.ntiles as f64,
        rgb_le2,
        rgb_le2 as f64 * 100.0 / base.ntiles as f64,
        rgb_le4,
        rgb_le4 as f64 * 100.0 / base.ntiles as f64,
        pct(0.50),
        pct(0.75),
        pct(0.90),
        pct(0.95),
        pct(0.99),
        sorted_scores.last().copied().unwrap_or(0),
    );

    let full_settle_e1: usize = base.final_e1_per_tile.iter().sum();
    let _ = base.final_e4_total_bytes;
    let raw_m = score_bgra(final_src_bgra, final_dec_bgra, base.width, base.height);
    let raw_s2 = ssimu2_bin.map(|bin| {
        run_ssimulacra2_pair(
            bin,
            tmp_dir,
            &format!("cmp-ref-q{q}"),
            &format!("cmp-raw-q{q}"),
            final_src_bgra,
            final_dec_bgra,
            base.width,
            base.height,
        )
    });
    println!(
        "     two-tier settle (raw overlay: PSNR-Y {:.2} · RGB {:.2} · SSIM {:.4}{} · full VP8L e=1 {:7.1} KB):",
        raw_m.luma_psnr,
        raw_m.rgb_psnr,
        raw_m.luma_ssim,
        raw_s2.map(|s| format!(" · S2 {s:.2}")).unwrap_or_default(),
        full_settle_e1 as f64 / 1024.0,
    );

    let mut comp_bgra = Vec::with_capacity(base.width * base.height * 4);
    for thresh in [24u16, 32, 48, 64, 80, 96] {
        comp_bgra.clear();
        comp_bgra.extend_from_slice(final_dec_bgra);
        let mut tier1_tiles = 0usize;
        let mut tier1_e1_bytes = 0usize;
        let mut tier1_unrev_tiles = 0usize;
        let mut tier1_unrev_bytes = 0usize;
        let mut unrev_total_bytes = 0usize;

        for ty in 0..base.trows {
            for tx in 0..base.tcols {
                let ti = ty * base.tcols + tx;
                let e1_b = base.final_e1_per_tile[ti];
                let unrev = base.final_unrevealed_vs_f0[ti];
                if unrev {
                    unrev_total_bytes += e1_b;
                }
                if stats[ti].score > thresh {
                    tier1_tiles += 1;
                    tier1_e1_bytes += e1_b;
                    if unrev {
                        tier1_unrev_tiles += 1;
                        tier1_unrev_bytes += e1_b;
                    }
                    // Simulate Tier 1 lossless tile arrival over the GSC4 video overlay.
                    let x0 = tx * TILE64_SIZE;
                    let y0 = ty * TILE64_SIZE;
                    let tw = TILE64_SIZE.min(base.width - x0);
                    let th = TILE64_SIZE.min(base.height - y0);
                    for r in 0..th {
                        let off = ((y0 + r) * base.width + x0) * 4;
                        comp_bgra[off..off + tw * 4]
                            .copy_from_slice(&final_src_bgra[off..off + tw * 4]);
                    }
                }
            }
        }
        let cm = score_bgra(final_src_bgra, &comp_bgra, base.width, base.height);
        let cs2 = ssimu2_bin.map(|bin| {
            run_ssimulacra2_pair(
                bin,
                tmp_dir,
                &format!("cmp-ref-q{q}-t{thresh}"),
                &format!("cmp-t1-q{q}-t{thresh}"),
                final_src_bgra,
                &comp_bgra,
                base.width,
                base.height,
            )
        });
        let fmt_psnr = |v: f64| {
            if v.is_infinite() {
                "  inf".to_string()
            } else {
                format!("{v:5.2}")
            }
        };
        println!(
            "       T={thresh:2}: Tier1 {:4}/{} tiles ({:4.1}%) = {:6.1} KB ({:4.1}% of full; unrev {:4} tiles = {:6.1} KB / {:4.1}%) -> post-Tier1 PSNR-Y {} · RGB {} · SSIM {:.5}{}",
            tier1_tiles,
            base.ntiles,
            tier1_tiles as f64 * 100.0 / base.ntiles as f64,
            tier1_e1_bytes as f64 / 1024.0,
            tier1_e1_bytes as f64 * 100.0 / full_settle_e1.max(1) as f64,
            tier1_unrev_tiles,
            tier1_unrev_bytes as f64 / 1024.0,
            tier1_unrev_bytes as f64 * 100.0 / unrev_total_bytes.max(1) as f64,
            fmt_psnr(cm.luma_psnr),
            fmt_psnr(cm.rgb_psnr),
            cm.luma_ssim,
            cs2.map(|s| format!(" · S2 {s:5.2}")).unwrap_or_default(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ssimulacra2_pair(
    bin: &str,
    tmp_dir: &str,
    ref_tag: &str,
    dist_tag: &str,
    ref_bgra: &[u8],
    dist_bgra: &[u8],
    w: usize,
    h: usize,
) -> f64 {
    if ref_bgra == dist_bgra {
        return 100.0;
    }
    let _ = fs::create_dir_all(tmp_dir);
    let ref_p = format!("{tmp_dir}/{ref_tag}.png");
    let dist_p = format!("{tmp_dir}/{dist_tag}.png");
    write_bgra_as_png(&ref_p, ref_bgra, w, h).expect("write ref png");
    write_bgra_as_png(&dist_p, dist_bgra, w, h).expect("write dist png");
    let out = Command::new(bin)
        .args([&ref_p, &dist_p])
        .output()
        .expect("run ssimulacra2");
    assert!(out.status.success(), "ssimulacra2 failed");
    let txt = String::from_utf8_lossy(&out.stdout);
    let score: f64 = txt.trim().parse().expect("parse ssimulacra2");
    let _ = fs::remove_file(&ref_p);
    let _ = fs::remove_file(&dist_p);
    score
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
