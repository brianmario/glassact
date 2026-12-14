use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

struct Bits {
    v: Vec<u8>,
    n: usize,
}
impl Bits {
    fn put(&mut self, x: u32, k: u32) {
        for i in (0..k).rev() {
            if self.n.is_multiple_of(8) {
                self.v.push(0);
            }
            *self.v.last_mut().unwrap() |= (((x >> i) & 1) as u8) << (7 - self.n % 8);
            self.n += 1;
        }
    }
}

/// A random sequence header payload: mostly reduced_still_picture_header ones of every colour
/// configuration, sometimes truncated or not reduced.
fn random_seq_header(rnd: &mut Rng) -> Vec<u8> {
    let mut b = Bits { v: Vec::new(), n: 0 };
    let profile = if rnd.below(8) == 0 { rnd.below(8) } else { rnd.below(3) };
    b.put(profile, 3);
    b.put(rnd.below(2), 1);
    b.put((rnd.below(10) != 0) as u32, 1); // reduced_still_picture_header
    b.put(rnd.below(32), 5);
    let (wb, hb) = (rnd.below(16) + 1, rnd.below(16) + 1);
    b.put(wb - 1, 4);
    b.put(hb - 1, 4);
    b.put(rnd.next(), wb);
    b.put(rnd.next(), hb);
    b.put(rnd.below(64), 6);
    let hbd = rnd.below(2);
    b.put(hbd, 1);
    if profile == 2 && hbd != 0 {
        b.put(rnd.below(2), 1);
    }
    if profile != 1 {
        b.put((rnd.below(3) == 0) as u32, 1);
    }
    if rnd.below(2) != 0 {
        b.put(1, 1);
        if rnd.below(3) == 0 {
            b.put(1, 8);
            b.put(13, 8);
            b.put(0, 8);
        } else {
            b.put(rnd.below(256), 8);
            b.put(rnd.below(256), 8);
            b.put(rnd.below(256), 8);
        }
    } else {
        b.put(0, 1);
    }
    b.put(rnd.next(), 3 + rnd.below(20)); // color range, csp, the rest
    let mut v = b.v;
    if rnd.below(8) == 0 {
        v.truncate(rnd.below(v.len() as u32 + 1) as usize);
    }
    v
}

fn leb128(out: &mut Vec<u8>, mut v: u64, pad: u32) {
    let mut bytes = Vec::new();
    loop {
        bytes.push((v & 0x7f) as u8);
        v >>= 7;
        if v == 0 {
            break;
        }
    }
    bytes.resize(bytes.len() + pad as usize, 0);
    let n = bytes.len();
    for (i, b) in bytes.iter_mut().enumerate() {
        if i + 1 < n {
            *b |= 0x80;
        }
    }
    out.extend_from_slice(&bytes);
}

fn obu(out: &mut Vec<u8>, rnd: &mut Rng, kind: u32, payload: &[u8], sized: bool) {
    let ext = rnd.below(4) == 0;
    out.push(((kind << 3) | ((ext as u32) << 2) | ((sized as u32) << 1)) as u8);
    if ext {
        out.push(rnd.next() as u8);
    }
    if sized {
        leb128(
            out,
            payload.len() as u64,
            if rnd.below(6) == 0 { rnd.below(3) } else { 0 },
        );
    }
    out.extend_from_slice(payload);
}

/// A random OBU stream: other OBUs, then (usually) a sequence header, then a frame; sometimes
/// random bytes or a truncation.
fn random_stream(rnd: &mut Rng) -> Vec<u8> {
    let mut s = Vec::new();
    if rnd.below(16) == 0 {
        return (0..rnd.below(64)).map(|_| rnd.next() as u8).collect();
    }
    if rnd.below(2) != 0 {
        obu(&mut s, rnd, 2, &[], true); // temporal delimiter
    }
    for _ in 0..rnd.below(3) {
        let k = [3, 4, 5, 6, 7, 8, 15][rnd.below(7) as usize];
        let p: Vec<u8> = (0..rnd.below(40)).map(|_| rnd.next() as u8).collect();
        obu(&mut s, rnd, k, &p, true);
    }
    if rnd.below(10) != 0 {
        let sh = random_seq_header(rnd);
        let sized = rnd.below(8) != 0;
        obu(&mut s, rnd, 1, &sh, sized);
        if sized {
            let p: Vec<u8> = (0..rnd.below(200)).map(|_| rnd.next() as u8).collect();
            let sized = rnd.below(2) != 0;
            obu(&mut s, rnd, 6, &p, sized);
        }
    }
    if rnd.below(10) == 0 {
        s.truncate(rnd.below(s.len() as u32 + 1) as usize);
    }
    s
}

#[test]
fn exif_orientations() {
    let want = [
        (-1, -1),
        (-1, -1),
        (-1, 1),
        (2, -1),
        (-1, 0),
        (1, 0),
        (3, -1),
        (3, 0),
        (1, -1),
        (-1, -1),
    ];
    for (o, w) in want.iter().enumerate() {
        assert_eq!(exif_orientation_to_irot_imir(o as i32), *w);
    }
}

#[test]
fn rejects_streams_without_a_still_sequence_header() {
    assert_eq!(mux_avif(&[], 16, 16), Err(ERR_INVALID));
    assert_eq!(mux_avif(&[0x12, 0x00], 16, 16), Err(ERR_INVALID));
}

/// The top-level boxes tile the file, mdat holds the OBUs, and iloc points at them.
#[test]
fn boxes_are_consistent() {
    let mut rnd = Rng(0x0a1f_0002);
    let mut n_ok = 0;
    for _ in 0..2000 {
        let obus = random_stream(&mut rnd);
        let icc: Vec<u8> = (0..rnd.below(50)).map(|_| rnd.next() as u8).collect();
        let md = Meta {
            icc: &icc,
            irot: rnd.below(5) as i32 - 1,
            imir: rnd.below(3) as i32 - 1,
        };
        let Ok(f) = mux_avif_ex(&obus, 64, 48, Some(&md)) else {
            continue;
        };
        n_ok += 1;
        let be32 = |p: usize| u32::from_be_bytes(f[p..p + 4].try_into().unwrap()) as usize;
        let mut at = 0;
        let mut kinds = Vec::new();
        while at < f.len() {
            kinds.push(f[at + 4..at + 8].to_vec());
            at += be32(at);
        }
        assert_eq!(at, f.len());
        assert_eq!(kinds, [b"ftyp".to_vec(), b"meta".to_vec(), b"mdat".to_vec()]);
        assert!(f.ends_with(&obus));
        let iloc = f.windows(4).position(|w| w == b"iloc").unwrap() - 4;
        assert_eq!(be32(iloc + 22), f.len() - obus.len());
        assert_eq!(be32(iloc + 26), obus.len());
    }
    assert!(n_ok > 1000);
}

#[test]
fn ten_bit_and_cicp_boxes() {
    use crate::types::{EncodeOpts, FrameParams};
    use crate::writer::{Output, Record, Writer};

    let make_still = |bit_depth: u8, mono: u8, cdesc: u8, cp: u8, tc: u8, mc: u8, cr: u8| -> Vec<u8> {
        let mut fp = FrameParams {
            version: crate::types::DECISIONS_VERSION,
            width: 16,
            height: 16,
            base_q_idx: 120,
            monochrome: mono,
            bit_depth,
            color_description_present: cdesc,
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: mc,
            color_range: cr,
            ..Default::default()
        };
        fp.loop_filter_level = [0; 4];
        let mut rec = Record::new(
            fp,
            vec![crate::types::Block {
                bsize: crate::tables::BLOCK_16X16 as u8,
                skip: 1,
                ..Default::default()
            }],
        );
        rec.layout().unwrap();
        let mut w = Writer::with_threads(1);
        let mut out = Output::default();
        w.encode(
            rec.as_mut(),
            &EncodeOpts {
                flags: 0,
                seq_level_idx: -1,
            },
            &mut out,
        )
        .unwrap();
        out.obu
    };

    let find_box = |file: &[u8], tag: &[u8; 4]| -> Vec<u8> {
        let p = file.windows(4).position(|w| w == tag).expect("box present") - 4;
        let len = u32::from_be_bytes(file[p..p + 4].try_into().unwrap()) as usize;
        file[p + 8..p + len].to_vec()
    };

    // 8-bit legacy default (color_description_present = 0): pixi 8-bit, colr (1, 13, 6, full=1)
    let obus8 = make_still(8, 0, 0, 0, 0, 0, 0);
    let f8 = mux_avif(&obus8, 16, 16).unwrap();
    assert_eq!(find_box(&f8, b"pixi"), [0, 0, 0, 0, 3, 8, 8, 8]);
    assert_eq!(find_box(&f8, b"av1C")[2] & 0x40, 0); // high_bitdepth = 0
    assert_eq!(find_box(&f8, b"colr"), [b'n', b'c', b'l', b'x', 0, 1, 0, 13, 0, 6, 0x80]);

    // 10-bit .p3_10 SDR: CP 12, TC 13, MC 1, full=1
    let obus_p3 = make_still(10, 0, 1, 12, 13, 1, 1);
    let f_p3 = mux_avif(&obus_p3, 16, 16).unwrap();
    assert_eq!(find_box(&f_p3, b"pixi"), [0, 0, 0, 0, 3, 10, 10, 10]);
    assert_ne!(find_box(&f_p3, b"av1C")[2] & 0x40, 0); // high_bitdepth = 1
    assert_eq!(find_box(&f_p3, b"colr"), [b'n', b'c', b'l', b'x', 0, 12, 0, 13, 0, 1, 0x80]);

    // 10-bit .p3HDR10 PQ full range & limited range
    let obus_hdr_full = make_still(10, 0, 1, 12, 16, 9, 1);
    let f_hdr_full = mux_avif(&obus_hdr_full, 16, 16).unwrap();
    assert_eq!(find_box(&f_hdr_full, b"pixi"), [0, 0, 0, 0, 3, 10, 10, 10]);
    assert_eq!(find_box(&f_hdr_full, b"colr"), [b'n', b'c', b'l', b'x', 0, 12, 0, 16, 0, 9, 0x80]);

    let obus_hdr_lim = make_still(10, 0, 1, 12, 16, 9, 0);
    let f_hdr_lim = mux_avif(&obus_hdr_lim, 16, 16).unwrap();
    assert_eq!(find_box(&f_hdr_lim, b"colr"), [b'n', b'c', b'l', b'x', 0, 12, 0, 16, 0, 9, 0x00]);

    // 10-bit monochrome: pixi [1, 10]
    let obus_mono = make_still(10, 1, 1, 12, 13, 1, 1);
    let f_mono = mux_avif(&obus_mono, 16, 16).unwrap();
    assert_eq!(find_box(&f_mono, b"pixi"), [0, 0, 0, 0, 1, 10]);
}

mod snapshots {
    use super::*;
    use crate::testsupport::snapshot::Snapshot;

    /// Where the C++ would read past the end of `obus` (an OBU header with an extension flag as
    /// the stream's last byte, no size field, sequence header type): skipped, as when the snapshot
    /// was recorded against it.
    fn c_overreads(obus: &[u8]) -> bool {
        let n = obus.len();
        let mut pos = 0usize;
        while pos < n {
            let h = obus[pos];
            pos += 1;
            if (h >> 2) & 1 != 0 {
                pos += 1;
            }
            let mut sz = n.wrapping_sub(pos) as u64;
            if (h >> 1) & 1 != 0 {
                match read_leb128(obus, &mut pos) {
                    Some(v) => sz = v,
                    None => return false,
                }
            }
            if (pos as u64).wrapping_add(sz) > n as u64 {
                return false;
            }
            if (h >> 3) & 15 == 1 {
                return pos > n;
            }
            pos = pos.wrapping_add(sz as usize);
        }
        false
    }

    #[test]
    fn exif_orientations_snapshot() {
        let mut s = Snapshot::new(&["irot_imir"]);
        for o in -3..12 {
            s.put("irot_imir", &(exif_orientation_to_irot_imir(o)));
        }
        s.check(&[("irot_imir", 0x4a96e5418a774022)]);
    }

    /// Random streams, with and without ICC, for every irot and imir (and out-of-range ones).
    #[test]
    fn mux_snapshot() {
        let mut s = Snapshot::new(&["mux"]);
        let mut rnd = Rng(0x0a1f_0001);
        let (mut ok, mut compared) = (0, 0);
        for _ in 0..3000 {
            let obus = random_stream(&mut rnd);
            if c_overreads(&obus) {
                continue;
            }
            let (w, h) = (rnd.next(), rnd.next());
            let icc: Vec<u8> = (0..if rnd.below(2) != 0 { rnd.below(600) } else { 0 })
                .map(|_| rnd.next() as u8)
                .collect();
            let mut metas = vec![None];
            for irot in -1..=3 {
                for imir in -1..=1 {
                    metas.push(Some(Meta { icc: &icc, irot, imir }));
                }
            }
            metas.push(Some(Meta {
                icc: &icc,
                irot: 6 + rnd.below(100) as i32,
                imir: 2 + rnd.below(100) as i32,
            }));
            metas.push(Some(Meta {
                icc: &icc,
                irot: -2 - rnd.below(100) as i32,
                imir: -2 - rnd.below(100) as i32,
            }));
            for md in &metas {
                let ours = if md.is_none() {
                    mux_avif(&obus, w, h)
                } else {
                    mux_avif_ex(&obus, w, h, md.as_ref())
                };
                s.put("mux", &ours);
                ok += ours.is_ok() as u32;
                compared += 1;
            }
        }
        assert!(ok > compared / 2, "{ok} of {compared} valid");
        // Re-recorded from 0x4ad16dd97a168a6c when pixi gained 10/12-bit depth and colr nclx
        // reflected explicit sequence-header CICP (8-bit color_description_present=0 unchanged;
        // see ten_bit_and_cicp_boxes).
        s.check(&[("mux", 0x5b2bf5c7fc294c74)]);
    }
}
