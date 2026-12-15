//! Published vectors (FIPS 180-4 / 197, RFC 4231, RFC 5869, the GCM spec's test cases, RFC 9001
//! Appendix A), and every hardware path held to the scalar reference on seeded random inputs.

use super::aes::{Aes128, Backend};
use super::gcm::Aes128Gcm;
use super::hkdf::{self, Hmac};
use super::sha256::Sha256;
use crate::protect::{self, PacketKey};

pub(crate) fn hex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(s.len().is_multiple_of(2), "odd hex");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn arr<const N: usize>(s: &str) -> [u8; N] {
    hex(s).try_into().unwrap()
}

/// SplitMix64, as the spikes' relay uses.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub(crate) fn fill(&mut self, b: &mut [u8]) {
        for x in b {
            *x = self.next() as u8;
        }
    }
}

fn hardware() -> Backend {
    Backend::hardware().expect("this CPU has no AES / carry-less multiply instructions")
}

#[test]
fn sha256_vectors() {
    assert_eq!(
        Sha256::digest(b"").to_vec(),
        hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    );
    assert_eq!(
        Sha256::digest(b"abc").to_vec(),
        hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    );
    assert_eq!(
        Sha256::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_vec(),
        hex("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
    );
    // A million 'a's, fed in uneven pieces to exercise the buffering.
    let mut s = Sha256::new();
    let a = [b'a'; 997];
    let mut left = 1_000_000;
    while left > 0 {
        let n = left.min(a.len() - (left % 7));
        s.update(&a[..n]);
        left -= n;
    }
    assert_eq!(
        s.finish().to_vec(),
        hex("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")
    );
}

#[test]
fn hmac_rfc4231() {
    assert_eq!(
        Hmac::mac(&[0x0b; 20], b"Hi There").to_vec(),
        hex("b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7")
    );
    assert_eq!(
        Hmac::mac(b"Jefe", b"what do ya want for nothing?").to_vec(),
        hex("5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")
    );
    // Case 6: a key longer than the block is hashed first.
    assert_eq!(
        Hmac::mac(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First").to_vec(),
        hex("60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54")
    );
}

#[test]
fn hkdf_rfc5869() {
    let prk = hkdf::extract(&hex("000102030405060708090a0b0c"), &[0x0b; 22]);
    assert_eq!(
        prk.to_vec(),
        hex("077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5")
    );
    let mut okm = [0u8; 42];
    hkdf::expand(&prk, &hex("f0f1f2f3f4f5f6f7f8f9"), &mut okm);
    assert_eq!(
        okm.to_vec(),
        hex("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865")
    );
}

#[test]
fn aes_fips197() {
    for backend in [hardware(), Backend::Scalar] {
        let aes = Aes128::with_backend(&arr("000102030405060708090a0b0c0d0e0f"), backend);
        let mut b = arr("00112233445566778899aabbccddeeff");
        aes.encrypt_block(&mut b);
        assert_eq!(b.to_vec(), hex("69c4e0d86a7b0430d8cdb78070b4c55a"), "{backend:?}");
        // Appendix A.1: the last round key.
        let aes = Aes128::with_backend(&arr("2b7e151628aed2a6abf7158809cf4f3c"), backend);
        assert_eq!(
            aes.rk[10].to_vec(),
            hex("d014f9a8c9ee2589e13f0cc8b6630ca6"),
            "{backend:?}"
        );
    }
}

#[test]
fn aes_hardware_matches_scalar() {
    let mut rng = Rng(1);
    for _ in 0..1000 {
        let mut key = [0u8; 16];
        let mut block = [0u8; 16];
        rng.fill(&mut key);
        rng.fill(&mut block);
        let hw = Aes128::with_backend(&key, hardware());
        let sc = Aes128::with_backend(&key, Backend::Scalar);
        assert_eq!(hw.rk, sc.rk);
        let mut a = block;
        let mut b = block;
        hw.encrypt_block(&mut a);
        sc.encrypt_block(&mut b);
        assert_eq!(a, b);
    }
}

struct GcmCase {
    key: &'static str,
    iv: &'static str,
    aad: &'static str,
    pt: &'static str,
    ct: &'static str,
    tag: &'static str,
}

// Test cases 1–4 of "The Galois/Counter Mode of Operation (GCM)" (McGrew and Viega), AES-128.
const GCM_CASES: [GcmCase; 4] = [
    GcmCase {
        key: "00000000000000000000000000000000",
        iv: "000000000000000000000000",
        aad: "",
        pt: "",
        ct: "",
        tag: "58e2fccefa7e3061367f1d57a4e7455a",
    },
    GcmCase {
        key: "00000000000000000000000000000000",
        iv: "000000000000000000000000",
        aad: "",
        pt: "00000000000000000000000000000000",
        ct: "0388dace60b6a392f328c2b971b2fe78",
        tag: "ab6e47d42cec13bdf53a67b21257bddf",
    },
    GcmCase {
        key: "feffe9928665731c6d6a8f9467308308",
        iv: "cafebabefacedbaddecaf888",
        aad: "",
        pt: "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255",
        ct: "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985",
        tag: "4d5c2af327cd64a62cf35abd2ba6fab4",
    },
    GcmCase {
        key: "feffe9928665731c6d6a8f9467308308",
        iv: "cafebabefacedbaddecaf888",
        aad: "feedfacedeadbeeffeedfacedeadbeefabaddad2",
        pt: "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        ct: "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091",
        tag: "5bc94fbc3221a5db94fae95ae7121a47",
    },
];

#[test]
fn gcm_vectors() {
    for backend in [hardware(), Backend::Scalar] {
        for (i, c) in GCM_CASES.iter().enumerate() {
            let g = Aes128Gcm::with_backend(&arr(c.key), backend);
            let iv = arr(c.iv);
            let aad = hex(c.aad);
            let mut data = hex(c.pt);
            let tag = g.seal(&iv, &aad, &mut data);
            assert_eq!(data, hex(c.ct), "case {} {backend:?}", i + 1);
            assert_eq!(tag.to_vec(), hex(c.tag), "case {} {backend:?}", i + 1);
            g.open(&iv, &aad, &mut data, &tag).unwrap();
            assert_eq!(data, hex(c.pt));
        }
    }
}

#[test]
fn gcm_rejects_tampering() {
    let g = Aes128Gcm::with_backend(&arr(GCM_CASES[3].key), hardware());
    let iv = arr(GCM_CASES[3].iv);
    let aad = hex(GCM_CASES[3].aad);
    let pt = hex(GCM_CASES[3].pt);
    let mut sealed = pt.clone();
    let tag = g.seal(&iv, &aad, &mut sealed);
    for flip in 0..(sealed.len() + aad.len() + 16) * 8 {
        let (mut d, mut a, mut t) = (sealed.clone(), aad.clone(), tag);
        let (byte, bit) = (flip / 8, 1u8 << (flip % 8));
        if byte < d.len() {
            d[byte] ^= bit;
        } else if byte < d.len() + a.len() {
            a[byte - d.len()] ^= bit;
        } else {
            t[byte - d.len() - a.len()] ^= bit;
        }
        assert!(g.open(&iv, &a, &mut d, &t).is_err(), "bit {flip}");
        assert!(d.iter().all(|&b| b == 0), "a bad tag zeroes the buffer");
    }
}

#[test]
fn gcm_hardware_matches_scalar() {
    let mut rng = Rng(2);
    let mut lens: Vec<usize> = (0..=200).collect();
    lens.extend([1150, 1200, 1397, 1452]);
    for &len in &lens {
        for aad_len in [0, 1, 13, 16, 21, 33] {
            let mut key = [0u8; 16];
            let mut iv = [0u8; 12];
            rng.fill(&mut key);
            rng.fill(&mut iv);
            let mut aad = vec![0u8; aad_len];
            let mut pt = vec![0u8; len];
            rng.fill(&mut aad);
            rng.fill(&mut pt);
            let (mut a, mut b) = (pt.clone(), pt.clone());
            let ta = Aes128Gcm::with_backend(&key, hardware()).seal(&iv, &aad, &mut a);
            let tb = Aes128Gcm::with_backend(&key, Backend::Scalar).seal(&iv, &aad, &mut b);
            assert_eq!((a.clone(), ta), (b, tb), "len {len} aad {aad_len}");
            Aes128Gcm::with_backend(&key, hardware())
                .open(&iv, &aad, &mut a, &ta)
                .unwrap();
            assert_eq!(a, pt);
        }
    }
}

#[test]
fn hkdf_labels_rfc9001() {
    // RFC 9001 §A.1's HkdfLabel encodings.
    assert_eq!(
        hkdf::hkdf_label_for_test(b"client in", &[], 32),
        hex("00200f746c73313320636c69656e7420696e00")
    );
    assert_eq!(
        hkdf::hkdf_label_for_test(b"server in", &[], 32),
        hex("00200f746c7331332073657276657220696e00")
    );
    assert_eq!(
        hkdf::hkdf_label_for_test(b"quic key", &[], 16),
        hex("00100e746c7331332071756963206b657900")
    );
    assert_eq!(
        hkdf::hkdf_label_for_test(b"quic iv", &[], 12),
        hex("000c0d746c733133207175696320697600")
    );
    assert_eq!(
        hkdf::hkdf_label_for_test(b"quic hp", &[], 16),
        hex("00100d746c733133207175696320687000")
    );
}

#[test]
fn initial_secrets_rfc9001() {
    let dcid = hex("8394c8f03e515708");
    let initial = hkdf::extract(&protect::INITIAL_SALT_V1, &dcid);
    assert_eq!(
        initial.to_vec(),
        hex("7db5df06e7a69e432496adedb00851923595221596ae2ae9fb8115c1e9ed0a44")
    );
    let (client, server) = protect::initial_secrets(&dcid);
    assert_eq!(
        client.to_vec(),
        hex("c00cf151ca5be075ed0ebfb5c80323c42d6b7db67881289af4008f1f6c357aea")
    );
    assert_eq!(
        server.to_vec(),
        hex("3c199828fd139efd216c155ad844cc81fb82fa8d7446fa7d78be803acdda951b")
    );
    let mut out = [0u8; 16];
    hkdf::expand_label(&client, b"quic key", &[], &mut out);
    assert_eq!(out.to_vec(), hex("1f369613dd76d5467730efcbe3b1a22d"));
    hkdf::expand_label(&client, b"quic hp", &[], &mut out);
    assert_eq!(out.to_vec(), hex("9f50449e04a0e810283a1e9933adedd2"));
    let mut iv = [0u8; 12];
    hkdf::expand_label(&client, b"quic iv", &[], &mut iv);
    assert_eq!(iv.to_vec(), hex("fa044b2f42a3fd3b46fb255c"));
    hkdf::expand_label(&server, b"quic key", &[], &mut out);
    assert_eq!(out.to_vec(), hex("cf3a5331653c364c88f0f379b6067e37"));
    hkdf::expand_label(&server, b"quic hp", &[], &mut out);
    assert_eq!(out.to_vec(), hex("c206b8d9b9f0f37644430b490eeaa314"));
    hkdf::expand_label(&server, b"quic iv", &[], &mut iv);
    assert_eq!(iv.to_vec(), hex("0ac1493ca1905853b0bba03e"));
}

// RFC 9001 §A.2: the client's first Initial packet, protected.
const A2_CRYPTO: &str =
    "060040f1010000ed0303ebf8fa56f12939b9584a3896472ec40bb863cfd3e86804fe3a47f06a2b69484c000004130113
    02010000c000000010000e00000b6578616d706c652e636f6dff01000100000a00080006001d00170018001000070005
    04616c706e0005000501000000000033002600 24001d00209370b2c9caa47fbabaf4559fedba753de171fa71f50f1ce1
    5d43e994ec74d748002b0003020304000d0010000e0403050306030203080408050806002d00020101001c0002400100
    3900320408ffffffffffffffff05048000ffff07048000ffff0801100104800075300901100f088394c8f03e51570806
    048000ffff";
const A2_HEADER: &str = "c300000001088394c8f03e5157080000449e00000002";
const A2_PACKET: &str = "
    c000000001088394c8f03e5157080000449e7b9aec34d1b1c98dd7689fb8ec11
    d242b123dc9bd8bab936b47d92ec356c0bab7df5976d27cd449f63300099f399
    1c260ec4c60d17b31f8429157bb35a1282a643a8d2262cad67500cadb8e7378c
    8eb7539ec4d4905fed1bee1fc8aafba17c750e2c7ace01e6005f80fcb7df6212
    30c83711b39343fa028cea7f7fb5ff89eac2308249a02252155e2347b63d58c5
    457afd84d05dfffdb20392844ae812154682e9cf012f9021a6f0be17ddd0c208
    4dce25ff9b06cde535d0f920a2db1bf362c23e596d11a4f5a6cf3948838a3aec
    4e15daf8500a6ef69ec4e3feb6b1d98e610ac8b7ec3faf6ad760b7bad1db4ba3
    485e8a94dc250ae3fdb41ed15fb6a8e5eba0fc3dd60bc8e30c5c4287e53805db
    059ae0648db2f64264ed5e39be2e20d82df566da8dd5998ccabdae053060ae6c
    7b4378e846d29f37ed7b4ea9ec5d82e7961b7f25a9323851f681d582363aa5f8
    9937f5a67258bf63ad6f1a0b1d96dbd4faddfcefc5266ba6611722395c906556
    be52afe3f565636ad1b17d508b73d8743eeb524be22b3dcbc2c7468d54119c74
    68449a13d8e3b95811a198f3491de3e7fe942b330407abf82a4ed7c1b311663a
    c69890f4157015853d91e923037c227a33cdd5ec281ca3f79c44546b9d90ca00
    f064c99e3dd97911d39fe9c5d0b23a229a234cb36186c4819e8b9c5927726632
    291d6a418211cc2962e20fe47feb3edf330f2c603a9d48c0fcb5699dbfe58964
    25c5bac4aee82e57a85aaf4e2513e4f05796b07ba2ee47d80506f8d2c25e50fd
    14de71e6c418559302f939b0e1abd576f279c4b2e0feb85c1f28ff18f58891ff
    ef132eef2fa09346aee33c28eb130ff28f5b766953334113211996d20011a198
    e3fc433f9f2541010ae17c1bf202580f6047472fb36857fe843b19f5984009dd
    c324044e847a4f4a0ab34f719595de37252d6235365e9b84392b061085349d73
    203a4a13e96f5432ec0fd4a1ee65accdd5e3904df54c1da510b0ff20dcc0c77f
    cb2c0e0eb605cb0504db87632cf3d8b4dae6e705769d1de354270123cb11450e
    fc60ac47683d7b8d0f811365565fd98c4c8eb936bcab8d069fc33bd801b03ade
    a2e1fbc5aa463d08ca19896d2bf59a071b851e6c239052172f296bfb5e724047
    90a2181014f3b94a4e97d117b438130368cc39dbb2d198065ae3986547926cd2
    162f40a29f0c3c8745c0f50fba3852e566d44575c29d39a03f0cda721984b6f4
    40591f355e12d439ff150aab7613499dbd49adabc8676eef023b15b65bfc5ca0
    6948109f23f350db82123535eb8a7433bdabcb909271a6ecbcb58b936a88cd4e
    8f2e6ff5800175f113253d8fa9ca8885c2f552e657dc603f252e1a8e308f76f0
    be79e2fb8f5d5fbbe2e30ecadd220723c8c0aea8078cdfcb3868263ff8f09400
    54da48781893a7e49ad5aff4af300cd804a6b6279ab3ff3afb64491c85194aab
    760d58a606654f9f4400e8b38591356fbf6425aca26dc85244259ff2b19c41b9
    f96f3ca9ec1dde434da7d2d392b905ddf3d1f9af93d1af5950bd493f5aa731b4
    056df31bd267b6b90a079831aaf579be0a39013137aac6d404f518cfd4684064
    7e78bfe706ca4cf5e9c5453e9f7cfd2b8b4c8d169a44e55c88d4a9a7f9474241
    e221af44860018ab0856972e194cd934";

// RFC 9001 §A.3: the server's Initial.
const A3_PAYLOAD: &str =
    "02000000000600405a020000560303eefce7f7b37ba1d1632e96677825ddf73988cfc79825df566dc5430b9a045a1200
    130100002e00330024001d00209d3c940d89690b84d08a60993c144eca684d1081287c834d5311bcf32bb9da1a002b00
    020304";
const A3_HEADER: &str = "c1000000010008f067a5502a4262b50040750001";
const A3_PACKET: &str = "cf000000010008f067a5502a4262b5004075c0d95a482cd0991cd25b0aac406a
    5816b6394100f37a1c69797554780bb38cc5a99f5ede4cf73c3ec2493a1839b3
    dbcba3f6ea46c5b7684df3548e7ddeb9c3bf9c73cc3f3bded74b562bfb19fb84
    022f8ef4cdd93795d77d06edbb7aaf2f58891850abbdca3d20398c276456cbc4
    2158407dd074ee";

fn protect_case(secret: &[u8; 32], header: &str, payload: &[u8], pn_len: usize, pn: u64, packet: &str) {
    for backend in [hardware(), Backend::Scalar] {
        let key = PacketKey::from_secret_with(secret, backend);
        let header = hex(header);
        let mut buf = header.clone();
        buf.extend_from_slice(payload);
        buf.extend_from_slice(&[0; 16]);
        let pn_offset = header.len() - pn_len;
        let n = key.protect(&mut buf, pn_offset, pn_len, pn, payload.len());
        assert_eq!(n, buf.len());
        assert_eq!(buf, hex(packet), "{backend:?}");
        let (got_pn, range) = key.unprotect(&mut buf, pn_offset, Some(pn - 1)).unwrap();
        assert_eq!(got_pn, pn);
        assert_eq!(&buf[..pn_offset + pn_len], &header[..]);
        assert_eq!(&buf[range], payload);
    }
}

#[test]
fn packet_protection_rfc9001_a2() {
    let (client, _) = protect::initial_secrets(&hex("8394c8f03e515708"));
    let mut payload = hex(A2_CRYPTO);
    payload.resize(1162, 0);
    protect_case(&client, A2_HEADER, &payload, 4, 2, A2_PACKET);
}

#[test]
fn packet_protection_rfc9001_a3() {
    let (_, server) = protect::initial_secrets(&hex("8394c8f03e515708"));
    protect_case(&server, A3_HEADER, &hex(A3_PAYLOAD), 2, 1, A3_PACKET);
}

#[test]
fn packet_number_decoding_rfc9000() {
    // §A.3's example.
    assert_eq!(protect::decode_pn(Some(0xa82f30ea), 0x9b32, 16), 0xa82f9b32);
    assert_eq!(protect::decode_pn(None, 0, 8), 0);
    assert_eq!(protect::decode_pn(Some(255), 0, 8), 256);
    assert_eq!(protect::decode_pn(Some(300), 0xff, 8), 255);
}

#[test]
fn matches_cryptokit() {
    // tests/vectors/cryptokit.txt, from gen-cryptokit.swift: CryptoKit's AES.GCM and HKDF<SHA256>.
    let text = include_str!("../../tests/vectors/cryptokit.txt");
    let (mut gcm, mut kdf) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "gcm" => {
                let [aad, pt, ct]: [&str; 3] = f[3].split('.').collect::<Vec<_>>().try_into().unwrap();
                for backend in [hardware(), Backend::Scalar] {
                    let g = Aes128Gcm::with_backend(&arr(f[1]), backend);
                    let mut data = hex(pt);
                    let tag = g.seal(&arr(f[2]), &hex(aad), &mut data);
                    assert_eq!((data, tag.to_vec()), (hex(ct), hex(f[4])), "{line}");
                }
                gcm += 1;
            }
            "hkdf" => {
                let [ikm, salt, info]: [&str; 3] = f[1].split('.').collect::<Vec<_>>().try_into().unwrap();
                let expected = hex(f[2]);
                let mut out = vec![0u8; expected.len()];
                hkdf::expand(&hkdf::extract(&hex(salt), &hex(ikm)), &hex(info), &mut out);
                assert_eq!(out, expected, "{line}");
                kdf += 1;
            }
            _ => panic!("unknown line {line}"),
        }
    }
    assert_eq!((gcm, kdf), (33, 4));
}
