//! AES-128-GCM (NIST SP 800-38D) with 96-bit nonces and 16-byte tags, sealed and opened in place.
//!
//! GHASH is computed as POLYVAL (RFC 8452), whose field needs no bit reflection, through RFC 8452
//! Appendix A: GHASH(H, X…) = ByteReverse(POLYVAL(mulX(ByteReverse(H)), ByteReverse(X)…)). Reading
//! a block big-endian is the byte reversal, so a GHASH block is `u128::from_be_bytes`.

use super::aes::{Aes128, Backend, NoHardware};

pub const TAG_LEN: usize = 16;
pub const NONCE_LEN: usize = 12;

/// The tag didn't verify; the buffer has been zeroed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadTag;

#[derive(Clone)]
pub struct Aes128Gcm {
    aes: Aes128,
    /// POLYVAL's key: mulX(ByteReverse(H)), H = AES_K(0).
    h: u128,
}

impl Aes128Gcm {
    pub fn new(key: &[u8; 16]) -> Result<Self, NoHardware> {
        Ok(Self::with_backend(key, Backend::hardware()?))
    }

    pub(crate) fn with_backend(key: &[u8; 16], backend: Backend) -> Self {
        let aes = Aes128::with_backend(key, backend);
        let mut h = [0u8; 16];
        aes.encrypt_block(&mut h);
        Aes128Gcm {
            aes,
            h: mul_x(u128::from_be_bytes(h)),
        }
    }

    /// Encrypts `data` in place and returns the tag.
    pub fn seal(&self, nonce: &[u8; NONCE_LEN], aad: &[u8], data: &mut [u8]) -> [u8; TAG_LEN] {
        match self.aes.backend {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the backend was chosen for a CPU with AES (and PMULL) and NEON.
            Backend::Neon => unsafe { neon::seal(&self.aes.rk, self.h, nonce, aad, data) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the backend was chosen for a CPU with AES-NI, PCLMULQDQ and SSE4.1.
            Backend::AesNi => unsafe { aesni::seal(&self.aes.rk, self.h, nonce, aad, data) },
            // SAFETY: the scalar primitives have no requirements.
            Backend::Scalar => unsafe { seal_with::<scalar::Prims>(&self.aes.rk, self.h, nonce, aad, data) },
        }
    }

    /// Verifies `tag` and decrypts `data` in place. On a bad tag, `data` is zeroed.
    pub fn open(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        data: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), BadTag> {
        let ok = match self.aes.backend {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: as in `seal`.
            Backend::Neon => unsafe { neon::open(&self.aes.rk, self.h, nonce, aad, data, tag) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as in `seal`.
            Backend::AesNi => unsafe { aesni::open(&self.aes.rk, self.h, nonce, aad, data, tag) },
            // SAFETY: as in `seal`.
            Backend::Scalar => unsafe { open_with::<scalar::Prims>(&self.aes.rk, self.h, nonce, aad, data, tag) },
        };
        if ok {
            Ok(())
        } else {
            data.fill(0);
            Err(BadTag)
        }
    }

    pub fn backend(&self) -> Backend {
        self.aes.backend
    }
}

/// x · H in POLYVAL's field, x^128 + x^127 + x^126 + x^121 + 1.
fn mul_x(v: u128) -> u128 {
    let carry = v >> 127;
    (v << 1) ^ (carry.wrapping_neg() & 0xC200_0000_0000_0000_0000_0000_0000_0001)
}

/// POLYVAL's dot(a, b) = a · b · x^-128, from the 256-bit carry-less product `(lo, hi)`, by
/// Montgomery reduction one 64-bit limb at a time: adding X0 · P clears limb 0, then m1 · x^64 · P
/// clears limb 1, and the high 128 bits are the result. P's terms below x^128 are 1, x^121, x^126
/// and x^127, which are the shifts by 0, 57/7, 62/2 and 63/1 across a limb boundary.
#[inline(always)]
fn reduce(lo: u128, hi: u128) -> u128 {
    let x0 = lo as u64;
    let x1 = (lo >> 64) as u64;
    let x2 = hi as u64;
    let x3 = (hi >> 64) as u64;
    let m1 = x1 ^ (x0 << 57) ^ (x0 << 62) ^ (x0 << 63);
    let r0 = x2 ^ x0 ^ (x0 >> 1) ^ (x0 >> 2) ^ (x0 >> 7) ^ (m1 << 57) ^ (m1 << 62) ^ (m1 << 63);
    let r1 = x3 ^ m1 ^ (m1 >> 1) ^ (m1 >> 2) ^ (m1 >> 7);
    (r1 as u128) << 64 | r0 as u128
}

/// What a backend provides: AES on a block, and a 128 × 128 → 256-bit carry-less multiply.
trait Prims {
    type Keys;
    unsafe fn keys(rk: &[[u8; 16]; 11]) -> Self::Keys;
    unsafe fn aes(k: &Self::Keys, block: [u8; 16]) -> [u8; 16];
    /// Four blocks at once, so the AES rounds of independent blocks overlap in the pipeline.
    unsafe fn aes4(k: &Self::Keys, blocks: [[u8; 16]; 4]) -> [[u8; 16]; 4];
    unsafe fn clmul(a: u128, b: u128) -> (u128, u128);
}

#[inline(always)]
unsafe fn dot<P: Prims>(a: u128, b: u128) -> u128 {
    // SAFETY: the caller's backend provides P's instructions.
    let (lo, hi) = unsafe { P::clmul(a, b) };
    reduce(lo, hi)
}

#[inline(always)]
unsafe fn ghash<P: Prims>(h: u128, mut s: u128, data: &[u8]) -> u128 {
    let (blocks, rest) = data.as_chunks::<16>();
    for c in blocks {
        // SAFETY: as in `dot`.
        s = unsafe { dot::<P>(s ^ u128::from_be_bytes(*c), h) };
    }
    if !rest.is_empty() {
        let mut b = [0u8; 16];
        b[..rest.len()].copy_from_slice(rest);
        // SAFETY: as in `dot`.
        s = unsafe { dot::<P>(s ^ u128::from_be_bytes(b), h) };
    }
    s
}

#[inline(always)]
fn counter_block(nonce: &[u8; NONCE_LEN], ctr: u32) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..12].copy_from_slice(nonce);
    b[12..].copy_from_slice(&ctr.to_be_bytes());
    b
}

/// XORs the key stream from counter 2 on (counter 1 masks the tag) into `data`.
#[inline(always)]
unsafe fn ctr<P: Prims>(k: &P::Keys, nonce: &[u8; NONCE_LEN], data: &mut [u8]) {
    let mut ctr = 2u32;
    let (quads, rest) = data.as_chunks_mut::<64>();
    for q in quads {
        let blocks = core::array::from_fn(|i| counter_block(nonce, ctr.wrapping_add(i as u32)));
        // SAFETY: the caller's backend provides P's instructions.
        let ks = unsafe { P::aes4(k, blocks) };
        for (d, s) in q.as_chunks_mut::<16>().0.iter_mut().zip(ks) {
            *d = (u128::from_ne_bytes(*d) ^ u128::from_ne_bytes(s)).to_ne_bytes();
        }
        ctr = ctr.wrapping_add(4);
    }
    for c in rest.chunks_mut(16) {
        // SAFETY: as above.
        let ks = unsafe { P::aes(k, counter_block(nonce, ctr)) };
        for (d, s) in c.iter_mut().zip(ks) {
            *d ^= s;
        }
        ctr = ctr.wrapping_add(1);
    }
}

#[inline(always)]
unsafe fn tag<P: Prims>(k: &P::Keys, h: u128, nonce: &[u8; NONCE_LEN], aad: &[u8], ct: &[u8]) -> [u8; TAG_LEN] {
    // SAFETY: the caller's backend provides P's instructions.
    unsafe {
        let s = ghash::<P>(h, 0, aad);
        let s = ghash::<P>(h, s, ct);
        let lens = ((aad.len() as u128 * 8) << 64) | (ct.len() as u128 * 8);
        let s = dot::<P>(s ^ lens, h);
        let mask = P::aes(k, counter_block(nonce, 1));
        (s ^ u128::from_be_bytes(mask)).to_be_bytes()
    }
}

#[inline(always)]
unsafe fn seal_with<P: Prims>(
    rk: &[[u8; 16]; 11],
    h: u128,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    data: &mut [u8],
) -> [u8; TAG_LEN] {
    // SAFETY: the caller's backend provides P's instructions.
    unsafe {
        let k = P::keys(rk);
        ctr::<P>(&k, nonce, data);
        tag::<P>(&k, h, nonce, aad, data)
    }
}

#[inline(always)]
unsafe fn open_with<P: Prims>(
    rk: &[[u8; 16]; 11],
    h: u128,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    data: &mut [u8],
    expected: &[u8; TAG_LEN],
) -> bool {
    // SAFETY: the caller's backend provides P's instructions.
    unsafe {
        let k = P::keys(rk);
        let t = tag::<P>(&k, h, nonce, aad, data);
        if !ct_eq(&t, expected) {
            return false;
        }
        ctr::<P>(&k, nonce, data);
        true
    }
}

/// Constant-time equality of two tags.
fn ct_eq(a: &[u8; TAG_LEN], b: &[u8; TAG_LEN]) -> bool {
    let mut d = 0u8;
    for i in 0..TAG_LEN {
        d |= a[i] ^ b[i];
    }
    core::hint::black_box(d) == 0
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use crate::crypto::aes::neon as aes;
    use core::arch::aarch64::*;

    pub struct Prims;

    impl super::Prims for Prims {
        type Keys = [uint8x16_t; 11];

        #[inline(always)]
        unsafe fn keys(rk: &[[u8; 16]; 11]) -> Self::Keys {
            // SAFETY: the caller is inside a function with NEON and AES enabled.
            unsafe { aes::load_keys(rk) }
        }

        #[inline(always)]
        unsafe fn aes(k: &Self::Keys, block: [u8; 16]) -> [u8; 16] {
            // SAFETY: as above; `block` is 16 bytes.
            unsafe {
                let mut out = [0u8; 16];
                vst1q_u8(out.as_mut_ptr(), aes::encrypt(k, vld1q_u8(block.as_ptr())));
                out
            }
        }

        #[inline(always)]
        unsafe fn aes4(k: &Self::Keys, blocks: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
            // SAFETY: as above. The four blocks go round by round, interleaved.
            unsafe {
                let mut s: [uint8x16_t; 4] = core::array::from_fn(|i| vld1q_u8(blocks[i].as_ptr()));
                for key in &k[..9] {
                    for x in &mut s {
                        *x = vaesmcq_u8(vaeseq_u8(*x, *key));
                    }
                }
                let mut out = [[0u8; 16]; 4];
                for i in 0..4 {
                    vst1q_u8(out[i].as_mut_ptr(), veorq_u8(vaeseq_u8(s[i], k[9]), k[10]));
                }
                out
            }
        }

        #[inline(always)]
        unsafe fn clmul(a: u128, b: u128) -> (u128, u128) {
            // SAFETY: PMULL is part of the AES feature the caller enabled.
            unsafe {
                let (a0, a1) = (a as u64, (a >> 64) as u64);
                let (b0, b1) = (b as u64, (b >> 64) as u64);
                let lo = vmull_p64(a0, b0);
                let hi = vmull_p64(a1, b1);
                let mid = vmull_p64(a0, b1) ^ vmull_p64(a1, b0);
                (lo ^ (mid << 64), hi ^ (mid >> 64))
            }
        }
    }

    #[target_feature(enable = "neon,aes")]
    pub unsafe fn seal(rk: &[[u8; 16]; 11], h: u128, n: &[u8; NONCE_LEN], aad: &[u8], d: &mut [u8]) -> [u8; TAG_LEN] {
        // SAFETY: this function's features are the ones `Prims` needs.
        unsafe { seal_with::<Prims>(rk, h, n, aad, d) }
    }

    #[target_feature(enable = "neon,aes")]
    pub unsafe fn open(
        rk: &[[u8; 16]; 11],
        h: u128,
        n: &[u8; NONCE_LEN],
        aad: &[u8],
        d: &mut [u8],
        t: &[u8; TAG_LEN],
    ) -> bool {
        // SAFETY: as in `seal`.
        unsafe { open_with::<Prims>(rk, h, n, aad, d, t) }
    }
}

#[cfg(target_arch = "x86_64")]
mod aesni {
    use super::*;
    use crate::crypto::aes::aesni as aes;
    use core::arch::x86_64::*;

    pub struct Prims;

    impl super::Prims for Prims {
        type Keys = [__m128i; 11];

        #[inline(always)]
        unsafe fn keys(rk: &[[u8; 16]; 11]) -> Self::Keys {
            // SAFETY: the caller is inside a function with AES-NI enabled.
            unsafe { aes::load_keys(rk) }
        }

        #[inline(always)]
        unsafe fn aes(k: &Self::Keys, block: [u8; 16]) -> [u8; 16] {
            // SAFETY: as above; unaligned 16-byte loads and stores.
            unsafe {
                let mut out = [0u8; 16];
                let s = aes::encrypt(k, _mm_loadu_si128(block.as_ptr() as *const __m128i));
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, s);
                out
            }
        }

        #[inline(always)]
        unsafe fn aes4(k: &Self::Keys, blocks: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
            // SAFETY: as above. The four blocks go round by round, interleaved.
            unsafe {
                let mut s: [__m128i; 4] = core::array::from_fn(|i| {
                    _mm_xor_si128(_mm_loadu_si128(blocks[i].as_ptr() as *const __m128i), k[0])
                });
                for key in &k[1..10] {
                    for x in &mut s {
                        *x = _mm_aesenc_si128(*x, *key);
                    }
                }
                let mut out = [[0u8; 16]; 4];
                for i in 0..4 {
                    _mm_storeu_si128(out[i].as_mut_ptr() as *mut __m128i, _mm_aesenclast_si128(s[i], k[10]));
                }
                out
            }
        }

        #[inline(always)]
        unsafe fn clmul(a: u128, b: u128) -> (u128, u128) {
            // SAFETY: the caller enabled PCLMULQDQ and SSE4.1.
            unsafe {
                let va = _mm_set_epi64x((a >> 64) as i64, a as i64);
                let vb = _mm_set_epi64x((b >> 64) as i64, b as i64);
                let lo = _mm_clmulepi64_si128::<0x00>(va, vb);
                let hi = _mm_clmulepi64_si128::<0x11>(va, vb);
                let mid = _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x01>(va, vb),
                    _mm_clmulepi64_si128::<0x10>(va, vb),
                );
                let u =
                    |v: __m128i| (_mm_extract_epi64::<1>(v) as u64 as u128) << 64 | _mm_cvtsi128_si64(v) as u64 as u128;
                let (lo, hi, mid) = (u(lo), u(hi), u(mid));
                (lo ^ (mid << 64), hi ^ (mid >> 64))
            }
        }
    }

    #[target_feature(enable = "aes,pclmulqdq,sse4.1")]
    pub unsafe fn seal(rk: &[[u8; 16]; 11], h: u128, n: &[u8; NONCE_LEN], aad: &[u8], d: &mut [u8]) -> [u8; TAG_LEN] {
        // SAFETY: this function's features are the ones `Prims` needs.
        unsafe { seal_with::<Prims>(rk, h, n, aad, d) }
    }

    #[target_feature(enable = "aes,pclmulqdq,sse4.1")]
    pub unsafe fn open(
        rk: &[[u8; 16]; 11],
        h: u128,
        n: &[u8; NONCE_LEN],
        aad: &[u8],
        d: &mut [u8],
        t: &[u8; TAG_LEN],
    ) -> bool {
        // SAFETY: as in `seal`.
        unsafe { open_with::<Prims>(rk, h, n, aad, d, t) }
    }
}

/// The reference: the table AES and a bitwise carry-less multiply. Tests only.
mod scalar {
    use crate::crypto::aes::scalar as aes;

    pub struct Prims;

    fn clmul64(a: u64, b: u64) -> u128 {
        let mut r = 0u128;
        for i in 0..64 {
            let bit = ((b >> i) & 1) as u128;
            r ^= ((a as u128) << i) & bit.wrapping_neg();
        }
        r
    }

    impl super::Prims for Prims {
        type Keys = [[u8; 16]; 11];

        unsafe fn keys(rk: &[[u8; 16]; 11]) -> Self::Keys {
            *rk
        }

        unsafe fn aes(k: &Self::Keys, mut block: [u8; 16]) -> [u8; 16] {
            aes::encrypt_block(k, &mut block);
            block
        }

        unsafe fn aes4(k: &Self::Keys, mut blocks: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
            for b in &mut blocks {
                aes::encrypt_block(k, b);
            }
            blocks
        }

        unsafe fn clmul(a: u128, b: u128) -> (u128, u128) {
            let (a0, a1) = (a as u64, (a >> 64) as u64);
            let (b0, b1) = (b as u64, (b >> 64) as u64);
            let lo = clmul64(a0, b0);
            let hi = clmul64(a1, b1);
            let mid = clmul64(a0, b1) ^ clmul64(a1, b0);
            (lo ^ (mid << 64), hi ^ (mid >> 64))
        }
    }
}
