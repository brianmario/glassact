//! AES-128 (FIPS 197): key expansion and block encryption.
//!
//! Two hardware backends (`aarch64` AES, `x86_64` AES-NI) and a scalar reference. The reference
//! looks bytes up in the S-box, which isn't constant time, so it's only for tests: a key made for
//! use (`Aes128::new`) needs the hardware, and the tests hold the hardware to the reference.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    AesNi,
    /// Table-based, not constant time: tests only.
    Scalar,
}

/// The CPU lacks AES or carry-less multiply instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoHardware;

impl Backend {
    /// The hardware backend, if this CPU has it (AES and carry-less multiply).
    pub fn hardware() -> Result<Backend, NoHardware> {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("aes") && std::arch::is_aarch64_feature_detected!("neon") {
                return Ok(Backend::Neon);
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("aes")
                && std::arch::is_x86_feature_detected!("pclmulqdq")
                && std::arch::is_x86_feature_detected!("sse4.1")
            {
                return Ok(Backend::AesNi);
            }
        }
        Err(NoHardware)
    }
}

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// AES-128's 11 round keys, in byte order.
#[derive(Clone)]
pub struct Aes128 {
    pub(crate) rk: [[u8; 16]; 11],
    pub(crate) backend: Backend,
}

impl Aes128 {
    pub fn new(key: &[u8; 16]) -> Result<Self, NoHardware> {
        Ok(Self::with_backend(key, Backend::hardware()?))
    }

    pub(crate) fn with_backend(key: &[u8; 16], backend: Backend) -> Self {
        let sub_word: fn(u32) -> u32 = match backend {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Backend::Neon` is only chosen once `hardware()` saw AES and NEON (or by a test on
            // such a CPU).
            Backend::Neon => |w| unsafe { neon::sub_word(w) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for AES-NI.
            Backend::AesNi => |w| unsafe { aesni::sub_word(w) },
            Backend::Scalar => scalar::sub_word,
        };
        // Words are little-endian (byte 0 lowest), so RotWord is a right rotation by 8.
        let mut w = [0u32; 44];
        for i in 0..4 {
            w[i] = u32::from_le_bytes(key[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 4..44 {
            let mut t = w[i - 1];
            if i.is_multiple_of(4) {
                t = sub_word(t).rotate_right(8) ^ RCON[i / 4 - 1] as u32;
            }
            w[i] = w[i - 4] ^ t;
        }
        let mut rk = [[0u8; 16]; 11];
        for (r, k) in rk.iter_mut().enumerate() {
            for c in 0..4 {
                k[4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c].to_le_bytes());
            }
        }
        Aes128 { rk, backend }
    }

    pub fn encrypt_block(&self, block: &mut [u8; 16]) {
        match self.backend {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the backend was chosen for a CPU with AES and NEON.
            Backend::Neon => unsafe { neon::encrypt_block(&self.rk, block) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the backend was chosen for a CPU with AES-NI.
            Backend::AesNi => unsafe { aesni::encrypt_block(&self.rk, block) },
            Backend::Scalar => scalar::encrypt_block(&self.rk, block),
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use core::arch::aarch64::*;

    /// SubWord: with the word in all four columns, ShiftRows moves nothing, so AESE with a zero key
    /// is SubBytes on each copy.
    #[target_feature(enable = "neon,aes")]
    pub unsafe fn sub_word(w: u32) -> u32 {
        let v = vreinterpretq_u8_u32(vdupq_n_u32(w));
        let s = vaeseq_u8(v, vdupq_n_u8(0));
        vgetq_lane_u32::<0>(vreinterpretq_u32_u8(s))
    }

    #[inline]
    #[target_feature(enable = "neon,aes")]
    pub unsafe fn load_keys(rk: &[[u8; 16]; 11]) -> [uint8x16_t; 11] {
        // SAFETY: each round key is 16 readable bytes.
        core::array::from_fn(|i| unsafe { vld1q_u8(rk[i].as_ptr()) })
    }

    /// One block through the 10 rounds. AESE is AddRoundKey, ShiftRows and SubBytes; AESMC is
    /// MixColumns; the last round has no MixColumns and ends with the 11th key.
    #[inline]
    #[target_feature(enable = "neon,aes")]
    pub unsafe fn encrypt(k: &[uint8x16_t; 11], mut s: uint8x16_t) -> uint8x16_t {
        for key in &k[..9] {
            s = vaesmcq_u8(vaeseq_u8(s, *key));
        }
        veorq_u8(vaeseq_u8(s, k[9]), k[10])
    }

    #[target_feature(enable = "neon,aes")]
    pub unsafe fn encrypt_block(rk: &[[u8; 16]; 11], block: &mut [u8; 16]) {
        // SAFETY: `block` is 16 bytes, read and written in place.
        unsafe {
            let k = load_keys(rk);
            vst1q_u8(block.as_mut_ptr(), encrypt(&k, vld1q_u8(block.as_ptr())));
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod aesni {
    use core::arch::x86_64::*;

    /// SubWord: AESENCLAST with a zero key is ShiftRows and SubBytes, and ShiftRows moves nothing
    /// when every column holds the same word.
    #[target_feature(enable = "aes,sse4.1")]
    pub unsafe fn sub_word(w: u32) -> u32 {
        let s = _mm_aesenclast_si128(_mm_set1_epi32(w as i32), _mm_setzero_si128());
        _mm_cvtsi128_si32(s) as u32
    }

    #[inline]
    #[target_feature(enable = "aes,sse4.1")]
    pub unsafe fn load_keys(rk: &[[u8; 16]; 11]) -> [__m128i; 11] {
        // SAFETY: each round key is 16 readable bytes; loadu has no alignment requirement.
        core::array::from_fn(|i| unsafe { _mm_loadu_si128(rk[i].as_ptr() as *const __m128i) })
    }

    #[inline]
    #[target_feature(enable = "aes,sse4.1")]
    pub unsafe fn encrypt(k: &[__m128i; 11], s: __m128i) -> __m128i {
        let mut s = _mm_xor_si128(s, k[0]);
        for key in &k[1..10] {
            s = _mm_aesenc_si128(s, *key);
        }
        _mm_aesenclast_si128(s, k[10])
    }

    #[target_feature(enable = "aes,sse4.1")]
    pub unsafe fn encrypt_block(rk: &[[u8; 16]; 11], block: &mut [u8; 16]) {
        // SAFETY: `block` is 16 bytes, read and written in place; unaligned loads and stores.
        unsafe {
            let k = load_keys(rk);
            let s = encrypt(&k, _mm_loadu_si128(block.as_ptr() as *const __m128i));
            _mm_storeu_si128(block.as_mut_ptr() as *mut __m128i, s);
        }
    }
}

/// The textbook cipher, for tests.
pub(crate) mod scalar {
    pub(crate) const SBOX: [u8; 256] = {
        // The S-box from its definition: the multiplicative inverse in GF(2^8), then the affine map.
        let mut sbox = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            let inv = if i == 0 { 0 } else { inverse(i as u8) };
            let mut s = inv;
            let mut r = 1;
            while r < 5 {
                s ^= inv.rotate_left(r);
                r += 1;
            }
            sbox[i] = s ^ 0x63;
            i += 1;
        }
        sbox
    };

    const fn mul(mut a: u8, mut b: u8) -> u8 {
        let mut p = 0;
        while b != 0 {
            if b & 1 != 0 {
                p ^= a;
            }
            a = xtime(a);
            b >>= 1;
        }
        p
    }

    const fn inverse(a: u8) -> u8 {
        // a^254 = a^-1 in GF(2^8), as a^2 · a^4 · … · a^128.
        let mut r = 1u8;
        let mut x = a;
        let mut i = 0;
        while i < 7 {
            x = mul(x, x);
            r = mul(r, x);
            i += 1;
        }
        r
    }

    const fn xtime(a: u8) -> u8 {
        (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 }
    }

    pub fn sub_word(w: u32) -> u32 {
        u32::from_le_bytes(w.to_le_bytes().map(|b| SBOX[b as usize]))
    }

    pub fn encrypt_block(rk: &[[u8; 16]; 11], s: &mut [u8; 16]) {
        add(s, &rk[0]);
        for (round, key) in rk.iter().enumerate().skip(1) {
            for b in s.iter_mut() {
                *b = SBOX[*b as usize];
            }
            shift_rows(s);
            if round < 10 {
                mix_columns(s);
            }
            add(s, key);
        }
    }

    fn add(s: &mut [u8; 16], k: &[u8; 16]) {
        for (a, b) in s.iter_mut().zip(k) {
            *a ^= b;
        }
    }

    // The state is column-major: byte 4c + r is row r of column c.
    fn shift_rows(s: &mut [u8; 16]) {
        let t = *s;
        for c in 0..4 {
            for r in 0..4 {
                s[4 * c + r] = t[4 * ((c + r) % 4) + r];
            }
        }
    }

    fn mix_columns(s: &mut [u8; 16]) {
        for c in s.as_chunks_mut::<4>().0 {
            let [a0, a1, a2, a3] = [c[0], c[1], c[2], c[3]];
            c[0] = xtime(a0) ^ (xtime(a1) ^ a1) ^ a2 ^ a3;
            c[1] = a0 ^ xtime(a1) ^ (xtime(a2) ^ a2) ^ a3;
            c[2] = a0 ^ a1 ^ xtime(a2) ^ (xtime(a3) ^ a3);
            c[3] = (xtime(a0) ^ a0) ^ a1 ^ a2 ^ xtime(a3);
        }
    }
}
