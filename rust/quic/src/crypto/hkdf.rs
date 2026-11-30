//! HMAC-SHA256 (RFC 2104), HKDF (RFC 5869) and TLS 1.3's HKDF-Expand-Label (RFC 8446 §7.1).

use super::sha256::{BLOCK_LEN, DIGEST_LEN, Sha256};

pub struct Hmac {
    inner: Sha256,
    outer: Sha256,
}

impl Hmac {
    pub fn new(key: &[u8]) -> Self {
        let mut k = [0u8; BLOCK_LEN];
        if key.len() > BLOCK_LEN {
            k[..DIGEST_LEN].copy_from_slice(&Sha256::digest(key));
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut ipad = [0x36u8; BLOCK_LEN];
        let mut opad = [0x5cu8; BLOCK_LEN];
        for i in 0..BLOCK_LEN {
            ipad[i] ^= k[i];
            opad[i] ^= k[i];
        }
        let mut inner = Sha256::new();
        inner.update(&ipad);
        let mut outer = Sha256::new();
        outer.update(&opad);
        Hmac { inner, outer }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    pub fn finish(self) -> [u8; DIGEST_LEN] {
        let mut outer = self.outer;
        outer.update(&self.inner.finish());
        outer.finish()
    }

    pub fn mac(key: &[u8], data: &[u8]) -> [u8; DIGEST_LEN] {
        let mut h = Hmac::new(key);
        h.update(data);
        h.finish()
    }
}

pub fn extract(salt: &[u8], ikm: &[u8]) -> [u8; DIGEST_LEN] {
    Hmac::mac(salt, ikm)
}

/// HKDF-Expand into `out` (at most 255 × 32 bytes).
pub fn expand(prk: &[u8], info: &[u8], out: &mut [u8]) {
    assert!(out.len() <= 255 * DIGEST_LEN, "HKDF-Expand: output too long");
    let mut prev = [0u8; DIGEST_LEN];
    let mut prev_len = 0;
    for (i, chunk) in out.chunks_mut(DIGEST_LEN).enumerate() {
        let mut h = Hmac::new(prk);
        h.update(&prev[..prev_len]);
        h.update(info);
        h.update(&[(i + 1) as u8]);
        prev = h.finish();
        prev_len = DIGEST_LEN;
        chunk.copy_from_slice(&prev[..chunk.len()]);
    }
}

/// TLS 1.3's HKDF-Expand-Label: `info` is the `HkdfLabel` struct, with the label prefixed "tls13 ".
pub fn expand_label(secret: &[u8], label: &[u8], context: &[u8], out: &mut [u8]) {
    let mut info = [0u8; 2 + 1 + 255 + 1 + 255];
    let n = hkdf_label(label, context, out.len(), &mut info);
    expand(secret, &info[..n], out);
}

/// TLS 1.3's Derive-Secret (RFC 8446 §7.1): HKDF-Expand-Label with a 32-byte transcript hash.
pub fn derive_secret(secret: &[u8; DIGEST_LEN], label: &[u8], transcript_hash: &[u8; DIGEST_LEN]) -> [u8; DIGEST_LEN] {
    let mut out = [0u8; DIGEST_LEN];
    expand_label(secret, label, transcript_hash, &mut out);
    out
}

/// Constant-time equality for MACs and verify_data.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (&x, &y) in a.iter().zip(b) {
        d |= x ^ y;
    }
    core::hint::black_box(d) == 0
}

fn hkdf_label(label: &[u8], context: &[u8], len: usize, info: &mut [u8]) -> usize {
    const PREFIX: &[u8] = b"tls13 ";
    let full = PREFIX.len() + label.len();
    assert!(full <= 255 && context.len() <= 255 && len <= u16::MAX as usize);
    let mut n = 0;
    info[n..n + 2].copy_from_slice(&(len as u16).to_be_bytes());
    n += 2;
    info[n] = full as u8;
    n += 1;
    info[n..n + PREFIX.len()].copy_from_slice(PREFIX);
    n += PREFIX.len();
    info[n..n + label.len()].copy_from_slice(label);
    n += label.len();
    info[n] = context.len() as u8;
    n += 1;
    info[n..n + context.len()].copy_from_slice(context);
    n + context.len()
}

#[cfg(test)]
pub(crate) fn hkdf_label_for_test(label: &[u8], context: &[u8], len: usize) -> Vec<u8> {
    let mut info = [0u8; 2 + 1 + 255 + 1 + 255];
    let n = hkdf_label(label, context, len, &mut info);
    info[..n].to_vec()
}
