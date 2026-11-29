//! QUIC packet protection (RFC 9001 §5): the AEAD over a packet's payload, keyed per packet by its
//! number, and header protection over the first byte's low bits and the packet number.

use crate::crypto::aes::{Aes128, Backend, NoHardware};
use crate::crypto::gcm::{Aes128Gcm, BadTag, NONCE_LEN, TAG_LEN};
use crate::crypto::hkdf;

/// QUIC v1's Initial salt (RFC 9001 §5.2).
pub const INITIAL_SALT_V1: [u8; 20] = [
    0x38, 0x76, 0x2c, 0xf7, 0xf5, 0x59, 0x34, 0xb3, 0x4d, 0x17, 0x9a, 0xe6, 0xa4, 0xc8, 0x0c, 0xad, 0xcc, 0xbb, 0x7f,
    0x0a,
];

pub const SAMPLE_LEN: usize = 16;

/// One direction's keys at one encryption level.
#[derive(Clone)]
pub struct PacketKey {
    aead: Aes128Gcm,
    iv: [u8; NONCE_LEN],
    hp: Aes128,
}

/// A packet that failed to unprotect: too short to sample, or its tag didn't verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unprotect {
    TooShort,
    BadTag,
}

impl From<BadTag> for Unprotect {
    fn from(_: BadTag) -> Self {
        Unprotect::BadTag
    }
}

impl PacketKey {
    /// The key, IV and header-protection key from a TLS traffic secret (RFC 9001 §5.1).
    pub fn from_secret(secret: &[u8; 32]) -> Result<Self, NoHardware> {
        Ok(Self::from_secret_with(secret, Backend::hardware()?))
    }

    pub(crate) fn from_secret_with(secret: &[u8; 32], backend: Backend) -> Self {
        let mut key = [0u8; 16];
        let mut iv = [0u8; NONCE_LEN];
        let mut hp = [0u8; 16];
        hkdf::expand_label(secret, b"quic key", &[], &mut key);
        hkdf::expand_label(secret, b"quic iv", &[], &mut iv);
        hkdf::expand_label(secret, b"quic hp", &[], &mut hp);
        PacketKey {
            aead: Aes128Gcm::with_backend(&key, backend),
            iv,
            hp: Aes128::with_backend(&hp, backend),
        }
    }

    fn nonce(&self, pn: u64) -> [u8; NONCE_LEN] {
        let mut n = self.iv;
        for (b, p) in n[NONCE_LEN - 8..].iter_mut().zip(pn.to_be_bytes()) {
            *b ^= p;
        }
        n
    }

    fn mask(&self, sample: &[u8]) -> [u8; 16] {
        let mut m: [u8; 16] = sample[..SAMPLE_LEN].try_into().unwrap();
        self.hp.encrypt_block(&mut m);
        m
    }

    /// Protects a packet in place. `buf[..pn_offset + pn_len]` is the header, its packet number
    /// already written in `pn_len` bytes; the payload follows, `payload_len` bytes, and `buf` has
    /// room for the tag after it. Returns the packet's length. The payload must be long enough
    /// for the sample: `pn_len + payload_len >= 4` (RFC 9001 §5.4.2).
    pub fn protect(&self, buf: &mut [u8], pn_offset: usize, pn_len: usize, pn: u64, payload_len: usize) -> usize {
        debug_assert!((1..=4).contains(&pn_len) && pn_len + payload_len >= 4);
        let hdr_end = pn_offset + pn_len;
        let end = hdr_end + payload_len;
        let (hdr, rest) = buf.split_at_mut(hdr_end);
        let tag = self.aead.seal(&self.nonce(pn), hdr, &mut rest[..payload_len]);
        buf[end..end + TAG_LEN].copy_from_slice(&tag);
        let mask = self.mask(&buf[pn_offset + 4..]);
        buf[0] ^= mask[0] & if buf[0] & 0x80 != 0 { 0x0f } else { 0x1f };
        for i in 0..pn_len {
            buf[pn_offset + i] ^= mask[1 + i];
        }
        end + TAG_LEN
    }

    /// Unprotects the packet `buf` in place, whose packet number starts at `pn_offset`;
    /// `largest_pn` is the largest packet number received in its space so far (RFC 9000 §A.3).
    /// Returns the packet number and the plaintext payload's range. On an error, the caller drops
    /// the packet; the buffer's contents are then undefined.
    pub fn unprotect(
        &self,
        buf: &mut [u8],
        pn_offset: usize,
        largest_pn: Option<u64>,
    ) -> Result<(u64, core::ops::Range<usize>), Unprotect> {
        if buf.len() < pn_offset + 4 + SAMPLE_LEN {
            return Err(Unprotect::TooShort);
        }
        let mask = self.mask(&buf[pn_offset + 4..]);
        buf[0] ^= mask[0] & if buf[0] & 0x80 != 0 { 0x0f } else { 0x1f };
        let pn_len = (buf[0] & 0x03) as usize + 1;
        let mut truncated = 0u64;
        for i in 0..pn_len {
            buf[pn_offset + i] ^= mask[1 + i];
            truncated = truncated << 8 | buf[pn_offset + i] as u64;
        }
        let pn = decode_pn(largest_pn, truncated, pn_len * 8);
        let hdr_end = pn_offset + pn_len;
        if buf.len() < hdr_end + TAG_LEN {
            return Err(Unprotect::TooShort);
        }
        let ct_end = buf.len() - TAG_LEN;
        let tag: [u8; TAG_LEN] = buf[ct_end..].try_into().unwrap();
        let (hdr, rest) = buf.split_at_mut(hdr_end);
        self.aead
            .open(&self.nonce(pn), hdr, &mut rest[..ct_end - hdr_end], &tag)?;
        Ok((pn, hdr_end..ct_end))
    }
}

/// The full packet number from its truncated encoding (RFC 9000 §A.3).
pub fn decode_pn(largest: Option<u64>, truncated: u64, bits: usize) -> u64 {
    let expected = largest.map_or(0, |l| l + 1);
    let win = 1u64 << bits;
    let hwin = win / 2;
    let mask = win - 1;
    let candidate = (expected & !mask) | truncated;
    if candidate + hwin <= expected && candidate < (1u64 << 62) - win {
        candidate + win
    } else if candidate > expected + hwin && candidate >= win {
        candidate - win
    } else {
        candidate
    }
}

/// The client's and server's Initial secrets for a client-chosen Destination Connection ID.
pub fn initial_secrets(dcid: &[u8]) -> ([u8; 32], [u8; 32]) {
    let initial = hkdf::extract(&INITIAL_SALT_V1, dcid);
    let mut client = [0u8; 32];
    let mut server = [0u8; 32];
    hkdf::expand_label(&initial, b"client in", &[], &mut client);
    hkdf::expand_label(&initial, b"server in", &[], &mut server);
    (client, server)
}
