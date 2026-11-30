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

/// A packet that failed to unprotect: too short to sample, its tag didn't verify, or its
/// header's reserved bits were non-zero after AEAD authentication (RFC 9000 §17.2/§17.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unprotect {
    TooShort,
    BadTag,
    ReservedBits,
}

/// RFC 9001 §6.6 limits for AES-128-GCM.
pub const AEAD_CONFIDENTIALITY_LIMIT: u64 = 1 << 23;
pub const AEAD_INTEGRITY_LIMIT: u64 = 1 << 52;
/// Initiate a key update halfway to the confidentiality limit (~1.5 min at 50 MB/s).
pub const DEFAULT_KEY_UPDATE_AFTER: u64 = 1 << 22;

/// Next-phase 1-RTT application traffic secret (RFC 9001 §6.1).
pub fn key_update_secret(secret: &[u8; 32]) -> [u8; 32] {
    let mut next = [0u8; 32];
    hkdf::expand_label(secret, b"quic ku", &[], &mut next);
    next
}

/// AEAD key and IV without header protection (for 1-RTT key updates, where `hp` stays fixed).
#[derive(Clone)]
pub struct AeadKey {
    aead: Aes128Gcm,
    iv: [u8; NONCE_LEN],
}

impl AeadKey {
    pub(crate) fn from_secret_with(secret: &[u8; 32], backend: Backend) -> Self {
        let mut key = [0u8; 16];
        let mut iv = [0u8; NONCE_LEN];
        hkdf::expand_label(secret, b"quic key", &[], &mut key);
        hkdf::expand_label(secret, b"quic iv", &[], &mut iv);
        AeadKey {
            aead: Aes128Gcm::with_backend(&key, backend),
            iv,
        }
    }

    fn nonce(&self, pn: u64) -> [u8; NONCE_LEN] {
        let mut n = self.iv;
        for (b, p) in n[NONCE_LEN - 8..].iter_mut().zip(pn.to_be_bytes()) {
            *b ^= p;
        }
        n
    }
}

/// 1-RTT bidirectional packet protection with RFC 9001 §6 key updates.
/// Header protection keys are fixed for the connection's lifetime; AEAD keys and IVs rotate
/// either when initiated locally (before `AEAD_CONFIDENTIALITY_LIMIT`) or when the peer flips
/// the short-header key phase bit on a packet that authenticates under the next key.
pub struct AppKeys {
    backend: Backend,
    tx_hp: Aes128,
    rx_hp: Aes128,
    tx_secret: [u8; 32],
    tx_aead: AeadKey,
    tx_phase: bool,
    tx_encrypted: u64,
    /// Lowest PN sent in the current TX phase (`Some(u64::MAX)` until the first packet goes out).
    tx_update_pn: Option<u64>,
    rx_secret: [u8; 32],
    rx_cur: AeadKey,
    rx_next_secret: [u8; 32],
    rx_next: AeadKey,
    rx_prev: Option<AeadKey>,
    rx_prev_discard_at: Option<u64>,
    rx_phase: bool,
    /// Lowest PN received in the current RX phase; packets with lower PN and opposite phase use `rx_prev`.
    rx_phase_first_pn: u64,
    pub key_update_after: u64,
    pub aead_failures: u64,
    pub key_updates_completed: u64,
}

impl AppKeys {
    pub fn from_secrets(tx_secret: &[u8; 32], rx_secret: &[u8; 32]) -> Result<Self, NoHardware> {
        Ok(Self::from_secrets_with(tx_secret, rx_secret, Backend::hardware()?))
    }

    pub(crate) fn from_secrets_with(tx_secret: &[u8; 32], rx_secret: &[u8; 32], backend: Backend) -> Self {
        let mut tx_hp_raw = [0u8; 16];
        let mut rx_hp_raw = [0u8; 16];
        hkdf::expand_label(tx_secret, b"quic hp", &[], &mut tx_hp_raw);
        hkdf::expand_label(rx_secret, b"quic hp", &[], &mut rx_hp_raw);
        let rx_next_secret = key_update_secret(rx_secret);
        let rx_next = AeadKey::from_secret_with(&rx_next_secret, backend);
        AppKeys {
            backend,
            tx_hp: Aes128::with_backend(&tx_hp_raw, backend),
            rx_hp: Aes128::with_backend(&rx_hp_raw, backend),
            tx_secret: *tx_secret,
            tx_aead: AeadKey::from_secret_with(tx_secret, backend),
            tx_phase: false,
            tx_encrypted: 0,
            tx_update_pn: None,
            rx_secret: *rx_secret,
            rx_cur: AeadKey::from_secret_with(rx_secret, backend),
            rx_next_secret,
            rx_next,
            rx_prev: None,
            rx_prev_discard_at: None,
            rx_phase: false,
            rx_phase_first_pn: 0,
            key_update_after: DEFAULT_KEY_UPDATE_AFTER,
            aead_failures: 0,
            key_updates_completed: 0,
        }
    }

    /// Creates a fixed-key `AppKeys` from pre-built `PacketKey`s (for `sim` / Gate 2-3 tests,
    /// where no TLS traffic secret exists and key updates aren't initiated).
    pub fn from_fixed(tx: PacketKey, rx: PacketKey) -> Self {
        let backend = tx.aead.backend();
        let tx_aead = AeadKey {
            aead: tx.aead,
            iv: tx.iv,
        };
        let rx_cur = AeadKey {
            aead: rx.aead.clone(),
            iv: rx.iv,
        };
        let rx_next = AeadKey {
            aead: rx.aead,
            iv: rx.iv,
        };
        AppKeys {
            backend,
            tx_hp: tx.hp,
            rx_hp: rx.hp,
            tx_secret: [0; 32],
            tx_aead,
            tx_phase: false,
            tx_encrypted: 0,
            tx_update_pn: None,
            rx_secret: [0; 32],
            rx_cur,
            rx_next_secret: [0; 32],
            rx_next,
            rx_prev: None,
            rx_prev_discard_at: None,
            rx_phase: false,
            rx_phase_first_pn: 0,
            key_update_after: u64::MAX,
            aead_failures: 0,
            key_updates_completed: 0,
        }
    }

    pub fn tx_phase(&self) -> bool {
        self.tx_phase
    }

    pub fn rx_phase(&self) -> bool {
        self.rx_phase
    }

    pub fn tx_encrypted(&self) -> u64 {
        self.tx_encrypted
    }

    pub fn prev_discard_at(&self) -> Option<u64> {
        self.rx_prev_discard_at
    }

    pub fn on_timeout(&mut self, now: u64) {
        if self.rx_prev_discard_at.is_some_and(|t| now >= t) {
            self.rx_prev = None;
            self.rx_prev_discard_at = None;
        }
    }

    /// RFC 9001 §6.2: may initiate a key update only after handshake confirmation and once a
    /// packet sent in the current phase has been acknowledged (and no update is already in flight).
    pub fn can_initiate_update(&self, handshake_confirmed: bool, largest_acked: Option<u64>) -> bool {
        handshake_confirmed
            && self.tx_phase == self.rx_phase
            && self
                .tx_update_pn
                .is_none_or(|p| largest_acked.is_some_and(|la| la >= p))
    }

    pub fn initiate_update(&mut self, handshake_confirmed: bool, largest_acked: Option<u64>) -> bool {
        if !self.can_initiate_update(handshake_confirmed, largest_acked) {
            return false;
        }
        self.rotate_tx();
        true
    }

    pub fn should_auto_update(&self, handshake_confirmed: bool, largest_acked: Option<u64>) -> bool {
        self.tx_encrypted >= self.key_update_after && self.can_initiate_update(handshake_confirmed, largest_acked)
    }

    pub fn aead_limit_exceeded(&self) -> bool {
        self.tx_encrypted >= AEAD_CONFIDENTIALITY_LIMIT || self.aead_failures >= AEAD_INTEGRITY_LIMIT
    }

    fn rotate_tx(&mut self) {
        self.tx_secret = key_update_secret(&self.tx_secret);
        self.tx_aead = AeadKey::from_secret_with(&self.tx_secret, self.backend);
        self.tx_phase = !self.tx_phase;
        self.tx_encrypted = 0;
        self.tx_update_pn = Some(u64::MAX);
    }

    fn mask_hp(hp: &Aes128, sample: &[u8]) -> [u8; 16] {
        let mut m: [u8; 16] = sample[..SAMPLE_LEN].try_into().unwrap();
        hp.encrypt_block(&mut m);
        m
    }

    /// Protects a 1-RTT short-header packet in place, setting its key-phase bit (0x04) from `tx_phase`.
    pub fn protect(&mut self, buf: &mut [u8], pn_offset: usize, pn_len: usize, pn: u64, payload_len: usize) -> usize {
        debug_assert!((1..=4).contains(&pn_len) && pn_len + payload_len >= 4);
        debug_assert!(buf[0] & 0x80 == 0, "AppKeys only protects 1-RTT short headers");
        if self.tx_phase {
            buf[0] |= 0x04;
        } else {
            buf[0] &= !0x04;
        }
        if self.tx_update_pn == Some(u64::MAX) {
            self.tx_update_pn = Some(pn);
        }
        let hdr_end = pn_offset + pn_len;
        let end = hdr_end + payload_len;
        let (hdr, rest) = buf.split_at_mut(hdr_end);
        let tag = self
            .tx_aead
            .aead
            .seal(&self.tx_aead.nonce(pn), hdr, &mut rest[..payload_len]);
        buf[end..end + TAG_LEN].copy_from_slice(&tag);
        let mask = Self::mask_hp(&self.tx_hp, &buf[pn_offset + 4..]);
        buf[0] ^= mask[0] & 0x1f;
        for i in 0..pn_len {
            buf[pn_offset + i] ^= mask[1 + i];
        }
        self.tx_encrypted += 1;
        end + TAG_LEN
    }

    /// Unprotects a 1-RTT short-header packet in place, handling key updates and reordered packets
    /// from the prior phase (RFC 9001 §6.3–§6.5).
    pub fn unprotect(
        &mut self,
        buf: &mut [u8],
        pn_offset: usize,
        largest_pn: Option<u64>,
        handshake_confirmed: bool,
        now: u64,
        pto: u64,
    ) -> Result<(u64, core::ops::Range<usize>), Unprotect> {
        if buf.len() < pn_offset + 4 + SAMPLE_LEN {
            return Err(Unprotect::TooShort);
        }
        self.on_timeout(now);
        let mask = Self::mask_hp(&self.rx_hp, &buf[pn_offset + 4..]);
        buf[0] ^= mask[0] & 0x1f;
        let pn_len = (buf[0] & 0x03) as usize + 1;
        let phase = (buf[0] & 0x04) != 0;
        let reserved = buf[0] & 0x18;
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
        let payload = &mut rest[..ct_end - hdr_end];

        if phase == self.rx_phase {
            if self
                .rx_cur
                .aead
                .open(&self.rx_cur.nonce(pn), hdr, payload, &tag)
                .is_err()
            {
                self.aead_failures += 1;
                return Err(Unprotect::BadTag);
            }
            if reserved != 0 {
                return Err(Unprotect::ReservedBits);
            }
            if self.rx_prev.is_some() {
                self.rx_phase_first_pn = self.rx_phase_first_pn.min(pn);
            }
            return Ok((pn, hdr_end..ct_end));
        }

        // Opposite key phase: either an old reordered packet or a peer key update.
        if let Some(prev) = &self.rx_prev
            && pn < self.rx_phase_first_pn
        {
            if prev.aead.open(&prev.nonce(pn), hdr, payload, &tag).is_err() {
                self.aead_failures += 1;
                return Err(Unprotect::BadTag);
            }
            if reserved != 0 {
                return Err(Unprotect::ReservedBits);
            }
            return Ok((pn, hdr_end..ct_end));
        }

        if !handshake_confirmed {
            self.aead_failures += 1;
            return Err(Unprotect::BadTag);
        }

        if self
            .rx_next
            .aead
            .open(&self.rx_next.nonce(pn), hdr, payload, &tag)
            .is_err()
        {
            // Forged or corrupt key-phase flip: do NOT rotate keys (RFC 9001 §6.3).
            self.aead_failures += 1;
            return Err(Unprotect::BadTag);
        }
        if reserved != 0 {
            return Err(Unprotect::ReservedBits);
        }

        // Authenticated under the next key: commit RX rotation, precompute the following key, and
        // respond with a TX rotation if the peer initiated this update (RFC 9001 §6.2).
        let next_secret = key_update_secret(&self.rx_next_secret);
        let next_aead = AeadKey::from_secret_with(&next_secret, self.backend);
        let old_cur = core::mem::replace(&mut self.rx_cur, core::mem::replace(&mut self.rx_next, next_aead));
        self.rx_prev = Some(old_cur);
        self.rx_prev_discard_at = Some(now.saturating_add(pto.saturating_mul(3).max(1_000_000)));
        self.rx_secret = core::mem::replace(&mut self.rx_next_secret, next_secret);
        self.rx_phase = phase;
        self.rx_phase_first_pn = pn;
        self.key_updates_completed += 1;

        if self.tx_phase != self.rx_phase {
            self.rotate_tx();
        }
        Ok((pn, hdr_end..ct_end))
    }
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
        let reserved = if buf[0] & 0x80 != 0 { 0x0c } else { 0x18 };
        if buf[0] & reserved != 0 {
            return Err(Unprotect::ReservedBits);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_short_packet(keys: &mut AppKeys, cid: &[u8], pn: u64, payload: &[u8]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(1 + cid.len() + 4 + payload.len() + TAG_LEN);
        buf.push(0x43); // short header, 4-byte PN
        buf.extend_from_slice(cid);
        buf.extend_from_slice(&(pn as u32).to_be_bytes());
        buf.extend_from_slice(payload);
        buf.extend_from_slice(&[0u8; TAG_LEN]);
        let n = keys.protect(&mut buf, 1 + cid.len(), 4, pn, payload.len());
        buf.truncate(n);
        buf
    }

    #[test]
    fn key_update_local_peer_reordered_and_forged() {
        let c_sec = [0x11u8; 32];
        let s_sec = [0x22u8; 32];
        let mut client = AppKeys::from_secrets(&c_sec, &s_sec).unwrap();
        let mut server = AppKeys::from_secrets(&s_sec, &c_sec).unwrap();
        let cid = b"12345678";

        // Phase 0 normal traffic.
        let mut p0 = make_short_packet(&mut client, cid, 0, b"hello0");
        let (pn, r) = server
            .unprotect(&mut p0, 1 + cid.len(), None, true, 1000, 20_000)
            .unwrap();
        assert_eq!((pn, &p0[r]), (0, &b"hello0"[..]));

        // Prepare an old-phase packet (pn=1) that will arrive AFTER the key update.
        let mut old_p1 = make_short_packet(&mut client, cid, 1, b"delayed1");

        // Cannot initiate before handshake confirmed.
        assert!(!client.initiate_update(false, Some(0)));
        // Client initiates key update (phase 0 -> 1).
        assert!(client.initiate_update(true, Some(0)));
        assert!(client.tx_phase());
        assert!(!client.rx_phase());
        // Cannot initiate a second update until a packet in the new phase is acked.
        assert!(!client.initiate_update(true, Some(0)));

        // Forged key-phase flip must fail WITHOUT rotating server keys.
        let mut forged = make_short_packet(&mut client, cid, 2, b"phase1");
        let last = forged.len() - 1;
        forged[last] ^= 0x01;
        assert_eq!(
            server.unprotect(&mut forged, 1 + cid.len(), Some(0), true, 2000, 20_000),
            Err(Unprotect::BadTag)
        );
        assert!(!server.rx_phase());
        assert!(!server.tx_phase());
        assert_eq!(server.aead_failures, 1);

        // Authentic phase-1 packet (pn=2) rotates server RX and TX to phase 1.
        let mut p2 = make_short_packet(&mut client, cid, 2, b"phase1");
        let (pn, r) = server
            .unprotect(&mut p2, 1 + cid.len(), Some(0), true, 3000, 20_000)
            .unwrap();
        assert_eq!((pn, &p2[r]), (2, &b"phase1"[..]));
        assert!(server.rx_phase());
        assert!(server.tx_phase());
        assert_eq!(server.key_updates_completed, 1);

        // Reordered phase-0 packet (pn=1 < first_pn=2) still decrypts via rx_prev!
        let (pn, r) = server
            .unprotect(&mut old_p1, 1 + cid.len(), Some(2), true, 4000, 20_000)
            .unwrap();
        assert_eq!((pn, &old_p1[r]), (1, &b"delayed1"[..]));

        // Server replies in phase 1 -> client completes RX rotation to phase 1 (TX stays phase 1).
        let mut sp0 = make_short_packet(&mut server, cid, 0, b"ack1");
        let (pn, r) = client
            .unprotect(&mut sp0, 1 + cid.len(), None, true, 5000, 20_000)
            .unwrap();
        assert_eq!((pn, &sp0[r]), (0, &b"ack1"[..]));
        assert!(client.rx_phase());
        assert!(client.tx_phase());
        assert_eq!(client.key_updates_completed, 1);

        // After pn=2 is acknowledged, client can initiate a second key update (phase 1 -> 0).
        assert!(client.initiate_update(true, Some(2)));
        assert!(!client.tx_phase());
        let mut p3 = make_short_packet(&mut client, cid, 3, b"phase2");
        let (pn, r) = server
            .unprotect(&mut p3, 1 + cid.len(), Some(2), true, 6000, 20_000)
            .unwrap();
        assert_eq!((pn, &p3[r]), (3, &b"phase2"[..]));
        assert!(!server.rx_phase());
        assert!(!server.tx_phase());
        assert_eq!(server.key_updates_completed, 2);

        // After 3*PTO, old phase-1 key is discarded.
        let discard_at = server.prev_discard_at().unwrap();
        server.on_timeout(discard_at);
        assert!(server.prev_discard_at().is_none());
    }

    #[test]
    fn key_update_simultaneous() {
        let c_sec = [0x33u8; 32];
        let s_sec = [0x44u8; 32];
        let mut client = AppKeys::from_secrets(&c_sec, &s_sec).unwrap();
        let mut server = AppKeys::from_secrets(&s_sec, &c_sec).unwrap();
        let cid = b"12345678";

        assert!(client.initiate_update(true, None));
        assert!(server.initiate_update(true, None));
        let mut cp = make_short_packet(&mut client, cid, 0, b"c1");
        let mut sp = make_short_packet(&mut server, cid, 0, b"s1");
        let (pn, r) = server
            .unprotect(&mut cp, 1 + cid.len(), None, true, 1000, 20_000)
            .unwrap();
        assert_eq!((pn, &cp[r]), (0, &b"c1"[..]));
        let (pn, r) = client
            .unprotect(&mut sp, 1 + cid.len(), None, true, 1000, 20_000)
            .unwrap();
        assert_eq!((pn, &sp[r]), (0, &b"s1"[..]));
        // Both converged to phase 1 without double-rotating!
        assert!(client.tx_phase() && client.rx_phase());
        assert!(server.tx_phase() && server.rx_phase());
        let mut cp2 = make_short_packet(&mut client, cid, 1, b"c2");
        let (_, r) = server
            .unprotect(&mut cp2, 1 + cid.len(), Some(0), true, 2000, 20_000)
            .unwrap();
        assert_eq!(&cp2[r], b"c2");
    }
}
