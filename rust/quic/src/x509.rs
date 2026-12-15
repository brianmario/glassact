//! Minimal X.509 v3 DER parsing and self-signed P-256 certificate construction (DESIGN §13).
//!
//! Glass Act authenticates peers by the SHA-256 of their P-256 SubjectPublicKeyInfo DER (the
//! standard SPKI pin), never by CA chains. Possession of the private key is proved by TLS 1.3's
//! CertificateVerify over the handshake transcript.

use crate::crypto::sha256::{DIGEST_LEN, Sha256};

/// DER SubjectPublicKeyInfo prefix for an uncompressed P-256 key, up to the 65-byte X9.63 point:
/// `SEQUENCE { SEQUENCE { id-ecPublicKey, prime256v1 }, BIT STRING (0 unused) }`.
/// Matches `QUICIdentity.p256SPKIPrefix` in `Sources/GlassActTransport/Identity.swift`.
pub const P256_SPKI_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE,
    0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03]; // 2.5.4.3
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01]; // 1.2.840.10045.2.1
const OID_PRIME256V1: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07]; // 1.2.840.10045.3.1.7
const OID_ECDSA_SHA256: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02]; // 1.2.840.10045.4.3.2

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X509Error {
    MalformedDer,
    UnsupportedKey,
}

/// What Glass Act needs from a peer's leaf certificate (DESIGN §13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerCert {
    /// Uncompressed X9.63 P-256 public key (`0x04 || X || Y`).
    pub public_key: [u8; 65],
    /// SHA-256 of the SubjectPublicKeyInfo DER (`key ID`).
    pub key_id: [u8; DIGEST_LEN],
    /// Subject Common Name, if present.
    pub common_name: String,
}

impl PeerCert {
    /// Lowercase 64-char hex representation of `key_id`, matching `QUICIdentity.fingerprint`.
    pub fn key_id_hex(&self) -> String {
        key_id_hex(&self.key_id)
    }
}

/// Computes the DESIGN §13 SPKI key ID directly from a 65-byte uncompressed P-256 public key.
pub fn spki_key_id(public_key: &[u8; 65]) -> [u8; DIGEST_LEN] {
    let mut h = Sha256::new();
    h.update(&P256_SPKI_PREFIX);
    h.update(public_key);
    h.finish()
}

pub fn key_id_hex(key_id: &[u8; DIGEST_LEN]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(DIGEST_LEN * 2);
    for &b in key_id {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

struct Der<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Der<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Der { buf, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn peek(&self) -> Option<u8> {
        self.buf.get(self.pos).copied()
    }

    /// Reads one strict-DER TLV, returning `(tag, value_slice, raw_tlv_slice)`.
    fn tlv(&mut self) -> Result<(u8, &'a [u8], &'a [u8]), X509Error> {
        let start = self.pos;
        let tag = *self.buf.get(self.pos).ok_or(X509Error::MalformedDer)?;
        self.pos += 1;
        let len_byte = *self.buf.get(self.pos).ok_or(X509Error::MalformedDer)?;
        self.pos += 1;
        let len = if len_byte < 0x80 {
            len_byte as usize
        } else {
            let n = (len_byte & 0x7f) as usize;
            if n == 0 || n > 4 {
                return Err(X509Error::MalformedDer); // indefinite or oversized
            }
            let bytes = self.buf.get(self.pos..self.pos + n).ok_or(X509Error::MalformedDer)?;
            self.pos += n;
            if bytes[0] == 0 {
                return Err(X509Error::MalformedDer); // non-minimal length
            }
            let mut v = 0usize;
            for &b in bytes {
                v = (v << 8) | b as usize;
            }
            if v < 0x80 {
                return Err(X509Error::MalformedDer); // non-minimal length
            }
            v
        };
        let end = self.pos.checked_add(len).ok_or(X509Error::MalformedDer)?;
        let val = self.buf.get(self.pos..end).ok_or(X509Error::MalformedDer)?;
        self.pos = end;
        Ok((tag, val, &self.buf[start..end]))
    }

    fn expect(&mut self, expected_tag: u8) -> Result<(&'a [u8], &'a [u8]), X509Error> {
        let (tag, val, raw) = self.tlv()?;
        if tag != expected_tag {
            return Err(X509Error::MalformedDer);
        }
        Ok((val, raw))
    }
}

/// Extracts the P-256 public key, SPKI key ID, and optional Common Name from an X.509 DER certificate.
pub fn parse_peer_cert(cert_der: &[u8]) -> Result<PeerCert, X509Error> {
    let mut outer = Der::new(cert_der);
    let (cert_body, _) = outer.expect(0x30)?;
    if !outer.is_empty() {
        return Err(X509Error::MalformedDer);
    }

    let mut cert = Der::new(cert_body);
    let (tbs_body, _) = cert.expect(0x30)?;
    let _ = cert.expect(0x30)?; // signatureAlgorithm
    let _ = cert.expect(0x03)?; // signatureValue
    if !cert.is_empty() {
        return Err(X509Error::MalformedDer);
    }

    let mut tbs = Der::new(tbs_body);
    // Optional explicit [0] version.
    if tbs.peek() == Some(0xa0) {
        let _ = tbs.tlv()?;
    }
    let _ = tbs.expect(0x02)?; // serialNumber
    let _ = tbs.expect(0x30)?; // signature
    let _ = tbs.expect(0x30)?; // issuer
    let _ = tbs.expect(0x30)?; // validity
    let (subject_body, _) = tbs.expect(0x30)?;
    let (spki_body, spki_raw) = tbs.expect(0x30)?;

    let common_name = extract_common_name(subject_body)?;
    let public_key = parse_p256_spki(spki_body)?;
    let key_id = Sha256::digest(spki_raw);

    Ok(PeerCert {
        public_key,
        key_id,
        common_name,
    })
}

fn extract_common_name(subject: &[u8]) -> Result<String, X509Error> {
    let mut name = Der::new(subject);
    let mut cn = String::new();
    while !name.is_empty() {
        let (rdn_body, _) = name.expect(0x31)?; // SET
        let mut rdn = Der::new(rdn_body);
        while !rdn.is_empty() {
            let (atv_body, _) = rdn.expect(0x30)?; // SEQUENCE
            let mut atv = Der::new(atv_body);
            let (oid, _) = atv.expect(0x06)?; // OID
            let (val_tag, val, _) = atv.tlv()?;
            if !atv.is_empty() {
                return Err(X509Error::MalformedDer);
            }
            if oid == OID_COMMON_NAME && matches!(val_tag, 0x0c | 0x13 | 0x16) {
                cn = std::str::from_utf8(val)
                    .map_err(|_| X509Error::MalformedDer)?
                    .to_owned();
            }
        }
    }
    Ok(cn)
}

fn parse_p256_spki(spki_body: &[u8]) -> Result<[u8; 65], X509Error> {
    let mut spki = Der::new(spki_body);
    let (alg_body, _) = spki.expect(0x30)?;
    let (bits, _) = spki.expect(0x03)?;
    if !spki.is_empty() {
        return Err(X509Error::MalformedDer);
    }

    let mut alg = Der::new(alg_body);
    let (alg_oid, _) = alg.expect(0x06)?;
    let (curve_oid, _) = alg.expect(0x06).map_err(|_| X509Error::UnsupportedKey)?;
    if !alg.is_empty() || alg_oid != OID_EC_PUBLIC_KEY || curve_oid != OID_PRIME256V1 {
        return Err(X509Error::UnsupportedKey);
    }

    if bits.len() != 66 || bits[0] != 0 || bits[1] != 0x04 {
        return Err(X509Error::UnsupportedKey);
    }
    let mut pk = [0u8; 65];
    pk.copy_from_slice(&bits[1..66]);
    Ok(pk)
}

// MARK: minimal DER encoder for self-signed P-256 certificates

fn der_tlv(tag: u8, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(value.len() + 6);
    out.push(tag);
    let n = value.len();
    if n < 0x80 {
        out.push(n as u8);
    } else {
        let bytes = n.to_be_bytes();
        let first = bytes.iter().position(|&b| b != 0).unwrap();
        let len_bytes = &bytes[first..];
        out.push(0x80 | len_bytes.len() as u8);
        out.extend_from_slice(len_bytes);
    }
    out.extend_from_slice(value);
    out
}

fn der_seq(items: &[&[u8]]) -> Vec<u8> {
    let total: usize = items.iter().map(|i| i.len()).sum();
    let mut body = Vec::with_capacity(total);
    for item in items {
        body.extend_from_slice(item);
    }
    der_tlv(0x30, &body)
}

fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(bytes.len() + 1);
    body.push(0);
    body.extend_from_slice(bytes);
    der_tlv(0x03, &body)
}

fn der_positive_int(magnitude: &[u8]) -> Vec<u8> {
    let mut v = magnitude.to_vec();
    while v.len() > 1 && v[0] == 0 && v[1] & 0x80 == 0 {
        v.remove(0);
    }
    if v.first().is_some_and(|&b| b & 0x80 != 0) {
        v.insert(0, 0);
    }
    if v.is_empty() {
        v.push(0);
    }
    der_tlv(0x02, &v)
}

/// Builds a minimal self-signed X.509 v3 P-256 certificate matching `SelfSignedIdentity.swift`.
/// `not_before` / `not_after` are UTCTime strings (`YYMMDDHHMMSSZ`, e.g. `"250101000000Z"`).
pub fn make_self_signed_cert<E>(
    public_key: &[u8; 65],
    common_name: &str,
    serial: &[u8; 16],
    not_before: &str,
    not_after: &str,
    sign: impl FnOnce(&[u8]) -> Result<Vec<u8>, E>,
) -> Result<Vec<u8>, E> {
    let mut ser = *serial;
    ser[0] &= 0x7f;
    if ser[0] == 0 {
        ser[0] = 1;
    }
    let version = der_tlv(0xa0, &der_tlv(0x02, &[2]));
    let serial_der = der_positive_int(&ser);
    let sig_alg = der_seq(&[&der_tlv(0x06, OID_ECDSA_SHA256)]);
    let cn_atv = der_seq(&[&der_tlv(0x06, OID_COMMON_NAME), &der_tlv(0x0c, common_name.as_bytes())]);
    let name = der_seq(&[&der_tlv(0x31, &cn_atv)]);
    let validity = der_seq(&[
        &der_tlv(0x17, not_before.as_bytes()),
        &der_tlv(0x17, not_after.as_bytes()),
    ]);
    let mut spki = Vec::with_capacity(P256_SPKI_PREFIX.len() + 65);
    spki.extend_from_slice(&P256_SPKI_PREFIX);
    spki.extend_from_slice(public_key);
    let tbs = der_seq(&[&version, &serial_der, &sig_alg, &name, &validity, &name, &spki]);
    let sig = sign(&tbs)?;
    let sig_bits = der_bit_string(&sig);
    Ok(der_seq(&[&tbs, &sig_alg, &sig_bits]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_self_signed_cert_and_spki_key_id() {
        let mut pk = [0u8; 65];
        pk[0] = 0x04;
        for (i, b) in pk[1..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let serial = [0x12; 16];
        let cert = make_self_signed_cert(&pk, "glassact-host", &serial, "250101000000Z", "350101000000Z", |_| {
            Ok::<_, ()>(vec![0x30, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01])
        })
        .unwrap();

        let parsed = parse_peer_cert(&cert).unwrap();
        assert_eq!(parsed.public_key, pk);
        assert_eq!(parsed.common_name, "glassact-host");
        assert_eq!(parsed.key_id, spki_key_id(&pk));
        assert_eq!(parsed.key_id_hex().len(), 64);

        // Truncation at every byte must fail cleanly without panicking.
        for cut in 0..cert.len() {
            assert!(parse_peer_cert(&cert[..cut]).is_err(), "cut at {cut}");
        }
        // Trailing garbage must fail.
        let mut extra = cert.clone();
        extra.push(0);
        assert!(parse_peer_cert(&extra).is_err());
    }

    #[test]
    fn rejects_non_p256_or_non_minimal_der() {
        // Non-minimal DER length: 0x81 0x01 (should be 0x01).
        assert_eq!(parse_peer_cert(&[0x30, 0x81, 0x01, 0x00]), Err(X509Error::MalformedDer));
        // Indefinite length.
        assert_eq!(parse_peer_cert(&[0x30, 0x80, 0x00, 0x00]), Err(X509Error::MalformedDer));
        // Wrong curve OID inside an otherwise valid cert.
        let mut pk = [0x04u8; 65];
        pk[1] = 1;
        let mut cert = make_self_signed_cert(&pk, "test", &[1; 16], "250101000000Z", "350101000000Z", |_| {
            Ok::<_, ()>(vec![0x30, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01])
        })
        .unwrap();
        // Flip the last byte of prime256v1 OID inside the cert.
        let pos = cert
            .windows(OID_PRIME256V1.len())
            .position(|w| w == OID_PRIME256V1)
            .unwrap();
        cert[pos + OID_PRIME256V1.len() - 1] ^= 0x01;
        assert_eq!(parse_peer_cert(&cert), Err(X509Error::UnsupportedKey));
    }
}
