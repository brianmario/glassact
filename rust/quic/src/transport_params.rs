//! QUIC v1 transport parameters (RFC 9000 §18.2, RFC 9221 §3), carried in TLS extension 0x0039.

use crate::frame::{Malformed, Reader, Writer, varint_len};

pub const MAX_CID_LEN: usize = 20;

/// A QUIC Connection ID (0..=20 bytes, RFC 9000 §17.2).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Cid {
    bytes: [u8; MAX_CID_LEN],
    len: u8,
}

impl Cid {
    pub const fn empty() -> Self {
        Cid {
            bytes: [0; MAX_CID_LEN],
            len: 0,
        }
    }

    pub fn from_slice(s: &[u8]) -> Option<Self> {
        if s.len() > MAX_CID_LEN {
            return None;
        }
        let mut bytes = [0u8; MAX_CID_LEN];
        bytes[..s.len()].copy_from_slice(s);
        Some(Cid {
            bytes,
            len: s.len() as u8,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl core::fmt::Debug for Cid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in self.as_slice() {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

const TP_ORIGINAL_DCID: u64 = 0x00;
const TP_MAX_IDLE_TIMEOUT: u64 = 0x01;
const TP_STATELESS_RESET_TOKEN: u64 = 0x02;
const TP_MAX_UDP_PAYLOAD_SIZE: u64 = 0x03;
const TP_INITIAL_MAX_DATA: u64 = 0x04;
const TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL: u64 = 0x05;
const TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE: u64 = 0x06;
const TP_INITIAL_MAX_STREAM_DATA_UNI: u64 = 0x07;
const TP_INITIAL_MAX_STREAMS_BIDI: u64 = 0x08;
const TP_INITIAL_MAX_STREAMS_UNI: u64 = 0x09;
const TP_ACK_DELAY_EXPONENT: u64 = 0x0a;
const TP_MAX_ACK_DELAY: u64 = 0x0b;
const TP_DISABLE_ACTIVE_MIGRATION: u64 = 0x0c;
const TP_PREFERRED_ADDRESS: u64 = 0x0d;
const TP_ACTIVE_CONNECTION_ID_LIMIT: u64 = 0x0e;
const TP_INITIAL_SCID: u64 = 0x0f;
const TP_RETRY_SCID: u64 = 0x10;
const TP_MAX_DATAGRAM_FRAME_SIZE: u64 = 0x20; // RFC 9221 §3

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpError;

impl From<Malformed> for TpError {
    fn from(_: Malformed) -> Self {
        TpError
    }
}

/// QUIC v1 + RFC 9221 transport parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportParams {
    pub original_destination_connection_id: Option<Cid>,
    /// Milliseconds; 0 disables idle timeout.
    pub max_idle_timeout: u64,
    pub stateless_reset_token: Option<[u8; 16]>,
    pub max_udp_payload_size: u64,
    pub initial_max_data: u64,
    pub initial_max_stream_data_bidi_local: u64,
    pub initial_max_stream_data_bidi_remote: u64,
    pub initial_max_stream_data_uni: u64,
    pub initial_max_streams_bidi: u64,
    pub initial_max_streams_uni: u64,
    pub ack_delay_exponent: u64,
    /// Milliseconds.
    pub max_ack_delay: u64,
    pub disable_active_migration: bool,
    pub active_connection_id_limit: u64,
    pub initial_source_connection_id: Option<Cid>,
    pub retry_source_connection_id: Option<Cid>,
    /// RFC 9221 §3: 0 means DATAGRAM frames are not supported.
    pub max_datagram_frame_size: u64,
}

impl Default for TransportParams {
    /// RFC 9000 §18.2 wire defaults (what an omitted parameter means).
    fn default() -> Self {
        TransportParams {
            original_destination_connection_id: None,
            max_idle_timeout: 0,
            stateless_reset_token: None,
            max_udp_payload_size: 65_527,
            initial_max_data: 0,
            initial_max_stream_data_bidi_local: 0,
            initial_max_stream_data_bidi_remote: 0,
            initial_max_stream_data_uni: 0,
            initial_max_streams_bidi: 0,
            initial_max_streams_uni: 0,
            ack_delay_exponent: 3,
            max_ack_delay: 25,
            disable_active_migration: false,
            active_connection_id_limit: 2,
            initial_source_connection_id: None,
            retry_source_connection_id: None,
            max_datagram_frame_size: 0,
        }
    }
}

impl TransportParams {
    /// Glass Act's defaults, matching `QUICTransport.swift` (§6).
    pub fn glassact(max_udp_payload_size: u64) -> Self {
        TransportParams {
            max_idle_timeout: 30_000,
            max_udp_payload_size: max_udp_payload_size.max(1200),
            initial_max_data: 64 << 20,
            initial_max_stream_data_bidi_local: 24 << 20,
            initial_max_stream_data_bidi_remote: 24 << 20,
            initial_max_stream_data_uni: 24 << 20,
            initial_max_streams_bidi: 64,
            initial_max_streams_uni: 64,
            ack_delay_exponent: 3,
            max_ack_delay: 25,
            disable_active_migration: true,
            active_connection_id_limit: 2,
            max_datagram_frame_size: 1400,
            ..Self::default()
        }
    }

    pub fn encode(&self, is_server: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        let push_varint = |out: &mut Vec<u8>, v: u64| {
            let mut b = [0u8; 8];
            let n = {
                let mut w = Writer::new(&mut b, 0);
                w.varint(v);
                w.pos
            };
            out.extend_from_slice(&b[..n]);
        };
        let push_bytes = |out: &mut Vec<u8>, id: u64, val: &[u8]| {
            push_varint(out, id);
            push_varint(out, val.len() as u64);
            out.extend_from_slice(val);
        };
        let push_u64 = |out: &mut Vec<u8>, id: u64, val: u64| {
            push_varint(out, id);
            push_varint(out, varint_len(val) as u64);
            push_varint(out, val);
        };

        if is_server {
            if let Some(cid) = &self.original_destination_connection_id {
                push_bytes(&mut out, TP_ORIGINAL_DCID, cid.as_slice());
            }
            if let Some(tok) = &self.stateless_reset_token {
                push_bytes(&mut out, TP_STATELESS_RESET_TOKEN, tok);
            }
        }
        if self.max_idle_timeout != 0 {
            push_u64(&mut out, TP_MAX_IDLE_TIMEOUT, self.max_idle_timeout);
        }
        if self.max_udp_payload_size != 65_527 {
            push_u64(&mut out, TP_MAX_UDP_PAYLOAD_SIZE, self.max_udp_payload_size);
        }
        if self.initial_max_data != 0 {
            push_u64(&mut out, TP_INITIAL_MAX_DATA, self.initial_max_data);
        }
        if self.initial_max_stream_data_bidi_local != 0 {
            push_u64(
                &mut out,
                TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL,
                self.initial_max_stream_data_bidi_local,
            );
        }
        if self.initial_max_stream_data_bidi_remote != 0 {
            push_u64(
                &mut out,
                TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE,
                self.initial_max_stream_data_bidi_remote,
            );
        }
        if self.initial_max_stream_data_uni != 0 {
            push_u64(
                &mut out,
                TP_INITIAL_MAX_STREAM_DATA_UNI,
                self.initial_max_stream_data_uni,
            );
        }
        if self.initial_max_streams_bidi != 0 {
            push_u64(&mut out, TP_INITIAL_MAX_STREAMS_BIDI, self.initial_max_streams_bidi);
        }
        if self.initial_max_streams_uni != 0 {
            push_u64(&mut out, TP_INITIAL_MAX_STREAMS_UNI, self.initial_max_streams_uni);
        }
        if self.ack_delay_exponent != 3 {
            push_u64(&mut out, TP_ACK_DELAY_EXPONENT, self.ack_delay_exponent);
        }
        if self.max_ack_delay != 25 {
            push_u64(&mut out, TP_MAX_ACK_DELAY, self.max_ack_delay);
        }
        if self.disable_active_migration {
            push_bytes(&mut out, TP_DISABLE_ACTIVE_MIGRATION, &[]);
        }
        if self.active_connection_id_limit != 2 {
            push_u64(&mut out, TP_ACTIVE_CONNECTION_ID_LIMIT, self.active_connection_id_limit);
        }
        if let Some(cid) = &self.initial_source_connection_id {
            push_bytes(&mut out, TP_INITIAL_SCID, cid.as_slice());
        }
        if self.max_datagram_frame_size != 0 {
            push_u64(&mut out, TP_MAX_DATAGRAM_FRAME_SIZE, self.max_datagram_frame_size);
        }
        out
    }

    pub fn decode(buf: &[u8], from_server: bool) -> Result<Self, TpError> {
        let mut tp = TransportParams::default();
        let mut r = Reader::new(buf);
        let mut seen: Vec<u64> = Vec::with_capacity(16);

        let exact_varint = |val: &[u8]| -> Result<u64, TpError> {
            let mut vr = Reader::new(val);
            let v = vr.varint()?;
            if !vr.is_empty() {
                return Err(TpError);
            }
            Ok(v)
        };

        while !r.is_empty() {
            let id = r.varint()?;
            if seen.contains(&id) {
                return Err(TpError); // RFC 9000 §7.4: duplicate parameter
            }
            seen.push(id);
            let len = usize::try_from(r.varint()?).map_err(|_| TpError)?;
            let val = r.bytes(len)?;
            match id {
                TP_ORIGINAL_DCID => {
                    if !from_server {
                        return Err(TpError);
                    }
                    tp.original_destination_connection_id = Some(Cid::from_slice(val).ok_or(TpError)?);
                }
                TP_MAX_IDLE_TIMEOUT => tp.max_idle_timeout = exact_varint(val)?,
                TP_STATELESS_RESET_TOKEN => {
                    if !from_server || val.len() != 16 {
                        return Err(TpError);
                    }
                    tp.stateless_reset_token = Some(val.try_into().unwrap());
                }
                TP_MAX_UDP_PAYLOAD_SIZE => {
                    let v = exact_varint(val)?;
                    if v < 1200 {
                        return Err(TpError);
                    }
                    tp.max_udp_payload_size = v;
                }
                TP_INITIAL_MAX_DATA => tp.initial_max_data = exact_varint(val)?,
                TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL => tp.initial_max_stream_data_bidi_local = exact_varint(val)?,
                TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE => tp.initial_max_stream_data_bidi_remote = exact_varint(val)?,
                TP_INITIAL_MAX_STREAM_DATA_UNI => tp.initial_max_stream_data_uni = exact_varint(val)?,
                TP_INITIAL_MAX_STREAMS_BIDI => {
                    let v = exact_varint(val)?;
                    if v > (1 << 60) {
                        return Err(TpError);
                    }
                    tp.initial_max_streams_bidi = v;
                }
                TP_INITIAL_MAX_STREAMS_UNI => {
                    let v = exact_varint(val)?;
                    if v > (1 << 60) {
                        return Err(TpError);
                    }
                    tp.initial_max_streams_uni = v;
                }
                TP_ACK_DELAY_EXPONENT => {
                    let v = exact_varint(val)?;
                    if v > 20 {
                        return Err(TpError);
                    }
                    tp.ack_delay_exponent = v;
                }
                TP_MAX_ACK_DELAY => {
                    let v = exact_varint(val)?;
                    if v >= (1 << 14) {
                        return Err(TpError);
                    }
                    tp.max_ack_delay = v;
                }
                TP_DISABLE_ACTIVE_MIGRATION => {
                    if !val.is_empty() {
                        return Err(TpError);
                    }
                    tp.disable_active_migration = true;
                }
                TP_PREFERRED_ADDRESS => {
                    if !from_server {
                        return Err(TpError);
                    }
                    // Ignored (we don't migrate).
                }
                TP_ACTIVE_CONNECTION_ID_LIMIT => {
                    let v = exact_varint(val)?;
                    if v < 2 {
                        return Err(TpError);
                    }
                    tp.active_connection_id_limit = v;
                }
                TP_INITIAL_SCID => {
                    tp.initial_source_connection_id = Some(Cid::from_slice(val).ok_or(TpError)?);
                }
                TP_RETRY_SCID => {
                    if !from_server {
                        return Err(TpError);
                    }
                    tp.retry_source_connection_id = Some(Cid::from_slice(val).ok_or(TpError)?);
                }
                TP_MAX_DATAGRAM_FRAME_SIZE => tp.max_datagram_frame_size = exact_varint(val)?,
                _ => {} // RFC 9000 §18.1: ignore unknown parameters
            }
        }
        Ok(tp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_client_and_server() {
        let mut tp = TransportParams::glassact(1452);
        tp.original_destination_connection_id = Cid::from_slice(b"12345678");
        tp.initial_source_connection_id = Cid::from_slice(b"abcdefgh");
        let enc = tp.encode(true);
        let dec = TransportParams::decode(&enc, true).unwrap();
        assert_eq!(dec, tp);

        // Client encoding omits server-only params.
        let mut ctp = TransportParams::glassact(1400);
        ctp.initial_source_connection_id = Cid::from_slice(b"clientid");
        let cenc = ctp.encode(false);
        let cdec = TransportParams::decode(&cenc, false).unwrap();
        assert_eq!(cdec, ctp);
    }

    #[test]
    fn rfc9001_a2_transport_params() {
        // The quic_transport_parameters extension body from RFC 9001 §A.2.
        let raw = crate::crypto::tests::hex(
            "0408ffffffffffffffff05048000ffff07048000ffff0801100104800075300901100f088394c8f03e51570806048000ffff",
        );
        let tp = TransportParams::decode(&raw, false).unwrap();
        assert_eq!(tp.initial_max_data, (1 << 62) - 1);
        assert_eq!(tp.initial_max_stream_data_bidi_local, 65_535);
        assert_eq!(tp.initial_max_stream_data_bidi_remote, 65_535);
        assert_eq!(tp.initial_max_stream_data_uni, 65_535);
        assert_eq!(tp.initial_max_streams_bidi, 16);
        assert_eq!(tp.initial_max_streams_uni, 16);
        assert_eq!(tp.max_idle_timeout, 30_000);
        assert_eq!(
            tp.initial_source_connection_id.unwrap().as_slice(),
            &crate::crypto::tests::hex("8394c8f03e515708")[..]
        );
    }

    #[test]
    fn rejects_invalid_params() {
        // Server-only param sent by client.
        let s = TransportParams {
            original_destination_connection_id: Cid::from_slice(b"12345678"),
            ..TransportParams::default()
        };
        assert!(TransportParams::decode(&s.encode(true), false).is_err());
        // Duplicate param.
        assert!(TransportParams::decode(&[0x01, 0x01, 0x05, 0x01, 0x01, 0x05], false).is_err());
        // ack_delay_exponent > 20.
        assert!(TransportParams::decode(&[0x0a, 0x01, 21], false).is_err());
        // max_udp_payload_size < 1200.
        assert!(TransportParams::decode(&[0x03, 0x01, 10], false).is_err());
        // active_connection_id_limit < 2.
        assert!(TransportParams::decode(&[0x0e, 0x01, 1], false).is_err());
        // Non-empty disable_active_migration.
        assert!(TransportParams::decode(&[0x0c, 0x01, 0x00], false).is_err());
        // Unknown parameter is ignored.
        let tp = TransportParams::decode(&[0x3f, 0x02, 0xaa, 0xbb], false).unwrap();
        assert_eq!(tp, TransportParams::default());
    }
}
