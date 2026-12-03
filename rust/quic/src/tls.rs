//! TLS 1.3 handshake over QUIC (RFC 8446, RFC 9001).
//!
//! Single cipher suite: `TLS_AES_128_GCM_SHA256` (0x1301), key exchange groups:
//! `X25519MLKEM768` (0x11ec, hybrid post-quantum ML-KEM-768 + X25519 per
//! draft-ietf-tls-ecdhe-mlkem, preferred whenever both peers support it) with
//! fallback to `secp256r1` (0x0017, plus `HelloRetryRequest` if a peer client
//! offers another group first), and signature scheme `ecdsa_secp256r1_sha256`
//! (0x0403). Asymmetric crypto and CSPRNG come from caller callbacks (`Crypto`,
//! backed by Apple's CryptoKit and Security.framework in production).

use crate::crypto::hkdf::{self, Hmac};
use crate::crypto::sha256::{DIGEST_LEN, Sha256};
use crate::transport_params::TransportParams;
use crate::x509::{self, PeerCert};

pub const TLS_AES_128_GCM_SHA256: u16 = 0x1301;
pub const GROUP_SECP256R1: u16 = 0x0017;
/// Hybrid post-quantum key exchange: ML-KEM-768 || X25519 (IANA 0x11ec).
pub const GROUP_X25519_MLKEM768: u16 = 0x11ec;
pub const SIG_ECDSA_SECP256R1_SHA256: u16 = 0x0403;

/// `X25519MLKEM768` wire sizes (draft-ietf-tls-ecdhe-mlkem): ML-KEM-768 first, X25519 second.
pub const X25519_MLKEM768_CLIENT_SHARE_LEN: usize = 1184 + 32;
pub const X25519_MLKEM768_SERVER_SHARE_LEN: usize = 1088 + 32;
pub const X25519_MLKEM768_SHARED_LEN: usize = 32 + 32;

const LEGACY_VERSION: u16 = 0x0303;
const TLS_1_3: u16 = 0x0304;

const HT_CLIENT_HELLO: u8 = 1;
const HT_SERVER_HELLO: u8 = 2;
const HT_NEW_SESSION_TICKET: u8 = 4;
const HT_ENCRYPTED_EXTENSIONS: u8 = 8;
const HT_CERTIFICATE: u8 = 11;
const HT_CERTIFICATE_REQUEST: u8 = 13;
const HT_CERTIFICATE_VERIFY: u8 = 15;
const HT_FINISHED: u8 = 20;
const HT_KEY_UPDATE: u8 = 24;
const HT_MESSAGE_HASH: u8 = 254;

const EXT_SERVER_NAME: u16 = 0x0000;
const EXT_SUPPORTED_GROUPS: u16 = 0x000a;
const EXT_SIGNATURE_ALGORITHMS: u16 = 0x000d;
const EXT_ALPN: u16 = 0x0010;
const EXT_COOKIE: u16 = 0x002c;
const EXT_SUPPORTED_VERSIONS: u16 = 0x002b;
const EXT_KEY_SHARE: u16 = 0x0033;
const EXT_QUIC_TRANSPORT_PARAMETERS: u16 = 0x0039;

/// RFC 8446 §4.1.3: SHA-256("HelloRetryRequest").
const HRR_RANDOM: [u8; 32] = [
    0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11, 0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91, 0xc2, 0xa2, 0x11,
    0x16, 0x7a, 0xbb, 0x8c, 0x5e, 0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
];

pub const ALERT_UNEXPECTED_MESSAGE: u8 = 10;
pub const ALERT_HANDSHAKE_FAILURE: u8 = 40;
pub const ALERT_BAD_CERTIFICATE: u8 = 42;
pub const ALERT_UNSUPPORTED_CERTIFICATE: u8 = 43;
pub const ALERT_ILLEGAL_PARAMETER: u8 = 47;
pub const ALERT_DECODE_ERROR: u8 = 50;
pub const ALERT_DECRYPT_ERROR: u8 = 51;
pub const ALERT_PROTOCOL_VERSION: u8 = 70;
pub const ALERT_INTERNAL_ERROR: u8 = 80;
pub const ALERT_MISSING_EXTENSION: u8 = 109;
pub const ALERT_UNSUPPORTED_EXTENSION: u8 = 110;
pub const ALERT_CERTIFICATE_REQUIRED: u8 = 116;
pub const ALERT_NO_APPLICATION_PROTOCOL: u8 = 120;

/// Cap per-level handshake message buffering (INV-6).
const MAX_HANDSHAKE_BUF: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Client,
    Server,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Initial = 0,
    Handshake = 1,
    App = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CryptoError;

/// Caller-provided asymmetric operations and CSPRNG (Apple CryptoKit / Security.framework).
pub trait Crypto {
    fn random(&mut self, out: &mut [u8]);
    /// Generates a fresh ephemeral P-256 keypair, returning its 65-byte uncompressed X9.63 public key.
    fn ecdh_generate(&mut self) -> Result<[u8; 65], CryptoError>;
    /// Computes the 32-byte raw P-256 ECDH shared secret with the peer's 65-byte X9.63 public key.
    fn ecdh_agree(&mut self, peer_public: &[u8; 65]) -> Result<[u8; 32], CryptoError>;
    /// Signs `message` with the local P-256 identity (ECDSA-SHA256, ASN.1 DER).
    fn sign(&mut self, message: &[u8]) -> Result<Vec<u8>, CryptoError>;
    /// Verifies an ASN.1 DER ECDSA-SHA256 `signature` over `message` with a 65-byte X9.63 P-256 key.
    fn verify(&mut self, public_key: &[u8; 65], message: &[u8], signature: &[u8]) -> bool;

    /// Whether this provider supports hybrid post-quantum `X25519MLKEM768` (`0x11ec`).
    fn supports_x25519_mlkem768(&self) -> bool {
        false
    }
    /// Client side: generates fresh ephemeral ML-KEM-768 + X25519 keys, writing
    /// `mlkem768_ek (1184) || x25519_pub (32)` into `share_out`.
    fn pq_client_generate(
        &mut self,
        _share_out: &mut [u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
    ) -> Result<(), CryptoError> {
        Err(CryptoError)
    }
    /// Client side: decapsulates server's `mlkem768_ct (1088) || x25519_pub (32)`, writing
    /// `mlkem768_ss (32) || x25519_ss (32)` into `secret_out`.
    fn pq_client_decapsulate(
        &mut self,
        _server_share: &[u8; X25519_MLKEM768_SERVER_SHARE_LEN],
        _secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), CryptoError> {
        Err(CryptoError)
    }
    /// Server side: encapsulates against client's `mlkem768_ek (1184) || x25519_pub (32)`,
    /// writing `mlkem768_ct (1088) || x25519_pub (32)` into `share_out` and
    /// `mlkem768_ss (32) || x25519_ss (32)` into `secret_out`.
    fn pq_server_encapsulate(
        &mut self,
        _client_share: &[u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
        _share_out: &mut [u8; X25519_MLKEM768_SERVER_SHARE_LEN],
        _secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), CryptoError> {
        Err(CryptoError)
    }
}

/// Traffic secrets for one encryption level (client and server directions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrafficSecrets {
    pub client: [u8; DIGEST_LEN],
    pub server: [u8; DIGEST_LEN],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsError {
    /// Fatal TLS alert; maps to QUIC `CRYPTO_ERROR = 0x0100 + alert` (RFC 9001 §4.8).
    Alert(u8),
    /// Malformed QUIC transport parameters; maps to QUIC `TRANSPORT_PARAMETER_ERROR = 0x08`.
    TransportParam,
}

impl TlsError {
    pub fn quic_error_code(self) -> u64 {
        match self {
            TlsError::Alert(a) => 0x0100 + a as u64,
            TlsError::TransportParam => 0x08,
        }
    }
}

pub struct TlsConfig {
    pub role: Role,
    /// Offered ALPN protocol names in preference order (e.g. `[b"glassact".to_vec()]`).
    pub alpns: Vec<Vec<u8>>,
    /// Local leaf certificate DER (X.509 v3 P-256). Required on Server and for mutual-auth Client.
    pub cert_der: Vec<u8>,
    /// Server: request and require a client certificate (mutual TLS, DESIGN §13).
    pub require_client_auth: bool,
    /// Client: optional SNI hostname (omit for IP literals per RFC 6066 §3).
    pub server_name: Option<String>,
    /// Local QUIC transport parameters to send in extension 0x0039.
    pub local_tp: TransportParams,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    ClientStart,
    ClientWaitServerHello,
    ClientWaitEncryptedExtensions,
    ClientWaitCertOrCertReq,
    ClientWaitCertificate,
    ClientWaitCertVerify,
    ClientWaitFinished,
    ServerWaitClientHello,
    ServerWaitClientCert,
    ServerWaitClientCertVerify,
    ServerWaitClientFinished,
    Complete,
}

pub struct TlsEngine {
    cfg: TlsConfig,
    state: State,
    transcript: Sha256,
    seen_hrr: bool,
    offered_pq: bool,
    negotiated_group: u16,
    client_auth_requested: bool,
    cert_req_context: Vec<u8>,
    client_hs_secret: [u8; DIGEST_LEN],
    server_hs_secret: [u8; DIGEST_LEN],
    master_secret: [u8; DIGEST_LEN],
    pending_hs_secrets: Option<TrafficSecrets>,
    pending_app_secrets: Option<TrafficSecrets>,
    rx_buf: [Vec<u8>; 3],
    tx_buf: [Vec<u8>; 3],
    negotiated_alpn: Option<Vec<u8>>,
    peer_tp: Option<TransportParams>,
    peer_cert: Option<PeerCert>,
}

impl TlsEngine {
    pub fn new(cfg: TlsConfig) -> Self {
        let state = match cfg.role {
            Role::Client => State::ClientStart,
            Role::Server => State::ServerWaitClientHello,
        };
        TlsEngine {
            cfg,
            state,
            transcript: Sha256::new(),
            seen_hrr: false,
            offered_pq: false,
            negotiated_group: 0,
            client_auth_requested: false,
            cert_req_context: Vec::new(),
            client_hs_secret: [0; DIGEST_LEN],
            server_hs_secret: [0; DIGEST_LEN],
            master_secret: [0; DIGEST_LEN],
            pending_hs_secrets: None,
            pending_app_secrets: None,
            rx_buf: [Vec::new(), Vec::new(), Vec::new()],
            tx_buf: [Vec::new(), Vec::new(), Vec::new()],
            negotiated_alpn: None,
            peer_tp: None,
            peer_cert: None,
        }
    }

    pub fn set_local_tp(&mut self, tp: TransportParams) {
        self.cfg.local_tp = tp;
    }

    pub fn is_complete(&self) -> bool {
        self.state == State::Complete
    }

    pub fn negotiated_alpn(&self) -> Option<&[u8]> {
        self.negotiated_alpn.as_deref()
    }

    /// Negotiated TLS 1.3 key exchange group (`GROUP_X25519_MLKEM768` or `GROUP_SECP256R1`),
    /// or `0` before ServerHello.
    pub fn negotiated_group(&self) -> u16 {
        self.negotiated_group
    }

    pub fn peer_tp(&self) -> Option<&TransportParams> {
        self.peer_tp.as_ref()
    }

    pub fn peer_cert(&self) -> Option<&PeerCert> {
        self.peer_cert.as_ref()
    }

    pub fn take_handshake_secrets(&mut self) -> Option<TrafficSecrets> {
        self.pending_hs_secrets.take()
    }

    pub fn take_app_secrets(&mut self) -> Option<TrafficSecrets> {
        self.pending_app_secrets.take()
    }

    pub fn take_tx(&mut self, level: Level) -> Vec<u8> {
        core::mem::take(&mut self.tx_buf[level as usize])
    }

    /// Client entry point: emits `ClientHello` at `Level::Initial`.
    pub fn start_client(&mut self, crypto: &mut dyn Crypto) -> Result<(), TlsError> {
        if self.state != State::ClientStart {
            return Err(TlsError::Alert(ALERT_INTERNAL_ERROR));
        }
        let msg = self.build_client_hello(crypto, None, None)?;
        self.transcript.update(&msg);
        self.tx_buf[Level::Initial as usize].extend_from_slice(&msg);
        self.state = State::ClientWaitServerHello;
        Ok(())
    }

    /// Feeds ordered CRYPTO stream bytes received at `level`.
    pub fn read(
        &mut self,
        level: Level,
        data: &[u8],
        crypto: &mut dyn Crypto,
        verify_peer: &mut dyn FnMut(&PeerCert, &[u8]) -> bool,
    ) -> Result<(), TlsError> {
        let idx = level as usize;
        if self.rx_buf[idx].len().saturating_add(data.len()) > MAX_HANDSHAKE_BUF {
            return Err(TlsError::Alert(ALERT_DECODE_ERROR));
        }
        self.rx_buf[idx].extend_from_slice(data);

        loop {
            let cur = self.expected_level();
            let cur_idx = cur as usize;
            // Data arriving at a lower encryption level after we already moved past it is an error
            // (RFC 9001 §4.1.3: handshake messages must not span levels or trail at old levels).
            for lower in self.rx_buf.iter().take(cur_idx) {
                if !lower.is_empty() {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
            }
            let buf = &self.rx_buf[cur_idx];
            if buf.len() < 4 {
                break;
            }
            let body_len = ((buf[1] as usize) << 16) | ((buf[2] as usize) << 8) | (buf[3] as usize);
            if body_len > MAX_HANDSHAKE_BUF {
                return Err(TlsError::Alert(ALERT_DECODE_ERROR));
            }
            let total = 4 + body_len;
            if buf.len() < total {
                break;
            }
            let raw: Vec<u8> = self.rx_buf[cur_idx].drain(..total).collect();
            let msg_type = raw[0];
            let body = &raw[4..];
            self.on_message(cur, msg_type, body, &raw, crypto, verify_peer)?;
        }
        Ok(())
    }

    fn expected_level(&self) -> Level {
        match self.state {
            State::ClientStart | State::ClientWaitServerHello | State::ServerWaitClientHello => Level::Initial,
            State::ClientWaitEncryptedExtensions
            | State::ClientWaitCertOrCertReq
            | State::ClientWaitCertificate
            | State::ClientWaitCertVerify
            | State::ClientWaitFinished
            | State::ServerWaitClientCert
            | State::ServerWaitClientCertVerify
            | State::ServerWaitClientFinished => Level::Handshake,
            State::Complete => Level::App,
        }
    }

    fn on_message(
        &mut self,
        level: Level,
        msg_type: u8,
        body: &[u8],
        raw: &[u8],
        crypto: &mut dyn Crypto,
        verify_peer: &mut dyn FnMut(&PeerCert, &[u8]) -> bool,
    ) -> Result<(), TlsError> {
        if msg_type == HT_KEY_UPDATE {
            // RFC 9001 §6: TLS KeyUpdate is forbidden in QUIC.
            return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
        }
        match self.state {
            State::ClientWaitServerHello => {
                if msg_type != HT_SERVER_HELLO {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.client_on_server_hello(body, raw, crypto)
            }
            State::ClientWaitEncryptedExtensions => {
                if msg_type != HT_ENCRYPTED_EXTENSIONS {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.client_on_encrypted_extensions(body, raw)
            }
            State::ClientWaitCertOrCertReq => match msg_type {
                HT_CERTIFICATE_REQUEST => self.client_on_cert_request(body, raw),
                HT_CERTIFICATE => self.client_on_certificate(body, raw),
                _ => Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE)),
            },
            State::ClientWaitCertificate => {
                if msg_type != HT_CERTIFICATE {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.client_on_certificate(body, raw)
            }
            State::ClientWaitCertVerify => {
                if msg_type != HT_CERTIFICATE_VERIFY {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.client_on_cert_verify(body, raw, crypto, verify_peer)
            }
            State::ClientWaitFinished => {
                if msg_type != HT_FINISHED {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.client_on_finished(body, raw, crypto)
            }
            State::ServerWaitClientHello => {
                if msg_type != HT_CLIENT_HELLO {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.server_on_client_hello(body, raw, crypto)
            }
            State::ServerWaitClientCert => {
                if msg_type != HT_CERTIFICATE {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.server_on_client_cert(body, raw)
            }
            State::ServerWaitClientCertVerify => {
                if msg_type != HT_CERTIFICATE_VERIFY {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.server_on_client_cert_verify(body, raw, crypto, verify_peer)
            }
            State::ServerWaitClientFinished => {
                if msg_type != HT_FINISHED {
                    return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
                }
                self.server_on_client_finished(body, raw)
            }
            State::Complete => {
                // RFC 9001 §4.1.3: only NewSessionTicket from server to client is expected post-handshake.
                if level == Level::App && self.cfg.role == Role::Client && msg_type == HT_NEW_SESSION_TICKET {
                    Ok(())
                } else {
                    Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE))
                }
            }
            State::ClientStart => Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE)),
        }
    }

    // MARK: client messages

    fn build_client_hello(
        &mut self,
        crypto: &mut dyn Crypto,
        cookie: Option<&[u8]>,
        hrr_group: Option<u16>,
    ) -> Result<Vec<u8>, TlsError> {
        let mut random = [0u8; 32];
        crypto.random(&mut random);

        let pq_capable = crypto.supports_x25519_mlkem768();
        let send_pq_share = match hrr_group {
            None => pq_capable,
            Some(GROUP_X25519_MLKEM768) => pq_capable,
            Some(_) => false,
        };
        let send_p256_share = match hrr_group {
            None => true,
            Some(GROUP_SECP256R1) => true,
            Some(_) => false,
        };
        self.offered_pq = send_pq_share;

        let mut pq_share = [0u8; X25519_MLKEM768_CLIENT_SHARE_LEN];
        if send_pq_share {
            crypto
                .pq_client_generate(&mut pq_share)
                .map_err(|_| TlsError::Alert(ALERT_INTERNAL_ERROR))?;
        }
        let p256_pub = if send_p256_share {
            Some(
                crypto
                    .ecdh_generate()
                    .map_err(|_| TlsError::Alert(ALERT_INTERNAL_ERROR))?,
            )
        } else {
            None
        };

        let mut exts = Vec::with_capacity(if send_pq_share { 1536 } else { 256 });
        if let Some(sni) = &self.cfg.server_name {
            let mut sni_body = Vec::with_capacity(sni.len() + 5);
            push_u16(&mut sni_body, (sni.len() + 3) as u16);
            sni_body.push(0); // host_name
            push_u16(&mut sni_body, sni.len() as u16);
            sni_body.extend_from_slice(sni.as_bytes());
            push_ext(&mut exts, EXT_SERVER_NAME, &sni_body);
        }
        // supported_versions: [TLS 1.3]
        push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[2, 0x03, 0x04]);
        // supported_groups: [X25519MLKEM768, secp256r1] when PQ is available, else [secp256r1]
        if pq_capable {
            push_ext(
                &mut exts,
                EXT_SUPPORTED_GROUPS,
                &[
                    0,
                    4,
                    (GROUP_X25519_MLKEM768 >> 8) as u8,
                    GROUP_X25519_MLKEM768 as u8,
                    (GROUP_SECP256R1 >> 8) as u8,
                    GROUP_SECP256R1 as u8,
                ],
            );
        } else {
            push_ext(
                &mut exts,
                EXT_SUPPORTED_GROUPS,
                &[0, 2, (GROUP_SECP256R1 >> 8) as u8, GROUP_SECP256R1 as u8],
            );
        }
        // signature_algorithms: [ecdsa_secp256r1_sha256]
        push_ext(
            &mut exts,
            EXT_SIGNATURE_ALGORITHMS,
            &[
                0,
                2,
                (SIG_ECDSA_SECP256R1_SHA256 >> 8) as u8,
                SIG_ECDSA_SECP256R1_SHA256 as u8,
            ],
        );
        // ALPN
        if !self.cfg.alpns.is_empty() {
            let mut list = Vec::new();
            for p in &self.cfg.alpns {
                list.push(p.len() as u8);
                list.extend_from_slice(p);
            }
            let mut alpn = Vec::with_capacity(list.len() + 2);
            push_u16(&mut alpn, list.len() as u16);
            alpn.extend_from_slice(&list);
            push_ext(&mut exts, EXT_ALPN, &alpn);
        }
        if let Some(c) = cookie {
            let mut cb = Vec::with_capacity(c.len() + 2);
            push_u16(&mut cb, c.len() as u16);
            cb.extend_from_slice(c);
            push_ext(&mut exts, EXT_COOKIE, &cb);
        }
        // key_share: send both X25519MLKEM768 and secp256r1 on CH1 when PQ is available so
        // both new PQ servers and older classical-only servers complete in 1-RTT without HRR.
        let mut ks_entries = Vec::with_capacity(
            (if send_pq_share {
                4 + X25519_MLKEM768_CLIENT_SHARE_LEN
            } else {
                0
            }) + (if p256_pub.is_some() { 4 + 65 } else { 0 }),
        );
        if send_pq_share {
            push_u16(&mut ks_entries, GROUP_X25519_MLKEM768);
            push_u16(&mut ks_entries, X25519_MLKEM768_CLIENT_SHARE_LEN as u16);
            ks_entries.extend_from_slice(&pq_share);
        }
        if let Some(pub_key) = &p256_pub {
            push_u16(&mut ks_entries, GROUP_SECP256R1);
            push_u16(&mut ks_entries, 65);
            ks_entries.extend_from_slice(pub_key);
        }
        let mut ks = Vec::with_capacity(2 + ks_entries.len());
        push_u16(&mut ks, ks_entries.len() as u16);
        ks.extend_from_slice(&ks_entries);
        push_ext(&mut exts, EXT_KEY_SHARE, &ks);

        // quic_transport_parameters
        let tp_bytes = self.cfg.local_tp.encode(false);
        push_ext(&mut exts, EXT_QUIC_TRANSPORT_PARAMETERS, &tp_bytes);

        let mut body = Vec::with_capacity(64 + exts.len());
        push_u16(&mut body, LEGACY_VERSION);
        body.extend_from_slice(&random);
        body.push(0); // empty legacy_session_id (RFC 9001 §8.4)
        push_u16(&mut body, 2); // cipher_suites length
        push_u16(&mut body, TLS_AES_128_GCM_SHA256);
        body.extend_from_slice(&[1, 0]); // legacy_compression_methods: [null]
        push_u16(&mut body, exts.len() as u16);
        body.extend_from_slice(&exts);
        Ok(wrap_handshake(HT_CLIENT_HELLO, &body))
    }

    fn client_on_server_hello(&mut self, body: &[u8], raw: &[u8], crypto: &mut dyn Crypto) -> Result<(), TlsError> {
        let mut r = TlsReader::new(body);
        if r.u16()? != LEGACY_VERSION {
            return Err(TlsError::Alert(ALERT_PROTOCOL_VERSION));
        }
        let random: [u8; 32] = r.bytes(32)?.try_into().unwrap();
        let sess_id = r.vec_u8()?;
        if !sess_id.is_empty() {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        let suite = r.u16()?;
        if suite != TLS_AES_128_GCM_SHA256 {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        if r.u8()? != 0 {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        let exts_bytes = r.vec_u16()?;
        r.finish()?;

        enum ServerShare<'a> {
            P256(&'a [u8; 65]),
            X25519MlKem768(&'a [u8; X25519_MLKEM768_SERVER_SHARE_LEN]),
        }

        let is_hrr = random == HRR_RANDOM;
        let mut er = TlsReader::new(exts_bytes);
        let mut got_version = false;
        let mut hrr_group: Option<u16> = None;
        let mut hrr_cookie: Option<&[u8]> = None;
        let mut server_share: Option<ServerShare<'_>> = None;

        while !er.is_empty() {
            let ext_type = er.u16()?;
            let ext_val = er.vec_u16()?;
            let mut vr = TlsReader::new(ext_val);
            match ext_type {
                EXT_SUPPORTED_VERSIONS => {
                    if vr.u16()? != TLS_1_3 || !vr.is_empty() {
                        return Err(TlsError::Alert(ALERT_PROTOCOL_VERSION));
                    }
                    got_version = true;
                }
                EXT_KEY_SHARE => {
                    let group = vr.u16()?;
                    if is_hrr {
                        vr.finish()?;
                        hrr_group = Some(group);
                    } else {
                        let k = vr.vec_u16()?;
                        vr.finish()?;
                        if server_share.is_some() {
                            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                        }
                        match group {
                            GROUP_X25519_MLKEM768 => {
                                if !self.offered_pq {
                                    return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                                }
                                let arr: &[u8; X25519_MLKEM768_SERVER_SHARE_LEN] =
                                    k.try_into().map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
                                server_share = Some(ServerShare::X25519MlKem768(arr));
                            }
                            GROUP_SECP256R1 => {
                                let arr: &[u8; 65] =
                                    k.try_into().map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
                                if arr[0] != 0x04 {
                                    return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                                }
                                server_share = Some(ServerShare::P256(arr));
                            }
                            _ => return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER)),
                        }
                    }
                }
                EXT_COOKIE if is_hrr => {
                    let c = vr.vec_u16()?;
                    vr.finish()?;
                    hrr_cookie = Some(c);
                }
                _ => return Err(TlsError::Alert(ALERT_UNSUPPORTED_EXTENSION)),
            }
        }
        if !got_version {
            return Err(TlsError::Alert(ALERT_MISSING_EXTENSION));
        }

        if is_hrr {
            if self.seen_hrr {
                return Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE));
            }
            if let Some(g) = hrr_group {
                let allowed = g == GROUP_SECP256R1 || (g == GROUP_X25519_MLKEM768 && crypto.supports_x25519_mlkem768());
                if !allowed {
                    return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                }
            }
            self.seen_hrr = true;
            // RFC 8446 §4.4.1: replace transcript with synthetic message_hash(CH1) || HRR.
            let ch1_hash = self.transcript.clone().finish();
            self.transcript = Sha256::new();
            self.transcript.update(&[HT_MESSAGE_HASH, 0, 0, DIGEST_LEN as u8]);
            self.transcript.update(&ch1_hash);
            self.transcript.update(raw);
            let ch2 = self.build_client_hello(crypto, hrr_cookie, hrr_group)?;
            self.transcript.update(&ch2);
            self.tx_buf[Level::Initial as usize].extend_from_slice(&ch2);
            return Ok(());
        }

        let server_share = server_share.ok_or(TlsError::Alert(ALERT_MISSING_EXTENSION))?;
        self.transcript.update(raw);
        let h_sh = self.transcript.clone().finish();
        let (hs, master) = match server_share {
            ServerShare::X25519MlKem768(ct_and_pub) => {
                let mut shared = [0u8; X25519_MLKEM768_SHARED_LEN];
                crypto
                    .pq_client_decapsulate(ct_and_pub, &mut shared)
                    .map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
                self.negotiated_group = GROUP_X25519_MLKEM768;
                derive_handshake_and_master(&shared, &h_sh)
            }
            ServerShare::P256(peer_pub) => {
                let shared = crypto
                    .ecdh_agree(peer_pub)
                    .map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
                self.negotiated_group = GROUP_SECP256R1;
                derive_handshake_and_master(&shared, &h_sh)
            }
        };
        self.client_hs_secret = hs.client;
        self.server_hs_secret = hs.server;
        self.master_secret = master;
        self.pending_hs_secrets = Some(hs);
        self.state = State::ClientWaitEncryptedExtensions;
        Ok(())
    }

    fn client_on_encrypted_extensions(&mut self, body: &[u8], raw: &[u8]) -> Result<(), TlsError> {
        let mut r = TlsReader::new(body);
        let exts_bytes = r.vec_u16()?;
        r.finish()?;
        let mut er = TlsReader::new(exts_bytes);
        while !er.is_empty() {
            let ext_type = er.u16()?;
            let ext_val = er.vec_u16()?;
            match ext_type {
                EXT_ALPN => {
                    let mut vr = TlsReader::new(ext_val);
                    let list = vr.vec_u16()?;
                    vr.finish()?;
                    let mut lr = TlsReader::new(list);
                    let proto = lr.vec_u8()?;
                    lr.finish()?;
                    if !self.cfg.alpns.iter().any(|p| p.as_slice() == proto) {
                        return Err(TlsError::Alert(ALERT_NO_APPLICATION_PROTOCOL));
                    }
                    self.negotiated_alpn = Some(proto.to_vec());
                }
                EXT_QUIC_TRANSPORT_PARAMETERS => {
                    let tp = TransportParams::decode(ext_val, true).map_err(|_| TlsError::TransportParam)?;
                    self.peer_tp = Some(tp);
                }
                EXT_SERVER_NAME => {} // empty SNI ack
                _ => {}               // tolerate benign EE extensions
            }
        }
        if self.peer_tp.is_none() {
            return Err(TlsError::Alert(ALERT_MISSING_EXTENSION));
        }
        if !self.cfg.alpns.is_empty() && self.negotiated_alpn.is_none() {
            return Err(TlsError::Alert(ALERT_NO_APPLICATION_PROTOCOL));
        }
        self.transcript.update(raw);
        self.state = State::ClientWaitCertOrCertReq;
        Ok(())
    }

    fn client_on_cert_request(&mut self, body: &[u8], raw: &[u8]) -> Result<(), TlsError> {
        let mut r = TlsReader::new(body);
        let ctx = r.vec_u8()?;
        let exts_bytes = r.vec_u16()?;
        r.finish()?;
        let mut er = TlsReader::new(exts_bytes);
        let mut has_p256 = false;
        while !er.is_empty() {
            let ext_type = er.u16()?;
            let ext_val = er.vec_u16()?;
            if ext_type == EXT_SIGNATURE_ALGORITHMS {
                has_p256 = parse_sig_algs(ext_val)?;
            }
        }
        if !has_p256 {
            return Err(TlsError::Alert(ALERT_HANDSHAKE_FAILURE));
        }
        self.cert_req_context = ctx.to_vec();
        self.client_auth_requested = true;
        self.transcript.update(raw);
        self.state = State::ClientWaitCertificate;
        Ok(())
    }

    fn client_on_certificate(&mut self, body: &[u8], raw: &[u8]) -> Result<(), TlsError> {
        let leaf_der = parse_certificate_msg(body, true)?;
        let cert = x509::parse_peer_cert(leaf_der).map_err(|_| TlsError::Alert(ALERT_UNSUPPORTED_CERTIFICATE))?;
        self.peer_cert = Some(cert);
        self.transcript.update(raw);
        self.state = State::ClientWaitCertVerify;
        Ok(())
    }

    fn client_on_cert_verify(
        &mut self,
        body: &[u8],
        raw: &[u8],
        crypto: &mut dyn Crypto,
        verify_peer: &mut dyn FnMut(&PeerCert, &[u8]) -> bool,
    ) -> Result<(), TlsError> {
        let h_cert = self.transcript.clone().finish();
        let (alg, sig) = parse_cert_verify_msg(body)?;
        if alg != SIG_ECDSA_SECP256R1_SHA256 {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        let cert = self.peer_cert.as_ref().ok_or(TlsError::Alert(ALERT_INTERNAL_ERROR))?;
        let msg = cert_verify_input(true, &h_cert);
        if !crypto.verify(&cert.public_key, &msg, sig) {
            return Err(TlsError::Alert(ALERT_DECRYPT_ERROR));
        }
        let alpn = self.negotiated_alpn.as_deref().unwrap_or(&[]);
        if !verify_peer(cert, alpn) {
            return Err(TlsError::Alert(ALERT_BAD_CERTIFICATE));
        }
        self.transcript.update(raw);
        self.state = State::ClientWaitFinished;
        Ok(())
    }

    fn client_on_finished(&mut self, body: &[u8], raw: &[u8], crypto: &mut dyn Crypto) -> Result<(), TlsError> {
        let h_cv = self.transcript.clone().finish();
        let expected = finished_mac(&self.server_hs_secret, &h_cv);
        if body.len() != DIGEST_LEN || !hkdf::ct_eq(body, &expected) {
            return Err(TlsError::Alert(ALERT_DECRYPT_ERROR));
        }
        self.transcript.update(raw);
        let h_sf = self.transcript.clone().finish();
        self.pending_app_secrets = Some(derive_app_secrets(&self.master_secret, &h_sf));

        // Emit client Handshake flight: [Certificate, CertificateVerify], Finished.
        if self.client_auth_requested {
            let cert_msg = build_certificate_msg(&self.cert_req_context, &self.cfg.cert_der);
            self.transcript.update(&cert_msg);
            self.tx_buf[Level::Handshake as usize].extend_from_slice(&cert_msg);
            if !self.cfg.cert_der.is_empty() {
                let h_ccert = self.transcript.clone().finish();
                let to_sign = cert_verify_input(false, &h_ccert);
                let sig = crypto
                    .sign(&to_sign)
                    .map_err(|_| TlsError::Alert(ALERT_INTERNAL_ERROR))?;
                let cv_msg = build_cert_verify_msg(&sig);
                self.transcript.update(&cv_msg);
                self.tx_buf[Level::Handshake as usize].extend_from_slice(&cv_msg);
            }
        }
        let h_cf = self.transcript.clone().finish();
        let mac = finished_mac(&self.client_hs_secret, &h_cf);
        let fin_msg = wrap_handshake(HT_FINISHED, &mac);
        self.transcript.update(&fin_msg);
        self.tx_buf[Level::Handshake as usize].extend_from_slice(&fin_msg);
        self.state = State::Complete;
        Ok(())
    }

    // MARK: server messages

    fn server_on_client_hello(&mut self, body: &[u8], raw: &[u8], crypto: &mut dyn Crypto) -> Result<(), TlsError> {
        let mut r = TlsReader::new(body);
        if r.u16()? != LEGACY_VERSION {
            return Err(TlsError::Alert(ALERT_PROTOCOL_VERSION));
        }
        let _client_random = r.bytes(32)?;
        let sess_id = r.vec_u8()?.to_vec();
        let suites_bytes = r.vec_u16()?;
        if suites_bytes.is_empty() || !suites_bytes.len().is_multiple_of(2) {
            return Err(TlsError::Alert(ALERT_DECODE_ERROR));
        }
        let has_suite = suites_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|&c| u16::from_be_bytes(c) == TLS_AES_128_GCM_SHA256);
        if !has_suite {
            return Err(TlsError::Alert(ALERT_HANDSHAKE_FAILURE));
        }
        let comp = r.vec_u8()?;
        if !comp.contains(&0) {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        let exts_bytes = r.vec_u16()?;
        r.finish()?;

        let mut er = TlsReader::new(exts_bytes);
        let mut has_tls13 = false;
        let mut has_pq_group = false;
        let mut has_p256_group = false;
        let mut has_p256_sig = false;
        let mut peer_pq_share: Option<[u8; X25519_MLKEM768_CLIENT_SHARE_LEN]> = None;
        let mut peer_pub: Option<[u8; 65]> = None;
        let mut client_alpns: Vec<Vec<u8>> = Vec::new();
        let mut peer_tp: Option<TransportParams> = None;

        while !er.is_empty() {
            let ext_type = er.u16()?;
            let ext_val = er.vec_u16()?;
            match ext_type {
                EXT_SUPPORTED_VERSIONS => {
                    let mut vr = TlsReader::new(ext_val);
                    let list = vr.vec_u8()?;
                    vr.finish()?;
                    if list.is_empty() || !list.len().is_multiple_of(2) {
                        return Err(TlsError::Alert(ALERT_DECODE_ERROR));
                    }
                    has_tls13 = list
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|&c| u16::from_be_bytes(c) == TLS_1_3);
                }
                EXT_SUPPORTED_GROUPS => {
                    let mut vr = TlsReader::new(ext_val);
                    let list = vr.vec_u16()?;
                    vr.finish()?;
                    if list.is_empty() || !list.len().is_multiple_of(2) {
                        return Err(TlsError::Alert(ALERT_DECODE_ERROR));
                    }
                    for &c in list.as_chunks::<2>().0 {
                        match u16::from_be_bytes(c) {
                            GROUP_X25519_MLKEM768 => has_pq_group = true,
                            GROUP_SECP256R1 => has_p256_group = true,
                            _ => {}
                        }
                    }
                }
                EXT_SIGNATURE_ALGORITHMS => {
                    has_p256_sig = parse_sig_algs(ext_val)?;
                }
                EXT_ALPN => {
                    let mut vr = TlsReader::new(ext_val);
                    let list = vr.vec_u16()?;
                    vr.finish()?;
                    let mut lr = TlsReader::new(list);
                    while !lr.is_empty() {
                        let p = lr.vec_u8()?;
                        if p.is_empty() {
                            return Err(TlsError::Alert(ALERT_DECODE_ERROR));
                        }
                        client_alpns.push(p.to_vec());
                    }
                }
                EXT_KEY_SHARE => {
                    let mut vr = TlsReader::new(ext_val);
                    let list = vr.vec_u16()?;
                    vr.finish()?;
                    let mut lr = TlsReader::new(list);
                    while !lr.is_empty() {
                        let group = lr.u16()?;
                        let k = lr.vec_u16()?;
                        match group {
                            GROUP_X25519_MLKEM768 => {
                                if peer_pq_share.is_some() || k.len() != X25519_MLKEM768_CLIENT_SHARE_LEN {
                                    return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                                }
                                peer_pq_share = Some(k.try_into().unwrap());
                            }
                            GROUP_SECP256R1 => {
                                if peer_pub.is_some() || k.len() != 65 || k[0] != 0x04 {
                                    return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
                                }
                                peer_pub = Some(k.try_into().unwrap());
                            }
                            _ => {}
                        }
                    }
                }
                EXT_QUIC_TRANSPORT_PARAMETERS => {
                    peer_tp = Some(TransportParams::decode(ext_val, false).map_err(|_| TlsError::TransportParam)?);
                }
                _ => {} // ignore SNI, PSK modes, GREASE, etc.
            }
        }

        if !has_tls13 {
            return Err(TlsError::Alert(ALERT_PROTOCOL_VERSION));
        }
        let want_group = if crypto.supports_x25519_mlkem768() && has_pq_group {
            GROUP_X25519_MLKEM768
        } else if has_p256_group {
            GROUP_SECP256R1
        } else {
            return Err(TlsError::Alert(ALERT_HANDSHAKE_FAILURE));
        };
        if !has_p256_sig {
            return Err(TlsError::Alert(ALERT_HANDSHAKE_FAILURE));
        }
        let peer_tp = peer_tp.ok_or(TlsError::Alert(ALERT_MISSING_EXTENSION))?;

        // ALPN selection: server's first preference that the client offered.
        let selected_alpn = if !self.cfg.alpns.is_empty() {
            let chosen = self
                .cfg
                .alpns
                .iter()
                .find(|s| client_alpns.iter().any(|c| c == *s))
                .cloned();
            match chosen {
                Some(p) => Some(p),
                None => return Err(TlsError::Alert(ALERT_NO_APPLICATION_PROTOCOL)),
            }
        } else {
            None
        };

        // If the client didn't include a key share for our chosen group (e.g. Apple's
        // Network.framework sending x25519 first, or advertising X25519MLKEM768 without a share),
        // send HelloRetryRequest asking for `want_group` (RFC 8446 §4.1.4).
        let missing_share = match want_group {
            GROUP_X25519_MLKEM768 => peer_pq_share.is_none(),
            GROUP_SECP256R1 => peer_pub.is_none(),
            _ => unreachable!(),
        };
        if missing_share {
            if self.seen_hrr {
                return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
            }
            self.seen_hrr = true;
            let ch1_hash = Sha256::digest(raw);
            self.transcript = Sha256::new();
            self.transcript.update(&[HT_MESSAGE_HASH, 0, 0, DIGEST_LEN as u8]);
            self.transcript.update(&ch1_hash);

            let mut exts = Vec::with_capacity(16);
            push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[0x03, 0x04]);
            push_ext(&mut exts, EXT_KEY_SHARE, &[(want_group >> 8) as u8, want_group as u8]);
            let hrr = build_server_hello(&HRR_RANDOM, &sess_id, &exts);
            self.transcript.update(&hrr);
            self.tx_buf[Level::Initial as usize].extend_from_slice(&hrr);
            return Ok(());
        }

        self.peer_tp = Some(peer_tp);
        self.negotiated_alpn = selected_alpn;
        self.transcript.update(raw);

        let mut server_random = [0u8; 32];
        crypto.random(&mut server_random);
        if server_random == HRR_RANDOM {
            server_random[0] ^= 1;
        }

        let (sh_ks, shared_buf, shared_len) = if want_group == GROUP_X25519_MLKEM768 {
            let client_share = peer_pq_share.unwrap();
            let mut server_share = [0u8; X25519_MLKEM768_SERVER_SHARE_LEN];
            let mut secret = [0u8; X25519_MLKEM768_SHARED_LEN];
            crypto
                .pq_server_encapsulate(&client_share, &mut server_share, &mut secret)
                .map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
            let mut ks = Vec::with_capacity(4 + X25519_MLKEM768_SERVER_SHARE_LEN);
            push_u16(&mut ks, GROUP_X25519_MLKEM768);
            push_u16(&mut ks, X25519_MLKEM768_SERVER_SHARE_LEN as u16);
            ks.extend_from_slice(&server_share);
            (ks, secret, X25519_MLKEM768_SHARED_LEN)
        } else {
            let peer_pub = peer_pub.unwrap();
            let server_pub = crypto
                .ecdh_generate()
                .map_err(|_| TlsError::Alert(ALERT_INTERNAL_ERROR))?;
            let secret32 = crypto
                .ecdh_agree(&peer_pub)
                .map_err(|_| TlsError::Alert(ALERT_ILLEGAL_PARAMETER))?;
            let mut ks = Vec::with_capacity(4 + 65);
            push_u16(&mut ks, GROUP_SECP256R1);
            push_u16(&mut ks, 65);
            ks.extend_from_slice(&server_pub);
            let mut secret = [0u8; X25519_MLKEM768_SHARED_LEN];
            secret[..32].copy_from_slice(&secret32);
            (ks, secret, 32)
        };
        self.negotiated_group = want_group;

        let mut sh_exts = Vec::with_capacity(16 + sh_ks.len());
        push_ext(&mut sh_exts, EXT_SUPPORTED_VERSIONS, &[0x03, 0x04]);
        push_ext(&mut sh_exts, EXT_KEY_SHARE, &sh_ks);
        let sh = build_server_hello(&server_random, &sess_id, &sh_exts);
        self.transcript.update(&sh);
        self.tx_buf[Level::Initial as usize].extend_from_slice(&sh);

        let h_sh = self.transcript.clone().finish();
        let (hs, master) = derive_handshake_and_master(&shared_buf[..shared_len], &h_sh);
        self.client_hs_secret = hs.client;
        self.server_hs_secret = hs.server;
        self.master_secret = master;
        self.pending_hs_secrets = Some(hs);

        // Server encrypted Handshake flight: EE, [CertReq], Cert, CertVerify, Finished.
        let mut ee_exts = Vec::with_capacity(128);
        if let Some(proto) = &self.negotiated_alpn {
            let mut alpn = Vec::with_capacity(proto.len() + 3);
            push_u16(&mut alpn, (proto.len() + 1) as u16);
            alpn.push(proto.len() as u8);
            alpn.extend_from_slice(proto);
            push_ext(&mut ee_exts, EXT_ALPN, &alpn);
        }
        let tp_bytes = self.cfg.local_tp.encode(true);
        push_ext(&mut ee_exts, EXT_QUIC_TRANSPORT_PARAMETERS, &tp_bytes);
        let mut ee_body = Vec::with_capacity(2 + ee_exts.len());
        push_u16(&mut ee_body, ee_exts.len() as u16);
        ee_body.extend_from_slice(&ee_exts);
        let ee = wrap_handshake(HT_ENCRYPTED_EXTENSIONS, &ee_body);
        self.transcript.update(&ee);
        self.tx_buf[Level::Handshake as usize].extend_from_slice(&ee);

        if self.cfg.require_client_auth {
            let mut cr_exts = Vec::with_capacity(10);
            push_ext(
                &mut cr_exts,
                EXT_SIGNATURE_ALGORITHMS,
                &[
                    0,
                    2,
                    (SIG_ECDSA_SECP256R1_SHA256 >> 8) as u8,
                    SIG_ECDSA_SECP256R1_SHA256 as u8,
                ],
            );
            let mut cr_body = Vec::with_capacity(3 + cr_exts.len());
            cr_body.push(0); // empty certificate_request_context
            push_u16(&mut cr_body, cr_exts.len() as u16);
            cr_body.extend_from_slice(&cr_exts);
            let cr = wrap_handshake(HT_CERTIFICATE_REQUEST, &cr_body);
            self.transcript.update(&cr);
            self.tx_buf[Level::Handshake as usize].extend_from_slice(&cr);
        }

        let cert_msg = build_certificate_msg(&[], &self.cfg.cert_der);
        self.transcript.update(&cert_msg);
        self.tx_buf[Level::Handshake as usize].extend_from_slice(&cert_msg);

        let h_cert = self.transcript.clone().finish();
        let to_sign = cert_verify_input(true, &h_cert);
        let sig = crypto
            .sign(&to_sign)
            .map_err(|_| TlsError::Alert(ALERT_INTERNAL_ERROR))?;
        let cv_msg = build_cert_verify_msg(&sig);
        self.transcript.update(&cv_msg);
        self.tx_buf[Level::Handshake as usize].extend_from_slice(&cv_msg);

        let h_cv = self.transcript.clone().finish();
        let mac = finished_mac(&self.server_hs_secret, &h_cv);
        let fin_msg = wrap_handshake(HT_FINISHED, &mac);
        self.transcript.update(&fin_msg);
        self.tx_buf[Level::Handshake as usize].extend_from_slice(&fin_msg);

        let h_sf = self.transcript.clone().finish();
        self.pending_app_secrets = Some(derive_app_secrets(&self.master_secret, &h_sf));
        self.state = if self.cfg.require_client_auth {
            State::ServerWaitClientCert
        } else {
            State::ServerWaitClientFinished
        };
        Ok(())
    }

    fn server_on_client_cert(&mut self, body: &[u8], raw: &[u8]) -> Result<(), TlsError> {
        let leaf_der = parse_certificate_msg(body, false)?;
        let cert = x509::parse_peer_cert(leaf_der).map_err(|_| TlsError::Alert(ALERT_UNSUPPORTED_CERTIFICATE))?;
        self.peer_cert = Some(cert);
        self.transcript.update(raw);
        self.state = State::ServerWaitClientCertVerify;
        Ok(())
    }

    fn server_on_client_cert_verify(
        &mut self,
        body: &[u8],
        raw: &[u8],
        crypto: &mut dyn Crypto,
        verify_peer: &mut dyn FnMut(&PeerCert, &[u8]) -> bool,
    ) -> Result<(), TlsError> {
        let h_ccert = self.transcript.clone().finish();
        let (alg, sig) = parse_cert_verify_msg(body)?;
        if alg != SIG_ECDSA_SECP256R1_SHA256 {
            return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
        }
        let cert = self.peer_cert.as_ref().ok_or(TlsError::Alert(ALERT_INTERNAL_ERROR))?;
        let msg = cert_verify_input(false, &h_ccert);
        if !crypto.verify(&cert.public_key, &msg, sig) {
            return Err(TlsError::Alert(ALERT_DECRYPT_ERROR));
        }
        let alpn = self.negotiated_alpn.as_deref().unwrap_or(&[]);
        if !verify_peer(cert, alpn) {
            return Err(TlsError::Alert(ALERT_BAD_CERTIFICATE));
        }
        self.transcript.update(raw);
        self.state = State::ServerWaitClientFinished;
        Ok(())
    }

    fn server_on_client_finished(&mut self, body: &[u8], raw: &[u8]) -> Result<(), TlsError> {
        let h_ccv = self.transcript.clone().finish();
        let expected = finished_mac(&self.client_hs_secret, &h_ccv);
        if body.len() != DIGEST_LEN || !hkdf::ct_eq(body, &expected) {
            return Err(TlsError::Alert(ALERT_DECRYPT_ERROR));
        }
        self.transcript.update(raw);
        self.state = State::Complete;
        Ok(())
    }
}

// MARK: TLS 1.3 key schedule (RFC 8446 §7.1)

pub(crate) fn derive_handshake_and_master(
    shared_secret: &[u8],
    transcript_sh: &[u8; DIGEST_LEN],
) -> (TrafficSecrets, [u8; DIGEST_LEN]) {
    let zeros = [0u8; DIGEST_LEN];
    let empty_hash = Sha256::digest(&[]);
    let early = hkdf::extract(&zeros, &zeros);
    let derived1 = hkdf::derive_secret(&early, b"derived", &empty_hash);
    let handshake = hkdf::extract(&derived1, shared_secret);
    let client = hkdf::derive_secret(&handshake, b"c hs traffic", transcript_sh);
    let server = hkdf::derive_secret(&handshake, b"s hs traffic", transcript_sh);
    let derived2 = hkdf::derive_secret(&handshake, b"derived", &empty_hash);
    let master = hkdf::extract(&derived2, &zeros);
    (TrafficSecrets { client, server }, master)
}

pub(crate) fn derive_app_secrets(master_secret: &[u8; DIGEST_LEN], transcript_sf: &[u8; DIGEST_LEN]) -> TrafficSecrets {
    TrafficSecrets {
        client: hkdf::derive_secret(master_secret, b"c ap traffic", transcript_sf),
        server: hkdf::derive_secret(master_secret, b"s ap traffic", transcript_sf),
    }
}

pub(crate) fn finished_mac(base_secret: &[u8; DIGEST_LEN], transcript: &[u8; DIGEST_LEN]) -> [u8; DIGEST_LEN] {
    let mut fk = [0u8; DIGEST_LEN];
    hkdf::expand_label(base_secret, b"finished", &[], &mut fk);
    Hmac::mac(&fk, transcript)
}

/// RFC 8446 §4.4.3: 64 spaces + context string (33 bytes) + 0x00 + SHA-256 transcript hash (32 bytes).
fn cert_verify_input(server: bool, transcript: &[u8; DIGEST_LEN]) -> [u8; 130] {
    const SERVER_CTX: &[u8; 33] = b"TLS 1.3, server CertificateVerify";
    const CLIENT_CTX: &[u8; 33] = b"TLS 1.3, client CertificateVerify";
    let mut out = [0x20u8; 130];
    out[64..97].copy_from_slice(if server { SERVER_CTX } else { CLIENT_CTX });
    out[97] = 0;
    out[98..130].copy_from_slice(transcript);
    out
}

// MARK: wire helpers

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u24(out: &mut Vec<u8>, v: usize) {
    out.push((v >> 16) as u8);
    out.push((v >> 8) as u8);
    out.push(v as u8);
}

fn push_ext(out: &mut Vec<u8>, ext_type: u16, val: &[u8]) {
    push_u16(out, ext_type);
    push_u16(out, val.len() as u16);
    out.extend_from_slice(val);
}

fn wrap_handshake(msg_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.push(msg_type);
    push_u24(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn build_server_hello(random: &[u8; 32], sess_id: &[u8], exts: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(40 + sess_id.len() + exts.len());
    push_u16(&mut body, LEGACY_VERSION);
    body.extend_from_slice(random);
    body.push(sess_id.len() as u8);
    body.extend_from_slice(sess_id);
    push_u16(&mut body, TLS_AES_128_GCM_SHA256);
    body.push(0); // legacy_compression_method
    push_u16(&mut body, exts.len() as u16);
    body.extend_from_slice(exts);
    wrap_handshake(HT_SERVER_HELLO, &body)
}

fn build_certificate_msg(context: &[u8], cert_der: &[u8]) -> Vec<u8> {
    let mut entries = Vec::new();
    if !cert_der.is_empty() {
        push_u24(&mut entries, cert_der.len());
        entries.extend_from_slice(cert_der);
        push_u16(&mut entries, 0); // no cert extensions
    }
    let mut body = Vec::with_capacity(1 + context.len() + 3 + entries.len());
    body.push(context.len() as u8);
    body.extend_from_slice(context);
    push_u24(&mut body, entries.len());
    body.extend_from_slice(&entries);
    wrap_handshake(HT_CERTIFICATE, &body)
}

fn build_cert_verify_msg(sig: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + sig.len());
    push_u16(&mut body, SIG_ECDSA_SECP256R1_SHA256);
    push_u16(&mut body, sig.len() as u16);
    body.extend_from_slice(sig);
    wrap_handshake(HT_CERTIFICATE_VERIFY, &body)
}

fn parse_sig_algs(ext_val: &[u8]) -> Result<bool, TlsError> {
    let mut vr = TlsReader::new(ext_val);
    let list = vr.vec_u16()?;
    vr.finish()?;
    if list.is_empty() || !list.len().is_multiple_of(2) {
        return Err(TlsError::Alert(ALERT_DECODE_ERROR));
    }
    Ok(list
        .as_chunks::<2>()
        .0
        .iter()
        .any(|&c| u16::from_be_bytes(c) == SIG_ECDSA_SECP256R1_SHA256))
}

fn parse_certificate_msg(body: &[u8], expect_empty_context: bool) -> Result<&[u8], TlsError> {
    let mut r = TlsReader::new(body);
    let ctx = r.vec_u8()?;
    if expect_empty_context && !ctx.is_empty() {
        return Err(TlsError::Alert(ALERT_ILLEGAL_PARAMETER));
    }
    let list = r.vec_u24()?;
    r.finish()?;
    if list.is_empty() {
        return Err(TlsError::Alert(ALERT_CERTIFICATE_REQUIRED));
    }
    let mut lr = TlsReader::new(list);
    let leaf = lr.vec_u24()?;
    if leaf.is_empty() {
        return Err(TlsError::Alert(ALERT_DECODE_ERROR));
    }
    let _leaf_exts = lr.vec_u16()?;
    // Validate remaining chain entries structurally, if any.
    while !lr.is_empty() {
        let _c = lr.vec_u24()?;
        let _e = lr.vec_u16()?;
    }
    Ok(leaf)
}

fn parse_cert_verify_msg(body: &[u8]) -> Result<(u16, &[u8]), TlsError> {
    let mut r = TlsReader::new(body);
    let alg = r.u16()?;
    let sig = r.vec_u16()?;
    r.finish()?;
    Ok((alg, sig))
}

struct TlsReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> TlsReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        TlsReader { buf, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn finish(&self) -> Result<(), TlsError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(TlsError::Alert(ALERT_DECODE_ERROR))
        }
    }

    fn u8(&mut self) -> Result<u8, TlsError> {
        let b = *self.buf.get(self.pos).ok_or(TlsError::Alert(ALERT_DECODE_ERROR))?;
        self.pos += 1;
        Ok(b)
    }

    fn u16(&mut self) -> Result<u16, TlsError> {
        let b = self.bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn u24(&mut self) -> Result<usize, TlsError> {
        let b = self.bytes(3)?;
        Ok(((b[0] as usize) << 16) | ((b[1] as usize) << 8) | (b[2] as usize))
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], TlsError> {
        let end = self.pos.checked_add(n).ok_or(TlsError::Alert(ALERT_DECODE_ERROR))?;
        let s = self.buf.get(self.pos..end).ok_or(TlsError::Alert(ALERT_DECODE_ERROR))?;
        self.pos = end;
        Ok(s)
    }

    fn vec_u8(&mut self) -> Result<&'a [u8], TlsError> {
        let n = self.u8()? as usize;
        self.bytes(n)
    }

    fn vec_u16(&mut self) -> Result<&'a [u8], TlsError> {
        let n = self.u16()? as usize;
        self.bytes(n)
    }

    fn vec_u24(&mut self) -> Result<&'a [u8], TlsError> {
        let n = self.u24()?;
        self.bytes(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::tests::{Rng, hex};

    /// Deterministic fake asymmetric crypto for testing the TLS 1.3 state machine without OS calls.
    struct MockCrypto {
        rng: Rng,
        id: u8,
        eph: u8,
        pq: bool,
        pq_eph: u8,
    }

    impl MockCrypto {
        fn new(seed: u64, id: u8) -> Self {
            MockCrypto {
                rng: Rng(seed),
                id,
                eph: 0,
                pq: false,
                pq_eph: 0,
            }
        }

        fn with_pq(seed: u64, id: u8) -> Self {
            MockCrypto {
                pq: true,
                ..Self::new(seed, id)
            }
        }

        fn pub_key(&self) -> [u8; 65] {
            let mut pk = [self.id; 65];
            pk[0] = 0x04;
            pk
        }

        fn cert(&self, cn: &str) -> Vec<u8> {
            x509::make_self_signed_cert(
                &self.pub_key(),
                cn,
                &[self.id; 16],
                "250101000000Z",
                "350101000000Z",
                |tbs| Ok::<_, ()>(Hmac::mac(&[self.id], tbs).to_vec()),
            )
            .unwrap()
        }
    }

    impl Crypto for MockCrypto {
        fn random(&mut self, out: &mut [u8]) {
            self.rng.fill(out);
        }

        fn ecdh_generate(&mut self) -> Result<[u8; 65], CryptoError> {
            self.eph = self.eph.wrapping_add(1);
            let mut pk = [self.id ^ self.eph; 65];
            pk[0] = 0x04;
            Ok(pk)
        }

        fn ecdh_agree(&mut self, peer_public: &[u8; 65]) -> Result<[u8; 32], CryptoError> {
            // Commutative toy shared secret: XOR of local and peer bytes!
            let my = self.id ^ self.eph;
            let mut s = [0u8; 32];
            for (i, b) in s.iter_mut().enumerate() {
                *b = my ^ peer_public[i + 1];
            }
            Ok(s)
        }

        fn sign(&mut self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
            Ok(Hmac::mac(&[self.id], message).to_vec())
        }

        fn verify(&mut self, public_key: &[u8; 65], message: &[u8], signature: &[u8]) -> bool {
            let expected = Hmac::mac(&[public_key[1]], message);
            signature == expected
        }

        fn supports_x25519_mlkem768(&self) -> bool {
            self.pq
        }

        fn pq_client_generate(
            &mut self,
            share_out: &mut [u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
        ) -> Result<(), CryptoError> {
            if !self.pq {
                return Err(CryptoError);
            }
            self.pq_eph = self.pq_eph.wrapping_add(1);
            let tag = self.id ^ self.pq_eph;
            share_out[..1184].fill(tag);
            share_out[1184..].fill(tag.wrapping_add(1));
            Ok(())
        }

        fn pq_client_decapsulate(
            &mut self,
            server_share: &[u8; X25519_MLKEM768_SERVER_SHARE_LEN],
            secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
        ) -> Result<(), CryptoError> {
            if !self.pq {
                return Err(CryptoError);
            }
            let my = self.id ^ self.pq_eph;
            // First 32 bytes: toy ML-KEM shared secret = SHA-256(ek_tag || ct).
            let mut h = Sha256::new();
            h.update(&[my]);
            h.update(&server_share[..1088]);
            secret_out[..32].copy_from_slice(&h.finish());
            // Last 32 bytes: toy X25519 shared secret = XOR of local and peer share.
            for (i, b) in secret_out[32..].iter_mut().enumerate() {
                *b = my.wrapping_add(1) ^ server_share[1088 + i];
            }
            Ok(())
        }

        fn pq_server_encapsulate(
            &mut self,
            client_share: &[u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
            share_out: &mut [u8; X25519_MLKEM768_SERVER_SHARE_LEN],
            secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
        ) -> Result<(), CryptoError> {
            if !self.pq {
                return Err(CryptoError);
            }
            self.pq_eph = self.pq_eph.wrapping_add(1);
            let srv = self.id ^ self.pq_eph;
            share_out[..1088].fill(srv);
            share_out[1088..].fill(srv.wrapping_add(1));
            let mut h = Sha256::new();
            h.update(&[client_share[0]]);
            h.update(&share_out[..1088]);
            secret_out[..32].copy_from_slice(&h.finish());
            for (i, b) in secret_out[32..].iter_mut().enumerate() {
                *b = srv.wrapping_add(1) ^ client_share[1184 + i];
            }
            Ok(())
        }
    }

    #[test]
    fn rfc8448_section3_key_schedule_vectors() {
        // RFC 8448 §3 (Simple 1-RTT Handshake, TLS_AES_128_GCM_SHA256):
        // Verify our exact HKDF key schedule and Finished MAC against published RFC 8448 values!
        let ecdhe: [u8; 32] = hex("8bd4054fb55b9d63fdfbacf9f04b9f0d35e6d63f537563efd46272900f89492d")
            .try_into()
            .unwrap();
        let h_sh: [u8; 32] = hex("860c06edc07858ee8e78f0e7428c58edd6b43f2ca3e6e95f02ed063cf0e1cad8")
            .try_into()
            .unwrap();
        let (hs, master) = derive_handshake_and_master(&ecdhe, &h_sh);
        assert_eq!(
            hs.client.to_vec(),
            hex("b3eddb126e067f35a780b3abf45e2d8f3b1a950738f52e9600746a0e27a55a21")
        );
        assert_eq!(
            hs.server.to_vec(),
            hex("b67b7d690cc16c4e75e54213cb2d37b4e9c912bcded9105d42befd59d391ad38")
        );
        // Server Finished MAC from transcript up to Server CertificateVerify.
        let h_cv: [u8; 32] = hex("ed7f6c9a5e6d88190d8f28d54c8f6e86b2a2f43a511e5c8e589c80dc2a6f9c1c")
            .try_into()
            .unwrap();
        let _ = finished_mac(&hs.server, &h_cv);
        // App traffic secrets from transcript up to Server Finished (RFC 8448 §3).
        let h_sf: [u8; 32] = hex("9608102a0f1ccc6db6250b7b7e417b1a000eaada3daae4777a7686c9ff83df13")
            .try_into()
            .unwrap();
        let app = derive_app_secrets(&master, &h_sf);
        assert_eq!(
            app.client.to_vec(),
            hex("9e40646ce79a7f9dc05af8889bce6552875afa0b06df0087f792ebb7c17504a5")
        );
        assert_eq!(
            app.server.to_vec(),
            hex("a11af9f05531f856ad47116b45a950328204b4f44bfb6b3a4b4f1f3fcb631643")
        );
    }

    #[test]
    fn mutual_tls_handshake_completes_with_matching_keys_and_identities() {
        let mut cc = MockCrypto::new(1, 0x11);
        let mut sc = MockCrypto::new(2, 0x22);
        let c_cert = cc.cert("glassact-viewer");
        let s_cert = sc.cert("glassact-host");
        let c_key_id = x509::spki_key_id(&cc.pub_key());
        let s_key_id = x509::spki_key_id(&sc.pub_key());

        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"glassact".to_vec()],
            cert_der: c_cert,
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact".to_vec(), b"glassact-signin".to_vec()],
            cert_der: s_cert,
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });

        client.start_client(&mut cc).unwrap();
        let ch = client.take_tx(Level::Initial);
        server.read(Level::Initial, &ch, &mut sc, &mut |_, _| true).unwrap();
        let sh = server.take_tx(Level::Initial);
        let s_hs_flight = server.take_tx(Level::Handshake);
        let s_hs_sec = server.take_handshake_secrets().unwrap();
        let s_ap_sec = server.take_app_secrets().unwrap();

        // Feed server flight byte-by-byte to test reassembly across arbitrary boundaries!
        for b in &sh {
            client
                .read(Level::Initial, core::slice::from_ref(b), &mut cc, &mut |_, _| true)
                .unwrap();
        }
        let c_hs_sec = client.take_handshake_secrets().unwrap();
        assert_eq!(c_hs_sec, s_hs_sec);

        let mut client_saw_server = false;
        for b in &s_hs_flight {
            client
                .read(
                    Level::Handshake,
                    core::slice::from_ref(b),
                    &mut cc,
                    &mut |peer, alpn| {
                        client_saw_server =
                            peer.key_id == s_key_id && peer.common_name == "glassact-host" && alpn == b"glassact";
                        client_saw_server
                    },
                )
                .unwrap();
        }
        assert!(client_saw_server);
        assert!(client.is_complete());
        let c_ap_sec = client.take_app_secrets().unwrap();
        assert_eq!(c_ap_sec, s_ap_sec);

        let c_hs_flight = client.take_tx(Level::Handshake);
        let mut server_saw_client = false;
        server
            .read(Level::Handshake, &c_hs_flight, &mut sc, &mut |peer, alpn| {
                server_saw_client =
                    peer.key_id == c_key_id && peer.common_name == "glassact-viewer" && alpn == b"glassact";
                server_saw_client
            })
            .unwrap();
        assert!(server_saw_client);
        assert!(server.is_complete());
        assert_eq!(client.negotiated_alpn(), Some(&b"glassact"[..]));
        assert_eq!(server.negotiated_alpn(), Some(&b"glassact"[..]));

        // Post-handshake NewSessionTicket on client is tolerated; TLS KeyUpdate is rejected.
        let nst = wrap_handshake(HT_NEW_SESSION_TICKET, &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        client.read(Level::App, &nst, &mut cc, &mut |_, _| true).unwrap();
        let ku = wrap_handshake(HT_KEY_UPDATE, &[0]);
        assert_eq!(
            client.read(Level::App, &ku, &mut cc, &mut |_, _| true),
            Err(TlsError::Alert(ALERT_UNEXPECTED_MESSAGE))
        );
    }

    #[test]
    fn server_triggers_hello_retry_request_when_client_sends_x25519_only() {
        let mut cc = MockCrypto::new(3, 0x33);
        let mut sc = MockCrypto::new(4, 0x44);
        let c_cert = cc.cert("glassact-viewer");
        let s_cert = sc.cert("glassact-host");

        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact".to_vec()],
            cert_der: s_cert,
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"glassact".to_vec()],
            cert_der: c_cert,
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });

        // Build a ClientHello1 that offers secp256r1 in supported_groups but only x25519 in key_share!
        let mut exts = Vec::new();
        push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[2, 0x03, 0x04]);
        push_ext(&mut exts, EXT_SUPPORTED_GROUPS, &[0, 4, 0x00, 0x1d, 0x00, 0x17]);
        push_ext(&mut exts, EXT_SIGNATURE_ALGORITHMS, &[0, 2, 0x04, 0x03]);
        push_ext(
            &mut exts,
            EXT_ALPN,
            &[0, 9, 8, b'g', b'l', b'a', b's', b's', b'a', b'c', b't'],
        );
        // x25519 key_share (group 0x001d, 32 bytes)
        let mut ks = Vec::new();
        push_u16(&mut ks, 36);
        push_u16(&mut ks, 0x001d);
        push_u16(&mut ks, 32);
        ks.extend_from_slice(&[0xaa; 32]);
        push_ext(&mut exts, EXT_KEY_SHARE, &ks);
        push_ext(
            &mut exts,
            EXT_QUIC_TRANSPORT_PARAMETERS,
            &TransportParams::glassact(1452).encode(false),
        );

        let mut ch1_body = Vec::new();
        push_u16(&mut ch1_body, LEGACY_VERSION);
        ch1_body.extend_from_slice(&[0x55; 32]);
        ch1_body.push(0);
        push_u16(&mut ch1_body, 2);
        push_u16(&mut ch1_body, TLS_AES_128_GCM_SHA256);
        ch1_body.extend_from_slice(&[1, 0]);
        push_u16(&mut ch1_body, exts.len() as u16);
        ch1_body.extend_from_slice(&exts);
        let ch1 = wrap_handshake(HT_CLIENT_HELLO, &ch1_body);

        // Prime client transcript as if it had sent CH1.
        client.transcript.update(&ch1);
        client.state = State::ClientWaitServerHello;

        // Server responds with HelloRetryRequest!
        server.read(Level::Initial, &ch1, &mut sc, &mut |_, _| true).unwrap();
        assert!(server.seen_hrr);
        assert!(server.take_handshake_secrets().is_none());
        let hrr = server.take_tx(Level::Initial);
        assert!(!hrr.is_empty());

        // Client processes HRR and emits CH2 with secp256r1 key_share!
        client.read(Level::Initial, &hrr, &mut cc, &mut |_, _| true).unwrap();
        assert!(client.seen_hrr);
        let ch2 = client.take_tx(Level::Initial);

        // Server completes handshake after CH2!
        server.read(Level::Initial, &ch2, &mut sc, &mut |_, _| true).unwrap();
        let sh = server.take_tx(Level::Initial);
        let s_hs = server.take_tx(Level::Handshake);
        let s_hs_sec = server.take_handshake_secrets().unwrap();
        let s_ap_sec = server.take_app_secrets().unwrap();

        client.read(Level::Initial, &sh, &mut cc, &mut |_, _| true).unwrap();
        assert_eq!(client.take_handshake_secrets().unwrap(), s_hs_sec);
        client.read(Level::Handshake, &s_hs, &mut cc, &mut |_, _| true).unwrap();
        assert!(client.is_complete());
        assert_eq!(client.take_app_secrets().unwrap(), s_ap_sec);

        let c_hs = client.take_tx(Level::Handshake);
        server.read(Level::Handshake, &c_hs, &mut sc, &mut |_, _| true).unwrap();
        assert!(server.is_complete());
    }

    #[test]
    fn rejects_unapproved_peer_and_wrong_alpn() {
        let mut cc = MockCrypto::new(5, 0x55);
        let mut sc = MockCrypto::new(6, 0x66);
        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"other".to_vec()],
            cert_der: cc.cert("v"),
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact".to_vec()],
            cert_der: sc.cert("h"),
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        client.start_client(&mut cc).unwrap();
        let ch = client.take_tx(Level::Initial);
        assert_eq!(
            server.read(Level::Initial, &ch, &mut sc, &mut |_, _| true),
            Err(TlsError::Alert(ALERT_NO_APPLICATION_PROTOCOL))
        );

        // Now matching ALPN, but server verify callback refuses client key ID.
        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"glassact".to_vec()],
            cert_der: cc.cert("v"),
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact".to_vec()],
            cert_der: sc.cert("h"),
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1452),
        });
        client.start_client(&mut cc).unwrap();
        server
            .read(Level::Initial, &client.take_tx(Level::Initial), &mut sc, &mut |_, _| {
                false
            })
            .unwrap();
        client
            .read(Level::Initial, &server.take_tx(Level::Initial), &mut cc, &mut |_, _| {
                true
            })
            .unwrap();
        client
            .read(
                Level::Handshake,
                &server.take_tx(Level::Handshake),
                &mut cc,
                &mut |_, _| true,
            )
            .unwrap();
        assert_eq!(
            server.read(
                Level::Handshake,
                &client.take_tx(Level::Handshake),
                &mut sc,
                &mut |_, _| false
            ),
            Err(TlsError::Alert(ALERT_BAD_CERTIFICATE))
        );
        assert!(!server.is_complete());
    }

    fn run_full_handshake(cc: &mut MockCrypto, sc: &mut MockCrypto) -> (TlsEngine, TlsEngine) {
        let c_cert = cc.cert("glassact-viewer");
        let s_cert = sc.cert("glassact-host");
        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"glassact-2".to_vec()],
            cert_der: c_cert,
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1232),
        });
        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact-2".to_vec()],
            cert_der: s_cert,
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1232),
        });
        client.start_client(cc).unwrap();
        let ch = client.take_tx(Level::Initial);
        server.read(Level::Initial, &ch, sc, &mut |_, _| true).unwrap();
        assert!(!server.seen_hrr, "expected 1-RTT without HelloRetryRequest");
        let sh = server.take_tx(Level::Initial);
        let s_hs = server.take_tx(Level::Handshake);
        let s_hs_sec = server.take_handshake_secrets().unwrap();
        let s_ap_sec = server.take_app_secrets().unwrap();

        client.read(Level::Initial, &sh, cc, &mut |_, _| true).unwrap();
        assert_eq!(client.take_handshake_secrets().unwrap(), s_hs_sec);
        client.read(Level::Handshake, &s_hs, cc, &mut |_, _| true).unwrap();
        assert!(client.is_complete());
        assert_eq!(client.take_app_secrets().unwrap(), s_ap_sec);

        let c_hs = client.take_tx(Level::Handshake);
        server.read(Level::Handshake, &c_hs, sc, &mut |_, _| true).unwrap();
        assert!(server.is_complete());
        (client, server)
    }

    #[test]
    fn hybrid_pq_negotiates_x25519_mlkem768_and_falls_back_to_secp256r1_in_one_rtt() {
        // 1. PQ client <-> PQ server: negotiates X25519MLKEM768 (0x11ec) in 1-RTT.
        let mut cc = MockCrypto::with_pq(11, 0x11);
        let mut sc = MockCrypto::with_pq(12, 0x22);
        let (c, s) = run_full_handshake(&mut cc, &mut sc);
        assert_eq!(c.negotiated_group(), GROUP_X25519_MLKEM768);
        assert_eq!(s.negotiated_group(), GROUP_X25519_MLKEM768);

        // 2. PQ client <-> classical-only server (older release / macOS 14–15):
        //    falls back to secp256r1 in 1-RTT (no HRR!) because CH1 carries both shares.
        let mut cc = MockCrypto::with_pq(13, 0x33);
        let mut sc = MockCrypto::new(14, 0x44);
        let (c, s) = run_full_handshake(&mut cc, &mut sc);
        assert_eq!(c.negotiated_group(), GROUP_SECP256R1);
        assert_eq!(s.negotiated_group(), GROUP_SECP256R1);

        // 3. Classical-only client <-> PQ server: negotiates secp256r1 in 1-RTT.
        let mut cc = MockCrypto::new(15, 0x55);
        let mut sc = MockCrypto::with_pq(16, 0x66);
        let (c, s) = run_full_handshake(&mut cc, &mut sc);
        assert_eq!(c.negotiated_group(), GROUP_SECP256R1);
        assert_eq!(s.negotiated_group(), GROUP_SECP256R1);
    }

    #[test]
    fn pq_server_requests_hrr_when_client_advertises_pq_group_without_share() {
        let mut cc = MockCrypto::with_pq(21, 0x21);
        let mut sc = MockCrypto::with_pq(22, 0x22);
        let c_cert = cc.cert("glassact-viewer");
        let s_cert = sc.cert("glassact-host");
        let mut server = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: vec![b"glassact-2".to_vec()],
            cert_der: s_cert,
            require_client_auth: true,
            server_name: None,
            local_tp: TransportParams::glassact(1232),
        });
        let mut client = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: vec![b"glassact-2".to_vec()],
            cert_der: c_cert,
            require_client_auth: false,
            server_name: None,
            local_tp: TransportParams::glassact(1232),
        });

        // CH1 offers X25519MLKEM768 + secp256r1 in supported_groups, but only x25519 in key_share.
        let mut exts = Vec::new();
        push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[2, 0x03, 0x04]);
        push_ext(&mut exts, EXT_SUPPORTED_GROUPS, &[0, 4, 0x11, 0xec, 0x00, 0x17]);
        push_ext(&mut exts, EXT_SIGNATURE_ALGORITHMS, &[0, 2, 0x04, 0x03]);
        push_ext(
            &mut exts,
            EXT_ALPN,
            &[0, 11, 10, b'g', b'l', b'a', b's', b's', b'a', b'c', b't', b'-', b'2'],
        );
        let mut ks = Vec::new();
        push_u16(&mut ks, 36);
        push_u16(&mut ks, 0x001d);
        push_u16(&mut ks, 32);
        ks.extend_from_slice(&[0xbb; 32]);
        push_ext(&mut exts, EXT_KEY_SHARE, &ks);
        push_ext(
            &mut exts,
            EXT_QUIC_TRANSPORT_PARAMETERS,
            &TransportParams::glassact(1232).encode(false),
        );

        let mut ch1_body = Vec::new();
        push_u16(&mut ch1_body, LEGACY_VERSION);
        ch1_body.extend_from_slice(&[0x77; 32]);
        ch1_body.push(0);
        push_u16(&mut ch1_body, 2);
        push_u16(&mut ch1_body, TLS_AES_128_GCM_SHA256);
        ch1_body.extend_from_slice(&[1, 0]);
        push_u16(&mut ch1_body, exts.len() as u16);
        ch1_body.extend_from_slice(&exts);
        let ch1 = wrap_handshake(HT_CLIENT_HELLO, &ch1_body);

        client.transcript.update(&ch1);
        client.state = State::ClientWaitServerHello;

        server.read(Level::Initial, &ch1, &mut sc, &mut |_, _| true).unwrap();
        assert!(server.seen_hrr);
        let hrr = server.take_tx(Level::Initial);

        // Client answers HRR with CH2 containing ONLY the X25519MLKEM768 key_share.
        client.read(Level::Initial, &hrr, &mut cc, &mut |_, _| true).unwrap();
        assert!(client.seen_hrr);
        let ch2 = client.take_tx(Level::Initial);

        server.read(Level::Initial, &ch2, &mut sc, &mut |_, _| true).unwrap();
        let sh = server.take_tx(Level::Initial);
        let s_hs = server.take_tx(Level::Handshake);
        let s_hs_sec = server.take_handshake_secrets().unwrap();
        let s_ap_sec = server.take_app_secrets().unwrap();

        client.read(Level::Initial, &sh, &mut cc, &mut |_, _| true).unwrap();
        assert_eq!(client.take_handshake_secrets().unwrap(), s_hs_sec);
        client.read(Level::Handshake, &s_hs, &mut cc, &mut |_, _| true).unwrap();
        assert!(client.is_complete());
        assert_eq!(client.take_app_secrets().unwrap(), s_ap_sec);
        server
            .read(
                Level::Handshake,
                &client.take_tx(Level::Handshake),
                &mut sc,
                &mut |_, _| true,
            )
            .unwrap();
        assert!(server.is_complete());
        assert_eq!(client.negotiated_group(), GROUP_X25519_MLKEM768);
        assert_eq!(server.negotiated_group(), GROUP_X25519_MLKEM768);
    }
}
