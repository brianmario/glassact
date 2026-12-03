//! End-to-end QUIC v1 handshake, loss recovery, flow control, and key-update tests using real
//! macOS `Security.framework` P-256 ECDH & ECDSA (`AppleCrypto`).

#![cfg(target_os = "macos")]

use crate::apple_crypto::AppleCrypto;
use crate::conn::{ClientConfig, CloseReason, Connection, ServerConfig, StreamPriority};
use crate::recovery::DeliveryRate;
use crate::transport_params::TransportParams;
use std::collections::VecDeque;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

struct Pair {
    client: Connection<DeliveryRate>,
    server: Connection<DeliveryRate>,
    c2s: VecDeque<(u64, Vec<u8>)>,
    s2c: VecDeque<(u64, Vec<u8>)>,
    now: u64,
    delay_us: u64,
    loss_pct: u64,
    reorder_pct: u64,
    rng: Rng,
    c_key_id: [u8; 32],
    s_key_id: [u8; 32],
}

impl Pair {
    fn new(
        client_tp: TransportParams,
        server_tp: TransportParams,
        client_alpns: Vec<Vec<u8>>,
        server_alpns: Vec<Vec<u8>>,
        server_accepts_client: bool,
        client_accepts_server: bool,
    ) -> Self {
        let c_crypto = AppleCrypto::generate("glassact-viewer").unwrap();
        let s_crypto = AppleCrypto::generate("glassact-host").unwrap();
        let c_key_id = c_crypto.key_id();
        let s_key_id = s_crypto.key_id();
        let c_cert = c_crypto.cert_der().to_vec();
        let s_cert = s_crypto.cert_der().to_vec();

        let client = Connection::client(
            ClientConfig {
                alpns: client_alpns,
                cert_der: c_cert,
                server_name: None,
                max_packet: 1452,
                transport_params: client_tp,
            },
            DeliveryRate::new(1452),
            Box::new(c_crypto),
            Box::new(move |peer, _| client_accepts_server && peer.key_id == s_key_id),
        )
        .unwrap();

        let server = Connection::server(
            ServerConfig {
                alpns: server_alpns,
                cert_der: s_cert,
                require_client_auth: true,
                max_packet: 1452,
                transport_params: server_tp,
            },
            DeliveryRate::new(1452),
            Box::new(s_crypto),
            Box::new(move |peer, _| server_accepts_client && peer.key_id == c_key_id),
        )
        .unwrap();

        Pair {
            client,
            server,
            c2s: VecDeque::new(),
            s2c: VecDeque::new(),
            now: 0,
            delay_us: 10_000,
            loss_pct: 0,
            reorder_pct: 0,
            rng: Rng(42),
            c_key_id,
            s_key_id,
        }
    }

    fn enqueue(&mut self, to_server: bool, pkt: Vec<u8>) {
        if self.loss_pct > 0 && (self.rng.next() % 100) < self.loss_pct {
            return;
        }
        let extra = if self.reorder_pct > 0 && (self.rng.next() % 100) < self.reorder_pct {
            self.delay_us / 2
        } else {
            0
        };
        let at = self.now + self.delay_us + extra;
        let q = if to_server { &mut self.c2s } else { &mut self.s2c };
        // Keep queue ordered by delivery time so reordering actually swaps packet arrival order.
        let pos = q.iter().position(|(t, _)| *t > at).unwrap_or(q.len());
        q.insert(pos, (at, pkt));
    }

    /// Drives the virtual network until `stop` returns true or `max_us` elapses.
    fn drive(&mut self, max_us: u64, mut stop: impl FnMut(&mut Self) -> bool) {
        let end = self.now + max_us;
        let mut buf = [0u8; 2048];
        while self.now <= end {
            while let Some(n) = self.client.poll_transmit(self.now, &mut buf) {
                self.enqueue(true, buf[..n].to_vec());
            }
            while let Some(n) = self.server.poll_transmit(self.now, &mut buf) {
                self.enqueue(false, buf[..n].to_vec());
            }
            while self.c2s.front().is_some_and(|(t, _)| *t <= self.now) {
                let (_, mut pkt) = self.c2s.pop_front().unwrap();
                self.server.recv(self.now, &mut pkt);
            }
            while self.s2c.front().is_some_and(|(t, _)| *t <= self.now) {
                let (_, mut pkt) = self.s2c.pop_front().unwrap();
                self.client.recv(self.now, &mut pkt);
            }
            if self.client.timeout().is_some_and(|t| t <= self.now) {
                self.client.on_timeout(self.now);
            }
            if self.server.timeout().is_some_and(|t| t <= self.now) {
                self.server.on_timeout(self.now);
            }
            while let Some(n) = self.client.poll_transmit(self.now, &mut buf) {
                self.enqueue(true, buf[..n].to_vec());
            }
            while let Some(n) = self.server.poll_transmit(self.now, &mut buf) {
                self.enqueue(false, buf[..n].to_vec());
            }
            if stop(self) {
                return;
            }
            let next = [
                self.c2s.front().map(|(t, _)| *t),
                self.s2c.front().map(|(t, _)| *t),
                self.client.timeout(),
                self.server.timeout(),
            ]
            .into_iter()
            .flatten()
            .min();
            match next {
                Some(t) if t <= end => self.now = t.max(self.now + 1),
                _ => break,
            }
        }
    }
}

#[test]
fn mutual_tls_handshake_streams_datagrams_and_key_updates() {
    let mut p = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    p.drive(2_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p.client.is_established() && p.client.is_confirmed());
    assert!(p.server.is_established() && p.server.is_confirmed());
    assert_eq!(p.client.negotiated_alpn(), Some(&b"glassact"[..]));
    assert_eq!(p.server.negotiated_alpn(), Some(&b"glassact"[..]));
    assert_eq!(p.client.peer_cert().unwrap().key_id, p.s_key_id);
    assert_eq!(p.server.peer_cert().unwrap().key_id, p.c_key_id);
    assert_eq!(p.client.peer_cert().unwrap().common_name, "glassact-host");
    assert_eq!(p.server.peer_cert().unwrap().common_name, "glassact-viewer");

    // Host opens control stream (1) and video stream (5); exchange messages & datagrams both ways.
    let ctl = p.server.open_stream(true, StreamPriority::Control).unwrap();
    assert_eq!(ctl, 1);
    p.server.stream_write(ctl, b"HELLO\n");
    let vid = p.server.open_stream(true, StreamPriority::Normal).unwrap();
    assert_eq!(vid, 5);
    p.server.stream_write(vid, b"Vvideo-payload");
    assert!(p.server.send_datagram(p.now, b"host-tile-0"));

    p.drive(200_000, |p| {
        p.client.stream_readable(ctl) == b"HELLO\n" && p.client.stream_readable(vid) == b"Vvideo-payload"
    });
    assert_eq!(p.client.stream_readable(ctl), b"HELLO\n");
    p.client.stream_consume(ctl, 6);
    assert_eq!(p.client.stream_readable(vid), b"Vvideo-payload");
    p.client.stream_consume(vid, 14);
    let mut dg_buf = [0u8; 64];
    let n = p.client.recv_datagram(&mut dg_buf).unwrap();
    assert_eq!(&dg_buf[..n], b"host-tile-0");

    // Client replies on stream 1 and sends a datagram back.
    p.client.stream_write(ctl, b"HELLO_OK\n");
    assert!(p.client.send_datagram(p.now, b"viewer-ack-0"));
    p.drive(200_000, |p| p.server.stream_readable(ctl) == b"HELLO_OK\n");
    assert_eq!(p.server.stream_readable(ctl), b"HELLO_OK\n");
    p.server.stream_consume(ctl, 9);
    let n = p.server.recv_datagram(&mut dg_buf).unwrap();
    assert_eq!(&dg_buf[..n], b"viewer-ack-0");

    // Explicit key update from server, then from client!
    assert!(p.server.initiate_key_update());
    p.server.stream_write(ctl, b"AFTER_KU_1\n");
    p.drive(200_000, |p| {
        p.client.stream_readable(ctl) == b"AFTER_KU_1\n" && p.server.key_updates_completed() == 1
    });
    assert_eq!(p.client.stream_readable(ctl), b"AFTER_KU_1\n");
    p.client.stream_consume(ctl, 11);
    assert_eq!(p.client.key_updates_completed(), 1);
    assert_eq!(p.server.key_updates_completed(), 1);
    assert!(p.client.tx_key_phase() && p.server.tx_key_phase());

    // RFC 9001 §6.2: client sent only an ACK in phase 1 (unacknowledged), so it must wait until a
    // phase-1 packet it sends is acknowledged before initiating a second key update.
    assert!(!p.client.initiate_key_update());
    p.client.stream_write(ctl, b"ACK_KU_1\n");
    p.drive(200_000, |p| {
        p.server.stream_readable(ctl) == b"ACK_KU_1\n" && p.client.initiate_key_update()
    });
    p.server.stream_consume(ctl, 9);
    assert!(!p.client.tx_key_phase());
    p.client.stream_write(ctl, b"AFTER_KU_2\n");
    p.drive(200_000, |p| {
        p.server.stream_readable(ctl) == b"AFTER_KU_2\n" && p.client.key_updates_completed() == 2
    });
    assert_eq!(p.server.stream_readable(ctl), b"AFTER_KU_2\n");
    assert_eq!(p.client.key_updates_completed(), 2);
    assert_eq!(p.server.key_updates_completed(), 2);
    assert!(!p.client.tx_key_phase() && !p.server.tx_key_phase());

    // Clean application close.
    p.server.close(true, 0, b"goodbye");
    p.drive(100_000, |p| p.client.is_closed());
    assert_eq!(
        p.client.close_reason(),
        Some(&CloseReason::Peer {
            app: true,
            error: 0,
            reason: "goodbye".into(),
        })
    );
}

#[test]
fn handshake_and_automatic_key_updates_under_loss_and_reordering() {
    let mut p = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    p.loss_pct = 15;
    p.reorder_pct = 25;
    p.drive(10_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p.client.is_confirmed(), "client failed to confirm under 15% loss");
    assert!(p.server.is_confirmed(), "server failed to confirm under 15% loss");

    // Trigger automatic key updates every 15 packets while transferring 200 KiB under loss & reordering!
    p.server.set_key_update_after(15);
    p.loss_pct = 5;
    let payload: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
    let s = p.server.open_stream(true, StreamPriority::Normal).unwrap();
    p.server.stream_write(s, &payload);
    p.server.stream_finish(s);

    let mut received = Vec::with_capacity(payload.len());
    p.drive(10_000_000, |p| {
        let r = p.client.stream_readable(s);
        if !r.is_empty() {
            received.extend_from_slice(r);
            let n = r.len();
            p.client.stream_consume(s, n);
        }
        p.client.stream_finished(s)
    });
    assert_eq!(received, payload);
    assert!(
        p.server.key_updates_completed() >= 3 && p.client.key_updates_completed() >= 3,
        "expected >= 3 automatic key updates, got server={} client={}",
        p.server.key_updates_completed(),
        p.client.key_updates_completed()
    );
}

#[test]
fn tight_flow_control_replenishes_max_data_and_max_stream_data() {
    let mut small_tp = TransportParams::glassact(1452);
    small_tp.initial_max_data = 16 * 1024;
    small_tp.initial_max_stream_data_bidi_local = 8 * 1024;
    small_tp.initial_max_stream_data_bidi_remote = 8 * 1024;
    let mut p = Pair::new(
        small_tp.clone(),
        small_tp,
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    p.loss_pct = 5;
    p.drive(5_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p.client.is_confirmed() && p.server.is_confirmed());

    let data: Vec<u8> = (0..128 * 1024).map(|i| (i % 251) as u8).collect();
    let s = p.server.open_stream(true, StreamPriority::Normal).unwrap();
    p.server.stream_write(s, &data);
    p.server.stream_finish(s);

    let mut got = Vec::with_capacity(data.len());
    p.drive(10_000_000, |p| {
        let r = p.client.stream_readable(s);
        if !r.is_empty() {
            got.extend_from_slice(r);
            let n = r.len();
            p.client.stream_consume(s, n);
        }
        p.client.stream_finished(s)
    });
    assert_eq!(got, data);
}

#[test]
fn rejects_unapproved_viewer_and_wrong_alpn_with_crypto_error() {
    // Unapproved viewer key -> CRYPTO_ERROR bad_certificate (0x12a).
    let mut p = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        false, // server rejects viewer
        true,
    );
    p.drive(2_000_000, |p| p.client.is_closed() && p.server.is_closed());
    assert!(!p.server.is_established());
    assert_eq!(
        p.server.close_reason(),
        Some(&CloseReason::Local {
            app: false,
            error: 0x0100 + 42,
        })
    );
    assert_eq!(
        p.client.close_reason(),
        Some(&CloseReason::Peer {
            app: false,
            error: 0x0100 + 42,
            reason: "tls error".into(),
        })
    );

    // ALPN mismatch -> CRYPTO_ERROR no_application_protocol (0x178).
    let mut p2 = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"wrong-alpn".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    p2.drive(2_000_000, |p| p.client.is_closed() && p.server.is_closed());
    assert!(!p2.server.is_established() && !p2.client.is_established());
    assert_eq!(
        p2.client.close_reason(),
        Some(&CloseReason::Peer {
            app: false,
            error: 0x0100 + 120,
            reason: "tls error".into(),
        })
    );
}

#[test]
fn idle_timeout_closes_silent_connection() {
    let mut tp = TransportParams::glassact(1452);
    tp.max_idle_timeout = 500; // 500 ms
    let mut p = Pair::new(
        tp.clone(),
        tp,
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    p.drive(2_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p.client.is_confirmed());
    // Stop delivering packets; advance time past the 500 ms idle timeout (and 3 * PTO).
    p.now += 2_000_000;
    p.client.on_timeout(p.now);
    assert!(p.client.is_closed());
    assert_eq!(p.client.close_reason(), Some(&CloseReason::IdleTimeout));
}

#[test]
fn hostile_datagrams_never_panic() {
    let mut rng = Rng(0xfeed_face);
    let mut buf = vec![0u8; 1500];

    // Pre-handshake server & client fed random, truncated, and header-shaped garbage.
    let mut p = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    for i in 0..2000u64 {
        let len = (rng.next() as usize) % buf.len();
        for b in &mut buf[..len] {
            *b = rng.next() as u8;
        }
        if len > 0 && i % 3 == 0 {
            buf[0] = (buf[0] & 0x3f) | if i % 6 == 0 { 0xc0 } else { 0x40 };
        }
        let mut c = buf[..len].to_vec();
        p.server.recv(i * 100, &mut c);
        let mut c2 = buf[..len].to_vec();
        p.client.recv(i * 100, &mut c2);
    }

    // Mutate real handshake and 1-RTT packets across every byte offset.
    let mut p2 = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact".to_vec()],
        vec![b"glassact".to_vec()],
        true,
        true,
    );
    let mut out = [0u8; 2048];
    let n = p2.client.poll_transmit(0, &mut out).unwrap();
    let ch_pkt = out[..n].to_vec();
    for cut in [0, 1, 5, 10, 30, 100, 1199] {
        let mut trunc = ch_pkt[..cut.min(ch_pkt.len())].to_vec();
        p2.server.recv(1000, &mut trunc);
    }
    for flip in (0..ch_pkt.len()).step_by(17) {
        let mut bad = ch_pkt.clone();
        bad[flip] ^= 0x5a;
        p2.server.recv(2000, &mut bad);
    }
    // After surviving all hostile packets, the real handshake must still succeed!
    let mut real = ch_pkt;
    p2.server.recv(3000, &mut real);
    p2.now = 3000;
    p2.drive(2_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p2.client.is_confirmed() && p2.server.is_confirmed());

    // Now feed 1,000 hostile packets to the established 1-RTT connection.
    for i in 0..1000u64 {
        let len = (rng.next() as usize) % 256;
        for b in &mut buf[..len] {
            *b = rng.next() as u8;
        }
        let mut c = buf[..len].to_vec();
        p2.server.recv(p2.now + i, &mut c);
        let mut c2 = buf[..len].to_vec();
        p2.client.recv(p2.now + i, &mut c2);
    }
    // Connection remains healthy and can still exchange data after forged packets.
    let ctl = p2.server.open_stream(true, StreamPriority::Control).unwrap();
    p2.server.stream_write(ctl, b"STILL_ALIVE");
    p2.drive(200_000, |p| p.client.stream_readable(ctl) == b"STILL_ALIVE");
    assert_eq!(p2.client.stream_readable(ctl), b"STILL_ALIVE");
}

#[test]
fn stream_reset_notifies_peer_and_clears_backlog() {
    let mut p = Pair::new(
        TransportParams::glassact(1452),
        TransportParams::glassact(1452),
        vec![b"glassact-2".to_vec()],
        vec![b"glassact-2".to_vec()],
        true,
        true,
    );
    p.drive(2_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
    assert!(p.client.is_confirmed());

    let vid = p.server.open_stream(false, StreamPriority::Normal).unwrap();
    let payload = vec![0x56u8; 32 * 1024];
    p.server.stream_write(vid, &payload);
    assert_eq!(p.server.stream_unacked(vid), payload.len() as u64);

    // Send a few packets, then abruptly reset the stream before it finishes.
    p.drive(20_000, |p| !p.client.stream_readable(vid).is_empty());
    p.server.stream_reset(vid, 0x01);
    assert_eq!(p.server.stream_unacked(vid), 0);

    // Drive with loss so RESET_STREAM retransmission is also exercised.
    p.loss_pct = 20;
    p.drive(2_000_000, |p| p.client.stream_was_reset(vid));
    assert!(p.client.stream_was_reset(vid));
    assert!(p.client.stream_finished(vid));
    assert!(p.client.active_recv_streams().contains(&vid));

    // A replacement video stream on the same connection works normally.
    let vid2 = p.server.open_stream(false, StreamPriority::Normal).unwrap();
    assert_ne!(vid2, vid);
    p.server.stream_write(vid2, b"VNEW");
    p.drive(1_000_000, |p| p.client.stream_readable(vid2) == b"VNEW");
    assert_eq!(p.client.stream_readable(vid2), b"VNEW");
    assert!(!p.client.stream_was_reset(vid2));
}

#[test]
fn peek_dcid_parses_long_and_short_headers() {
    use crate::conn::{CID_LEN, peek_dcid};

    // Valid QUIC v1 Initial long header.
    let mut init = vec![0xc0, 0x00, 0x00, 0x00, 0x01, 8];
    init.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    init.extend_from_slice(&[0; 20]);
    let (cid, is_init) = peek_dcid(&init, CID_LEN).unwrap();
    assert_eq!(cid.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(is_init);

    // Handshake long header (type = 2 -> bits 0x20): valid DCID, not Initial.
    let mut hs = init.clone();
    hs[0] = 0xe0;
    let (cid, is_init) = peek_dcid(&hs, CID_LEN).unwrap();
    assert_eq!(cid.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(!is_init);

    // Wrong QUIC version (v2): still parses DCID, not v1 Initial.
    let mut v2 = init.clone();
    v2[4] = 0x02;
    let (_, is_init) = peek_dcid(&v2, CID_LEN).unwrap();
    assert!(!is_init);

    // Valid 1-RTT short header.
    let short = [0x43, 9, 8, 7, 6, 5, 4, 3, 2, 0, 0, 0, 0];
    let (cid, is_init) = peek_dcid(&short, CID_LEN).unwrap();
    assert_eq!(cid.as_slice(), &[9, 8, 7, 6, 5, 4, 3, 2]);
    assert!(!is_init);

    // Invalid: missing fixed bit, empty, truncated, or oversized CID length.
    assert!(peek_dcid(&[], CID_LEN).is_none());
    assert!(peek_dcid(&[0x00; 20], CID_LEN).is_none());
    assert!(peek_dcid(&[0x80; 20], CID_LEN).is_none());
    assert!(peek_dcid(&[0x40, 1, 2, 3], CID_LEN).is_none());
    let bad_len = [
        0xc0, 0, 0, 0, 1, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert!(peek_dcid(&bad_len, CID_LEN).is_none());
}

/// Wraps `AppleCrypto` with a deterministic toy `X25519MLKEM768` provider of exact wire sizes
/// (1216 B client share, 1120 B server share, 64 B shared secret) to exercise multi-packet QUIC
/// Initial fragmentation, reassembly, loss recovery, and RFC 9000 §14.1 padding end to end.
struct PqWrappedCrypto {
    inner: AppleCrypto,
    id: u8,
    eph: u8,
}

impl crate::tls::Crypto for PqWrappedCrypto {
    fn random(&mut self, out: &mut [u8]) {
        self.inner.random(out);
    }
    fn ecdh_generate(&mut self) -> Result<[u8; 65], crate::tls::CryptoError> {
        self.inner.ecdh_generate()
    }
    fn ecdh_agree(&mut self, peer_public: &[u8; 65]) -> Result<[u8; 32], crate::tls::CryptoError> {
        self.inner.ecdh_agree(peer_public)
    }
    fn sign(&mut self, message: &[u8]) -> Result<Vec<u8>, crate::tls::CryptoError> {
        self.inner.sign(message)
    }
    fn verify(&mut self, public_key: &[u8; 65], message: &[u8], signature: &[u8]) -> bool {
        self.inner.verify(public_key, message, signature)
    }
    fn supports_x25519_mlkem768(&self) -> bool {
        true
    }
    fn pq_client_generate(
        &mut self,
        share_out: &mut [u8; crate::tls::X25519_MLKEM768_CLIENT_SHARE_LEN],
    ) -> Result<(), crate::tls::CryptoError> {
        self.eph = self.eph.wrapping_add(1);
        let tag = self.id ^ self.eph;
        share_out[..1184].fill(tag);
        share_out[1184..].fill(tag.wrapping_add(3));
        Ok(())
    }
    fn pq_client_decapsulate(
        &mut self,
        server_share: &[u8; crate::tls::X25519_MLKEM768_SERVER_SHARE_LEN],
        secret_out: &mut [u8; crate::tls::X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), crate::tls::CryptoError> {
        let my = self.id ^ self.eph;
        let mut h = crate::crypto::sha256::Sha256::new();
        h.update(&[my]);
        h.update(&server_share[..1088]);
        secret_out[..32].copy_from_slice(&h.finish());
        for (i, b) in secret_out[32..].iter_mut().enumerate() {
            *b = my.wrapping_add(3) ^ server_share[1088 + i];
        }
        Ok(())
    }
    fn pq_server_encapsulate(
        &mut self,
        client_share: &[u8; crate::tls::X25519_MLKEM768_CLIENT_SHARE_LEN],
        share_out: &mut [u8; crate::tls::X25519_MLKEM768_SERVER_SHARE_LEN],
        secret_out: &mut [u8; crate::tls::X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), crate::tls::CryptoError> {
        self.eph = self.eph.wrapping_add(1);
        let srv = self.id ^ self.eph;
        share_out[..1088].fill(srv);
        share_out[1088..].fill(srv.wrapping_add(3));
        let mut h = crate::crypto::sha256::Sha256::new();
        h.update(&[client_share[0]]);
        h.update(&share_out[..1088]);
        secret_out[..32].copy_from_slice(&h.finish());
        for (i, b) in secret_out[32..].iter_mut().enumerate() {
            *b = srv.wrapping_add(3) ^ client_share[1184 + i];
        }
        Ok(())
    }
}

#[test]
fn pq_multi_packet_initial_handshake_survives_loss_and_reordering() {
    use crate::tls::GROUP_X25519_MLKEM768;

    for (loss, reorder, seed) in [(0, 0, 1), (15, 20, 7), (20, 30, 99)] {
        let c_inner = AppleCrypto::generate("glassact-viewer").unwrap();
        let s_inner = AppleCrypto::generate("glassact-host").unwrap();
        let c_key_id = c_inner.key_id();
        let s_key_id = s_inner.key_id();
        let c_cert = c_inner.cert_der().to_vec();
        let s_cert = s_inner.cert_der().to_vec();

        // Use Glass Act's conservative 1232 B max_packet so both ClientHello (~1470 B) and
        // ServerHello (~1210 B) span multiple QUIC Initial packets!
        let max_packet = 1232;
        let client = Connection::client(
            ClientConfig {
                alpns: vec![b"glassact-2".to_vec()],
                cert_der: c_cert,
                server_name: None,
                max_packet,
                transport_params: TransportParams::glassact(max_packet as u64),
            },
            DeliveryRate::new(max_packet as u64),
            Box::new(PqWrappedCrypto {
                inner: c_inner,
                id: 0x31,
                eph: 0,
            }),
            Box::new(move |peer, _| peer.key_id == s_key_id),
        )
        .unwrap();

        let server = Connection::server(
            ServerConfig {
                alpns: vec![b"glassact-2".to_vec()],
                cert_der: s_cert,
                require_client_auth: true,
                max_packet,
                transport_params: TransportParams::glassact(max_packet as u64),
            },
            DeliveryRate::new(max_packet as u64),
            Box::new(PqWrappedCrypto {
                inner: s_inner,
                id: 0x62,
                eph: 0,
            }),
            Box::new(move |peer, _| peer.key_id == c_key_id),
        )
        .unwrap();

        let mut p = Pair {
            client,
            server,
            c2s: VecDeque::new(),
            s2c: VecDeque::new(),
            now: 0,
            delay_us: 10_000,
            loss_pct: loss,
            reorder_pct: reorder,
            rng: Rng(seed),
            c_key_id,
            s_key_id,
        };
        p.drive(15_000_000, |p| p.client.is_confirmed() && p.server.is_confirmed());
        assert!(
            p.client.is_confirmed(),
            "PQ client failed to confirm (loss={loss}, reorder={reorder})"
        );
        assert!(
            p.server.is_confirmed(),
            "PQ server failed to confirm (loss={loss}, reorder={reorder})"
        );
        assert_eq!(p.client.negotiated_group(), GROUP_X25519_MLKEM768);
        assert_eq!(p.server.negotiated_group(), GROUP_X25519_MLKEM768);

        // Verify post-handshake 1-RTT stream traffic flows cleanly under the 64-byte PQ secret.
        let sid = p.server.open_stream(true, StreamPriority::Control).unwrap();
        p.server.stream_write(sid, b"pq-hello");
        p.drive(5_000_000, |p| p.client.stream_readable(sid) == b"pq-hello");
        assert_eq!(p.client.stream_readable(sid), b"pq-hello");
    }
}
