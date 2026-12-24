//! A QUIC v1 connection (RFC 9000/9001/9002/9221), sans-IO with an injected microsecond clock:
//! packets in through `recv`, packets out through `poll_transmit`, timers through `timeout` /
//! `on_timeout`.
//!
//! Supports full TLS 1.3 mutual-auth handshakes over Initial / Handshake / 1-RTT spaces (Gate 4),
//! RFC 9001 §6 key updates, flow control and multi-stream multiplexing, as well as a pre-keyed
//! 1-RTT mode (`with_controller`, feature `sim`) for the Gate 2/3 simulator and relay benchmarks.
//!
//! Sending order on 1-RTT is control streams, then normal/video streams, then datagrams:
//! - Datagrams and normal streams fill the congestion window up to `reserve` short of it; control
//!   streams may use all of it, so a full window of pixels never queues control behind it.
//! - A datagram that doesn't fit the window within `dg_max_wait_us` is dropped, not queued.
//! - Datagrams aren't retransmitted (RFC 9221 §5.2).

use crate::crypto::aes::NoHardware;
use crate::frame::{self, Frame, Malformed, Reader, Writer};
use crate::protect::{self, AppKeys, PacketKey, Unprotect};
use crate::ranges::RangeSet;
use crate::recovery::{Chunk, Controller, Events, MAX_CHUNKS, NewReno, Recovery, STREAM_CRYPTO, SentPacket, Space};
use crate::stream::{RecvStream, SendStream, StreamError};
use crate::tls::{Crypto, Level, Role, TlsConfig, TlsEngine, TlsError};
use crate::transport_params::{Cid, TransportParams};
use crate::x509::PeerCert;

pub const CID_LEN: usize = 8;
pub const PN_LEN: usize = 4;
pub const HEADER_LEN: usize = 1 + CID_LEN + PN_LEN;
pub const TAG_LEN: usize = 16;
pub const MAX_DATAGRAM: usize = 1400;
const MIN_INITIAL_UDP: usize = 1200;

/// Legacy Gate 2/3 fixed stream IDs (Host-initiated bidirectional control, Host-initiated uni video).
pub const CONTROL: u64 = 1;
pub const VIDEO: u64 = 3;

/// QUIC v1 transport error codes (RFC 9000 §20.1).
pub const ERR_NO_ERROR: u64 = 0x00;
pub const ERR_INTERNAL: u64 = 0x01;
pub const ERR_FLOW_CONTROL: u64 = 0x03;
pub const ERR_STREAM_LIMIT: u64 = 0x04;
pub const ERR_STREAM_STATE: u64 = 0x05;
pub const ERR_FINAL_SIZE: u64 = 0x06;
pub const ERR_FRAME_ENCODING: u64 = 0x07;
pub const ERR_TRANSPORT_PARAM: u64 = 0x08;
pub const ERR_CONNECTION_ID_LIMIT: u64 = 0x09;
pub const ERR_PROTOCOL_VIOLATION: u64 = 0x0a;
pub const ERR_AEAD_LIMIT_REACHED: u64 = 0x0f;

/// ACK every this many ack-eliciting 1-RTT packets (RFC 9000 §13.2.2), or after `ACK_DELAY_US`;
/// control-stream data and gaps (and all Initial/Handshake packets) are acknowledged at once.
pub const ACK_EVERY: u32 = 2;
pub const ACK_DELAY_US: u64 = 5_000;
/// Advertised max_ack_delay: what a peer adds to its PTO for our delayed ACKs.
pub const MAX_ACK_DELAY_US: u64 = 25_000;
const LOCAL_ACK_DELAY_EXPONENT: u32 = 3;
/// The ACK frame carries at most this many ranges; older ones are forgotten.
const ACK_RANGES: usize = 32;
const DGRAM_QUEUE: usize = 512;
const AUDIO_QUEUE: usize = 8;
const AUDIO_MAX_WAIT_US: u64 = 20_000;

/// Fixed 1-RTT keys for Gate 2/3 pre-keyed tests (`feature = "sim"`).
pub struct Keys {
    pub tx: PacketKey,
    pub rx: PacketKey,
    pub tx_cid: [u8; CID_LEN],
    pub rx_cid: [u8; CID_LEN],
}

pub type PeerVerifyFn = Box<dyn FnMut(&PeerCert, &[u8]) -> bool + Send>;

pub struct ClientConfig {
    pub alpns: Vec<Vec<u8>>,
    pub cert_der: Vec<u8>,
    pub server_name: Option<String>,
    pub max_packet: usize,
    pub transport_params: TransportParams,
}

pub struct ServerConfig {
    pub alpns: Vec<Vec<u8>>,
    pub cert_der: Vec<u8>,
    pub require_client_auth: bool,
    pub max_packet: usize,
    pub transport_params: TransportParams,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamPriority {
    /// Control stream: bypasses congestion-window reserve and is ACKed immediately.
    Control,
    /// Video / bulk stream: respects the reserve kept free for control.
    Normal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CloseReason {
    Local { app: bool, error: u64 },
    Peer { app: bool, error: u64, reason: String },
    IdleTimeout,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_dropped: u64,
    pub datagrams_sent: u64,
    pub datagrams_dropped_send: u64,
    pub datagrams_lost: u64,
    pub datagrams_received: u64,
    pub ptos: u64,
}

/// A ring of fixed-size datagram buffers.
struct DgRing {
    bufs: Box<[[u8; MAX_DATAGRAM]]>,
    lens: Box<[u16]>,
    times: Box<[u64]>,
    head: usize,
    len: usize,
    queued_bytes: usize,
}

impl DgRing {
    fn new(n: usize) -> Self {
        DgRing {
            bufs: vec![[0; MAX_DATAGRAM]; n].into_boxed_slice(),
            lens: vec![0; n].into_boxed_slice(),
            times: vec![0; n].into_boxed_slice(),
            head: 0,
            len: 0,
            queued_bytes: 0,
        }
    }

    fn push(&mut self, now: u64, d: &[u8]) -> bool {
        if self.len == self.bufs.len() || d.len() > MAX_DATAGRAM {
            return false;
        }
        let i = (self.head + self.len) % self.bufs.len();
        self.bufs[i][..d.len()].copy_from_slice(d);
        self.lens[i] = d.len() as u16;
        self.times[i] = now;
        self.len += 1;
        self.queued_bytes += d.len() + 32;
        true
    }

    fn front(&self) -> Option<(&[u8], u64)> {
        (self.len > 0).then(|| {
            (
                &self.bufs[self.head][..self.lens[self.head] as usize],
                self.times[self.head],
            )
        })
    }

    fn pop(&mut self) {
        let sz = self.lens[self.head] as usize + 32;
        self.queued_bytes = self.queued_bytes.saturating_sub(sz);
        self.head = (self.head + 1) % self.bufs.len();
        self.len -= 1;
    }
}

struct SpaceState {
    rx_pns: RangeSet,
    largest_rx: Option<u64>,
    largest_rx_time: u64,
    ack_pending: u32,
    ack_now: bool,
    ack_deadline: Option<u64>,
    crypto_send: SendStream,
    crypto_recv: RecvStream,
    probes: u8,
}

impl SpaceState {
    fn new(ack_cap: usize) -> Self {
        SpaceState {
            rx_pns: RangeSet::with_capacity(ack_cap),
            largest_rx: None,
            largest_rx_time: 0,
            ack_pending: 0,
            ack_now: false,
            ack_deadline: None,
            crypto_send: SendStream::default(),
            crypto_recv: RecvStream::default(),
            probes: 0,
        }
    }

    fn clear_handshake(&mut self) {
        self.rx_pns.clear();
        self.ack_pending = 0;
        self.ack_now = false;
        self.ack_deadline = None;
        self.crypto_send = SendStream::default();
        self.crypto_recv = RecvStream::default();
        self.probes = 0;
    }
}

struct StreamEntry {
    id: u64,
    priority: StreamPriority,
    send: SendStream,
    recv: RecvStream,
    send_max: u64,
    recv_max: u64,
    acked_recv_max: u64,
    recv_window: u64,
    send_max_stream_data: bool,
    reset_params: Option<(u64, u64)>,
    send_reset: bool,
    reset_acked: bool,
    recv_closed_counted: bool,
    recv_end_notified: bool,
}

struct HandshakeCtx {
    tls: TlsEngine,
    /// Released once the handshake completes so ephemeral ECDH keys don't linger.
    crypto: Option<Box<dyn Crypto + Send>>,
    verify_peer: Option<PeerVerifyFn>,
}

struct CloseFrame {
    app: bool,
    error: u64,
    frame_type: u64,
    reason: Vec<u8>,
    space: Space,
    sent: bool,
}

pub struct Connection<C = NewReno> {
    pub(crate) role: Role,
    local_cid: Cid,
    tx_cid: Cid,
    client_initial_dcid: Cid,
    peer_initial_scid: Option<Cid>,
    peer_cids: Vec<(u64, Cid)>,
    active_peer_cid_seq: u64,
    retire_cids: Vec<u64>,

    // Packet protection keys per space.
    initial_tx: Option<PacketKey>,
    initial_rx: Option<PacketKey>,
    hs_tx: Option<PacketKey>,
    hs_rx: Option<PacketKey>,
    app_keys: Option<AppKeys>,

    handshake: Option<HandshakeCtx>,
    local_tp: TransportParams,
    peer_tp: Option<TransportParams>,
    peer_tp_applied: bool,
    max_packet: usize,
    peer_max_udp: usize,
    peer_max_datagram_frame: usize,
    peer_ack_delay_exponent: u32,

    // Server anti-amplification (RFC 9000 §8.1).
    addr_validated: bool,
    bytes_rx_unvalidated: u64,
    bytes_tx_unvalidated: u64,

    pub rec: Recovery<C>,
    spaces: [SpaceState; 3],

    // 1-RTT streams & flow control.
    streams: Vec<StreamEntry>,
    next_local_bidi: u64,
    next_local_uni: u64,
    data_sent: u64,
    peer_max_data: u64,
    data_recvd: u64,
    data_consumed: u64,
    local_max_data: u64,
    acked_max_data: u64,
    local_data_window: u64,
    send_max_data: bool,
    peer_initial_max_streams_bidi: u64,
    peer_max_streams_bidi: u64,
    peer_max_streams_uni: u64,
    local_max_streams_bidi: u64,
    acked_max_streams_bidi: u64,
    send_max_streams_bidi: bool,
    local_max_streams_uni: u64,

    dg_out: DgRing,
    audio_out: DgRing,
    dg_in: DgRing,
    path_response: Option<[u8; 8]>,
    send_handshake_done: bool,
    handshake_done_acked: bool,
    ping_pending: bool,
    pad_next_app_to_mtu: bool,

    // Lifecycle & idle timeout.
    established: bool,
    closing: Option<CloseFrame>,
    closed: bool,
    close_reason: Option<CloseReason>,
    last_activity: Option<u64>,

    /// When the window last held back stream data or a datagram.
    blocked_at: Option<u64>,
    /// How long a queued datagram may wait for the window before it's dropped; 0 drops at once.
    pub dg_max_wait_us: u64,
    pub stats: Stats,
}

/// Room kept free of datagrams and normal streams for control: two packets, or a quarter of a small window.
fn reserve(max_packet: usize, cwnd: u64) -> u64 {
    (2 * max_packet as u64).min(cwnd / 4)
}

fn is_client_initiated(id: u64) -> bool {
    id & 1 == 0
}

fn is_bidi(id: u64) -> bool {
    id & 2 == 0
}

fn is_locally_initiated(role: Role, id: u64) -> bool {
    match role {
        Role::Client => is_client_initiated(id),
        Role::Server => !is_client_initiated(id),
    }
}

/// Cap locally-initiated bidi streams used for video stream aborts when the peer has not
/// replenished `MAX_STREAMS_BIDI` (`v26.11.0–v26.12.7` Viewers poll at most 32 active/ended
/// streams per batch). Once the peer sends `MAX_STREAMS_BIDI` above its initial limit,
/// full dynamic credits apply.
const LEGACY_POLL_SAFE_BIDI_LIMIT: u64 = 26;

struct Ev<'a> {
    spaces: &'a mut [SpaceState; 3],
    streams: &'a mut [StreamEntry],
    stats: &'a mut Stats,
    send_handshake_done: &'a mut bool,
    handshake_done_acked: &'a mut bool,
    local_max_data: u64,
    acked_max_data: &'a mut u64,
    send_max_data: &'a mut bool,
    local_max_streams_bidi: u64,
    acked_max_streams_bidi: &'a mut u64,
    send_max_streams_bidi: &'a mut bool,
}

impl Events for Ev<'_> {
    fn acked(&mut self, space: Space, p: &SentPacket) {
        for c in p.chunks() {
            if c.stream == STREAM_CRYPTO {
                self.spaces[space as usize].crypto_send.on_acked(c.offset, c.len as u64);
            } else if let Some(s) = self.streams.iter_mut().find(|s| s.id == c.stream) {
                s.send.on_acked(c.offset, c.len as u64);
            }
        }
        if p.has_handshake_done {
            *self.handshake_done_acked = true;
            *self.send_handshake_done = false;
        }
        if p.max_data_sent > 0 {
            *self.acked_max_data = (*self.acked_max_data).max(p.max_data_sent);
        }
        if p.max_streams_bidi_sent > 0 {
            *self.acked_max_streams_bidi = (*self.acked_max_streams_bidi).max(p.max_streams_bidi_sent);
        }
        if let Some((id, max)) = p.max_stream_data_sent
            && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
        {
            s.acked_recv_max = s.acked_recv_max.max(max);
        }
        if let Some(id) = p.reset_stream_id
            && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
        {
            s.reset_acked = true;
            s.send_reset = false;
        }
    }

    fn lost(&mut self, space: Space, p: &SentPacket) {
        for c in p.chunks() {
            if c.stream == STREAM_CRYPTO {
                self.spaces[space as usize]
                    .crypto_send
                    .on_lost(c.offset, c.len as u64, false);
            } else if let Some(s) = self.streams.iter_mut().find(|s| s.id == c.stream) {
                s.send.on_lost(c.offset, c.len as u64, c.fin);
            }
        }
        if p.has_datagram {
            self.stats.datagrams_lost += 1;
        }
        if p.has_handshake_done && !*self.handshake_done_acked {
            *self.send_handshake_done = true;
        }
        if p.max_data_sent > 0 && self.local_max_data > *self.acked_max_data {
            *self.send_max_data = true;
        }
        if p.max_streams_bidi_sent > 0 && self.local_max_streams_bidi > *self.acked_max_streams_bidi {
            *self.send_max_streams_bidi = true;
        }
        if let Some((id, _)) = p.max_stream_data_sent
            && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
            && s.recv_max > s.acked_recv_max
        {
            s.send_max_stream_data = true;
        }
        if let Some(id) = p.reset_stream_id
            && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
            && !s.reset_acked
        {
            s.send_reset = true;
        }
    }
}

impl Connection<NewReno> {
    pub fn new(keys: Keys, max_packet: usize) -> Self {
        Self::with_controller(keys, max_packet, NewReno::new(max_packet as u64))
    }
}

impl<C: Controller> Connection<C> {
    /// Pre-keyed 1-RTT connection with no handshake (Gate 2/3 simulator & relay benchmarks).
    pub fn with_controller(keys: Keys, max_packet: usize, cc: C) -> Self {
        let local_cid = Cid::from_slice(&keys.rx_cid).unwrap();
        let tx_cid = Cid::from_slice(&keys.tx_cid).unwrap();
        let mut rec = Recovery::new(cc, MAX_ACK_DELAY_US);
        rec.discard_space(Space::Initial);
        rec.discard_space(Space::Handshake);
        rec.handshake_confirmed = true;

        let make_fixed_stream = |id: u64, priority: StreamPriority| StreamEntry {
            id,
            priority,
            send: SendStream::default(),
            recv: RecvStream::default(),
            send_max: u64::MAX / 2,
            recv_max: 64 << 20,
            acked_recv_max: 64 << 20,
            recv_window: 64 << 20,
            send_max_stream_data: false,
            reset_params: None,
            send_reset: false,
            reset_acked: false,
            recv_closed_counted: false,
            recv_end_notified: false,
        };
        let streams = vec![
            make_fixed_stream(CONTROL, StreamPriority::Control),
            make_fixed_stream(VIDEO, StreamPriority::Normal),
        ];

        Connection {
            role: Role::Server,
            local_cid,
            tx_cid,
            client_initial_dcid: tx_cid,
            peer_initial_scid: Some(tx_cid),
            peer_cids: vec![(0, tx_cid)],
            active_peer_cid_seq: 0,
            retire_cids: Vec::new(),
            initial_tx: None,
            initial_rx: None,
            hs_tx: None,
            hs_rx: None,
            app_keys: Some(AppKeys::from_fixed(keys.tx, keys.rx)),
            handshake: None,
            local_tp: TransportParams::default(),
            peer_tp: None,
            peer_tp_applied: true,
            max_packet,
            peer_max_udp: max_packet,
            peer_max_datagram_frame: MAX_DATAGRAM + 8,
            peer_ack_delay_exponent: LOCAL_ACK_DELAY_EXPONENT,
            addr_validated: true,
            bytes_rx_unvalidated: 0,
            bytes_tx_unvalidated: 0,
            rec,
            spaces: [SpaceState::new(8), SpaceState::new(8), SpaceState::new(ACK_RANGES + 1)],
            streams,
            next_local_bidi: 1,
            next_local_uni: 1,
            data_sent: 0,
            peer_max_data: u64::MAX / 2,
            data_recvd: 0,
            data_consumed: 0,
            local_max_data: u64::MAX / 2,
            acked_max_data: u64::MAX / 2,
            local_data_window: 64 << 20,
            send_max_data: false,
            peer_initial_max_streams_bidi: 64,
            peer_max_streams_bidi: 64,
            peer_max_streams_uni: 64,
            local_max_streams_bidi: 64,
            acked_max_streams_bidi: 64,
            send_max_streams_bidi: false,
            local_max_streams_uni: 64,
            dg_out: DgRing::new(DGRAM_QUEUE),
            audio_out: DgRing::new(AUDIO_QUEUE),
            dg_in: DgRing::new(DGRAM_QUEUE),
            path_response: None,
            send_handshake_done: false,
            handshake_done_acked: true,
            ping_pending: false,
            pad_next_app_to_mtu: false,
            established: true,
            closing: None,
            closed: false,
            close_reason: None,
            last_activity: None,
            blocked_at: None,
            dg_max_wait_us: 0,
            stats: Stats::default(),
        }
    }

    /// Creates a QUIC v1 client connection and queues its TLS 1.3 `ClientHello`.
    pub fn client(
        cfg: ClientConfig,
        cc: C,
        mut crypto: Box<dyn Crypto + Send>,
        verify_peer: PeerVerifyFn,
    ) -> Result<Self, NoHardware> {
        let mut scid_bytes = [0u8; CID_LEN];
        let mut dcid_bytes = [0u8; CID_LEN];
        crypto.random(&mut scid_bytes);
        crypto.random(&mut dcid_bytes);
        let local_cid = Cid::from_slice(&scid_bytes).unwrap();
        let dcid = Cid::from_slice(&dcid_bytes).unwrap();
        let (c_in, s_in) = protect::initial_secrets(dcid.as_slice());
        let initial_tx = PacketKey::from_secret(&c_in)?;
        let initial_rx = PacketKey::from_secret(&s_in)?;

        let mut local_tp = cfg.transport_params;
        local_tp.initial_source_connection_id = Some(local_cid);
        local_tp.original_destination_connection_id = None;
        let local_max_data = local_tp.initial_max_data;
        let local_max_bidi = local_tp.initial_max_streams_bidi;
        let local_max_uni = local_tp.initial_max_streams_uni;

        let mut tls = TlsEngine::new(TlsConfig {
            role: Role::Client,
            alpns: cfg.alpns,
            cert_der: cfg.cert_der,
            require_client_auth: false,
            server_name: cfg.server_name,
            local_tp: local_tp.clone(),
        });
        let start_err = tls.start_client(&mut *crypto).err();
        let ch_bytes = tls.take_tx(Level::Initial);

        let mut spaces = [
            SpaceState::new(16),
            SpaceState::new(16),
            SpaceState::new(ACK_RANGES + 1),
        ];
        if start_err.is_none() {
            spaces[Space::Initial as usize].crypto_send.write(&ch_bytes);
        }

        let mut conn = Connection {
            role: Role::Client,
            local_cid,
            tx_cid: dcid,
            client_initial_dcid: dcid,
            peer_initial_scid: None,
            peer_cids: vec![(0, dcid)],
            active_peer_cid_seq: 0,
            retire_cids: Vec::new(),
            initial_tx: Some(initial_tx),
            initial_rx: Some(initial_rx),
            hs_tx: None,
            hs_rx: None,
            app_keys: None,
            handshake: Some(HandshakeCtx {
                tls,
                crypto: Some(crypto),
                verify_peer: Some(verify_peer),
            }),
            local_tp,
            peer_tp: None,
            peer_tp_applied: false,
            max_packet: cfg.max_packet.max(MIN_INITIAL_UDP),
            peer_max_udp: MIN_INITIAL_UDP,
            peer_max_datagram_frame: 0,
            peer_ack_delay_exponent: 3,
            addr_validated: true,
            bytes_rx_unvalidated: 0,
            bytes_tx_unvalidated: 0,
            rec: Recovery::new(cc, MAX_ACK_DELAY_US),
            spaces,
            streams: Vec::with_capacity(8),
            next_local_bidi: 0,
            next_local_uni: 0,
            data_sent: 0,
            peer_max_data: 0,
            data_recvd: 0,
            data_consumed: 0,
            local_max_data,
            acked_max_data: local_max_data,
            local_data_window: local_max_data,
            send_max_data: false,
            peer_initial_max_streams_bidi: 0,
            peer_max_streams_bidi: 0,
            peer_max_streams_uni: 0,
            local_max_streams_bidi: local_max_bidi,
            acked_max_streams_bidi: local_max_bidi,
            send_max_streams_bidi: false,
            local_max_streams_uni: local_max_uni,
            dg_out: DgRing::new(DGRAM_QUEUE),
            audio_out: DgRing::new(AUDIO_QUEUE),
            dg_in: DgRing::new(DGRAM_QUEUE),
            path_response: None,
            send_handshake_done: false,
            handshake_done_acked: false,
            ping_pending: false,
            pad_next_app_to_mtu: false,
            established: false,
            closing: None,
            closed: false,
            close_reason: None,
            last_activity: None,
            blocked_at: None,
            dg_max_wait_us: 0,
            stats: Stats::default(),
        };
        if let Some(e) = start_err {
            conn.closed = true;
            conn.close_reason = Some(CloseReason::Local {
                app: false,
                error: e.quic_error_code(),
            });
        }
        Ok(conn)
    }

    /// Creates a QUIC v1 server connection awaiting a client's Initial packet.
    pub fn server(
        cfg: ServerConfig,
        cc: C,
        mut crypto: Box<dyn Crypto + Send>,
        verify_peer: PeerVerifyFn,
    ) -> Result<Self, NoHardware> {
        // Verify AES/PMULL hardware is present before accepting connections (README).
        let _ = crate::crypto::aes::Backend::hardware()?;
        let mut scid_bytes = [0u8; CID_LEN];
        crypto.random(&mut scid_bytes);
        let local_cid = Cid::from_slice(&scid_bytes).unwrap();

        let mut local_tp = cfg.transport_params;
        local_tp.initial_source_connection_id = Some(local_cid);
        let local_max_data = local_tp.initial_max_data;
        let local_max_bidi = local_tp.initial_max_streams_bidi;
        let local_max_uni = local_tp.initial_max_streams_uni;

        let tls = TlsEngine::new(TlsConfig {
            role: Role::Server,
            alpns: cfg.alpns,
            cert_der: cfg.cert_der,
            require_client_auth: cfg.require_client_auth,
            server_name: None,
            local_tp: local_tp.clone(),
        });

        Ok(Connection {
            role: Role::Server,
            local_cid,
            tx_cid: Cid::empty(),
            client_initial_dcid: Cid::empty(),
            peer_initial_scid: None,
            peer_cids: Vec::with_capacity(8),
            active_peer_cid_seq: 0,
            retire_cids: Vec::new(),
            initial_tx: None,
            initial_rx: None,
            hs_tx: None,
            hs_rx: None,
            app_keys: None,
            handshake: Some(HandshakeCtx {
                tls,
                crypto: Some(crypto),
                verify_peer: Some(verify_peer),
            }),
            local_tp,
            peer_tp: None,
            peer_tp_applied: false,
            max_packet: cfg.max_packet.max(MIN_INITIAL_UDP),
            peer_max_udp: MIN_INITIAL_UDP,
            peer_max_datagram_frame: 0,
            peer_ack_delay_exponent: 3,
            addr_validated: false,
            bytes_rx_unvalidated: 0,
            bytes_tx_unvalidated: 0,
            rec: Recovery::new(cc, MAX_ACK_DELAY_US),
            spaces: [
                SpaceState::new(16),
                SpaceState::new(16),
                SpaceState::new(ACK_RANGES + 1),
            ],
            streams: Vec::with_capacity(8),
            next_local_bidi: 0,
            next_local_uni: 0,
            data_sent: 0,
            peer_max_data: 0,
            data_recvd: 0,
            data_consumed: 0,
            local_max_data,
            acked_max_data: local_max_data,
            local_data_window: local_max_data,
            send_max_data: false,
            peer_initial_max_streams_bidi: 0,
            peer_max_streams_bidi: 0,
            peer_max_streams_uni: 0,
            local_max_streams_bidi: local_max_bidi,
            acked_max_streams_bidi: local_max_bidi,
            send_max_streams_bidi: false,
            local_max_streams_uni: local_max_uni,
            dg_out: DgRing::new(DGRAM_QUEUE),
            audio_out: DgRing::new(AUDIO_QUEUE),
            dg_in: DgRing::new(DGRAM_QUEUE),
            path_response: None,
            send_handshake_done: false,
            handshake_done_acked: false,
            ping_pending: false,
            pad_next_app_to_mtu: false,
            established: false,
            closing: None,
            closed: false,
            close_reason: None,
            last_activity: None,
            blocked_at: None,
            dg_max_wait_us: 0,
            stats: Stats::default(),
        })
    }

    // MARK: handshake & lifecycle state

    pub fn is_established(&self) -> bool {
        self.established
    }

    pub fn is_confirmed(&self) -> bool {
        self.rec.handshake_confirmed
    }

    pub fn is_closed(&self) -> bool {
        self.closed || self.closing.is_some()
    }

    pub fn close_reason(&self) -> Option<&CloseReason> {
        self.close_reason.as_ref()
    }

    pub fn negotiated_alpn(&self) -> Option<&[u8]> {
        self.handshake.as_ref().and_then(|h| h.tls.negotiated_alpn())
    }

    /// Negotiated TLS 1.3 key exchange group (`GROUP_X25519_MLKEM768` or `GROUP_SECP256R1`),
    /// or `0` before ServerHello.
    pub fn negotiated_group(&self) -> u16 {
        self.handshake.as_ref().map_or(0, |h| h.tls.negotiated_group())
    }

    pub fn peer_cert(&self) -> Option<&PeerCert> {
        self.handshake.as_ref().and_then(|h| h.tls.peer_cert())
    }

    pub fn peer_transport_params(&self) -> Option<&TransportParams> {
        self.peer_tp.as_ref()
    }

    /// Effective maximum outbound DATAGRAM payload size (0 if peer didn't negotiate RFC 9221).
    pub fn max_datagram_payload(&self) -> usize {
        if self.peer_max_datagram_frame == 0 {
            return 0;
        }
        let pkt_cap = self
            .max_packet
            .min(self.peer_max_udp)
            .saturating_sub(1 + self.tx_cid.len() + PN_LEN + TAG_LEN + 3);
        let frame_cap = self.peer_max_datagram_frame.saturating_sub(3);
        pkt_cap.min(frame_cap).min(MAX_DATAGRAM)
    }

    /// Approximate congestion-window bytes currently available for outbound datagrams
    /// (above the control reserve and accounting for per-packet header/AEAD framing,
    /// unsent stream data packed ahead of datagrams, and datagrams already queued in `dg_out`).
    pub fn datagram_room(&self) -> u64 {
        if !self.established || self.peer_max_datagram_frame == 0 || self.dg_out.len >= DGRAM_QUEUE {
            return 0;
        }
        let res = reserve(self.max_packet, self.rec.cc.window());
        let pkt_overhead = (1 + self.tx_cid.len() + PN_LEN + TAG_LEN + 3) as u64;
        let audio_wire = (self.audio_out.queued_bytes as u64)
            .saturating_add((self.audio_out.len as u64).saturating_mul(pkt_overhead));
        let dg_wire =
            (self.dg_out.queued_bytes as u64).saturating_add((self.dg_out.len as u64).saturating_mul(pkt_overhead));
        let stream_wire: u64 = self
            .streams
            .iter()
            .filter(|s| s.send.has_data())
            .map(|s| s.send.unsent().saturating_add(16))
            .sum();
        let ctl_wire = if self.send_handshake_done
            || self.path_response.is_some()
            || !self.retire_cids.is_empty()
            || self.send_max_data
            || self.send_max_streams_bidi
            || self.streams.iter().any(|s| s.send_max_stream_data || s.send_reset)
        {
            64
        } else {
            0
        };
        self.rec
            .room()
            .saturating_sub(res)
            .saturating_sub(ctl_wire)
            .saturating_sub(stream_wire)
            .saturating_sub(audio_wire)
            .saturating_sub(dg_wire)
    }

    /// Initiates a 1-RTT key update (RFC 9001 §6.2). Returns false if the handshake isn't
    /// confirmed yet or a prior update hasn't been acknowledged.
    pub fn initiate_key_update(&mut self) -> bool {
        let Some(keys) = &mut self.app_keys else { return false };
        keys.initiate_update(self.rec.handshake_confirmed, self.rec.largest_acked(Space::App))
    }

    /// Overrides the automatic key-update packet threshold (for tests).
    pub fn set_key_update_after(&mut self, packets: u64) {
        if let Some(keys) = &mut self.app_keys {
            keys.key_update_after = packets;
        }
    }

    pub fn key_updates_completed(&self) -> u64 {
        self.app_keys.as_ref().map_or(0, |k| k.key_updates_completed)
    }

    pub fn tx_key_phase(&self) -> bool {
        self.app_keys.as_ref().is_some_and(|k| k.tx_phase())
    }

    /// Queues a 1-RTT PING frame (e.g. keepalive, or to drive a key update when idle).
    pub fn send_ping(&mut self) {
        self.ping_pending = true;
    }

    /// Resets RTT estimators for an active path migration and queues a full-session-MTU
    /// (`self.max_packet.min(peer_max_udp).max(1200)`) 1-RTT PING + PADDING probe packet on
    /// the next `poll_transmit`.
    pub fn send_mtu_ping(&mut self) {
        self.ping_pending = true;
        self.pad_next_app_to_mtu = true;
        self.rec.note_path_migration();
    }

    /// Notifies recovery/congestion control that the peer migrated to a new network path.
    pub fn note_path_migration(&mut self) {
        self.rec.note_path_migration();
    }

    /// Initiates an application or transport CONNECTION_CLOSE.
    pub fn close(&mut self, app: bool, error: u64, reason: &[u8]) {
        if self.closing.is_some() || self.closed {
            return;
        }
        let space = if app {
            if self.app_keys.is_some() {
                Space::App
            } else if self.hs_tx.is_some() {
                Space::Handshake
            } else {
                Space::Initial
            }
        } else if self.rec.handshake_confirmed && self.app_keys.is_some() {
            Space::App
        } else if self.hs_tx.is_some() && !self.rec.is_discarded(Space::Handshake) {
            Space::Handshake
        } else if self.initial_tx.is_some() && !self.rec.is_discarded(Space::Initial) {
            Space::Initial
        } else {
            Space::App
        };
        // RFC 9000 §10.2.3: CONNECTION_CLOSE_APP (0x1d) cannot be sent in Initial/Handshake.
        let (wire_app, wire_err) = if app && space != Space::App {
            (false, 0x0c) // APPLICATION_ERROR
        } else {
            (app, error)
        };
        self.close_reason = Some(CloseReason::Local { app, error });
        self.closing = Some(CloseFrame {
            app: wire_app,
            error: wire_err,
            frame_type: 0,
            reason: reason.to_vec(),
            space,
            sent: false,
        });
    }

    fn abort_transport(&mut self, error: u64, frame_type: u64, reason: &[u8]) {
        if self.closing.is_some() || self.closed {
            return;
        }
        let space = if self.rec.handshake_confirmed && self.app_keys.is_some() {
            Space::App
        } else if self.hs_tx.is_some() && !self.rec.is_discarded(Space::Handshake) {
            Space::Handshake
        } else if self.initial_tx.is_some() && !self.rec.is_discarded(Space::Initial) {
            Space::Initial
        } else {
            Space::App
        };
        self.close_reason = Some(CloseReason::Local { app: false, error });
        self.closing = Some(CloseFrame {
            app: false,
            error,
            frame_type,
            reason: reason.to_vec(),
            space,
            sent: false,
        });
    }

    // MARK: general stream API

    fn peer_initial_send_max(&self, id: u64) -> u64 {
        let Some(tp) = &self.peer_tp else {
            return u64::MAX / 2; // pre-keyed sim mode
        };
        if !is_bidi(id) {
            tp.initial_max_stream_data_uni
        } else if is_locally_initiated(self.role, id) {
            tp.initial_max_stream_data_bidi_remote
        } else {
            tp.initial_max_stream_data_bidi_local
        }
    }

    fn local_initial_recv_max(&self, id: u64) -> u64 {
        if !is_bidi(id) {
            self.local_tp.initial_max_stream_data_uni
        } else if is_locally_initiated(self.role, id) {
            self.local_tp.initial_max_stream_data_bidi_local
        } else {
            self.local_tp.initial_max_stream_data_bidi_remote
        }
    }

    fn ensure_stream(&mut self, id: u64, priority: StreamPriority) -> usize {
        if let Some(i) = self.streams.iter().position(|s| s.id == id) {
            return i;
        }
        let send_max = self.peer_initial_send_max(id);
        let recv_window = self.local_initial_recv_max(id);
        self.streams.push(StreamEntry {
            id,
            priority,
            send: SendStream::default(),
            recv: RecvStream::default(),
            send_max,
            recv_max: recv_window,
            acked_recv_max: recv_window,
            recv_window,
            send_max_stream_data: false,
            reset_params: None,
            send_reset: false,
            reset_acked: false,
            recv_closed_counted: false,
            recv_end_notified: false,
        });
        self.streams.len() - 1
    }

    /// Opens a new locally-initiated QUIC stream (bidirectional or unidirectional).
    pub fn open_stream(&mut self, bidi: bool, priority: StreamPriority) -> Option<u64> {
        let (seq, limit, type_bits) = if bidi {
            let bits = if self.role == Role::Client { 0 } else { 1 };
            (&mut self.next_local_bidi, self.peer_max_streams_bidi, bits)
        } else {
            let bits = if self.role == Role::Client { 2 } else { 3 };
            (&mut self.next_local_uni, self.peer_max_streams_uni, bits)
        };
        if *seq >= limit {
            return None;
        }
        let id = (*seq << 2) | type_bits;
        *seq += 1;
        self.ensure_stream(id, priority);
        Some(id)
    }

    pub fn set_stream_priority(&mut self, id: u64, priority: StreamPriority) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.priority = priority;
        }
    }

    pub fn stream_write(&mut self, id: u64, data: &[u8]) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.send.write(data);
        }
    }

    pub fn stream_finish(&mut self, id: u64) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.send.finish();
        }
    }

    /// Sends RESET_STREAM for `id` (RFC 9000 §19.4) and stops sending further data on it.
    pub fn stream_reset(&mut self, id: u64, error: u64) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
            && s.reset_params.is_none()
        {
            let final_size = s.send.highest_sent();
            s.send.stop();
            s.reset_params = Some((error, final_size));
            s.send_reset = true;
        }
    }

    pub fn stream_unacked(&self, id: u64) -> u64 {
        self.streams.iter().find(|s| s.id == id).map_or(0, |s| s.send.unacked())
    }

    pub fn stream_unsent(&self, id: u64) -> u64 {
        self.streams.iter().find(|s| s.id == id).map_or(0, |s| s.send.unsent())
    }

    pub fn stream_was_reset(&self, id: u64) -> bool {
        self.streams
            .iter()
            .find(|s| s.id == id)
            .is_some_and(|s| s.recv.was_reset())
    }

    pub fn local_cid(&self) -> Cid {
        self.local_cid
    }

    /// Stream IDs that currently have unread bytes, or an unacknowledged FIN / RESET_STREAM.
    pub fn active_recv_streams(&self) -> Vec<u64> {
        self.streams
            .iter()
            .filter(|s| {
                !s.recv.readable().is_empty() || (!s.recv_end_notified && (s.recv.finished() || s.recv.was_reset()))
            })
            .map(|s| s.id)
            .collect()
    }

    /// Zero-allocation version of `active_recv_streams`: writes up to `out.len()` IDs into `out`.
    pub fn fill_active_recv_streams(&self, out: &mut [u64]) -> usize {
        let mut n = 0;
        for s in &self.streams {
            if n == out.len() {
                break;
            }
            if !s.recv.readable().is_empty() || (!s.recv_end_notified && (s.recv.finished() || s.recv.was_reset())) {
                out[n] = s.id;
                n += 1;
            }
        }
        n
    }

    /// Marks `id`'s terminal receive event (`finished` or `was_reset`) as delivered to the
    /// application so `fill_active_recv_streams` does not keep returning closed streams.
    pub fn stream_ack_end(&mut self, id: u64) {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
            && (s.recv.finished() || s.recv.was_reset())
        {
            s.recv_end_notified = true;
        }
    }

    /// Remaining bidirectional stream credits safe for host-initiated video stream aborts.
    pub fn video_abort_credits(&self) -> u64 {
        let effective_limit = if self.peer_max_streams_bidi > self.peer_initial_max_streams_bidi {
            self.peer_max_streams_bidi
        } else {
            self.peer_max_streams_bidi.min(LEGACY_POLL_SAFE_BIDI_LIMIT)
        };
        effective_limit.saturating_sub(self.next_local_bidi)
    }

    pub fn stream_readable(&self, id: u64) -> &[u8] {
        self.streams
            .iter()
            .find(|s| s.id == id)
            .map_or(&[], |s| s.recv.readable())
    }

    pub fn stream_consume(&mut self, id: u64, n: usize) {
        if n == 0 {
            return;
        }
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.recv.consume(n);
            if s.recv_window > 0 && s.recv_max.saturating_sub(s.recv.read_offset()) < s.recv_window / 2 {
                s.recv_max = s.recv.read_offset().saturating_add(s.recv_window);
                s.send_max_stream_data = true;
            }
            self.data_consumed = self.data_consumed.saturating_add(n as u64);
            if self.local_data_window > 0
                && self.local_max_data.saturating_sub(self.data_consumed) < self.local_data_window / 2
            {
                self.local_max_data = self.data_consumed.saturating_add(self.local_data_window);
                self.send_max_data = true;
            }
        }
        self.maybe_replenish_remote_bidi(id);
    }

    pub fn stream_finished(&self, id: u64) -> bool {
        self.streams
            .iter()
            .find(|s| s.id == id)
            .is_some_and(|s| s.recv.finished())
    }

    /// Stream IDs that currently have unread bytes or FIN ready for the application.
    pub fn readable_streams(&self) -> Vec<u64> {
        self.streams
            .iter()
            .filter(|s| !s.recv.readable().is_empty())
            .map(|s| s.id)
            .collect()
    }

    // MARK: Gate 2/3 convenience API (CONTROL = 1, VIDEO = 3)

    pub fn write_control(&mut self, data: &[u8]) {
        let i = self.ensure_stream(CONTROL, StreamPriority::Control);
        self.streams[i].send.write(data);
    }

    pub fn write_video(&mut self, data: &[u8]) {
        let i = self.ensure_stream(VIDEO, StreamPriority::Normal);
        self.streams[i].send.write(data);
    }

    pub fn finish_video(&mut self) {
        self.stream_finish(VIDEO);
    }

    /// Queues a datagram. False if it's too big, peer didn't negotiate datagrams, or queue is full.
    pub fn send_datagram(&mut self, now: u64, d: &[u8]) -> bool {
        let cap = self.max_datagram_payload();
        let ok = d.len() <= cap && self.dg_out.push(now, d);
        if !ok {
            self.stats.datagrams_dropped_send += 1;
        }
        ok
    }

    /// Audio is an unreliable DATAGRAM like a tile, with a short deadline
    /// starting at the producer (including any time spent crossing XPC).
    pub fn send_audio_datagram(&mut self, created: u64, d: &[u8]) -> bool {
        if d.is_empty() || d.len() > self.max_datagram_payload() {
            self.stats.datagrams_dropped_send += 1;
            return false;
        }
        if self.audio_out.len == AUDIO_QUEUE {
            self.audio_out.pop();
            self.stats.datagrams_dropped_send += 1;
        }
        self.audio_out.push(created, d)
    }

    pub fn discard_audio(&mut self) {
        while self.audio_out.len > 0 {
            self.audio_out.pop();
            self.stats.datagrams_dropped_send += 1;
        }
    }

    pub fn discard_datagrams(&mut self) {
        while self.dg_out.len > 0 {
            self.dg_out.pop();
            self.stats.datagrams_dropped_send += 1;
        }
    }

    pub fn queued_datagram_payload_bytes(&self) -> usize {
        self.dg_out.queued_bytes.saturating_sub(self.dg_out.len * 32)
    }

    pub fn recv_datagram(&mut self, out: &mut [u8]) -> Option<usize> {
        let (d, _) = self.dg_in.front()?;
        let n = d.len().min(out.len());
        out[..n].copy_from_slice(&d[..n]);
        self.dg_in.pop();
        Some(n)
    }

    pub fn control_readable(&self) -> &[u8] {
        self.stream_readable(CONTROL)
    }

    pub fn consume_control(&mut self, n: usize) {
        self.stream_consume(CONTROL, n);
    }

    pub fn video_readable(&self) -> &[u8] {
        self.stream_readable(VIDEO)
    }

    pub fn consume_video(&mut self, n: usize) {
        self.stream_consume(VIDEO, n);
    }

    pub fn video_unacked(&self) -> u64 {
        self.streams
            .iter()
            .find(|s| s.id == VIDEO)
            .map_or(0, |s| s.send.unacked())
    }

    // MARK: receiving

    /// Processes one UDP datagram, which may contain coalesced QUIC packets (RFC 9000 §12.2).
    pub fn recv(&mut self, now: u64, dgram: &mut [u8]) {
        if self.closed {
            return;
        }
        if !self.addr_validated {
            self.bytes_rx_unvalidated = self.bytes_rx_unvalidated.saturating_add(dgram.len() as u64);
        }
        let dgram_len = dgram.len();
        let mut offset = 0;
        let mut any_valid = false;
        while offset < dgram_len {
            let slice = &mut dgram[offset..];
            if slice.is_empty() {
                break;
            }
            if slice[0] & 0x80 != 0 {
                match self.recv_long_header(now, slice, dgram_len) {
                    Ok(consumed) => {
                        any_valid = true;
                        offset += consumed;
                    }
                    Err(LongErr::Skip(consumed)) => {
                        self.stats.packets_dropped += 1;
                        offset += consumed;
                    }
                    Err(LongErr::Stop) => {
                        self.stats.packets_dropped += 1;
                        break;
                    }
                }
            } else {
                match self.recv_short_header(now, slice) {
                    Ok(()) => any_valid = true,
                    Err(_) => self.stats.packets_dropped += 1,
                }
                break;
            }
            if self.closed {
                break;
            }
        }
        if any_valid {
            self.last_activity = Some(now);
        }
    }

    fn recv_long_header(&mut self, now: u64, slice: &mut [u8], dgram_len: usize) -> Result<usize, LongErr> {
        if slice.len() < 7 || slice[0] & 0xc0 != 0xc0 {
            return Err(LongErr::Stop);
        }
        let version = u32::from_be_bytes([slice[1], slice[2], slice[3], slice[4]]);
        if version != 1 {
            return Err(LongErr::Stop); // QUIC v1 only
        }
        let pkt_type = (slice[0] >> 4) & 0x03;
        if pkt_type == 3 {
            return Err(LongErr::Stop); // Retry not supported
        }
        let mut pos = 5usize;
        let dcid_len = *slice.get(pos).ok_or(LongErr::Stop)? as usize;
        pos += 1;
        if dcid_len > 20 || pos + dcid_len >= slice.len() {
            return Err(LongErr::Stop);
        }
        let dcid = Cid::from_slice(&slice[pos..pos + dcid_len]).unwrap();
        pos += dcid_len;
        let scid_len = *slice.get(pos).ok_or(LongErr::Stop)? as usize;
        pos += 1;
        if scid_len > 20 || pos + scid_len > slice.len() {
            return Err(LongErr::Stop);
        }
        let scid = Cid::from_slice(&slice[pos..pos + scid_len]).unwrap();
        pos += scid_len;

        let mut r = Reader::new(&slice[pos..]);
        if pkt_type == 0 {
            // Initial token.
            let tok_len = usize::try_from(r.varint().map_err(|_| LongErr::Stop)?).map_err(|_| LongErr::Stop)?;
            r.bytes(tok_len).map_err(|_| LongErr::Stop)?;
        }
        let payload_len = usize::try_from(r.varint().map_err(|_| LongErr::Stop)?).map_err(|_| LongErr::Stop)?;
        let pn_offset = pos + r.pos();
        let pkt_end = pn_offset.checked_add(payload_len).ok_or(LongErr::Stop)?;
        if pkt_end > slice.len() {
            return Err(LongErr::Stop);
        }
        let pkt = &mut slice[..pkt_end];

        let space = match pkt_type {
            0 => Space::Initial,
            2 => Space::Handshake,
            _ => return Err(LongErr::Skip(pkt_end)), // 0-RTT ignored
        };
        if self.rec.is_discarded(space) {
            return Err(LongErr::Skip(pkt_end));
        }

        // First Initial packet on the server derives Initial keys from the client's DCID.
        let first_server_initial = space == Space::Initial && self.role == Role::Server && self.initial_rx.is_none();
        let (pn, range) = if first_server_initial {
            if dgram_len < MIN_INITIAL_UDP || dcid.len() < 8 {
                return Err(LongErr::Skip(pkt_end)); // RFC 9000 §14.1, §7.2
            }
            let (c_in, s_in) = protect::initial_secrets(dcid.as_slice());
            let c_key = PacketKey::from_secret(&c_in).map_err(|_| LongErr::Stop)?;
            let res = match c_key.unprotect(pkt, pn_offset, None) {
                Ok(v) => v,
                Err(Unprotect::ReservedBits) => {
                    self.abort_transport(ERR_PROTOCOL_VIOLATION, 0, b"reserved bits");
                    return Err(LongErr::Stop);
                }
                Err(_) => return Err(LongErr::Skip(pkt_end)),
            };
            let s_key = PacketKey::from_secret(&s_in).map_err(|_| LongErr::Stop)?;
            self.client_initial_dcid = dcid;
            self.tx_cid = scid;
            self.peer_initial_scid = Some(scid);
            self.peer_cids.clear();
            self.peer_cids.push((0, scid));
            self.initial_rx = Some(c_key);
            self.initial_tx = Some(s_key);
            self.local_tp.original_destination_connection_id = Some(dcid);
            self.local_tp.initial_source_connection_id = Some(self.local_cid);
            if let Some(h) = &mut self.handshake {
                h.tls.set_local_tp(self.local_tp.clone());
            }
            res
        } else {
            // Check destination CID matches ours (or original client DCID on server Initial retries).
            let cid_ok = dcid == self.local_cid
                || (space == Space::Initial && self.role == Role::Server && dcid == self.client_initial_dcid);
            if !cid_ok {
                return Err(LongErr::Skip(pkt_end));
            }
            let key = match space {
                Space::Initial => self.initial_rx.as_ref(),
                Space::Handshake => self.hs_rx.as_ref(),
                Space::App => None,
            };
            let Some(key) = key else {
                return Err(LongErr::Skip(pkt_end));
            };
            match key.unprotect(pkt, pn_offset, self.spaces[space as usize].largest_rx) {
                Ok(v) => v,
                Err(Unprotect::ReservedBits) => {
                    self.abort_transport(ERR_PROTOCOL_VIOLATION, 0, b"reserved bits");
                    return Err(LongErr::Stop);
                }
                Err(_) => return Err(LongErr::Skip(pkt_end)),
            }
        };

        // Client adopts the server's SCID on the first valid Server Initial (RFC 9000 §7.2).
        if space == Space::Initial && self.role == Role::Client && self.peer_initial_scid.is_none() {
            self.peer_initial_scid = Some(scid);
            self.tx_cid = scid;
            self.peer_cids.clear();
            self.peer_cids.push((0, scid));
        }

        // Server validates client address and discards Initial keys on first valid Handshake packet
        // (RFC 9000 §8.1, RFC 9001 §4.9.1).
        if space == Space::Handshake && self.role == Role::Server {
            self.addr_validated = true;
            self.discard_initial();
        }

        self.process_frames(space, now, pn, &pkt[range])
            .map_err(|_| LongErr::Stop)?;
        Ok(pkt_end)
    }

    fn recv_short_header(&mut self, now: u64, pkt: &mut [u8]) -> Result<(), Malformed> {
        let cid_len = self.local_cid.len();
        if pkt.len() < 1 + cid_len + 4 + TAG_LEN
            || pkt[0] & 0xc0 != 0x40
            || &pkt[1..1 + cid_len] != self.local_cid.as_slice()
        {
            return Err(Malformed);
        }
        let pto = self.rec.pto_period();
        let largest_rx = self.spaces[Space::App as usize].largest_rx;
        let confirmed = self.rec.handshake_confirmed;
        let keys = self.app_keys.as_mut().ok_or(Malformed)?;
        let (pn, range) = match keys.unprotect(pkt, 1 + cid_len, largest_rx, confirmed, now, pto) {
            Ok(v) => v,
            Err(Unprotect::ReservedBits) => {
                self.abort_transport(ERR_PROTOCOL_VIOLATION, 0, b"reserved bits");
                return Err(Malformed);
            }
            Err(_) => {
                if keys.aead_limit_exceeded() {
                    self.abort_transport(ERR_AEAD_LIMIT_REACHED, 0, b"aead integrity limit");
                }
                return Err(Malformed);
            }
        };
        if self.role == Role::Server {
            self.addr_validated = true;
        }
        self.process_frames(Space::App, now, pn, &pkt[range])
    }

    fn process_frames(&mut self, space: Space, now: u64, pn: u64, payload: &[u8]) -> Result<(), Malformed> {
        let sidx = space as usize;
        if self.spaces[sidx].rx_pns.contains(pn) {
            return Ok(()); // duplicate packet
        }
        if payload.is_empty() {
            // RFC 9000 §12.4: a packet MUST contain at least one frame.
            self.abort_transport(ERR_PROTOCOL_VIOLATION, 0, b"empty packet");
            return Err(Malformed);
        }
        self.stats.packets_received += 1;
        let mut eliciting = false;
        let mut urgent = space != Space::App;
        let mut crypto_arrived = false;
        let mut r = Reader::new(payload);
        while !r.is_empty() {
            let f = match frame::parse(&mut r) {
                Ok(f) => f,
                Err(Malformed) => {
                    self.abort_transport(ERR_FRAME_ENCODING, 0, b"malformed frame");
                    return Err(Malformed);
                }
            };
            if space != Space::App && !f.allowed_in_initial_or_handshake() {
                self.abort_transport(ERR_PROTOCOL_VIOLATION, 0, b"frame not allowed in space");
                return Err(Malformed);
            }
            eliciting |= f.is_ack_eliciting();
            match f {
                Frame::Padding | Frame::Ping => {}
                Frame::Ack(a) => {
                    let delay = a.delay.saturating_mul(1u64 << self.peer_ack_delay_exponent.min(20));
                    let mut ev = Ev {
                        spaces: &mut self.spaces,
                        streams: &mut self.streams,
                        stats: &mut self.stats,
                        send_handshake_done: &mut self.send_handshake_done,
                        handshake_done_acked: &mut self.handshake_done_acked,
                        local_max_data: self.local_max_data,
                        acked_max_data: &mut self.acked_max_data,
                        send_max_data: &mut self.send_max_data,
                        local_max_streams_bidi: self.local_max_streams_bidi,
                        acked_max_streams_bidi: &mut self.acked_max_streams_bidi,
                        send_max_streams_bidi: &mut self.send_max_streams_bidi,
                    };
                    if self.rec.on_ack(space, now, &a, delay, &mut ev).is_err() {
                        self.abort_transport(ERR_PROTOCOL_VIOLATION, frame::ACK, b"bad ack");
                        return Err(Malformed);
                    }
                }
                Frame::Crypto { offset, data } => {
                    // Cap CRYPTO reassembly at 64 KiB per space (INV-6).
                    if self.spaces[sidx]
                        .crypto_recv
                        .insert_checked(offset, data, false, 64 * 1024)
                        .is_err()
                    {
                        self.abort_transport(ERR_PROTOCOL_VIOLATION, frame::CRYPTO, b"crypto overflow");
                        return Err(Malformed);
                    }
                    crypto_arrived = true;
                }
                Frame::NewToken(_) => {
                    if self.role == Role::Server {
                        self.abort_transport(ERR_PROTOCOL_VIOLATION, frame::NEW_TOKEN, b"client sent new_token");
                        return Err(Malformed);
                    }
                }
                Frame::Stream { id, offset, data, fin } => {
                    if let Err(err_code) = self.on_stream_frame(id, offset, data, fin) {
                        self.abort_transport(err_code, frame::STREAM, b"stream error");
                        return Err(Malformed);
                    }
                    if self
                        .streams
                        .iter()
                        .find(|s| s.id == id)
                        .is_some_and(|s| s.priority == StreamPriority::Control)
                    {
                        urgent = true;
                    }
                }
                Frame::ResetStream { id, final_size, .. } => {
                    if let Err(err_code) = self.on_reset_stream(id, final_size) {
                        self.abort_transport(err_code, frame::RESET_STREAM, b"reset_stream error");
                        return Err(Malformed);
                    }
                }
                Frame::StopSending { id, .. } => {
                    if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
                        s.send.stop();
                    }
                }
                Frame::MaxData(max) => {
                    self.peer_max_data = self.peer_max_data.max(max);
                }
                Frame::MaxStreamData { id, max } => {
                    if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
                        s.send_max = s.send_max.max(max);
                    }
                }
                Frame::MaxStreams { bidi, max } => {
                    if bidi {
                        self.peer_max_streams_bidi = self.peer_max_streams_bidi.max(max);
                    } else {
                        self.peer_max_streams_uni = self.peer_max_streams_uni.max(max);
                    }
                }
                Frame::DataBlocked(_) | Frame::StreamDataBlocked { .. } | Frame::StreamsBlocked { .. } => {}
                Frame::NewConnectionId {
                    seq,
                    retire_prior_to,
                    cid,
                    ..
                } => {
                    self.on_new_connection_id(seq, retire_prior_to, cid)?;
                }
                Frame::RetireConnectionId(_) => {}
                Frame::PathChallenge(data) => {
                    self.path_response = Some(data);
                    urgent = true;
                }
                Frame::PathResponse(_) => {}
                Frame::HandshakeDone => {
                    if self.role == Role::Server {
                        self.abort_transport(ERR_PROTOCOL_VIOLATION, frame::HANDSHAKE_DONE, b"client sent done");
                        return Err(Malformed);
                    }
                    if !self.rec.handshake_confirmed {
                        self.rec.handshake_confirmed = true;
                        self.discard_handshake();
                    }
                }
                Frame::Datagram(d) => {
                    self.stats.datagrams_received += 1;
                    self.dg_in.push(now, d);
                }
                Frame::ConnectionClose { app, error, reason, .. } => {
                    self.closed = true;
                    if self.close_reason.is_none() {
                        self.close_reason = Some(CloseReason::Peer {
                            app,
                            error,
                            reason: String::from_utf8_lossy(reason).into_owned(),
                        });
                    }
                }
            }
        }

        // Update received packet numbers and ACK scheduling (only if space wasn't just discarded).
        if !self.rec.is_discarded(space) {
            let sp = &mut self.spaces[sidx];
            let in_order = sp.largest_rx.is_none_or(|l| pn == l + 1);
            sp.rx_pns.insert(pn, pn + 1);
            sp.rx_pns.keep_highest(ACK_RANGES);
            if sp.largest_rx.is_none_or(|l| pn > l) {
                sp.largest_rx = Some(pn);
                sp.largest_rx_time = now;
            }
            if eliciting {
                sp.ack_pending += 1;
                if urgent || !in_order || sp.ack_pending >= ACK_EVERY {
                    sp.ack_now = true;
                } else if sp.ack_deadline.is_none() {
                    sp.ack_deadline = Some(now + ACK_DELAY_US);
                }
            }
        }

        if crypto_arrived {
            self.drive_tls(space);
        }
        Ok(())
    }

    fn on_stream_frame(&mut self, id: u64, offset: u64, data: &[u8], fin: bool) -> Result<(), u64> {
        let local = is_locally_initiated(self.role, id);
        if local && !is_bidi(id) {
            return Err(ERR_STREAM_STATE); // peer cannot write to our unidirectional stream
        }
        if !local {
            let seq = id >> 2;
            let limit = if is_bidi(id) {
                self.local_max_streams_bidi
            } else {
                self.local_max_streams_uni
            };
            if seq >= limit {
                return Err(ERR_STREAM_LIMIT);
            }
        }
        // First bidirectional stream (0 or 1) gets Control priority by default.
        let default_prio = if id <= 1 {
            StreamPriority::Control
        } else {
            StreamPriority::Normal
        };
        let i = self.ensure_stream(id, default_prio);
        let recv_max = self.streams[i].recv_max;
        let end = offset.checked_add(data.len() as u64).ok_or(ERR_FLOW_CONTROL)?;
        let pre_delta = end.saturating_sub(self.streams[i].recv.max_recv_offset());
        if self.data_recvd.saturating_add(pre_delta) > self.local_max_data {
            return Err(ERR_FLOW_CONTROL);
        }
        let (_, delta) = self.streams[i]
            .recv
            .insert_checked(offset, data, fin, recv_max)
            .map_err(|e| match e {
                StreamError::FlowControl => ERR_FLOW_CONTROL,
                StreamError::FinalSize => ERR_FINAL_SIZE,
            })?;
        self.data_recvd = self.data_recvd.saturating_add(delta);
        self.maybe_replenish_remote_bidi(id);
        Ok(())
    }

    fn on_reset_stream(&mut self, id: u64, final_size: u64) -> Result<(), u64> {
        let local = is_locally_initiated(self.role, id);
        if local && !is_bidi(id) {
            return Err(ERR_STREAM_STATE);
        }
        if !local {
            let seq = id >> 2;
            let limit = if is_bidi(id) {
                self.local_max_streams_bidi
            } else {
                self.local_max_streams_uni
            };
            if seq >= limit {
                return Err(ERR_STREAM_LIMIT);
            }
        }
        let default_prio = if id <= 1 {
            StreamPriority::Control
        } else {
            StreamPriority::Normal
        };
        let i = self.ensure_stream(id, default_prio);
        let recv_max = self.streams[i].recv_max;
        let pre_delta = final_size.saturating_sub(self.streams[i].recv.max_recv_offset());
        if self.data_recvd.saturating_add(pre_delta) > self.local_max_data {
            return Err(ERR_FLOW_CONTROL);
        }
        let was_reset = self.streams[i].recv.was_reset();
        let prev_read = self.streams[i].recv.read_offset();
        let delta = self.streams[i]
            .recv
            .on_reset(final_size, recv_max)
            .map_err(|e| match e {
                StreamError::FlowControl => ERR_FLOW_CONTROL,
                StreamError::FinalSize => ERR_FINAL_SIZE,
            })?;
        self.data_recvd = self.data_recvd.saturating_add(delta);
        if !was_reset {
            let discarded = final_size.saturating_sub(prev_read);
            self.data_consumed = self.data_consumed.saturating_add(discarded);
            if self.local_data_window > 0
                && self.local_max_data.saturating_sub(self.data_consumed) < self.local_data_window / 2
            {
                self.local_max_data = self.data_consumed.saturating_add(self.local_data_window);
                self.send_max_data = true;
            }
        }
        self.maybe_replenish_remote_bidi(id);
        Ok(())
    }

    fn maybe_replenish_remote_bidi(&mut self, id: u64) {
        if is_locally_initiated(self.role, id) || !is_bidi(id) {
            return;
        }
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
            && !s.recv_closed_counted
            && (s.recv.was_reset() || s.recv.finished())
        {
            s.recv_closed_counted = true;
            self.local_max_streams_bidi = self.local_max_streams_bidi.saturating_add(1);
            self.send_max_streams_bidi = true;
        }
    }

    fn on_new_connection_id(&mut self, seq: u64, retire_prior_to: u64, cid: &[u8]) -> Result<(), Malformed> {
        let Some(c) = Cid::from_slice(cid) else {
            self.abort_transport(ERR_FRAME_ENCODING, frame::NEW_CONNECTION_ID, b"bad cid");
            return Err(Malformed);
        };
        // Retire CIDs older than `retire_prior_to`.
        let mut i = 0;
        while i < self.peer_cids.len() {
            if self.peer_cids[i].0 < retire_prior_to {
                let (old_seq, _) = self.peer_cids.remove(i);
                if !self.retire_cids.contains(&old_seq) {
                    self.retire_cids.push(old_seq);
                }
            } else {
                i += 1;
            }
        }
        if seq >= retire_prior_to && !self.peer_cids.iter().any(|(s, _)| *s == seq) {
            let limit = self.local_tp.active_connection_id_limit.max(8) as usize;
            if self.peer_cids.len() >= limit {
                self.abort_transport(ERR_CONNECTION_ID_LIMIT, frame::NEW_CONNECTION_ID, b"too many cids");
                return Err(Malformed);
            }
            self.peer_cids.push((seq, c));
        }
        // If our active TX CID was retired, switch to an available unretired peer CID.
        if self.active_peer_cid_seq < retire_prior_to
            && let Some(&(new_seq, new_cid)) = self.peer_cids.first()
        {
            self.active_peer_cid_seq = new_seq;
            self.tx_cid = new_cid;
        }
        Ok(())
    }

    fn drive_tls(&mut self, space: Space) {
        let level = match space {
            Space::Initial => Level::Initial,
            Space::Handshake => Level::Handshake,
            Space::App => Level::App,
        };
        let readable = self.spaces[space as usize].crypto_recv.readable().to_vec();
        if readable.is_empty() {
            return;
        }
        self.spaces[space as usize].crypto_recv.consume(readable.len());

        let result: Result<(), TlsError> = {
            let Some(h) = &mut self.handshake else { return };
            let mut dummy_crypto = InertCrypto;
            let crypto: &mut dyn Crypto = match h.crypto.as_deref_mut() {
                Some(c) => c,
                None => &mut dummy_crypto,
            };
            let mut allow = |_: &PeerCert, _: &[u8]| false;
            let verify: &mut dyn FnMut(&PeerCert, &[u8]) -> bool = match h.verify_peer.as_deref_mut() {
                Some(v) => v,
                None => &mut allow,
            };
            h.tls.read(level, &readable, crypto, verify)
        };

        if let Err(err) = result {
            self.abort_transport(err.quic_error_code(), frame::CRYPTO, b"tls error");
            return;
        }

        // Drain any CRYPTO data TLS wants to send and install newly derived keys.
        let (init_tx, hs_tx_data, hs_sec, ap_sec, peer_tp, complete) = {
            let Some(h) = &mut self.handshake else { return };
            (
                h.tls.take_tx(Level::Initial),
                h.tls.take_tx(Level::Handshake),
                h.tls.take_handshake_secrets(),
                h.tls.take_app_secrets(),
                if !self.peer_tp_applied {
                    h.tls.peer_tp().cloned()
                } else {
                    None
                },
                h.tls.is_complete(),
            )
        };

        if !init_tx.is_empty() && !self.rec.is_discarded(Space::Initial) {
            self.spaces[Space::Initial as usize].crypto_send.write(&init_tx);
        }
        if let Some(sec) = hs_sec {
            let (tx_s, rx_s) = match self.role {
                Role::Client => (&sec.client, &sec.server),
                Role::Server => (&sec.server, &sec.client),
            };
            match (PacketKey::from_secret(tx_s), PacketKey::from_secret(rx_s)) {
                (Ok(tx), Ok(rx)) => {
                    self.hs_tx = Some(tx);
                    self.hs_rx = Some(rx);
                }
                _ => {
                    self.abort_transport(ERR_INTERNAL, 0, b"no aes hardware");
                    return;
                }
            }
        }
        if !hs_tx_data.is_empty() && !self.rec.is_discarded(Space::Handshake) {
            self.spaces[Space::Handshake as usize].crypto_send.write(&hs_tx_data);
        }
        if let Some(tp) = peer_tp
            && !self.apply_peer_transport_params(tp)
        {
            return;
        }
        if let Some(sec) = ap_sec {
            let (tx_s, rx_s) = match self.role {
                Role::Client => (&sec.client, &sec.server),
                Role::Server => (&sec.server, &sec.client),
            };
            match AppKeys::from_secrets(tx_s, rx_s) {
                Ok(keys) => self.app_keys = Some(keys),
                Err(_) => {
                    self.abort_transport(ERR_INTERNAL, 0, b"no aes hardware");
                    return;
                }
            }
        }
        if complete && !self.established {
            self.established = true;
            if let Some(h) = &mut self.handshake {
                // Handshake asymmetric crypto and peer verify callback are no longer needed.
                h.crypto = None;
                h.verify_peer = None;
            }
            if self.role == Role::Server {
                // RFC 9001 §4.1.2 & §4.9.2: server handshake is confirmed upon verifying client
                // Finished; queue HANDSHAKE_DONE and discard Handshake keys.
                self.rec.handshake_confirmed = true;
                self.send_handshake_done = true;
                self.discard_initial();
                self.discard_handshake();
            }
        }
    }

    fn apply_peer_transport_params(&mut self, tp: TransportParams) -> bool {
        // RFC 9000 §7.3: authenticate connection IDs carried in transport parameters.
        if tp.initial_source_connection_id != self.peer_initial_scid {
            self.abort_transport(ERR_TRANSPORT_PARAM, frame::CRYPTO, b"initial_scid mismatch");
            return false;
        }
        if self.role == Role::Client {
            if tp.original_destination_connection_id != Some(self.client_initial_dcid) {
                self.abort_transport(ERR_TRANSPORT_PARAM, frame::CRYPTO, b"original_dcid mismatch");
                return false;
            }
            if tp.retry_source_connection_id.is_some() {
                self.abort_transport(ERR_TRANSPORT_PARAM, frame::CRYPTO, b"unexpected retry_scid");
                return false;
            }
        }
        self.peer_max_udp = (tp.max_udp_payload_size as usize).max(MIN_INITIAL_UDP);
        self.peer_max_datagram_frame = tp.max_datagram_frame_size as usize;
        self.peer_ack_delay_exponent = tp.ack_delay_exponent as u32;
        self.rec.max_ack_delay = tp.max_ack_delay.saturating_mul(1000);
        self.peer_max_data = tp.initial_max_data;
        self.peer_initial_max_streams_bidi = tp.initial_max_streams_bidi;
        self.peer_max_streams_bidi = tp.initial_max_streams_bidi;
        self.peer_max_streams_uni = tp.initial_max_streams_uni;
        self.peer_tp = Some(tp);
        self.peer_tp_applied = true;
        for s in &mut self.streams {
            let init_max = if !is_bidi(s.id) {
                self.peer_tp.as_ref().unwrap().initial_max_stream_data_uni
            } else if is_locally_initiated(self.role, s.id) {
                self.peer_tp.as_ref().unwrap().initial_max_stream_data_bidi_remote
            } else {
                self.peer_tp.as_ref().unwrap().initial_max_stream_data_bidi_local
            };
            s.send_max = init_max;
        }
        true
    }

    fn discard_initial(&mut self) {
        if self.rec.is_discarded(Space::Initial) {
            return;
        }
        self.initial_tx = None;
        self.initial_rx = None;
        self.spaces[Space::Initial as usize].clear_handshake();
        self.rec.discard_space(Space::Initial);
    }

    fn discard_handshake(&mut self) {
        if self.rec.is_discarded(Space::Handshake) {
            return;
        }
        self.hs_tx = None;
        self.hs_rx = None;
        self.spaces[Space::Handshake as usize].clear_handshake();
        self.rec.discard_space(Space::Handshake);
    }

    // MARK: timers

    fn idle_deadline(&self) -> Option<u64> {
        let last = self.last_activity?;
        let local = self.local_tp.max_idle_timeout.saturating_mul(1000);
        let peer = self
            .peer_tp
            .as_ref()
            .map_or(0, |tp| tp.max_idle_timeout.saturating_mul(1000));
        let base = match (local, peer) {
            (0, 0) => return None,
            (0, p) => p,
            (l, 0) => l,
            (l, p) => l.min(p),
        };
        let dur = base.max(self.rec.pto_period().saturating_mul(3));
        Some(last.saturating_add(dur))
    }

    pub fn timeout(&self) -> Option<u64> {
        if self.closed {
            return None;
        }
        let dg = self.dg_out.front().map(|(_, t)| t + self.dg_max_wait_us);
        let rec_t = self.rec.timeout(self.role == Role::Client, self.hs_tx.is_some());
        let key_discard = self.app_keys.as_ref().and_then(|k| k.prev_discard_at());
        [
            rec_t,
            self.spaces[Space::App as usize].ack_deadline,
            dg,
            self.audio_out.front().map(|(_, t)| t.saturating_add(AUDIO_MAX_WAIT_US)),
            key_discard,
            self.idle_deadline(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    pub fn on_timeout(&mut self, now: u64) {
        if self.closed {
            return;
        }
        if self.idle_deadline().is_some_and(|t| t <= now) {
            self.closed = true;
            if self.close_reason.is_none() {
                self.close_reason = Some(CloseReason::IdleTimeout);
            }
            return;
        }
        if let Some(keys) = &mut self.app_keys {
            keys.on_timeout(now);
        }
        let app_sp = &mut self.spaces[Space::App as usize];
        if app_sp.ack_deadline.is_some_and(|t| t <= now) {
            app_sp.ack_now = true;
            app_sp.ack_deadline = None;
        }
        let is_client = self.role == Role::Client;
        let has_hs = self.hs_tx.is_some();
        if self.rec.timeout(is_client, has_hs).is_some_and(|t| t <= now) {
            let mut ev = Ev {
                spaces: &mut self.spaces,
                streams: &mut self.streams,
                stats: &mut self.stats,
                send_handshake_done: &mut self.send_handshake_done,
                handshake_done_acked: &mut self.handshake_done_acked,
                local_max_data: self.local_max_data,
                acked_max_data: &mut self.acked_max_data,
                send_max_data: &mut self.send_max_data,
                local_max_streams_bidi: self.local_max_streams_bidi,
                acked_max_streams_bidi: &mut self.acked_max_streams_bidi,
                send_max_streams_bidi: &mut self.send_max_streams_bidi,
            };
            if let Some(space) = self.rec.on_timeout(now, is_client, has_hs, &mut ev) {
                self.stats.ptos += 1;
                self.spaces[space as usize].probes = 2;
            }
        }
    }

    // MARK: sending

    /// Writes the next UDP datagram into `out` (at least `max_packet` long). Returns its length,
    /// or `None` when there's nothing to send now.
    pub fn poll_transmit(&mut self, now: u64, out: &mut [u8]) -> Option<usize> {
        if self.closed {
            return None;
        }
        if self.closing.as_ref().is_some_and(|c| c.sent) {
            return None;
        }
        let max_udp = self.max_packet.min(self.peer_max_udp).min(out.len());
        let amp_cap = if self.addr_validated {
            max_udp
        } else {
            let budget = self
                .bytes_rx_unvalidated
                .saturating_mul(3)
                .saturating_sub(self.bytes_tx_unvalidated);
            (budget as usize).min(max_udp)
        };

        // Fast path once handshake is confirmed: skip Initial & Handshake checks cleanly.
        if (!self.rec.is_discarded(Space::Initial) || !self.rec.is_discarded(Space::Handshake))
            && let Some(n) = self.poll_transmit_handshake(now, &mut out[..amp_cap])
        {
            if !self.addr_validated {
                self.bytes_tx_unvalidated = self.bytes_tx_unvalidated.saturating_add(n as u64);
            }
            if self.last_activity.is_none() {
                self.last_activity = Some(now);
            }
            return Some(n);
        }

        self.app_keys.as_ref()?;
        // Only send 1-RTT traffic once established (or closing in App space).
        let closing_app = self.closing.as_ref().is_some_and(|c| !c.sent && c.space == Space::App);
        if !self.established && !closing_app {
            return None;
        }
        let n = self.poll_transmit_app(now, &mut out[..amp_cap])?;
        if !self.addr_validated {
            self.bytes_tx_unvalidated = self.bytes_tx_unvalidated.saturating_add(n as u64);
        }
        if self.last_activity.is_none() {
            self.last_activity = Some(now);
        }
        Some(n)
    }

    fn space_wants_send(&self, space: Space) -> bool {
        if self.rec.is_discarded(space) {
            return false;
        }
        let has_key = match space {
            Space::Initial => self.initial_tx.is_some(),
            Space::Handshake => self.hs_tx.is_some(),
            Space::App => self.app_keys.is_some(),
        };
        if !has_key {
            return false;
        }
        if self.closing.as_ref().is_some_and(|c| !c.sent && c.space == space) {
            return true;
        }
        if self.closing.is_some() {
            return false;
        }
        let sp = &self.spaces[space as usize];
        sp.crypto_send.has_data() || (sp.ack_pending > 0 && sp.ack_now) || sp.probes > 0
    }

    /// Coalesces Initial and Handshake packets into one UDP datagram when possible, enforcing
    /// RFC 9000 §14.1's 1200-byte minimum datagram size whenever an Initial packet is included.
    fn poll_transmit_handshake(&mut self, now: u64, out: &mut [u8]) -> Option<usize> {
        // RFC 9001 §4.9.1: once the client has Handshake data to send (e.g. Finished), it sends
        // Handshake and discards Initial keys rather than sending further Initial packets.
        let client_switching_to_hs = self.role == Role::Client
            && self.hs_tx.is_some()
            && self.spaces[Space::Handshake as usize].crypto_send.has_data()
            && !self.closing.as_ref().is_some_and(|c| c.space == Space::Initial);

        let want_init = !client_switching_to_hs && self.space_wants_send(Space::Initial);
        let want_hs = self.space_wants_send(Space::Handshake);
        if !want_init && !want_hs {
            return None;
        }

        let mut written = 0usize;
        let mut included_init_pad = false;

        if want_init {
            // RFC 9000 §14.1: client Initials and ack-eliciting server Initials must reach
            // 1200 B. When Handshake will coalesce in the same datagram, let Handshake carry
            // the padding; if Initial data alone leaves too little room (e.g. a ~1.2 KiB
            // X25519MLKEM768 ServerHello), pad Initial directly so the datagram never falls
            // short of 1200 B. ACK-only server Initials aren't ack-eliciting and don't need
            // padding (preserving the 3x anti-amplification budget on multi-packet ClientHellos).
            let init_sp = &self.spaces[Space::Initial as usize];
            let init_needs_pad = self.role == Role::Client || init_sp.crypto_send.has_data() || init_sp.probes > 0;
            let init_may_leave_room = want_hs
                && init_sp.probes == 0
                && out.len() >= MIN_INITIAL_UDP
                && (init_sp.crypto_send.unsent() as usize).saturating_add(224) <= out.len();
            let pad_init_to = if !init_needs_pad || init_may_leave_room {
                0
            } else {
                MIN_INITIAL_UDP
            };
            if pad_init_to > out.len() {
                return None; // amplification-blocked until client sends more
            }
            if let Some((n, eliciting)) = self.write_long_packet(Space::Initial, now, out, pad_init_to) {
                written += n;
                included_init_pad = self.role == Role::Client || eliciting;
            }
        }

        if want_hs {
            let min_hs = if included_init_pad && written < MIN_INITIAL_UDP {
                MIN_INITIAL_UDP - written
            } else {
                0
            };
            if out.len().saturating_sub(written) >= min_hs.max(64)
                && let Some((n, _)) = self.write_long_packet(Space::Handshake, now, &mut out[written..], min_hs)
            {
                written += n;
                if self.role == Role::Client {
                    // RFC 9001 §4.9.1: client discards Initial keys when first sending Handshake.
                    self.discard_initial();
                }
            }
        }

        // Edge case: Initial + Handshake wanted coalescing, Handshake didn't fit after Initial,
        // and Initial wasn't padded yet. Re-try Initial padded on its own next time? No: we only
        // skip Initial padding when `want_hs` AND `out.len() >= MIN_INITIAL_UDP` — if Handshake
        // always fits in remaining space (Initial is ~170 B, leaving > 1000 B!), Handshake always
        // writes and pads up to MIN_INITIAL_UDP! Just in case Initial was huge (> 1136 B), pad
        // Initial directly if it left < 64 B (handled below by `want_hs` still writing >= 64 B).
        if written > 0 { Some(written) } else { None }
    }

    fn write_long_packet(
        &mut self,
        space: Space,
        now: u64,
        out: &mut [u8],
        min_packet_len: usize,
    ) -> Option<(usize, bool)> {
        let sidx = space as usize;
        let probe = self.spaces[sidx].probes > 0;
        if probe
            && !self.spaces[sidx].crypto_send.has_data()
            && let Some(old) = self.rec.oldest_in_flight(space).copied()
        {
            for c in old.chunks() {
                if c.stream == STREAM_CRYPTO {
                    self.spaces[sidx].crypto_send.on_lost(c.offset, c.len as u64, false);
                }
            }
        }

        let pn = self.rec.next_pn(space);
        let first_byte = match space {
            Space::Initial => 0xc0 | (PN_LEN as u8 - 1),
            Space::Handshake => 0xe0 | (PN_LEN as u8 - 1),
            Space::App => unreachable!(),
        };
        // Header: 1 + 4 (ver) + 1 + dcid + 1 + scid + [1 token len] + 2 (length varint) + 4 (pn).
        let dcid = self.tx_cid;
        let scid = self.local_cid;
        let hdr_before_len = 1 + 4 + 1 + dcid.len() + 1 + scid.len() + if space == Space::Initial { 1 } else { 0 };
        let pn_offset = hdr_before_len + 2;
        let hdr_end = pn_offset + PN_LEN;
        if out.len() < hdr_end + TAG_LEN + 4 {
            return None;
        }
        out[0] = first_byte;
        out[1..5].copy_from_slice(&1u32.to_be_bytes());
        let mut p = 5;
        out[p] = dcid.len() as u8;
        p += 1;
        out[p..p + dcid.len()].copy_from_slice(dcid.as_slice());
        p += dcid.len();
        out[p] = scid.len() as u8;
        p += 1;
        out[p..p + scid.len()].copy_from_slice(scid.as_slice());
        p += scid.len();
        if space == Space::Initial {
            out[p] = 0; // empty token
            p += 1;
        }
        let len_offset = p;
        out[len_offset..len_offset + 2].copy_from_slice(&[0x40, 0x00]); // patched below
        out[pn_offset..hdr_end].copy_from_slice(&(pn as u32).to_be_bytes());

        let out_len = out.len();
        let limit = out_len - TAG_LEN;
        let mut w = Writer::new(&mut out[..limit], hdr_end);
        let mut sent = SentPacket::new(pn, now, 0, false);

        // CONNECTION_CLOSE takes precedence if aborting in this space.
        if let Some(cf) = &mut self.closing {
            if !cf.sent && cf.space == space {
                let need = frame::connection_close_len(cf.app, cf.error, cf.frame_type, &cf.reason);
                if w.left() >= need {
                    frame::write_connection_close(&mut w, cf.app, cf.error, cf.frame_type, &cf.reason);
                    cf.sent = true;
                    // Pad if needed for client Initial.
                    let cur_total = w.pos + TAG_LEN;
                    if cur_total < min_packet_len && min_packet_len <= out_len {
                        w.pad_zeros(min_packet_len - cur_total);
                    }
                    let payload = w.pos - hdr_end;
                    let wire_len = PN_LEN + payload + TAG_LEN;
                    out[len_offset..len_offset + 2].copy_from_slice(&(0x4000u16 | wire_len as u16).to_be_bytes());
                    let key = match space {
                        Space::Initial => self.initial_tx.as_ref().unwrap(),
                        Space::Handshake => self.hs_tx.as_ref().unwrap(),
                        Space::App => unreachable!(),
                    };
                    let n = key.protect(out, pn_offset, PN_LEN, pn, payload);
                    self.rec.on_sent(space, sent);
                    self.stats.packets_sent += 1;
                    return Some((n, false));
                }
            }
            return None;
        }

        let mut wrote_ack = false;
        if self.spaces[sidx].ack_pending > 0 && self.spaces[sidx].ack_now {
            self.write_ack(space, now, &mut w);
            wrote_ack = true;
        }

        while (sent.n_chunks as usize) < MAX_CHUNKS {
            let left = w.left();
            let overhead = frame::crypto_header_len(u32::MAX as u64, 0) + 2;
            if left <= overhead + 1 {
                break;
            }
            let Some((offset, data, _)) = self.spaces[sidx].crypto_send.next_chunk(left - overhead) else {
                break;
            };
            frame::write_crypto(&mut w, offset, data);
            sent.chunks[sent.n_chunks as usize] = Chunk {
                stream: STREAM_CRYPTO,
                offset,
                len: data.len() as u32,
                fin: false,
            };
            sent.n_chunks += 1;
            sent.ack_eliciting = true;
        }

        if probe && !sent.ack_eliciting {
            w.varint(frame::PING);
            sent.ack_eliciting = true;
        }

        if !sent.ack_eliciting && !wrote_ack {
            return None;
        }

        // Pad to `min_packet_len` when required (RFC 9000 §14.1: 1200 B for client Initial /
        // ack-eliciting server Initial).
        let need_pad = space == Space::Initial && (self.role == Role::Client || sent.ack_eliciting)
            || (space == Space::Handshake && min_packet_len > 0);
        if need_pad {
            let cur_total = w.pos + TAG_LEN;
            if cur_total < min_packet_len && min_packet_len <= out_len {
                w.pad_zeros(min_packet_len - cur_total);
            }
        }

        let payload = w.pos - hdr_end;
        let wire_len = PN_LEN + payload + TAG_LEN;
        debug_assert!(wire_len < 16_384);
        out[len_offset..len_offset + 2].copy_from_slice(&(0x4000u16 | wire_len as u16).to_be_bytes());
        let key = match space {
            Space::Initial => self.initial_tx.as_ref().unwrap(),
            Space::Handshake => self.hs_tx.as_ref().unwrap(),
            Space::App => unreachable!(),
        };
        let n = key.protect(out, pn_offset, PN_LEN, pn, payload);
        let eliciting = sent.ack_eliciting;
        if eliciting {
            sent.size = n as u32;
            if probe {
                self.spaces[sidx].probes -= 1;
            }
        }
        self.rec.on_sent(space, sent);
        self.stats.packets_sent += 1;
        Some((n, eliciting))
    }

    fn poll_transmit_app(&mut self, now: u64, out: &mut [u8]) -> Option<usize> {
        let sidx = Space::App as usize;
        // Automatic key update before AES-128-GCM's 2^23 confidentiality limit (RFC 9001 §6.6).
        if let Some(keys) = &mut self.app_keys {
            if keys.aead_limit_exceeded() && self.closing.is_none() {
                self.abort_transport(ERR_AEAD_LIMIT_REACHED, 0, b"aead confidentiality limit");
            } else if keys.should_auto_update(self.rec.handshake_confirmed, self.rec.largest_acked(Space::App)) {
                keys.initiate_update(self.rec.handshake_confirmed, self.rec.largest_acked(Space::App));
            }
        }

        let probe = self.spaces[sidx].probes > 0;
        let has_app_work = self
            .streams
            .iter()
            .any(|s| s.send.has_data() || s.send_max_stream_data || s.send_reset)
            || self.send_max_data
            || self.send_max_streams_bidi
            || self.send_handshake_done;
        if probe
            && !has_app_work
            && let Some(old) = self.rec.oldest_in_flight(Space::App).copied()
        {
            for c in old.chunks() {
                if let Some(s) = self.streams.iter_mut().find(|s| s.id == c.stream) {
                    s.send.on_lost(c.offset, c.len as u64, c.fin);
                }
            }
            if old.has_handshake_done && !self.handshake_done_acked {
                self.send_handshake_done = true;
            }
            if old.max_data_sent > 0 && self.local_max_data > self.acked_max_data {
                self.send_max_data = true;
            }
            if old.max_streams_bidi_sent > 0 && self.local_max_streams_bidi > self.acked_max_streams_bidi {
                self.send_max_streams_bidi = true;
            }
            if let Some((id, _)) = old.max_stream_data_sent
                && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
                && s.recv_max > s.acked_recv_max
            {
                s.send_max_stream_data = true;
            }
            if let Some(id) = old.reset_stream_id
                && let Some(s) = self.streams.iter_mut().find(|s| s.id == id)
                && !s.reset_acked
            {
                s.send_reset = true;
            }
        }

        let cid_len = self.tx_cid.len();
        let hdr_end = 1 + cid_len + PN_LEN;
        if out.len() < hdr_end + TAG_LEN + 4 {
            return None;
        }

        let pn = self.rec.next_pn(Space::App);
        out[0] = 0x40 | (PN_LEN as u8 - 1);
        out[1..1 + cid_len].copy_from_slice(self.tx_cid.as_slice());
        out[1 + cid_len..hdr_end].copy_from_slice(&(pn as u32).to_be_bytes());
        let out_len = out.len();
        let limit = out_len - TAG_LEN;
        let mut w = Writer::new(&mut out[..limit], hdr_end);
        let mut sent = SentPacket::new(pn, now, 0, false);

        if let Some(cf) = &mut self.closing {
            if !cf.sent && cf.space == Space::App {
                let need = frame::connection_close_len(cf.app, cf.error, cf.frame_type, &cf.reason);
                if w.left() >= need {
                    frame::write_connection_close(&mut w, cf.app, cf.error, cf.frame_type, &cf.reason);
                    cf.sent = true;
                    let payload = w.pos - hdr_end;
                    let n = self
                        .app_keys
                        .as_mut()
                        .unwrap()
                        .protect(out, 1 + cid_len, PN_LEN, pn, payload);
                    self.rec.on_sent(Space::App, sent);
                    self.stats.packets_sent += 1;
                    return Some(n);
                }
            }
            return None;
        }

        let room = if probe { u64::MAX } else { self.rec.room() };
        let res = reserve(self.max_packet, self.rec.cc.window());
        let mut blocked = false;

        let sp = &self.spaces[sidx];
        let want_ack = sp.ack_pending > 0 && (sp.ack_now || sp.ack_deadline.is_some_and(|t| t <= now));
        let mut wrote_ack = false;
        if want_ack {
            self.write_ack(Space::App, now, &mut w);
            wrote_ack = true;
        }

        // High-priority QUIC control frames: HANDSHAKE_DONE, PATH_RESPONSE, RETIRE_CID, flow control.
        if self.send_handshake_done && w.left() >= 1 {
            frame::write_handshake_done(&mut w);
            self.send_handshake_done = false;
            sent.has_handshake_done = true;
            sent.ack_eliciting = true;
        }
        if let Some(data) = self.path_response
            && w.left() >= 9
        {
            frame::write_path_response(&mut w, &data);
            self.path_response = None;
            sent.ack_eliciting = true;
        }
        while let Some(&seq) = self.retire_cids.first() {
            if w.left() < 1 + frame::varint_len(seq) {
                break;
            }
            frame::write_retire_cid(&mut w, seq);
            self.retire_cids.remove(0);
            sent.ack_eliciting = true;
        }
        if self.send_max_data && w.left() > frame::varint_len(self.local_max_data) {
            frame::write_max_data(&mut w, self.local_max_data);
            self.send_max_data = false;
            sent.max_data_sent = self.local_max_data;
            sent.ack_eliciting = true;
        }
        if self.send_max_streams_bidi && w.left() > frame::varint_len(self.local_max_streams_bidi) {
            frame::write_max_streams(&mut w, true, self.local_max_streams_bidi);
            self.send_max_streams_bidi = false;
            sent.max_streams_bidi_sent = self.local_max_streams_bidi;
            sent.ack_eliciting = true;
        }
        for s in &mut self.streams {
            if s.send_max_stream_data {
                let need = 1 + frame::varint_len(s.id) + frame::varint_len(s.recv_max);
                if w.left() >= need {
                    frame::write_max_stream_data(&mut w, s.id, s.recv_max);
                    s.send_max_stream_data = false;
                    sent.max_stream_data_sent = Some((s.id, s.recv_max));
                    sent.ack_eliciting = true;
                    break;
                }
            }
        }
        for s in &mut self.streams {
            if s.send_reset
                && let Some((err, final_size)) = s.reset_params
            {
                let need = 1 + frame::varint_len(s.id) + frame::varint_len(err) + frame::varint_len(final_size);
                if w.left() >= need {
                    frame::write_reset_stream(&mut w, s.id, err, final_size);
                    s.send_reset = false;
                    sent.reset_stream_id = Some(s.id);
                    sent.ack_eliciting = true;
                    break;
                }
            }
        }

        let fits = |floor: u64| room > floor;
        // Control streams first, then live audio, normal/video streams and tiles.
        // Even during a PTO probe audio must leave the control reserve intact.
        for (prio, floor) in [(StreamPriority::Control, 0u64), (StreamPriority::Normal, res)] {
            if prio == StreamPriority::Normal {
                while let Some((d, created)) = self.audio_out.front() {
                    let need = 1 + frame::varint_len(d.len() as u64) + d.len();
                    if now.saturating_sub(created) >= AUDIO_MAX_WAIT_US || need > self.peer_max_datagram_frame {
                        self.audio_out.pop();
                        self.stats.datagrams_dropped_send += 1;
                        continue;
                    }
                    if self.rec.room().saturating_sub(res) < (w.pos + need + TAG_LEN) as u64 {
                        blocked = true;
                        break;
                    }
                    if w.left() < need {
                        break;
                    }
                    w.varint(frame::DATAGRAM_LEN);
                    w.varint(d.len() as u64);
                    w.bytes(d);
                    self.audio_out.pop();
                    sent.has_datagram = true;
                    sent.ack_eliciting = true;
                    self.stats.datagrams_sent += 1;
                    break;
                }
            }
            if !fits(floor) {
                blocked |= self.streams.iter().any(|s| s.priority == prio && s.send.has_data());
                continue;
            }
            for i in 0..self.streams.len() {
                if self.streams[i].priority != prio {
                    continue;
                }
                while (sent.n_chunks as usize) < MAX_CHUNKS {
                    let s = &mut self.streams[i];
                    let id = s.id;
                    let left = w.left();
                    let overhead = frame::stream_header_len(id, u32::MAX as u64, 0) + 2;
                    if left <= overhead + 1 {
                        break;
                    }
                    let stream_credit = s.send_max.saturating_sub(s.send.highest_sent());
                    let conn_credit = self.peer_max_data.saturating_sub(self.data_sent);
                    let new_cap = stream_credit.min(conn_credit).min(usize::MAX as u64) as usize;
                    let Some((offset, data, fin, new_used)) = s.send.next_chunk_capped(left - overhead, new_cap) else {
                        break;
                    };
                    frame::write_stream(&mut w, id, offset, data, fin);
                    self.data_sent = self.data_sent.saturating_add(new_used as u64);
                    sent.chunks[sent.n_chunks as usize] = Chunk {
                        stream: id,
                        offset,
                        len: data.len() as u32,
                        fin,
                    };
                    sent.n_chunks += 1;
                    sent.ack_eliciting = true;
                }
            }
        }

        // Datagrams: one that can't fit the window within `dg_max_wait_us` of being queued is dropped.
        while let Some((d, queued)) = self.dg_out.front() {
            let need = 1 + frame::varint_len(d.len() as u64) + d.len();
            if self.peer_max_datagram_frame == 0 || need > self.peer_max_datagram_frame {
                self.dg_out.pop();
                self.stats.datagrams_dropped_send += 1;
                continue;
            }
            if !probe && !fits(res) {
                blocked = true;
                if now.saturating_sub(queued) < self.dg_max_wait_us {
                    break;
                }
                self.dg_out.pop();
                self.stats.datagrams_dropped_send += 1;
                continue;
            }
            if w.left() < need || sent.has_datagram {
                break; // the next packet
            }
            w.varint(frame::DATAGRAM_LEN);
            w.varint(d.len() as u64);
            w.bytes(d);
            self.dg_out.pop();
            sent.has_datagram = true;
            sent.ack_eliciting = true;
            self.stats.datagrams_sent += 1;
        }

        if (probe || self.ping_pending) && !sent.ack_eliciting && w.left() >= 1 {
            w.varint(frame::PING);
            self.ping_pending = false;
            sent.ack_eliciting = true;
        } else if sent.ack_eliciting {
            self.ping_pending = false;
        }

        if !sent.ack_eliciting && !wrote_ack {
            return None;
        }

        if self.pad_next_app_to_mtu {
            self.pad_next_app_to_mtu = false;
            let peer_cap = self
                .peer_tp
                .as_ref()
                .map_or(self.peer_max_udp, |tp| tp.max_udp_payload_size as usize);
            let target_mtu = self.max_packet.min(peer_cap).max(MIN_INITIAL_UDP);
            let pad_to = target_mtu.min(out_len);
            let cur_total = w.pos + TAG_LEN;
            if out_len >= MIN_INITIAL_UDP && cur_total < pad_to {
                w.pad_zeros(pad_to - cur_total);
            }
        }

        let payload = w.pos - hdr_end;
        let n = self
            .app_keys
            .as_mut()
            .unwrap()
            .protect(out, 1 + cid_len, PN_LEN, pn, payload);
        if blocked {
            self.blocked_at = Some(now);
        }
        if sent.ack_eliciting {
            sent.size = n as u32;
            let in_flight = self.rec.bytes_in_flight + n as u64;
            sent.cwnd_limited = 2 * in_flight >= self.rec.cc.window()
                || self
                    .blocked_at
                    .is_some_and(|t| now.saturating_sub(t) <= self.rec.smoothed_rtt);
            if probe {
                self.spaces[sidx].probes -= 1;
            }
        }
        self.rec.on_sent(Space::App, sent);
        self.stats.packets_sent += 1;
        Some(n)
    }

    fn write_ack(&mut self, space: Space, now: u64, w: &mut Writer) {
        let sp = &mut self.spaces[space as usize];
        let Some((_, end)) = sp.rx_pns.last() else { return };
        let largest = end - 1;
        let delay = if space == Space::App {
            now.saturating_sub(sp.largest_rx_time) >> LOCAL_ACK_DELAY_EXPONENT
        } else {
            0
        };
        let mut ranges = sp.rx_pns.iter().rev();
        let (s0, _) = ranges.next().unwrap();
        let extra = (sp.rx_pns.len() - 1).min(w.left().saturating_sub(40) / 16);
        w.varint(frame::ACK);
        w.varint(largest);
        w.varint(delay);
        w.varint(extra as u64);
        w.varint(largest - s0);
        let mut prev_lo = s0;
        for (s, e) in ranges.take(extra) {
            let hi = e - 1;
            w.varint(prev_lo - hi - 2);
            w.varint(hi - s);
            prev_lo = s;
        }
        sp.ack_pending = 0;
        sp.ack_now = false;
        sp.ack_deadline = None;
    }
}

/// Peeks the Destination Connection ID (DCID) from a raw QUIC UDP datagram for server
/// demultiplexing. Returns `(dcid, is_v1_initial)` or `None` if malformed / missing fixed bit.
pub fn peek_dcid(pkt: &[u8], local_cid_len: usize) -> Option<(Cid, bool)> {
    let first = *pkt.first()?;
    if first & 0x40 == 0 {
        return None;
    }
    if first & 0x80 != 0 {
        if pkt.len() < 6 {
            return None;
        }
        let dcid_len = pkt[5] as usize;
        if dcid_len > 20 || pkt.len() < 6 + dcid_len {
            return None;
        }
        let dcid = Cid::from_slice(&pkt[6..6 + dcid_len])?;
        let version = u32::from_be_bytes([pkt[1], pkt[2], pkt[3], pkt[4]]);
        let is_initial = version == 1 && (first & 0x30) == 0;
        Some((dcid, is_initial))
    } else {
        if local_cid_len > 20 || pkt.len() < 1 + local_cid_len {
            return None;
        }
        let dcid = Cid::from_slice(&pkt[1..1 + local_cid_len])?;
        Some((dcid, false))
    }
}

enum LongErr {
    Skip(usize),
    Stop,
}

struct InertCrypto;

impl Crypto for InertCrypto {
    fn random(&mut self, out: &mut [u8]) {
        out.fill(0);
    }

    fn ecdh_generate(&mut self) -> Result<[u8; 65], crate::tls::CryptoError> {
        Err(crate::tls::CryptoError)
    }

    fn ecdh_agree(&mut self, _: &[u8; 65]) -> Result<[u8; 32], crate::tls::CryptoError> {
        Err(crate::tls::CryptoError)
    }

    fn sign(&mut self, _: &[u8]) -> Result<Vec<u8>, crate::tls::CryptoError> {
        Err(crate::tls::CryptoError)
    }

    fn verify(&mut self, _: &[u8; 65], _: &[u8], _: &[u8]) -> bool {
        false
    }
}

#[cfg(all(test, feature = "sim"))]
mod audio_tests {
    use super::*;
    use crate::sim::test_keys;

    #[test]
    fn control_then_audio_before_video_and_tiles() {
        let (tx, rx) = test_keys(b"audio-priority").unwrap();
        let mut host = Connection::new(tx, 1200);
        let mut viewer = Connection::new(rx, 1200);
        viewer.role = Role::Client; // VIDEO is server-initiated and unidirectional.
        host.send_datagram(0, &[4; 90]);
        host.write_video(&[5; 4096]);
        host.send_audio_datagram(0, &[7; 120]);
        host.write_control(&[1; 1100]);
        let mut wire = [0; 1200];
        let mut data = [0; 128];
        let n = host.poll_transmit(0, &mut wire).unwrap();
        viewer.recv(1, &mut wire[..n]);
        assert_eq!(viewer.stream_readable(CONTROL).len(), 1100);
        assert_eq!(host.audio_out.len, 1);
        let n = host.poll_transmit(2, &mut wire).unwrap();
        viewer.recv(3, &mut wire[..n]);
        assert_eq!(viewer.recv_datagram(&mut data), Some(120));
        assert_eq!(data[..120], [7; 120]);
        assert!(!viewer.stream_readable(VIDEO).is_empty());
        assert_eq!(host.dg_out.len, 1);
    }

    #[test]
    fn audio_is_bounded_expires_and_leaves_control_reserve() {
        let (tx, _) = test_keys(b"audio-expiry").unwrap();
        let mut host = Connection::new(tx, 1200);
        let mut wire = [0; 1200];
        for i in 0..=(AUDIO_QUEUE as u64) {
            assert!(host.send_audio_datagram(i, &[i as u8; 120]));
        }
        assert_eq!(host.audio_out.len, AUDIO_QUEUE);
        assert_eq!(host.audio_out.front().unwrap().1, 1);
        let window = host.rec.cc.window();
        host.rec.bytes_in_flight = window - reserve(1200, window);
        assert_eq!(host.poll_transmit(AUDIO_QUEUE as u64 + 1, &mut wire), None);
        host.write_control(b"control");
        assert!(host.poll_transmit(AUDIO_QUEUE as u64 + 2, &mut wire).is_some());
        assert_eq!(host.audio_out.len, AUDIO_QUEUE);
        host.rec.bytes_in_flight = 0;
        assert_eq!(
            host.poll_transmit(AUDIO_MAX_WAIT_US + AUDIO_QUEUE as u64 + 1, &mut wire),
            None
        );
        assert_eq!(host.audio_out.len, 0);
        host.send_audio_datagram(AUDIO_MAX_WAIT_US + AUDIO_QUEUE as u64 + 2, b"revoked");
        host.discard_audio();
        assert_eq!(
            host.poll_transmit(AUDIO_MAX_WAIT_US + AUDIO_QUEUE as u64 + 3, &mut wire),
            None
        );
    }

    #[test]
    fn cwnd_held_tile_datagrams_drain_within_wait_and_discard_on_revoke() {
        let (tx, _) = test_keys(b"tile-hold-revoke").unwrap();
        let mut host = Connection::new(tx, 1232);
        host.local_tp = TransportParams::glassact(1232);
        host.peer_tp = Some(TransportParams::glassact(1232));
        host.dg_max_wait_us = 30_000;
        let mut wire = [0u8; 1232];

        // Fill cwnd up to reserve: queued tile datagram is held (not self-dropped) within 30 ms.
        let window = host.rec.cc.window();
        host.rec.bytes_in_flight = window - reserve(1232, window);
        let payload = [0xABu8; 600];
        assert!(host.send_datagram(1_000, &payload));
        assert_eq!(host.queued_datagram_payload_bytes(), payload.len());
        assert_eq!(host.poll_transmit(5_000, &mut wire), None);
        assert_eq!(host.stats.datagrams_dropped_send, 0);
        assert_eq!(host.queued_datagram_payload_bytes(), payload.len());

        // Once cwnd opens within 30 ms (`t = 20 ms`), the held fragment transmits with 0 drops.
        host.rec.bytes_in_flight = 0;
        assert!(host.poll_transmit(20_000, &mut wire).is_some());
        assert_eq!(host.stats.datagrams_sent, 1);
        assert_eq!(host.stats.datagrams_dropped_send, 0);
        assert_eq!(host.queued_datagram_payload_bytes(), 0);

        // Queue another held datagram, then simulate `revokeMedia()` (`discard_datagrams`):
        // freeing cwnd and flushing a final control message must emit ZERO held tile datagrams.
        host.rec.bytes_in_flight = window - reserve(1232, window);
        assert!(host.send_datagram(25_000, &payload));
        assert_eq!(host.poll_transmit(26_000, &mut wire), None);
        assert_eq!(host.queued_datagram_payload_bytes(), payload.len());
        host.discard_datagrams();
        assert_eq!(host.queued_datagram_payload_bytes(), 0);
        assert_eq!(host.stats.datagrams_dropped_send, 1);
        host.rec.bytes_in_flight = 0;
        assert_eq!(host.poll_transmit(27_000, &mut wire), None);
        assert_eq!(host.stats.datagrams_sent, 1);
    }

    #[test]
    fn bidi_stream_resets_replenish_max_streams_and_clear_polled_ends() {
        let (tx, rx) = test_keys(b"max-streams-replenish").unwrap();
        let mut host = Connection::new(tx, 1200);
        let mut viewer = Connection::new(rx, 1200);
        host.local_tp = TransportParams::glassact(1200);
        viewer.local_tp = TransportParams::glassact(1200);
        viewer.role = Role::Client;

        // Before the peer sends MAX_STREAMS_BIDI (> 64), abort credits respect the legacy
        // 32-stream poll safety cap (`26 - next_local_bidi(1) = 25`).
        assert_eq!(host.video_abort_credits(), 25);

        let mut wire = [0u8; 1200];
        let mut polled = [0u64; 32];
        let mut now = 1_000u64;

        // Reset 100 consecutive bidi video streams (well past both 32 and initial 64).
        for round in 0..100u64 {
            let sid = host
                .open_stream(true, StreamPriority::Normal)
                .expect("replenished bidi stream credit must allow > 64 resets");
            host.stream_write(sid, &[0x56, round as u8]);
            while let Some(n) = host.poll_transmit(now, &mut wire) {
                now += 100;
                viewer.recv(now, &mut wire[..n]);
            }
            // Truncate unsent tail + send RESET_STREAM error 1.
            host.stream_write(sid, &[0xAA; 8192]);
            assert!(host.stream_unsent(sid) >= 8192);
            host.stream_reset(sid, 1);
            assert_eq!(host.stream_unsent(sid), 0);
            assert_eq!(host.stream_unacked(sid), 0);

            while let Some(n) = host.poll_transmit(now, &mut wire) {
                now += 100;
                viewer.recv(now, &mut wire[..n]);
            }
            let n_active = viewer.fill_active_recv_streams(&mut polled);
            assert!(
                polled[..n_active].contains(&sid),
                "viewer must observe reset stream {sid} at round {round}"
            );
            assert!(viewer.stream_was_reset(sid));
            viewer.stream_ack_end(sid);
            let n_after = viewer.fill_active_recv_streams(&mut polled);
            assert!(
                !polled[..n_after].contains(&sid),
                "acknowledged reset stream {sid} must not linger in fill_active_recv_streams"
            );

            // Viewer flushes ACK + MAX_STREAMS_BIDI back to Host.
            now += 30_000;
            viewer.on_timeout(now);
            while let Some(n) = viewer.poll_transmit(now, &mut wire) {
                now += 100;
                host.recv(now, &mut wire[..n]);
            }
            assert!(
                host.video_abort_credits() >= 60,
                "credits must stay replenished after MAX_STREAMS_BIDI (got {})",
                host.video_abort_credits()
            );
        }
    }

    #[test]
    fn send_mtu_ping_pads_to_1200_and_reseeds_rtt_on_path_migration() {
        let (tx, rx) = test_keys(b"path-migration-mtu-ping").unwrap();
        let mut viewer = Connection::new(tx, 1232);
        let mut host = Connection::new(rx, 1232);
        viewer.role = Role::Client;

        let mut wire = [0u8; 1500];
        let mut now = 10_000u64;

        // Seed an initial high-RTT tunnel sample (40 ms RTT).
        viewer.send_ping();
        let n_ping = viewer.poll_transmit(now, &mut wire).expect("initial ping");
        assert!(n_ping < 200, "ordinary keepalive ping stays compact ({n_ping} B)");
        now += 20_000;
        host.recv(now, &mut wire[..n_ping]);
        host.spaces[Space::App as usize].ack_now = true;
        let n_ack = host.poll_transmit(now, &mut wire).expect("initial ack");
        now += 20_000;
        viewer.recv(now, &mut wire[..n_ack]);
        assert!(viewer.rec.has_rtt(), "rtt seeded");
        assert_eq!(viewer.rec.min_rtt, 40_000);
        assert_eq!(viewer.rec.smoothed_rtt, 40_000);

        // Trigger path migration MTU ping: must emit the negotiated session UDP payload size (1232 B)
        // rather than under-validating with a 1200 B probe, and re-seed RTT to 2 ms.
        viewer.send_mtu_ping();
        assert!(
            !viewer.rec.has_rtt(),
            "path migration clears stale tunnel RTT until new ACK"
        );
        let n_mtu = viewer.poll_transmit(now, &mut wire).expect("mtu ping");
        assert_eq!(
            n_mtu, 1232,
            "migration ping on a 1232 B session must pad 1-RTT UDP datagram to 1232 B"
        );

        now += 1_000;
        host.note_path_migration();
        host.recv(now, &mut wire[..n_mtu]);
        host.spaces[Space::App as usize].ack_now = true;
        let n_lan_ack = host.poll_transmit(now, &mut wire).expect("lan ack");
        now += 1_000;
        viewer.recv(now, &mut wire[..n_lan_ack]);

        assert!(viewer.rec.has_rtt(), "lan rtt seeded");
        assert_eq!(viewer.rec.min_rtt, 2_000);
        assert_eq!(viewer.rec.smoothed_rtt, 2_000);

        // On a 1200 B tunnel session, `send_mtu_ping` pads to 1200 B (`MIN_INITIAL_UDP`).
        let (tx1200, _rx1200) = test_keys(b"path-migration-mtu-ping-1200").unwrap();
        let mut tunnel_viewer = Connection::new(tx1200, MIN_INITIAL_UDP);
        tunnel_viewer.role = Role::Client;
        tunnel_viewer.send_mtu_ping();
        let n_tunnel_mtu = tunnel_viewer.poll_transmit(now, &mut wire).expect("1200 B mtu ping");
        assert_eq!(n_tunnel_mtu, MIN_INITIAL_UDP);
    }

    #[test]
    fn datagram_room_accounts_for_packet_framing_and_unsent_streams_without_self_drops() {
        let (tx, rx) = test_keys(b"datagram-room-no-self-drops").unwrap();
        let mut host = Connection::new(tx, 1232);
        let mut viewer = Connection::new(rx, 1232);
        host.local_tp = TransportParams::glassact(1232);
        viewer.local_tp = TransportParams::glassact(1232);
        viewer.role = Role::Client;
        host.peer_max_datagram_frame = 1200;
        viewer.peer_max_datagram_frame = 1200;

        let mut wire = [0u8; 1500];
        let mut now = 1_000u64;

        // Open a video stream and queue a VIDEO_STOP-sized write alongside a burst of full-size
        // tile datagrams gated strictly on `host.datagram_room() > 0` (matching QUICTransport's
        // `pumpDatagrams()` loop before `flush()`).
        let vid = host
            .open_stream(true, StreamPriority::Normal)
            .expect("open video stream");
        host.stream_write(vid, &[0x56; 320]);

        let max_dg = host.max_datagram_payload();
        assert!(max_dg >= 1100);
        let payload = vec![0xA5u8; max_dg];

        for round in 0..8u64 {
            if round % 2 == 1 {
                host.stream_write(vid, &[0x77; 480]);
            }
            let mut queued_this_round = 0usize;
            while host.datagram_room() > 0 {
                assert!(host.send_datagram(now, &payload));
                queued_this_round += 1;
            }
            assert!(queued_this_round > 0, "cwnd must admit datagrams in round {round}");
            while let Some(n) = host.poll_transmit(now, &mut wire) {
                now += 50;
                viewer.recv(now, &mut wire[..n]);
            }
            assert_eq!(
                host.stats.datagrams_dropped_send, 0,
                "datagram_room()-gated burst must never overflow cwnd - res into dg_out self-drops (round {round})"
            );
            assert_eq!(
                host.dg_out.len, 0,
                "every datagram admitted by datagram_room() must transmit in the flush (round {round})"
            );

            viewer.spaces[Space::App as usize].ack_now = true;
            while let Some(n) = viewer.poll_transmit(now, &mut wire) {
                now += 50;
                host.recv(now, &mut wire[..n]);
            }
        }
    }
}

#[cfg(all(test, feature = "sim"))]
mod ack_tests {
    use super::*;
    use crate::sim::test_keys;

    /// Everything `from` has to send at `now`, handed to `to` in order.
    fn deliver(now: u64, from: &mut Connection<NewReno>, to: &mut Connection<NewReno>) -> usize {
        let mut wire = [0; 1200];
        let mut packets = 0;
        while let Some(n) = from.poll_transmit(now, &mut wire) {
            to.recv(now, &mut wire[..n]);
            packets += 1;
        }
        packets
    }

    /// The round trip jumps past the probe timeout, so the Host resends video the Viewer already
    /// has. Both copies are acknowledged, and the stream's unacknowledged bytes must still fall to
    /// zero after it: the Host's delivery watchdog (DESIGN §4.6) reads them.
    #[test]
    fn a_probe_for_delivered_video_does_not_strand_the_unacked_count() {
        let (tx, rx) = test_keys(b"probe").unwrap();
        let mut host = Connection::new(tx, 1200);
        let mut viewer = Connection::new(rx, 1200);
        viewer.role = Role::Client; // VIDEO is server-initiated and unidirectional.
        let mut now = 1_000;
        for _ in 0..20 {
            host.write_video(&[5; 3000]);
            deliver(now, &mut host, &mut viewer);
            now += 30_000; // past the Viewer's delayed ACK
            deliver(now, &mut viewer, &mut host);
        }
        assert_eq!(host.video_unacked(), 0);

        // The Viewer's ACKs are held up until the Host has probed.
        host.write_video(&[6; 3000]);
        deliver(now, &mut host, &mut viewer);
        let mut late = Vec::new();
        let mut wire = [0; 1200];
        while let Some(n) = viewer.poll_transmit(now + 30_000, &mut wire) {
            late.push(wire[..n].to_vec());
        }
        assert!(!late.is_empty());
        now = host.timeout().unwrap().max(now + 30_000);
        host.on_timeout(now);
        assert!(host.stats.ptos > 0);
        assert!(deliver(now, &mut host, &mut viewer) > 0, "the probe");
        for p in &mut late {
            host.recv(now, p);
        }
        for _ in 0..20 {
            now += 30_000;
            deliver(now, &mut viewer, &mut host);
            host.write_video(&[7; 3000]);
            deliver(now, &mut host, &mut viewer);
        }
        now += 30_000;
        deliver(now, &mut viewer, &mut host);
        assert_eq!(viewer.video_readable().len(), 41 * 3000);
        assert_eq!(host.video_unacked(), 0);
    }
}
