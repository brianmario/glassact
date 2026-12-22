//! C API for `glassact-quic` (`Sources/GlassActQUICC/include/glassact_quic.h`),
//! wrapping `Connection<DeliveryRate>` for Swift without per-packet heap allocation.
#![allow(clippy::missing_safety_doc)]

use crate::conn::{ClientConfig, CloseReason, Connection, PeerVerifyFn, ServerConfig, StreamPriority, peek_dcid};
use crate::crypto::aes;
use crate::recovery::DeliveryRate;
use crate::tls::{
    Crypto, CryptoError, X25519_MLKEM768_CLIENT_SHARE_LEN, X25519_MLKEM768_SERVER_SHARE_LEN, X25519_MLKEM768_SHARED_LEN,
};
use crate::transport_params::TransportParams;
use crate::x509::PeerCert;
use core::ffi::{c_char, c_void};
use core::slice;
use std::sync::Arc;

pub const GQ_CLOSE_NONE: u32 = 0;
pub const GQ_CLOSE_LOCAL: u32 = 1;
pub const GQ_CLOSE_PEER: u32 = 2;
pub const GQ_CLOSE_IDLE_TIMEOUT: u32 = 3;

pub struct GqConn(Connection<DeliveryRate>);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GqCallbacks {
    pub ctx: *mut c_void,
    pub drop_ctx: Option<unsafe extern "C" fn(*mut c_void)>,
    pub random: Option<unsafe extern "C" fn(*mut c_void, *mut u8, usize)>,
    pub ecdh_generate: Option<unsafe extern "C" fn(*mut c_void, *mut u8) -> bool>,
    pub ecdh_agree: Option<unsafe extern "C" fn(*mut c_void, *const u8, *mut u8) -> bool>,
    pub sign: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u8, *mut usize) -> bool>,
    pub verify: Option<unsafe extern "C" fn(*mut c_void, *const u8, *const u8, usize, *const u8, usize) -> bool>,
    pub verify_peer:
        Option<unsafe extern "C" fn(*mut c_void, *const u8, *const c_char, usize, *const u8, usize) -> bool>,
    /// Optional hybrid post-quantum `X25519MLKEM768` (`0x11ec`) callbacks. When any is null,
    /// the connection falls back to classical `secp256r1` (`0x0017`).
    pub pq_client_generate: Option<unsafe extern "C" fn(*mut c_void, *mut u8) -> bool>,
    pub pq_client_decapsulate: Option<unsafe extern "C" fn(*mut c_void, *const u8, *mut u8) -> bool>,
    pub pq_server_encapsulate: Option<unsafe extern "C" fn(*mut c_void, *const u8, *mut u8, *mut u8) -> bool>,
}

#[repr(C)]
pub struct GqConfig {
    pub alpns_wire: *const u8,
    pub alpns_wire_len: usize,
    pub cert_der: *const u8,
    pub cert_der_len: usize,
    pub server_name: *const c_char,
    pub server_name_len: usize,
    pub require_client_auth: bool,
    pub max_packet: usize,
    pub max_idle_timeout_ms: u64,
    pub initial_max_data: u64,
    pub initial_max_stream_data_bidi: u64,
    pub initial_max_stream_data_uni: u64,
    pub initial_max_streams_bidi: u64,
    pub initial_max_streams_uni: u64,
    pub max_datagram_frame_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GqCloseInfo {
    pub kind: u32,
    pub app: bool,
    pub error: u64,
}

struct SharedCtx {
    ctx: *mut c_void,
    drop_ctx: Option<unsafe extern "C" fn(*mut c_void)>,
}

// SAFETY: `GqConn` is serial-queue-confined by its caller; `SharedCtx` is only accessed on
// that serial queue during handshake callbacks and dropped on that same queue.
unsafe impl Send for SharedCtx {}
unsafe impl Sync for SharedCtx {}

impl Drop for SharedCtx {
    fn drop(&mut self) {
        if let Some(f) = self.drop_ctx {
            // SAFETY: `drop_ctx` is invoked at most once when both crypto and verify_peer drop.
            unsafe { f(self.ctx) };
        }
    }
}

struct CCrypto {
    shared: Arc<SharedCtx>,
    cb: GqCallbacks,
}

// SAFETY: Function pointers are plain C callbacks and `SharedCtx` is `Send`.
unsafe impl Send for CCrypto {}

impl Crypto for CCrypto {
    fn random(&mut self, out: &mut [u8]) {
        if let Some(f) = self.cb.random {
            // SAFETY: `out` is valid for `out.len()` writable bytes.
            unsafe { f(self.shared.ctx, out.as_mut_ptr(), out.len()) };
        }
    }

    fn ecdh_generate(&mut self) -> Result<[u8; 65], CryptoError> {
        let f = self.cb.ecdh_generate.ok_or(CryptoError)?;
        let mut out = [0u8; 65];
        // SAFETY: `out` is 65 writable bytes.
        if unsafe { f(self.shared.ctx, out.as_mut_ptr()) } {
            Ok(out)
        } else {
            Err(CryptoError)
        }
    }

    fn ecdh_agree(&mut self, peer_pub: &[u8; 65]) -> Result<[u8; 32], CryptoError> {
        let f = self.cb.ecdh_agree.ok_or(CryptoError)?;
        let mut out = [0u8; 32];
        // SAFETY: `peer_pub` is 65 readable bytes and `out` is 32 writable bytes.
        if unsafe { f(self.shared.ctx, peer_pub.as_ptr(), out.as_mut_ptr()) } {
            Ok(out)
        } else {
            Err(CryptoError)
        }
    }

    fn sign(&mut self, msg: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let f = self.cb.sign.ok_or(CryptoError)?;
        let mut out = [0u8; 128];
        let mut len = out.len();
        // SAFETY: `msg` and `out` are valid buffers of their respective lengths.
        if unsafe { f(self.shared.ctx, msg.as_ptr(), msg.len(), out.as_mut_ptr(), &mut len) } && len <= out.len() {
            Ok(out[..len].to_vec())
        } else {
            Err(CryptoError)
        }
    }

    fn verify(&mut self, peer_pub: &[u8; 65], msg: &[u8], sig: &[u8]) -> bool {
        let Some(f) = self.cb.verify else {
            return false;
        };
        // SAFETY: all slices are valid for their lengths.
        unsafe {
            f(
                self.shared.ctx,
                peer_pub.as_ptr(),
                msg.as_ptr(),
                msg.len(),
                sig.as_ptr(),
                sig.len(),
            )
        }
    }

    fn supports_x25519_mlkem768(&self) -> bool {
        self.cb.pq_client_generate.is_some()
            && self.cb.pq_client_decapsulate.is_some()
            && self.cb.pq_server_encapsulate.is_some()
    }

    fn pq_client_generate(
        &mut self,
        share_out: &mut [u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
    ) -> Result<(), CryptoError> {
        let f = self.cb.pq_client_generate.ok_or(CryptoError)?;
        // SAFETY: `share_out` is 1216 writable bytes.
        if unsafe { f(self.shared.ctx, share_out.as_mut_ptr()) } {
            Ok(())
        } else {
            Err(CryptoError)
        }
    }

    fn pq_client_decapsulate(
        &mut self,
        server_share: &[u8; X25519_MLKEM768_SERVER_SHARE_LEN],
        secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), CryptoError> {
        let f = self.cb.pq_client_decapsulate.ok_or(CryptoError)?;
        // SAFETY: `server_share` is 1120 readable bytes and `secret_out` is 64 writable bytes.
        if unsafe { f(self.shared.ctx, server_share.as_ptr(), secret_out.as_mut_ptr()) } {
            Ok(())
        } else {
            Err(CryptoError)
        }
    }

    fn pq_server_encapsulate(
        &mut self,
        client_share: &[u8; X25519_MLKEM768_CLIENT_SHARE_LEN],
        share_out: &mut [u8; X25519_MLKEM768_SERVER_SHARE_LEN],
        secret_out: &mut [u8; X25519_MLKEM768_SHARED_LEN],
    ) -> Result<(), CryptoError> {
        let f = self.cb.pq_server_encapsulate.ok_or(CryptoError)?;
        // SAFETY: `client_share` is 1216 readable bytes, `share_out` is 1120 writable bytes,
        // and `secret_out` is 64 writable bytes.
        if unsafe {
            f(
                self.shared.ctx,
                client_share.as_ptr(),
                share_out.as_mut_ptr(),
                secret_out.as_mut_ptr(),
            )
        } {
            Ok(())
        } else {
            Err(CryptoError)
        }
    }
}

unsafe fn opt_slice<'a>(p: *const u8, len: usize) -> &'a [u8] {
    if p.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: caller guarantees `p` is readable for `len` bytes.
        unsafe { slice::from_raw_parts(p, len) }
    }
}

fn parse_alpns_wire(mut buf: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let n = buf[0] as usize;
        buf = &buf[1..];
        if n == 0 || n > buf.len() {
            return None;
        }
        out.push(buf[..n].to_vec());
        buf = &buf[n..];
    }
    if out.is_empty() { None } else { Some(out) }
}

fn build_tp(cfg: &GqConfig, max_packet: usize) -> TransportParams {
    let mut tp = TransportParams::glassact(max_packet as u64);
    if cfg.max_idle_timeout_ms > 0 {
        tp.max_idle_timeout = cfg.max_idle_timeout_ms;
    }
    if cfg.initial_max_data > 0 {
        tp.initial_max_data = cfg.initial_max_data;
    }
    if cfg.initial_max_stream_data_bidi > 0 {
        tp.initial_max_stream_data_bidi_local = cfg.initial_max_stream_data_bidi;
        tp.initial_max_stream_data_bidi_remote = cfg.initial_max_stream_data_bidi;
    }
    if cfg.initial_max_stream_data_uni > 0 {
        tp.initial_max_stream_data_uni = cfg.initial_max_stream_data_uni;
    }
    if cfg.initial_max_streams_bidi > 0 {
        tp.initial_max_streams_bidi = cfg.initial_max_streams_bidi;
    }
    if cfg.initial_max_streams_uni > 0 {
        tp.initial_max_streams_uni = cfg.initial_max_streams_uni;
    }
    if cfg.max_datagram_frame_size > 0 {
        tp.max_datagram_frame_size = cfg.max_datagram_frame_size;
    }
    tp
}

fn build_callbacks(cb: GqCallbacks) -> (Box<dyn Crypto + Send>, PeerVerifyFn) {
    let shared = Arc::new(SharedCtx {
        ctx: cb.ctx,
        drop_ctx: cb.drop_ctx,
    });
    let crypto: Box<dyn Crypto + Send> = Box::new(CCrypto {
        shared: Arc::clone(&shared),
        cb,
    });
    let verify_fn = cb.verify_peer;
    let verify_peer: PeerVerifyFn = Box::new(move |cert: &PeerCert, alpn: &[u8]| {
        let Some(f) = verify_fn else {
            return false;
        };
        let cn = cert.common_name.as_bytes();
        // SAFETY: `cert.key_id`, `cn`, and `alpn` are valid for the call duration.
        unsafe {
            f(
                shared.ctx,
                cert.key_id.as_ptr(),
                cn.as_ptr() as *const c_char,
                cn.len(),
                alpn.as_ptr(),
                alpn.len(),
            )
        }
    });
    (crypto, verify_peer)
}

#[unsafe(no_mangle)]
pub extern "C" fn gq_has_hardware_crypto() -> bool {
    aes::Backend::hardware().is_ok()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_client_new(cfg: *const GqConfig, cb: GqCallbacks) -> *mut GqConn {
    let (crypto, verify_peer) = build_callbacks(cb);
    if cfg.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `cfg` is non-null and valid for the duration of this call.
    let cfg = unsafe { &*cfg };
    let alpns_bytes = unsafe { opt_slice(cfg.alpns_wire, cfg.alpns_wire_len) };
    let Some(alpns) = parse_alpns_wire(alpns_bytes) else {
        return core::ptr::null_mut();
    };
    let cert_der = unsafe { opt_slice(cfg.cert_der, cfg.cert_der_len) }.to_vec();
    let server_name = if !cfg.server_name.is_null() && cfg.server_name_len > 0 {
        let s = unsafe { slice::from_raw_parts(cfg.server_name as *const u8, cfg.server_name_len) };
        core::str::from_utf8(s).ok().map(str::to_owned)
    } else {
        None
    };
    let max_packet = if cfg.max_packet >= 1200 { cfg.max_packet } else { 1232 };
    let tp = build_tp(cfg, max_packet);
    let client_cfg = ClientConfig {
        alpns,
        cert_der,
        server_name,
        max_packet,
        transport_params: tp,
    };
    match Connection::client(client_cfg, DeliveryRate::new(max_packet as u64), crypto, verify_peer) {
        Ok(conn) => Box::into_raw(Box::new(GqConn(conn))),
        Err(_) => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_server_new(cfg: *const GqConfig, cb: GqCallbacks) -> *mut GqConn {
    let (crypto, verify_peer) = build_callbacks(cb);
    if cfg.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `cfg` is non-null and valid for the duration of this call.
    let cfg = unsafe { &*cfg };
    let alpns_bytes = unsafe { opt_slice(cfg.alpns_wire, cfg.alpns_wire_len) };
    let Some(alpns) = parse_alpns_wire(alpns_bytes) else {
        return core::ptr::null_mut();
    };
    let cert_der = unsafe { opt_slice(cfg.cert_der, cfg.cert_der_len) }.to_vec();
    let max_packet = if cfg.max_packet >= 1200 { cfg.max_packet } else { 1232 };
    let tp = build_tp(cfg, max_packet);
    let server_cfg = ServerConfig {
        alpns,
        cert_der,
        require_client_auth: cfg.require_client_auth,
        max_packet,
        transport_params: tp,
    };
    match Connection::server(server_cfg, DeliveryRate::new(max_packet as u64), crypto, verify_peer) {
        Ok(conn) => Box::into_raw(Box::new(GqConn(conn))),
        Err(_) => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_conn_free(conn: *mut GqConn) {
    if !conn.is_null() {
        // SAFETY: `conn` was allocated by `gq_client_new` / `gq_server_new`.
        drop(unsafe { Box::from_raw(conn) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_recv(conn: *mut GqConn, now_us: u64, dgram: *mut u8, dgram_len: usize) -> bool {
    if conn.is_null() || dgram.is_null() || dgram_len == 0 {
        return false;
    }
    // SAFETY: caller owns `conn` on its serial queue and `dgram` for `dgram_len` writable bytes.
    let c = unsafe { &mut (*conn).0 };
    let buf = unsafe { slice::from_raw_parts_mut(dgram, dgram_len) };
    let before = c.stats.packets_received;
    let was_closed = c.is_closed();
    c.recv(now_us, buf);
    c.stats.packets_received > before || (!was_closed && c.is_closed())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_poll_transmit(conn: *mut GqConn, now_us: u64, out: *mut u8, out_cap: usize) -> usize {
    if conn.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: caller provides `out` with `out_cap` writable bytes.
    let c = unsafe { &mut (*conn).0 };
    let buf = unsafe { slice::from_raw_parts_mut(out, out_cap) };
    c.poll_transmit(now_us, buf).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_timeout(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return u64::MAX;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.timeout().unwrap_or(u64::MAX)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_on_timeout(conn: *mut GqConn, now_us: u64) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.on_timeout(now_us);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_is_established(conn: *const GqConn) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.is_established()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_is_confirmed(conn: *const GqConn) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.is_confirmed()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_is_closed(conn: *const GqConn) -> bool {
    if conn.is_null() {
        return true;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.is_closed()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_close_info(
    conn: *const GqConn,
    reason_out: *mut c_char,
    reason_cap: usize,
    reason_len: *mut usize,
) -> GqCloseInfo {
    if !reason_len.is_null() {
        // SAFETY: caller owns `reason_len`.
        unsafe { *reason_len = 0 };
    }
    if !reason_out.is_null() && reason_cap > 0 {
        // SAFETY: caller provides `reason_cap` bytes.
        unsafe { *reason_out = 0 };
    }
    if conn.is_null() {
        return GqCloseInfo {
            kind: GQ_CLOSE_NONE,
            app: false,
            error: 0,
        };
    }
    // SAFETY: `conn` is valid.
    match unsafe { &(*conn).0 }.close_reason() {
        None => GqCloseInfo {
            kind: GQ_CLOSE_NONE,
            app: false,
            error: 0,
        },
        Some(&CloseReason::Local { app, error }) => GqCloseInfo {
            kind: GQ_CLOSE_LOCAL,
            app,
            error,
        },
        Some(CloseReason::Peer { app, error, reason }) => {
            let bytes = reason.as_bytes();
            if !reason_len.is_null() {
                // SAFETY: caller owns `reason_len`.
                unsafe { *reason_len = bytes.len() };
            }
            if !reason_out.is_null() && reason_cap > 0 {
                let n = bytes.len().min(reason_cap - 1);
                // SAFETY: `reason_out` has `reason_cap` bytes.
                let dst = unsafe { slice::from_raw_parts_mut(reason_out as *mut u8, reason_cap) };
                dst[..n].copy_from_slice(&bytes[..n]);
                dst[n] = 0;
            }
            GqCloseInfo {
                kind: GQ_CLOSE_PEER,
                app: *app,
                error: *error,
            }
        }
        Some(CloseReason::IdleTimeout) => GqCloseInfo {
            kind: GQ_CLOSE_IDLE_TIMEOUT,
            app: false,
            error: 0,
        },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_negotiated_alpn(conn: *const GqConn, out: *mut u8, out_cap: usize) -> usize {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    let Some(alpn) = unsafe { &(*conn).0 }.negotiated_alpn() else {
        return 0;
    };
    if !out.is_null() && out_cap > 0 {
        let n = alpn.len().min(out_cap);
        // SAFETY: `out` has `out_cap` writable bytes.
        unsafe { slice::from_raw_parts_mut(out, n) }.copy_from_slice(&alpn[..n]);
    }
    alpn.len()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_negotiated_group(conn: *const GqConn) -> u16 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.negotiated_group()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_peer_cert(
    conn: *const GqConn,
    key_id_out: *mut u8,
    cn_out: *mut c_char,
    cn_cap: usize,
    cn_len: *mut usize,
) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    let Some(cert) = unsafe { &(*conn).0 }.peer_cert() else {
        return false;
    };
    if !key_id_out.is_null() {
        // SAFETY: caller provides a 32-byte buffer when non-null.
        unsafe { slice::from_raw_parts_mut(key_id_out, 32) }.copy_from_slice(&cert.key_id);
    }
    let cn_bytes = cert.common_name.as_bytes();
    if !cn_len.is_null() {
        // SAFETY: caller owns `cn_len`.
        unsafe { *cn_len = cn_bytes.len() };
    }
    if !cn_out.is_null() && cn_cap > 0 {
        let n = cn_bytes.len().min(cn_cap - 1);
        // SAFETY: `cn_out` has `cn_cap` writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(cn_out as *mut u8, cn_cap) };
        dst[..n].copy_from_slice(&cn_bytes[..n]);
        dst[n] = 0;
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_max_datagram_payload(conn: *const GqConn) -> usize {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.max_datagram_payload()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_datagram_room(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.datagram_room()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_rtt(conn: *const GqConn, smoothed_us: *mut u64, min_us: *mut u64) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    let c = unsafe { &(*conn).0 };
    if !c.rec.has_rtt() || c.rec.min_rtt == 0 {
        return false;
    }
    if !smoothed_us.is_null() {
        // SAFETY: caller owns `smoothed_us`.
        unsafe { *smoothed_us = c.rec.smoothed_rtt };
    }
    if !min_us.is_null() {
        // SAFETY: caller owns `min_us`.
        unsafe { *min_us = c.rec.min_rtt };
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_local_cid(conn: *const GqConn, out: *mut u8) -> usize {
    if conn.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid and `out` has at least 20 bytes.
    let cid = unsafe { &(*conn).0 }.local_cid();
    unsafe { slice::from_raw_parts_mut(out, cid.len()) }.copy_from_slice(cid.as_slice());
    cid.len()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_peek_dcid(
    pkt: *const u8,
    pkt_len: usize,
    local_cid_len: usize,
    dcid_out: *mut u8,
    dcid_len: *mut usize,
    is_initial: *mut bool,
) -> bool {
    if pkt.is_null() || pkt_len == 0 {
        return false;
    }
    // SAFETY: `pkt` is readable for `pkt_len` bytes.
    let bytes = unsafe { slice::from_raw_parts(pkt, pkt_len) };
    let Some((cid, init)) = peek_dcid(bytes, local_cid_len) else {
        return false;
    };
    if !dcid_out.is_null() {
        // SAFETY: `dcid_out` has at least 20 writable bytes.
        unsafe { slice::from_raw_parts_mut(dcid_out, cid.len()) }.copy_from_slice(cid.as_slice());
    }
    if !dcid_len.is_null() {
        // SAFETY: caller owns `dcid_len`.
        unsafe { *dcid_len = cid.len() };
    }
    if !is_initial.is_null() {
        // SAFETY: caller owns `is_initial`.
        unsafe { *is_initial = init };
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_open_stream(
    conn: *mut GqConn,
    bidi: bool,
    control_priority: bool,
    stream_id_out: *mut u64,
) -> bool {
    if conn.is_null() {
        return false;
    }
    let prio = if control_priority {
        StreamPriority::Control
    } else {
        StreamPriority::Normal
    };
    // SAFETY: `conn` is valid.
    let Some(id) = unsafe { &mut (*conn).0 }.open_stream(bidi, prio) else {
        return false;
    };
    if !stream_id_out.is_null() {
        // SAFETY: caller owns `stream_id_out`.
        unsafe { *stream_id_out = id };
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_set_stream_priority(conn: *mut GqConn, stream_id: u64, control_priority: bool) {
    if conn.is_null() {
        return;
    }
    let prio = if control_priority {
        StreamPriority::Control
    } else {
        StreamPriority::Normal
    };
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.set_stream_priority(stream_id, prio);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_write(conn: *mut GqConn, stream_id: u64, data: *const u8, len: usize) {
    if conn.is_null() || data.is_null() || len == 0 {
        return;
    }
    // SAFETY: `conn` and `data[..len]` are valid.
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    unsafe { &mut (*conn).0 }.stream_write(stream_id, bytes);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_finish(conn: *mut GqConn, stream_id: u64) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.stream_finish(stream_id);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_reset(conn: *mut GqConn, stream_id: u64, error: u64) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.stream_reset(stream_id, error);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_unacked(conn: *const GqConn, stream_id: u64) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.stream_unacked(stream_id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_unsent(conn: *const GqConn, stream_id: u64) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.stream_unsent(stream_id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_poll_streams(conn: *const GqConn, ids_out: *mut u64, cap: usize) -> usize {
    if conn.is_null() || ids_out.is_null() || cap == 0 {
        return 0;
    }
    // SAFETY: `conn` and `ids_out[..cap]` are valid.
    let out = unsafe { slice::from_raw_parts_mut(ids_out, cap) };
    unsafe { &(*conn).0 }.fill_active_recv_streams(out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_read(conn: *mut GqConn, stream_id: u64, out: *mut u8, out_cap: usize) -> usize {
    if conn.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: `conn` and `out[..out_cap]` are valid.
    let c = unsafe { &mut (*conn).0 };
    let readable = c.stream_readable(stream_id);
    if readable.is_empty() {
        return 0;
    }
    let n = readable.len().min(out_cap);
    unsafe { slice::from_raw_parts_mut(out, n) }.copy_from_slice(&readable[..n]);
    c.stream_consume(stream_id, n);
    n
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_finished(conn: *const GqConn, stream_id: u64) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.stream_finished(stream_id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_ack_end(conn: *mut GqConn, stream_id: u64) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.stream_ack_end(stream_id);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_video_abort_credits(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.video_abort_credits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_stream_was_reset(conn: *const GqConn, stream_id: u64) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.stream_was_reset(stream_id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_send_datagram(conn: *mut GqConn, now_us: u64, data: *const u8, len: usize) -> bool {
    if conn.is_null() || (len > 0 && data.is_null()) {
        return false;
    }
    // SAFETY: `conn` and `data[..len]` are valid.
    let bytes = unsafe { opt_slice(data, len) };
    unsafe { &mut (*conn).0 }.send_datagram(now_us, bytes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_send_audio_datagram(
    conn: *mut GqConn,
    created_us: u64,
    data: *const u8,
    len: usize,
) -> bool {
    if conn.is_null() || data.is_null() {
        return false;
    }
    // SAFETY: `conn` and `data[..len]` are valid for this call.
    unsafe { &mut (*conn).0 }.send_audio_datagram(created_us, unsafe { opt_slice(data, len) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_discard_audio(conn: *mut GqConn) {
    if !conn.is_null() {
        // SAFETY: `conn` is valid and exclusively borrowed.
        unsafe { &mut (*conn).0 }.discard_audio();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_discard_datagrams(conn: *mut GqConn) {
    if !conn.is_null() {
        // SAFETY: `conn` is valid and exclusively borrowed.
        unsafe { &mut (*conn).0 }.discard_datagrams();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_queued_datagram_bytes(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.queued_datagram_payload_bytes() as u64
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_datagrams_dropped_send(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.stats.datagrams_dropped_send
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_recv_datagram(conn: *mut GqConn, out: *mut u8, out_cap: usize) -> i32 {
    if conn.is_null() || (out_cap > 0 && out.is_null()) {
        return -1;
    }
    // SAFETY: `conn` and `out[..out_cap]` are valid.
    let buf = if out_cap == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(out, out_cap) }
    };
    match unsafe { &mut (*conn).0 }.recv_datagram(buf) {
        Some(n) => n as i32,
        None => -1,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_set_dg_max_wait_us(conn: *mut GqConn, us: u64) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.dg_max_wait_us = us;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_send_ping(conn: *mut GqConn) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.send_ping();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_send_mtu_ping(conn: *mut GqConn) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.send_mtu_ping();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_note_path_migration(conn: *mut GqConn) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.note_path_migration();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_initiate_key_update(conn: *mut GqConn) -> bool {
    if conn.is_null() {
        return false;
    }
    // SAFETY: `conn` is valid.
    unsafe { &mut (*conn).0 }.initiate_key_update()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_key_updates_completed(conn: *const GqConn) -> u64 {
    if conn.is_null() {
        return 0;
    }
    // SAFETY: `conn` is valid.
    unsafe { &(*conn).0 }.key_updates_completed()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gq_close(conn: *mut GqConn, app: bool, error: u64, reason: *const u8, reason_len: usize) {
    if conn.is_null() {
        return;
    }
    // SAFETY: `conn` and `reason[..reason_len]` are valid.
    let bytes = unsafe { opt_slice(reason, reason_len) };
    unsafe { &mut (*conn).0 }.close(app, error, bytes);
}
