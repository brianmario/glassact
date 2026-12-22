#ifndef GLASSACT_QUIC_H
#define GLASSACT_QUIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQ_CLOSE_NONE 0u
#define GQ_CLOSE_LOCAL 1u
#define GQ_CLOSE_PEER 2u
#define GQ_CLOSE_IDLE_TIMEOUT 3u

#define GQ_GROUP_SECP256R1 0x0017u
#define GQ_GROUP_X25519_MLKEM768 0x11ecu
#define GQ_X25519_MLKEM768_CLIENT_SHARE_LEN 1216u
#define GQ_X25519_MLKEM768_SERVER_SHARE_LEN 1120u
#define GQ_X25519_MLKEM768_SHARED_LEN 64u

typedef struct gq_conn gq_conn_t;

typedef struct {
    void *ctx;
    void (*drop_ctx)(void *ctx);
    void (*random)(void *ctx, uint8_t *out, size_t len);
    bool (*ecdh_generate)(void *ctx, uint8_t *pub_out);
    bool (*ecdh_agree)(void *ctx, const uint8_t *peer_pub, uint8_t *secret_out);
    bool (*sign)(void *ctx, const uint8_t *msg, size_t msg_len,
                 uint8_t *sig_out, size_t *sig_len);
    bool (*verify)(void *ctx, const uint8_t *peer_pub,
                   const uint8_t *msg, size_t msg_len,
                   const uint8_t *sig, size_t sig_len);
    bool (*verify_peer)(void *ctx,
                        const uint8_t *key_id,
                        const char *cn, size_t cn_len,
                        const uint8_t *alpn, size_t alpn_len);
    /// Optional hybrid post-quantum X25519MLKEM768 (0x11ec) callbacks; leave NULL for secp256r1 only.
    bool (*pq_client_generate)(void *ctx, uint8_t *share_out);
    bool (*pq_client_decapsulate)(void *ctx, const uint8_t *server_share, uint8_t *secret_out);
    bool (*pq_server_encapsulate)(void *ctx, const uint8_t *client_share,
                                  uint8_t *share_out, uint8_t *secret_out);
} gq_callbacks_t;

typedef struct {
    const uint8_t *alpns_wire;
    size_t alpns_wire_len;
    const uint8_t *cert_der;
    size_t cert_der_len;
    const char *server_name;
    size_t server_name_len;
    bool require_client_auth;
    size_t max_packet;
    uint64_t max_idle_timeout_ms;
    uint64_t initial_max_data;
    uint64_t initial_max_stream_data_bidi;
    uint64_t initial_max_stream_data_uni;
    uint64_t initial_max_streams_bidi;
    uint64_t initial_max_streams_uni;
    uint64_t max_datagram_frame_size;
} gq_config_t;

typedef struct {
    uint32_t kind;
    bool app;
    uint64_t error;
} gq_close_info_t;

bool gq_has_hardware_crypto(void);

/// Always takes ownership of `cb.ctx` and calls `cb.drop_ctx` (even if returning NULL).
gq_conn_t *gq_client_new(const gq_config_t *cfg, gq_callbacks_t cb);
gq_conn_t *gq_server_new(const gq_config_t *cfg, gq_callbacks_t cb);
void gq_conn_free(gq_conn_t *conn);

bool gq_recv(gq_conn_t *conn, uint64_t now_us, uint8_t *dgram, size_t dgram_len);
size_t gq_poll_transmit(gq_conn_t *conn, uint64_t now_us, uint8_t *out, size_t out_cap);
uint64_t gq_timeout(const gq_conn_t *conn);
void gq_on_timeout(gq_conn_t *conn, uint64_t now_us);

bool gq_is_established(const gq_conn_t *conn);
bool gq_is_confirmed(const gq_conn_t *conn);
bool gq_is_closed(const gq_conn_t *conn);
gq_close_info_t gq_close_info(const gq_conn_t *conn,
                              char *reason_out, size_t reason_cap, size_t *reason_len);
size_t gq_negotiated_alpn(const gq_conn_t *conn, uint8_t *out, size_t out_cap);
uint16_t gq_negotiated_group(const gq_conn_t *conn);
bool gq_peer_cert(const gq_conn_t *conn,
                  uint8_t *key_id_out,
                  char *cn_out, size_t cn_cap, size_t *cn_len);
size_t gq_max_datagram_payload(const gq_conn_t *conn);
uint64_t gq_datagram_room(const gq_conn_t *conn);
bool gq_rtt(const gq_conn_t *conn, uint64_t *smoothed_us, uint64_t *min_us);
size_t gq_local_cid(const gq_conn_t *conn, uint8_t *out);
bool gq_peek_dcid(const uint8_t *pkt, size_t pkt_len, size_t local_cid_len,
                  uint8_t *dcid_out, size_t *dcid_len, bool *is_initial);

bool gq_open_stream(gq_conn_t *conn, bool bidi, bool control_priority, uint64_t *stream_id_out);
void gq_set_stream_priority(gq_conn_t *conn, uint64_t stream_id, bool control_priority);
void gq_stream_write(gq_conn_t *conn, uint64_t stream_id, const uint8_t *data, size_t len);
void gq_stream_finish(gq_conn_t *conn, uint64_t stream_id);
void gq_stream_reset(gq_conn_t *conn, uint64_t stream_id, uint64_t error);
uint64_t gq_stream_unacked(const gq_conn_t *conn, uint64_t stream_id);
uint64_t gq_stream_unsent(const gq_conn_t *conn, uint64_t stream_id);
size_t gq_poll_streams(const gq_conn_t *conn, uint64_t *ids_out, size_t cap);
size_t gq_stream_read(gq_conn_t *conn, uint64_t stream_id, uint8_t *out, size_t out_cap);
bool gq_stream_finished(const gq_conn_t *conn, uint64_t stream_id);
bool gq_stream_was_reset(const gq_conn_t *conn, uint64_t stream_id);
void gq_stream_ack_end(gq_conn_t *conn, uint64_t stream_id);
uint64_t gq_video_abort_credits(const gq_conn_t *conn);

bool gq_send_datagram(gq_conn_t *conn, uint64_t now_us, const uint8_t *data, size_t len);
bool gq_send_audio_datagram(gq_conn_t *conn, uint64_t created_us, const uint8_t *data, size_t len);
void gq_discard_audio(gq_conn_t *conn);
void gq_discard_datagrams(gq_conn_t *conn);
uint64_t gq_queued_datagram_bytes(const gq_conn_t *conn);
uint64_t gq_datagrams_dropped_send(const gq_conn_t *conn);
int32_t gq_recv_datagram(gq_conn_t *conn, uint8_t *out, size_t out_cap);
void gq_set_dg_max_wait_us(gq_conn_t *conn, uint64_t us);

void gq_send_ping(gq_conn_t *conn);
void gq_send_mtu_ping(gq_conn_t *conn);
void gq_note_path_migration(gq_conn_t *conn);
bool gq_initiate_key_update(gq_conn_t *conn);
uint64_t gq_key_updates_completed(const gq_conn_t *conn);
void gq_close(gq_conn_t *conn, bool app, uint64_t error, const uint8_t *reason, size_t reason_len);

#ifdef __cplusplus
}
#endif

#endif // GLASSACT_QUIC_H
