#ifndef GLASSACT_GSC_H
#define GLASSACT_GSC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGSC_CONFIG_LEN 8

typedef struct GGSCMetalEncoder GGSCMetalEncoder;
typedef struct GGSCDecoder GGSCDecoder;
typedef struct GGSCExternalBuffer GGSCExternalBuffer;

// A budgeted refine sweep has blocks left to look at.
#define GGSC_REFINE_SWEEP_OPEN (1u << 0)
// The armed refine ran in this frame.
#define GGSC_REFINE_RAN        (1u << 1)

typedef struct GGSCEncodeInfo {
    uint8_t is_key;
    uint8_t q_used;
    uint16_t refine_state; // GGSC_REFINE_*
    uint32_t sb_changed;
    uint32_t sb_total;
    uint32_t sb_non_exact;
    double gpu_exec_s;
    double total_s;
} GGSCEncodeInfo;

typedef struct GGSCDecodeInfo {
    uint8_t is_key;
    uint8_t used_metal;
    uint16_t _pad;
    uint32_t _pad2;
    double cpu_parse_s;
    double gpu_exec_s;
    double total_s;
} GGSCDecodeInfo;

size_t ggsc_encode_config(int enable_patch_cache, uint8_t *out_cfg, size_t out_cap);
int ggsc_validate_config(const uint8_t *cfg, size_t cfg_len, int *out_patch_cache);

int ggsc_has_capable_gpu(void);
int ggsc_is_base_apple7_gpu(void);
uint64_t ggsc_metal_recommended_max_working_set_size(void);
size_t ggsc_copy_gpu_device_name(char *dst, size_t dst_cap);

int ggsc_metal_encoder_warmup(double *out_compile_s);
size_t ggsc_copy_metal_encoder_warmup_error(char *dst, size_t dst_cap);
int ggsc_metal_encoder_is_ready(void);
GGSCMetalEncoder *ggsc_metal_encoder_new(
    uint8_t initial_q,
    int enable_patch_cache,
    uint32_t width,
    uint32_t height
);
#define GGSC_RATE_FLAG_DISABLE_KEY_BOOST (1u << 0)
#define GGSC_RATE_FLAG_CLAMP_CHROMA_420  (1u << 1)
#define GGSC_RATE_FLAG_CLAMP_CHROMA_LF   (1u << 2)
#define GGSC_RATE_FLAG_COMPACT_SYNC      (1u << 3)
#define GGSC_RATE_FLAG_HIGH_CHURN_FAST   (1u << 4)
#define GGSC_RATE_FLAG_EFFORT_FAST       (1u << 5)
#define GGSC_RATE_FLAG_EFFORT_FASTEST    (1u << 6)

void ggsc_metal_encoder_free(GGSCMetalEncoder *enc);
void ggsc_metal_encoder_reset(GGSCMetalEncoder *enc, uint8_t initial_q, int enable_patch_cache);
void ggsc_metal_encoder_set_q(GGSCMetalEncoder *enc, uint8_t q);
void ggsc_metal_encoder_set_refine_pass(GGSCMetalEncoder *enc, int enable);
void ggsc_metal_encoder_set_refine_wake_budget(GGSCMetalEncoder *enc, uint32_t max_wake_sbs, int restart);
void ggsc_metal_encoder_set_rate_flags(GGSCMetalEncoder *enc, uint32_t flags);
void ggsc_metal_encoder_set_lossless_wake_budget(GGSCMetalEncoder *enc, uint32_t max_wake_sbs);
typedef void (*GGSCBytesCallback)(const uint8_t *bytes, size_t len, void *ctx);

int ggsc_metal_encoder_encode_bgra(
    GGSCMetalEncoder *enc,
    const uint8_t *bgra,
    size_t bgra_len,
    size_t src_row_bytes,
    uint32_t width,
    uint32_t height,
    int force_key,
    const uint8_t **out_ptr,
    size_t *out_len,
    GGSCEncodeInfo *out_info
);
GGSCExternalBuffer *ggsc_metal_encoder_create_external_buffer(
    const GGSCMetalEncoder *enc,
    uint8_t *base_ptr,
    size_t byte_len
);
int ggsc_metal_encoder_prepare_frame(
    GGSCMetalEncoder *enc,
    uint32_t rans_slot,
    const GGSCExternalBuffer *src_ext,
    const uint8_t *fallback_bgra,
    size_t fallback_bgra_len,
    size_t src_row_bytes,
    uint32_t width,
    uint32_t height,
    int force_key,
    GGSCEncodeInfo *out_info
);
int ggsc_metal_encoder_finish_rans(
    const GGSCMetalEncoder *enc,
    uint32_t rans_slot,
    GGSCBytesCallback on_bytes,
    void *cb_ctx,
    double *out_rans_s
);
int ggsc_metal_encoder_score_tiles_64(
    GGSCMetalEncoder *enc,
    const uint8_t *bgra,
    size_t bgra_len,
    size_t src_row_bytes,
    uint16_t *out_scores,
    size_t out_scores_len,
    double *out_gpu_s
);

int ggsc_metal_decoder_warmup(double *out_compile_s);
size_t ggsc_copy_metal_decoder_warmup_error(char *dst, size_t dst_cap);
int ggsc_metal_decoder_is_ready(void);
GGSCDecoder *ggsc_decoder_new(
    const uint8_t *cfg,
    size_t cfg_len,
    uint32_t expected_width,
    uint32_t expected_height,
    int allow_metal
);
GGSCDecoder *ggsc_decoder_new_ex(
    const uint8_t *cfg,
    size_t cfg_len,
    uint32_t expected_width,
    uint32_t expected_height,
    int allow_metal,
    int external_bgra
);
void ggsc_decoder_free(GGSCDecoder *dec);
void ggsc_decoder_reset(GGSCDecoder *dec);
size_t ggsc_copy_decoder_last_error(const GGSCDecoder *dec, char *dst, size_t dst_cap);
int ggsc_decoder_is_metal(const GGSCDecoder *dec);

int ggsc_decoder_decode_bgra(
    GGSCDecoder *dec,
    const uint8_t *data,
    size_t data_len,
    const uint8_t **out_bgra_ptr,
    size_t *out_bgra_len,
    size_t *out_row_bytes,
    GGSCDecodeInfo *out_info
);

int ggsc_decoder_decode_into_bgra(
    GGSCDecoder *dec,
    const uint8_t *data,
    size_t data_len,
    uint8_t *dst,
    size_t dst_len,
    size_t dst_row_bytes,
    GGSCDecodeInfo *out_info
);

GGSCExternalBuffer *ggsc_decoder_create_external_buffer(
    const GGSCDecoder *dec,
    uint8_t *base_ptr,
    size_t byte_len
);
void ggsc_external_buffer_free(GGSCExternalBuffer *buf);
int ggsc_decoder_decode_into_external_buffer(
    GGSCDecoder *dec,
    const uint8_t *data,
    size_t data_len,
    const GGSCExternalBuffer *dst_buf,
    size_t dst_row_bytes,
    GGSCDecodeInfo *out_info
);

#ifdef __cplusplus
}
#endif

#endif /* GLASSACT_GSC_H */
