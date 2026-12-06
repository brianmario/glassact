#ifndef GLASSACT_WEBP_H
#define GLASSACT_WEBP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GWebPDecoder GWebPDecoder;
typedef struct GWebPEncoder GWebPEncoder;

typedef struct GWebPFeatures {
    uint32_t width;
    uint32_t height;
    uint8_t format;        /* 1 = lossy VP8, 2 = lossless VP8L */
    uint8_t has_alpha;
    uint8_t has_animation;
    uint8_t _pad;
} GWebPFeatures;

GWebPDecoder *gwebp_decoder_new(void);
void gwebp_decoder_free(GWebPDecoder *dec);

int gwebp_probe(const uint8_t *src, size_t src_len, GWebPFeatures *out);

size_t gwebp_decode_bgra(
    GWebPDecoder *dec,
    const uint8_t *src,
    size_t src_len,
    uint32_t expected_width,
    uint32_t expected_height,
    int require_lossless,
    uint8_t *dst,
    size_t dst_len
);

GWebPEncoder *gwebp_encoder_new(void);
void gwebp_encoder_free(GWebPEncoder *enc);

size_t gwebp_encode_lossless_bgra(
    GWebPEncoder *enc,
    const uint8_t *bgra,
    size_t bgra_len,
    uint32_t width,
    uint32_t height,
    int effort,
    uint8_t *dst,
    size_t dst_len
);

size_t gwebp_encode_lossy_bgra_strided(
    GWebPEncoder *enc,
    const uint8_t *bgra,
    size_t bgra_len,
    uint32_t width,
    uint32_t height,
    size_t bytes_per_row,
    float quality,
    uint8_t *dst,
    size_t dst_len
);

size_t gwebp_encode_lossy_fast_bgra(
    GWebPEncoder *enc,
    const uint8_t *bgra,
    size_t bgra_len,
    uint32_t width,
    uint32_t height,
    float quality,
    uint8_t *dst,
    size_t dst_len
);

#ifdef __cplusplus
}
#endif

#endif /* GLASSACT_WEBP_H */
