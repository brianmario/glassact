#ifndef GLASSACT_OPUS_H
#define GLASSACT_OPUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GOpusEncoder GOpusEncoder;
typedef struct GOpusDecoder GOpusDecoder;
typedef struct GOpusMSEncoder GOpusMSEncoder;
typedef struct GOpusMSDecoder GOpusMSDecoder;

enum {
    GOPUS_BW_NARROWBAND = 0,
    GOPUS_BW_MEDIUMBAND = 1,
    GOPUS_BW_WIDEBAND = 2,
    GOPUS_BW_SUPERWIDEBAND = 3,
    GOPUS_BW_FULLBAND = 4
};

GOpusEncoder *gopus_encoder_new(int channels);
void gopus_encoder_free(GOpusEncoder *enc);
void gopus_encoder_reset(GOpusEncoder *enc);

int gopus_encoder_set_bitrate(GOpusEncoder *enc, uint32_t bitrate_bps);
int gopus_encoder_set_bandwidth(GOpusEncoder *enc, uint8_t bandwidth);
int gopus_encoder_set_vbr(GOpusEncoder *enc, int vbr, int constrained);
int gopus_encoder_set_complexity(GOpusEncoder *enc, uint32_t complexity);
int gopus_encoder_set_packet_loss_perc(GOpusEncoder *enc, uint32_t loss_perc);
int gopus_encoder_set_force_channels(GOpusEncoder *enc, int channels);

size_t gopus_encoder_lookahead(const GOpusEncoder *enc);
uint32_t gopus_encoder_final_range(const GOpusEncoder *enc);

size_t gopus_encode_float(
    GOpusEncoder *enc,
    const float *pcm,
    size_t frame_samples,
    uint8_t *dst,
    size_t dst_len
);

GOpusDecoder *gopus_decoder_new(int channels);
void gopus_decoder_free(GOpusDecoder *dec);
void gopus_decoder_reset(GOpusDecoder *dec);
uint32_t gopus_decoder_final_range(const GOpusDecoder *dec);

size_t gopus_decode_float(
    GOpusDecoder *dec,
    const uint8_t *src,
    size_t src_len,
    float *pcm,
    size_t frame_samples
);

GOpusMSEncoder *gopus_ms_encoder_new(
    int channels,
    int streams,
    int coupled_streams,
    const uint8_t *mapping,
    int lfe_stream
);
void gopus_ms_encoder_free(GOpusMSEncoder *enc);
void gopus_ms_encoder_reset(GOpusMSEncoder *enc);

int gopus_ms_encoder_set_bitrate(GOpusMSEncoder *enc, uint32_t bitrate_bps);
int gopus_ms_encoder_set_bandwidth(GOpusMSEncoder *enc, uint8_t bandwidth);
int gopus_ms_encoder_set_vbr(GOpusMSEncoder *enc, int vbr, int constrained);
int gopus_ms_encoder_set_complexity(GOpusMSEncoder *enc, uint32_t complexity);
int gopus_ms_encoder_set_packet_loss_perc(GOpusMSEncoder *enc, uint32_t loss_perc);

size_t gopus_ms_encoder_lookahead(const GOpusMSEncoder *enc);
uint32_t gopus_ms_encoder_final_range(const GOpusMSEncoder *enc);

size_t gopus_ms_encode_float(
    GOpusMSEncoder *enc,
    const float *pcm,
    size_t frame_samples,
    uint8_t *dst,
    size_t dst_len
);

GOpusMSDecoder *gopus_ms_decoder_new(
    int channels,
    int streams,
    int coupled_streams,
    const uint8_t *mapping
);
void gopus_ms_decoder_free(GOpusMSDecoder *dec);
void gopus_ms_decoder_reset(GOpusMSDecoder *dec);
uint32_t gopus_ms_decoder_final_range(const GOpusMSDecoder *dec);

size_t gopus_ms_decode_float(
    GOpusMSDecoder *dec,
    const uint8_t *src,
    size_t src_len,
    float *pcm,
    size_t frame_samples
);

int gopus_ms_validate_packet(
    const uint8_t *src,
    size_t src_len,
    int streams,
    size_t expected_samples
);

#ifdef __cplusplus
}
#endif

#endif /* GLASSACT_OPUS_H */
