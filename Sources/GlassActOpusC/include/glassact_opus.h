#ifndef GLASSACT_OPUS_H
#define GLASSACT_OPUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GOpusEncoder GOpusEncoder;
typedef struct GOpusDecoder GOpusDecoder;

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

#ifdef __cplusplus
}
#endif

#endif /* GLASSACT_OPUS_H */
