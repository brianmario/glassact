/* av1g/decoder.h - Glass Act's AV1 decoder (rust/av1/src/decoder.rs), for the streams the
 * DecisionRecord writer (the hybrid encoder's) produces.
 *
 *   av1g_decoder_create()         a decoder: its reference pictures, CDFs and buffers
 *   av1g_decoder_create_capped()  one for frames up to a size (a Viewer's region)
 *   av1g_decoder_decode()         one temporal unit in, the frame it shows out
 *   av1g_decoder_picture()        the last frame shown again
 *   av1g_decoder_reset()          forget the stream (the next frame must be a key frame)
 *   av1g_decoder_destroy()
 *
 * The toolset: still pictures, key and inter frames, 8-bit 4:2:0 or 4:4:4, monochrome,
 * 64x64 or 128x128 superblocks, uniform tiles, palettes, intra block copy, deblocking and CDEF,
 * LAST_FRAME and GOLDEN_FRAME references, frames up to AV1G_DEC_MAX_DIM a side (or the caller's
 * cap).  Anything else is refused with an error (AV1G_ERR_INVALID), never decoded approximately.
 * Input may be hostile: no input crashes, hangs or reads outside its buffer.  After an error the
 * reference pictures are dropped, so inter frames fail with AV1G_ERR_NO_REFERENCE until the next
 * key frame.
 *
 * A decoder is used from one thread at a time; it decodes on the crate's worker threads.
 */
#ifndef AV1G_DECODER_H
#define AV1G_DECODER_H

#include <stddef.h>
#include <stdint.h>
#include "av1g/av1g.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The largest frame side the decoder takes (the encoder's limit). */
#define AV1G_DEC_MAX_DIM 8192
/* The frame needs a picture the decoder doesn't hold (after a reset, an error, a new sequence
 * header, or before the stream's first key frame): the stream resumes at its next key frame. */
#define AV1G_ERR_NO_REFERENCE -5

typedef struct av1g_decoder av1g_decoder;

/* A decoded frame: valid until the decoder's next decode, reset or destroy. */
typedef struct av1g_dec_picture {
    const uint8_t *planes[3];  /* Y, U, V: row r of plane p at planes[p] + r * stride[p] (in bytes;
                                  uint16_t* samples when bit_depth == 10); U and V NULL for monochrome */
    uint32_t stride[3];        /* row stride in bytes */
    uint32_t plane_w[3];       /* each plane's size: Y width x height, 4:2:0 chroma (w+1)/2 x (h+1)/2,
                                  4:4:4 chroma w x h */
    uint32_t plane_h[3];
    uint32_t width, height;    /* the decoded frame's (its Y plane's) */
    uint32_t render_width;     /* the size the stream asks it shown at (a reduced frame's: the */
    uint32_t render_height;    /*   stream's) */
    uint8_t  chroma_format;    /* AV1G_CHROMA_420 / AV1G_CHROMA_444 */
    uint8_t  monochrome;
    uint8_t  key;              /* a key frame or still picture */
    uint8_t  bit_depth;        /* 8 or 10 */
    /* the sequence header's colour description (2, 2, 2 when it has none) and color_range */
    uint32_t color_primaries, transfer_characteristics, matrix_coefficients, color_range;
} av1g_dec_picture;

/* A decoder decoding on at most `threads` threads (<= 0: the available parallelism).  NULL only
 * when out of memory. */
av1g_decoder *av1g_decoder_create(int threads);

/* As av1g_decoder_create, for frames up to `max_width` x `max_height` (each at most
 * AV1G_DEC_MAX_DIM; 0: AV1G_DEC_MAX_DIM): a Viewer's decoder, capped at its region's size.  A
 * sequence header for larger frames, or a larger frame, is AV1G_ERR_INVALID before anything is
 * allocated for it, so the decoder never holds more than its (at most nine) pictures of that size
 * and the buffers one such frame needs. */
av1g_decoder *av1g_decoder_create_capped(int threads, uint32_t max_width, uint32_t max_height);

/* Decodes one temporal unit (`size` bytes of OBUs: a temporal delimiter, a sequence header, one
 * OBU_FRAME; metadata and padding are ignored) and fills `out` (if not NULL) with the frame it
 * shows.  Returns AV1G_OK, AV1G_ERR_INVALID (malformed, or outside the toolset),
 * AV1G_ERR_RANGE (coefficients out of the inverse transform's range) or AV1G_ERR_NO_REFERENCE,
 * with a message in `err` (if not NULL, `errlen` bytes, NUL-terminated); `out` is zeroed on an
 * error. */
int av1g_decoder_decode(av1g_decoder *d, const uint8_t *data, size_t size, av1g_dec_picture *out,
                        char *err, size_t errlen);

/* The frame the last decode showed: AV1G_OK, or AV1G_ERR_INVALID (`out` zeroed) when it showed
 * none. */
int av1g_decoder_picture(const av1g_decoder *d, av1g_dec_picture *out);

/* Forgets the stream (references, CDFs, sequence header); buffers are kept. */
void av1g_decoder_reset(av1g_decoder *d);

void av1g_decoder_destroy(av1g_decoder *d);

/* ---- the upscaler (rust/av1/src/upscale.rs): a reduced frame shown at its render size ----
 *
 *   av1g_upscaler_create()    an upscaler: its tables and rows, kept between pictures
 *   av1g_upscaler_scale()     one plane, or BGRA, scaled up
 *   av1g_upscaler_destroy()
 *
 * A separable filter in integers (Lanczos-5 by default), sample centres mapped onto each other
 * (the extents), edges extended; exactly twice the size on an axis takes a faster path with the
 * same results.  The same output on every architecture.  A picture allocates no buffers, except when
 * the sizes change.  Used from one thread at a time; it scales on the crate's worker threads. */
typedef struct av1g_upscaler av1g_upscaler;

#define AV1G_UPSCALE_LANCZOS5 0     /* the default (10 taps) */
#define AV1G_UPSCALE_LANCZOS3 1     /* research: the other candidates (BENCHMARKS) */
#define AV1G_UPSCALE_LANCZOS4 2
#define AV1G_UPSCALE_LANCZOS2 3
#define AV1G_UPSCALE_CATMULL_ROM 4

/* An upscaler on at most `threads` threads (<= 0: the available parallelism) with `filter`
 * (AV1G_UPSCALE_*).  NULL for another filter, or out of memory. */
av1g_upscaler *av1g_upscaler_create(int threads, int filter);

/* Scales `src` (`src_width` x `src_height` pixels of `channels` interleaved 8-bit samples, 1 or
 * 4; rows `src_stride` bytes apart) up to `dst` (`dst_width` x `dst_height`, each at least the
 * source's; rows `dst_stride` bytes apart), which mustn't overlap it.  With 4 channels the
 * channels are filtered alike (BGRA: alpha 255 stays 255).  AV1G_OK, or AV1G_ERR_INVALID (a size,
 * stride or channel count it doesn't take; nothing written). */
int av1g_upscaler_scale(av1g_upscaler *u, const uint8_t *src, uint32_t src_width, uint32_t src_height,
                        size_t src_stride, uint8_t *dst, uint32_t dst_width, uint32_t dst_height,
                        size_t dst_stride, uint32_t channels);

/* 10-bit av1g_upscaler_scale: samples in 0..=1023 stored in uint16_t, strides in uint16_t samples. */
int av1g_upscaler_scale_16(av1g_upscaler *u, const uint16_t *src, uint32_t src_width, uint32_t src_height,
                           size_t src_stride, uint16_t *dst, uint32_t dst_width, uint32_t dst_height,
                           size_t dst_stride, uint32_t channels);

void av1g_upscaler_destroy(av1g_upscaler *u);

#ifdef __cplusplus
}
#endif

#endif
