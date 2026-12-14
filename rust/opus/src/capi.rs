//! C ABI exported for Swift (`Sources/GlassActOpusC/include/glassact_opus.h`).

#![forbid(unsafe_op_in_unsafe_fn)]

use core::ffi::c_int;
use core::slice;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{
    Bandwidth, CeltEncoder, CeltFrameSize, OpusDecoder, OpusMultistreamDecoder, OpusMultistreamEncoder,
    validate_multistream_packet,
};

/// Opaque reusable CELT encoder handle (zero per-frame allocations in steady state).
pub struct GOpusEncoder {
    inner: CeltEncoder,
}

/// Opaque reusable full Opus (SILK + Hybrid + CELT) decoder handle with PLC
/// (zero per-frame allocations in steady state).
pub struct GOpusDecoder {
    inner: OpusDecoder,
}

/// Opaque reusable RFC 7845 Multistream CELT encoder handle (zero steady-state allocations).
pub struct GOpusMSEncoder {
    inner: OpusMultistreamEncoder,
}

/// Opaque reusable RFC 7845 Multistream Opus decoder handle (zero steady-state allocations).
pub struct GOpusMSDecoder {
    inner: OpusMultistreamDecoder,
}

fn bandwidth_from_u8(bw: u8) -> Option<Bandwidth> {
    match bw {
        0 => Some(Bandwidth::Narrowband),
        1 => Some(Bandwidth::Mediumband),
        2 => Some(Bandwidth::Wideband),
        3 => Some(Bandwidth::Superwideband),
        4 => Some(Bandwidth::Fullband),
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gopus_encoder_new(channels: c_int) -> *mut GOpusEncoder {
    if channels != 1 && channels != 2 {
        return core::ptr::null_mut();
    }
    match catch_unwind(AssertUnwindSafe(|| CeltEncoder::new(channels as usize))) {
        Ok(Ok(inner)) => Box::into_raw(Box::new(GOpusEncoder { inner })),
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `enc` must be null or a pointer previously returned by `gopus_encoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_free(enc: *mut GOpusEncoder) {
    if !enc.is_null() {
        // SAFETY: caller upholds unique ownership from `gopus_encoder_new`.
        unsafe { drop(Box::from_raw(enc)) };
    }
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_reset(enc: *mut GOpusEncoder) {
    if enc.is_null() {
        return;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    let _ = catch_unwind(AssertUnwindSafe(|| encoder.reset()));
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_bitrate(enc: *mut GOpusEncoder, bitrate_bps: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_bitrate(bitrate_bps).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_bandwidth(enc: *mut GOpusEncoder, bandwidth: u8) -> c_int {
    if enc.is_null() {
        return 0;
    }
    let Some(bw) = bandwidth_from_u8(bandwidth) else {
        return 0;
    };
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.set_bandwidth(bw);
        1
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_vbr(enc: *mut GOpusEncoder, vbr: c_int, constrained: c_int) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.set_vbr(vbr != 0);
        encoder.set_vbr_constraint(constrained != 0);
        1
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_complexity(enc: *mut GOpusEncoder, complexity: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_complexity(complexity).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_packet_loss_perc(enc: *mut GOpusEncoder, loss_perc: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_packet_loss_perc(loss_perc).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_set_force_channels(enc: *mut GOpusEncoder, channels: c_int) -> c_int {
    if enc.is_null() || channels < 0 {
        return 0;
    }
    let opt = if channels == 0 { None } else { Some(channels as usize) };
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_force_channels(opt).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_lookahead(enc: *const GOpusEncoder) -> usize {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid encoder pointer.
    unsafe { (*enc).inner.lookahead() }
}

/// # Safety
/// `enc` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encoder_final_range(enc: *const GOpusEncoder) -> u32 {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid encoder pointer.
    unsafe { (*enc).inner.final_range() }
}

/// Encodes interleaved 48 kHz `f32` PCM (`frame_samples * channels` floats) into a complete
/// single-frame CELT Opus packet. Returns packet byte length, or `0` on error.
///
/// # Safety
/// `enc` must be valid for exclusive access, `pcm` readable for `frame_samples * channels` floats,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_encode_float(
    enc: *mut GOpusEncoder,
    pcm: *const f32,
    frame_samples: usize,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if enc.is_null() || pcm.is_null() || dst.is_null() || dst_len < 3 {
        return 0;
    }
    let Some(frame_size) = CeltFrameSize::from_samples_48k(frame_samples) else {
        return 0;
    };
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    let Some(total_floats) = frame_samples.checked_mul(encoder.channels()) else {
        return 0;
    };
    // SAFETY: caller guarantees `pcm` has `total_floats` readable floats and `dst` has `dst_len` writable bytes.
    let input = unsafe { slice::from_raw_parts(pcm, total_floats) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.encode_packet(input, frame_size, output).unwrap_or(0)
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn gopus_decoder_new(channels: c_int) -> *mut GOpusDecoder {
    if channels != 1 && channels != 2 {
        return core::ptr::null_mut();
    }
    match catch_unwind(AssertUnwindSafe(|| OpusDecoder::new(channels as usize))) {
        Ok(Ok(inner)) => Box::into_raw(Box::new(GOpusDecoder { inner })),
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `dec` must be null or a pointer previously returned by `gopus_decoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_decoder_free(dec: *mut GOpusDecoder) {
    if !dec.is_null() {
        // SAFETY: caller upholds unique ownership from `gopus_decoder_new`.
        unsafe { drop(Box::from_raw(dec)) };
    }
}

/// # Safety
/// `dec` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_decoder_reset(dec: *mut GOpusDecoder) {
    if dec.is_null() {
        return;
    }
    // SAFETY: caller guarantees exclusive access to a valid decoder pointer.
    let decoder = unsafe { &mut (*dec).inner };
    let _ = catch_unwind(AssertUnwindSafe(|| decoder.reset()));
}

/// # Safety
/// `dec` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_decoder_final_range(dec: *const GOpusDecoder) -> u32 {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid decoder pointer.
    unsafe { (*dec).inner.final_range() }
}

/// Decodes an Opus packet (SILK, Hybrid, or CELT; or runs PLC when `src` is null or `src_len == 0`)
/// into interleaved 48 kHz `f32` PCM (`frame_samples * channels` capacity). Returns decoded samples
/// per channel, or `0` on error.
///
/// # Safety
/// `dec` must be valid for exclusive access; if `src` is non-null and `src_len > 0`, `src` must be
/// readable for `src_len` bytes; `pcm` must be writable for `frame_samples * channels` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_decode_float(
    dec: *mut GOpusDecoder,
    src: *const u8,
    src_len: usize,
    pcm: *mut f32,
    frame_samples: usize,
) -> usize {
    if dec.is_null() || pcm.is_null() || frame_samples == 0 || frame_samples > 5760 {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid decoder pointer.
    let decoder = unsafe { &mut (*dec).inner };
    let Some(total_floats) = frame_samples.checked_mul(decoder.channels()) else {
        return 0;
    };
    let packet = if src.is_null() || src_len == 0 {
        None
    } else {
        // SAFETY: caller guarantees `src` is valid for `src_len` bytes.
        Some(unsafe { slice::from_raw_parts(src, src_len) })
    };
    // SAFETY: caller guarantees `pcm` is writable for `total_floats` floats.
    let output = unsafe { slice::from_raw_parts_mut(pcm, total_floats) };
    catch_unwind(AssertUnwindSafe(|| {
        decoder.decode_packet(packet, output, frame_samples).unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Creates an RFC 7845 Multistream CELT encoder. `lfe_stream < 0` disables LFE mode.
///
/// # Safety
/// `mapping` must be readable for `channels` bytes when `channels > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_new(
    channels: c_int,
    streams: c_int,
    coupled_streams: c_int,
    mapping: *const u8,
    lfe_stream: c_int,
) -> *mut GOpusMSEncoder {
    if channels <= 0
        || channels > 255
        || streams <= 0
        || streams > 255
        || coupled_streams < 0
        || coupled_streams > streams
        || mapping.is_null()
        || lfe_stream < -1
    {
        return core::ptr::null_mut();
    }
    let ch = channels as usize;
    let st = streams as usize;
    let cp = coupled_streams as usize;
    let lfe = if lfe_stream < 0 {
        None
    } else {
        Some(lfe_stream as usize)
    };
    // SAFETY: caller guarantees `mapping` is readable for `ch` bytes.
    let map_slice = unsafe { slice::from_raw_parts(mapping, ch) };
    match catch_unwind(AssertUnwindSafe(|| {
        OpusMultistreamEncoder::new(ch, st, cp, map_slice, lfe)
    })) {
        Ok(Ok(inner)) => Box::into_raw(Box::new(GOpusMSEncoder { inner })),
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `enc` must be null or a pointer previously returned by `gopus_ms_encoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_free(enc: *mut GOpusMSEncoder) {
    if !enc.is_null() {
        // SAFETY: caller upholds unique ownership from `gopus_ms_encoder_new`.
        unsafe { drop(Box::from_raw(enc)) };
    }
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_reset(enc: *mut GOpusMSEncoder) {
    if enc.is_null() {
        return;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    let _ = catch_unwind(AssertUnwindSafe(|| encoder.reset()));
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_set_bitrate(enc: *mut GOpusMSEncoder, bitrate_bps: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_bitrate(bitrate_bps).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_set_bandwidth(enc: *mut GOpusMSEncoder, bandwidth: u8) -> c_int {
    if enc.is_null() {
        return 0;
    }
    let Some(bw) = bandwidth_from_u8(bandwidth) else {
        return 0;
    };
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.set_bandwidth(bw);
        1
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_set_vbr(enc: *mut GOpusMSEncoder, vbr: c_int, constrained: c_int) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.set_vbr(vbr != 0);
        encoder.set_vbr_constraint(constrained != 0);
        1
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_set_complexity(enc: *mut GOpusMSEncoder, complexity: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_complexity(complexity).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_set_packet_loss_perc(enc: *mut GOpusMSEncoder, loss_perc: u32) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(encoder.set_packet_loss_perc(loss_perc).is_ok())
    }))
    .unwrap_or(0)
}

/// # Safety
/// `enc` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_lookahead(enc: *const GOpusMSEncoder) -> usize {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid encoder pointer.
    unsafe { (*enc).inner.lookahead() }
}

/// # Safety
/// `enc` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encoder_final_range(enc: *const GOpusMSEncoder) -> u32 {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid encoder pointer.
    unsafe { (*enc).inner.final_range() }
}

/// Encodes interleaved 48 kHz `f32` multistream PCM (`frame_samples * channels` floats) into a
/// complete RFC 7845 multistream packet. Returns byte length written, or `0` on error.
///
/// # Safety
/// `enc` must be valid for exclusive access, `pcm` readable for `frame_samples * channels` floats,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_encode_float(
    enc: *mut GOpusMSEncoder,
    pcm: *const f32,
    frame_samples: usize,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if enc.is_null() || pcm.is_null() || dst.is_null() || dst_len < 3 {
        return 0;
    }
    let Some(frame_size) = CeltFrameSize::from_samples_48k(frame_samples) else {
        return 0;
    };
    // SAFETY: caller guarantees exclusive access to a valid encoder pointer.
    let encoder = unsafe { &mut (*enc).inner };
    let Some(total_floats) = frame_samples.checked_mul(encoder.channels()) else {
        return 0;
    };
    // SAFETY: caller guarantees `pcm` has `total_floats` readable floats and `dst` has `dst_len` writable bytes.
    let input = unsafe { slice::from_raw_parts(pcm, total_floats) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        encoder.encode_packet(input, frame_size, output).unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Creates an RFC 7845 Multistream Opus decoder.
///
/// # Safety
/// `mapping` must be readable for `channels` bytes when `channels > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_decoder_new(
    channels: c_int,
    streams: c_int,
    coupled_streams: c_int,
    mapping: *const u8,
) -> *mut GOpusMSDecoder {
    if channels <= 0
        || channels > 255
        || streams <= 0
        || streams > 255
        || coupled_streams < 0
        || coupled_streams > streams
        || mapping.is_null()
    {
        return core::ptr::null_mut();
    }
    let ch = channels as usize;
    let st = streams as usize;
    let cp = coupled_streams as usize;
    // SAFETY: caller guarantees `mapping` is readable for `ch` bytes.
    let map_slice = unsafe { slice::from_raw_parts(mapping, ch) };
    match catch_unwind(AssertUnwindSafe(|| OpusMultistreamDecoder::new(ch, st, cp, map_slice))) {
        Ok(Ok(inner)) => Box::into_raw(Box::new(GOpusMSDecoder { inner })),
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `dec` must be null or a pointer previously returned by `gopus_ms_decoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_decoder_free(dec: *mut GOpusMSDecoder) {
    if !dec.is_null() {
        // SAFETY: caller upholds unique ownership from `gopus_ms_decoder_new`.
        unsafe { drop(Box::from_raw(dec)) };
    }
}

/// # Safety
/// `dec` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_decoder_reset(dec: *mut GOpusMSDecoder) {
    if dec.is_null() {
        return;
    }
    // SAFETY: caller guarantees exclusive access to a valid decoder pointer.
    let decoder = unsafe { &mut (*dec).inner };
    let _ = catch_unwind(AssertUnwindSafe(|| decoder.reset()));
}

/// # Safety
/// `dec` must be null or valid for shared access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_decoder_final_range(dec: *const GOpusMSDecoder) -> u32 {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees shared access to a valid decoder pointer.
    unsafe { (*dec).inner.final_range() }
}

/// Decodes an RFC 7845 multistream Opus packet (or runs PLC when `src` is null / `src_len == 0`)
/// into interleaved 48 kHz `f32` PCM (`frame_samples * channels` capacity). Returns decoded samples
/// per channel, or `0` on error.
///
/// # Safety
/// `dec` must be valid for exclusive access; if `src` is non-null and `src_len > 0`, `src` must be
/// readable for `src_len` bytes; `pcm` must be writable for `frame_samples * channels` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_decode_float(
    dec: *mut GOpusMSDecoder,
    src: *const u8,
    src_len: usize,
    pcm: *mut f32,
    frame_samples: usize,
) -> usize {
    if dec.is_null() || pcm.is_null() || frame_samples == 0 || frame_samples > 5760 {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access to a valid decoder pointer.
    let decoder = unsafe { &mut (*dec).inner };
    let Some(total_floats) = frame_samples.checked_mul(decoder.channels()) else {
        return 0;
    };
    let packet = if src.is_null() || src_len == 0 {
        None
    } else {
        // SAFETY: caller guarantees `src` is valid for `src_len` bytes.
        Some(unsafe { slice::from_raw_parts(src, src_len) })
    };
    // SAFETY: caller guarantees `pcm` is writable for `total_floats` floats.
    let output = unsafe { slice::from_raw_parts_mut(pcm, total_floats) };
    catch_unwind(AssertUnwindSafe(|| {
        decoder.decode_packet(packet, output, frame_samples).unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Validates an RFC 7845 multistream packet header/framing with zero heap allocations (`INV-6`/`INV-7`).
/// Pass `expected_samples == 0` to accept any matching substream duration. Returns `1` if valid, `0` otherwise.
///
/// # Safety
/// If `src_len > 0`, `src` must be readable for `src_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gopus_ms_validate_packet(
    src: *const u8,
    src_len: usize,
    streams: c_int,
    expected_samples: usize,
) -> c_int {
    if src.is_null() || src_len == 0 || streams <= 0 || streams > 255 {
        return 0;
    }
    // SAFETY: caller guarantees `src` is readable for `src_len` bytes.
    let packet = unsafe { slice::from_raw_parts(src, src_len) };
    let exp = if expected_samples == 0 {
        None
    } else {
        Some(expected_samples)
    };
    catch_unwind(AssertUnwindSafe(|| {
        c_int::from(validate_multistream_packet(packet, streams as usize, exp))
    }))
    .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capi_roundtrip_plc_reset_and_guards() {
        // Null & bad-arg guards.
        assert!(gopus_encoder_new(0).is_null());
        assert!(gopus_encoder_new(3).is_null());
        assert!(gopus_decoder_new(0).is_null());
        assert!(gopus_decoder_new(3).is_null());
        // SAFETY: null pointers are explicitly accepted and guarded by every C entry point.
        unsafe {
            gopus_encoder_free(core::ptr::null_mut());
            gopus_decoder_free(core::ptr::null_mut());
            gopus_encoder_reset(core::ptr::null_mut());
            gopus_decoder_reset(core::ptr::null_mut());
            assert_eq!(gopus_encoder_lookahead(core::ptr::null()), 0);
            assert_eq!(gopus_encoder_final_range(core::ptr::null()), 0);
            assert_eq!(gopus_decoder_final_range(core::ptr::null()), 0);
            assert_eq!(gopus_encoder_set_bitrate(core::ptr::null_mut(), 96_000), 0);
            assert_eq!(
                gopus_encode_float(core::ptr::null_mut(), core::ptr::null(), 480, core::ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                gopus_decode_float(core::ptr::null_mut(), core::ptr::null(), 0, core::ptr::null_mut(), 480),
                0
            );
        }

        let enc = gopus_encoder_new(2);
        let dec = gopus_decoder_new(2);
        assert!(!enc.is_null() && !dec.is_null());

        let mut pcm_in = vec![0.0f32; 480 * 2];
        for i in 0..480 {
            let t = i as f64 / 48_000.0;
            pcm_in[2 * i] = (0.4 * (std::f64::consts::TAU * 500.0 * t).sin()) as f32;
            pcm_in[2 * i + 1] = (0.4 * (std::f64::consts::TAU * 900.0 * t).sin()) as f32;
        }
        let mut pkt = [0u8; 1276];
        let mut pcm_out = vec![0.0f32; 480 * 2];

        // SAFETY: valid owned handles and properly sized buffers.
        unsafe {
            assert_eq!(gopus_encoder_lookahead(enc), 120);
            assert_eq!(gopus_encoder_set_bitrate(enc, 96_000), 1);
            assert_eq!(gopus_encoder_set_bitrate(enc, 100), 0);
            assert_eq!(gopus_encoder_set_bandwidth(enc, 4), 1);
            assert_eq!(gopus_encoder_set_bandwidth(enc, 99), 0);
            assert_eq!(gopus_encoder_set_vbr(enc, 1, 1), 1);
            assert_eq!(gopus_encoder_set_complexity(enc, 10), 1);
            assert_eq!(gopus_encoder_set_complexity(enc, 11), 0);
            assert_eq!(gopus_encoder_set_packet_loss_perc(enc, 0), 1);
            assert_eq!(gopus_encoder_set_packet_loss_perc(enc, 101), 0);
            assert_eq!(gopus_encoder_set_force_channels(enc, 0), 1);
            assert_eq!(gopus_encoder_set_force_channels(enc, 3), 0);

            // Invalid frame size rejected.
            assert_eq!(
                gopus_encode_float(enc, pcm_in.as_ptr(), 300, pkt.as_mut_ptr(), pkt.len()),
                0
            );
            // Undersized dst rejected.
            assert_eq!(gopus_encode_float(enc, pcm_in.as_ptr(), 480, pkt.as_mut_ptr(), 2), 0);

            let mut len = 0usize;
            for _ in 0..5 {
                len = gopus_encode_float(enc, pcm_in.as_ptr(), 480, pkt.as_mut_ptr(), pkt.len());
                assert!((3..=1276).contains(&len));
                let decoded = gopus_decode_float(dec, pkt.as_ptr(), len, pcm_out.as_mut_ptr(), 480);
                assert_eq!(decoded, 480);
                assert_eq!(gopus_encoder_final_range(enc), gopus_decoder_final_range(dec));
            }
            // PLC via null packet.
            let plc = gopus_decode_float(dec, core::ptr::null(), 0, pcm_out.as_mut_ptr(), 480);
            assert_eq!(plc, 480);
            assert!(pcm_out.iter().all(|v| v.is_finite()));

            // Reset & re-encode.
            gopus_encoder_reset(enc);
            gopus_decoder_reset(dec);
            let len_after = gopus_encode_float(enc, pcm_in.as_ptr(), 480, pkt.as_mut_ptr(), pkt.len());
            assert!((3..=1276).contains(&len_after));
            let _ = len;

            gopus_encoder_free(enc);
            gopus_decoder_free(dec);
        }
    }

    #[test]
    fn capi_multistream_51_and_71_roundtrip_and_guards() {
        let map51 = [0u8, 4, 1, 2, 3, 5];
        let map71 = [0u8, 6, 1, 2, 3, 4, 5, 7];

        // SAFETY: null/bad-arg guards and owned C ABI handles.
        unsafe {
            assert!(gopus_ms_encoder_new(0, 1, 0, map51.as_ptr(), -1).is_null());
            assert!(gopus_ms_encoder_new(6, 4, 2, core::ptr::null(), 3).is_null());
            assert!(gopus_ms_decoder_new(6, 4, 2, core::ptr::null()).is_null());
            assert_eq!(gopus_ms_validate_packet(core::ptr::null(), 0, 4, 480), 0);
            gopus_ms_encoder_free(core::ptr::null_mut());
            gopus_ms_decoder_free(core::ptr::null_mut());
            gopus_ms_encoder_reset(core::ptr::null_mut());
            gopus_ms_decoder_reset(core::ptr::null_mut());

            for (ch, st, cp, map, lfe, bitrate) in [
                (6, 4, 2, &map51[..], 3, 256_000u32),
                (8, 5, 3, &map71[..], 4, 384_000u32),
            ] {
                let enc = gopus_ms_encoder_new(ch, st, cp, map.as_ptr(), lfe);
                let dec = gopus_ms_decoder_new(ch, st, cp, map.as_ptr());
                assert!(!enc.is_null() && !dec.is_null());
                assert_eq!(gopus_ms_encoder_lookahead(enc), 120);
                assert_eq!(gopus_ms_encoder_set_bitrate(enc, bitrate), 1);
                assert_eq!(gopus_ms_encoder_set_bandwidth(enc, 4), 1);
                assert_eq!(gopus_ms_encoder_set_vbr(enc, 1, 1), 1);
                assert_eq!(gopus_ms_encoder_set_complexity(enc, 10), 1);
                assert_eq!(gopus_ms_encoder_set_packet_loss_perc(enc, 0), 1);

                let mut pcm_in = vec![0.0f32; 480 * (ch as usize)];
                for i in 0..480 {
                    let t = i as f64 / 48_000.0;
                    for c in 0..(ch as usize) {
                        pcm_in[i * (ch as usize) + c] =
                            (0.35 * (std::f64::consts::TAU * (200.0 + 110.0 * c as f64) * t).sin()) as f32;
                    }
                }
                let mut pkt = [0u8; 1190];
                let mut pcm_out = vec![0.0f32; 480 * (ch as usize)];

                for _ in 0..5 {
                    let len = gopus_ms_encode_float(enc, pcm_in.as_ptr(), 480, pkt.as_mut_ptr(), pkt.len());
                    assert!(len > 0 && len <= 1190);
                    assert_eq!(gopus_ms_validate_packet(pkt.as_ptr(), len, st, 480), 1);
                    assert_eq!(gopus_ms_validate_packet(pkt.as_ptr(), len, st, 960), 0);
                    let decoded = gopus_ms_decode_float(dec, pkt.as_ptr(), len, pcm_out.as_mut_ptr(), 480);
                    assert_eq!(decoded, 480);
                    assert_eq!(gopus_ms_encoder_final_range(enc), gopus_ms_decoder_final_range(dec));
                }

                // PLC & reset
                let plc = gopus_ms_decode_float(dec, core::ptr::null(), 0, pcm_out.as_mut_ptr(), 480);
                assert_eq!(plc, 480);
                assert!(pcm_out.iter().all(|v| v.is_finite()));
                gopus_ms_encoder_reset(enc);
                gopus_ms_decoder_reset(dec);
                gopus_ms_encoder_free(enc);
                gopus_ms_decoder_free(dec);
            }
        }
    }
}
