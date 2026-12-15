//! RFC 6716 / RFC 8251 Opus codec in `std`-only Rust (full SILK + Hybrid + CELT decoder + CELT encoder).

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

pub mod bands;
#[cfg(feature = "capi")]
pub mod capi;
pub mod celt_dec;
pub mod celt_enc;
pub mod cwrs;
pub mod entcode;
pub mod fft;
pub mod laplace;
pub mod math;
pub mod mdct;
pub mod multistream;
pub mod opus_dec;
pub mod packet;
pub mod pitch;
pub mod quant_bands;
pub mod rate;
pub mod silk;
pub mod simd;
pub mod tables;
pub mod vq;

pub use celt_dec::CeltDecoder;
pub use celt_enc::CeltEncoder;
pub use multistream::{OpusMultistreamDecoder, OpusMultistreamEncoder, SurroundLayout, validate_multistream_packet};
pub use opus_dec::OpusDecoder;
pub use packet::{
    Bandwidth, CeltFrameSize, MAX_FRAME_BYTES, MAX_FRAMES_PER_PACKET, Mode, ParsedPacket, Toc, encode_frame_length,
    parse_packet, parse_self_delimited_packet,
};

/// Codec error returned for invalid arguments, malformed packets, unsupported modes, or undersized buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidArgument,
    InvalidPacket,
    UnsupportedMode,
    BufferTooSmall,
    CorruptedStream,
    InternalError,
}

pub type Result<T> = core::result::Result<T, Error>;
