//! RFC 6716 §4.2 + RFC 8251 bit-exact fixed-point SILK decoder (8/12/16 kHz internal -> 48 kHz API output).

#![forbid(unsafe_code)]

pub mod dec;
pub mod math;
pub mod nlsf;
pub mod plc;
pub mod resampler;
pub mod tables;

pub use dec::{SilkDecControl, SilkDecoder};
