//! Umbrella staticlib exporting both `glassact-av1` (`av1g_*`, `av1enc_*`, `av1dec_*`) and
//! `glassact-quic` (`gq_*`) from a single Rust `std`.

pub extern crate glassact_av1;
pub extern crate glassact_quic;
