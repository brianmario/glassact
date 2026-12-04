//! Umbrella staticlib exporting `glassact-av1` (`av1g_*`, `av1enc_*`, `av1dec_*`),
//! `glassact-quic` (`gq_*`), and `glassact-webp` (`gwebp_*`) from a single Rust `std`.

pub extern crate glassact_av1;
pub extern crate glassact_quic;
pub extern crate glassact_webp;
