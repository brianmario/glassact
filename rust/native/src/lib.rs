//! Umbrella staticlib exporting `glassact-av1` (`av1g_*`, `av1enc_*`, `av1dec_*`),
//! `glassact-quic` (`gq_*`), `glassact-webp` (`gwebp_*`), `glassact-opus` (`gopus_*`),
//! `glassact-gpu-codec` (`ggsc_*`), and `glassact-audio-driver` (`GlassActAudio_Create`)
//! from a single Rust `std`.

pub extern crate glassact_audio_driver;
pub extern crate glassact_av1;
pub extern crate glassact_gpu_codec;
pub extern crate glassact_opus;
pub extern crate glassact_quic;
pub extern crate glassact_webp;
