// GlassActAudioDriverC's C ABI (`GlassActAudio_Create`) is implemented in Rust
// (`rust/audio-driver`, linked via `libglassact_audio_driver.a` in `GlassActAudio.driver`
// and via `libglassact_rust.a` in `ShareTests`).
// SwiftPM and Xcode need a source file in a C target; this is it.
