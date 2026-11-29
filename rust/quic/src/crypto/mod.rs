//! The crypto the transport needs per packet and for key derivation. Asymmetric crypto (P-256
//! ECDH and ECDSA) isn't here: the Swift side provides it through Apple's frameworks.

pub mod aes;
pub mod gcm;
pub mod hkdf;
pub mod sha256;

#[cfg(test)]
pub(crate) mod tests;
