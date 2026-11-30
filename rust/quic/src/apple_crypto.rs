//! macOS `Security.framework` P-256 implementation of `tls::Crypto`, for tests and the
//! Network.framework interop oracle. Creates in-memory software keys (`kSecAttrIsPermanent = false`,
//! never touches any keychain).

use crate::tls::{Crypto, CryptoError};
use crate::x509;
use core::ffi::c_void;
use core::ptr;

type CFTypeRef = *const c_void;
type CFDataRef = CFTypeRef;
type CFDictionaryRef = CFTypeRef;
type CFNumberRef = CFTypeRef;
type SecKeyRef = CFTypeRef;

const CF_NUMBER_SINT32_TYPE: isize = 3;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanFalse: CFTypeRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFRelease(cf: CFTypeRef);
    fn CFDataCreate(allocator: CFTypeRef, bytes: *const u8, length: isize) -> CFDataRef;
    fn CFDataGetLength(the_data: CFDataRef) -> isize;
    fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
    fn CFNumberCreate(allocator: CFTypeRef, the_type: isize, value_ptr: *const c_void) -> CFNumberRef;
    fn CFDictionaryCreate(
        allocator: CFTypeRef,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        num_values: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;
}

#[link(name = "Security", kind = "framework")]
unsafe extern "C" {
    static kSecAttrKeyType: CFTypeRef;
    static kSecAttrKeyTypeECSECPrimeRandom: CFTypeRef;
    static kSecAttrKeySizeInBits: CFTypeRef;
    static kSecAttrKeyClass: CFTypeRef;
    static kSecAttrKeyClassPublic: CFTypeRef;
    static kSecAttrIsPermanent: CFTypeRef;
    static kSecKeyAlgorithmECDHKeyExchangeStandard: CFTypeRef;
    static kSecKeyAlgorithmECDSASignatureMessageX962SHA256: CFTypeRef;

    fn SecRandomCopyBytes(rnd: CFTypeRef, count: usize, bytes: *mut u8) -> i32;
    fn SecKeyCreateRandomKey(parameters: CFDictionaryRef, error: *mut CFTypeRef) -> SecKeyRef;
    fn SecKeyCopyPublicKey(key: SecKeyRef) -> SecKeyRef;
    fn SecKeyCopyExternalRepresentation(key: SecKeyRef, error: *mut CFTypeRef) -> CFDataRef;
    fn SecKeyCreateWithData(key_data: CFDataRef, attributes: CFDictionaryRef, error: *mut CFTypeRef) -> SecKeyRef;
    fn SecKeyCopyKeyExchangeResult(
        private_key: SecKeyRef,
        algorithm: CFTypeRef,
        public_key: SecKeyRef,
        parameters: CFDictionaryRef,
        error: *mut CFTypeRef,
    ) -> CFDataRef;
    fn SecKeyCreateSignature(
        key: SecKeyRef,
        algorithm: CFTypeRef,
        data_to_sign: CFDataRef,
        error: *mut CFTypeRef,
    ) -> CFDataRef;
    fn SecKeyVerifySignature(
        key: SecKeyRef,
        algorithm: CFTypeRef,
        signed_data: CFDataRef,
        signature: CFDataRef,
        error: *mut CFTypeRef,
    ) -> u8;
}

/// Owned CoreFoundation reference that releases on drop.
struct Cf(CFTypeRef);

// SAFETY: Immutable CFData / CFDictionary / SecKey objects in Security.framework are thread-safe.
unsafe impl Send for Cf {}

impl Cf {
    fn from_owned(p: CFTypeRef) -> Option<Self> {
        (!p.is_null()).then_some(Cf(p))
    }

    fn as_ptr(&self) -> CFTypeRef {
        self.0
    }

    fn data_to_vec(&self) -> Vec<u8> {
        // SAFETY: `self.0` is a valid non-null CFDataRef owned by `self`.
        unsafe {
            let len = CFDataGetLength(self.0) as usize;
            if len == 0 {
                return Vec::new();
            }
            let ptr = CFDataGetBytePtr(self.0);
            core::slice::from_raw_parts(ptr, len).to_vec()
        }
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is owned by `self` and non-null.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn cf_data(bytes: &[u8]) -> Result<Cf, CryptoError> {
    // SAFETY: `bytes` is valid for `bytes.len()` bytes; CFDataCreate copies them.
    let p = unsafe { CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize) };
    Cf::from_owned(p).ok_or(CryptoError)
}

fn cf_num_i32(v: i32) -> Result<Cf, CryptoError> {
    // SAFETY: `v` is a valid stack i32 matching `CF_NUMBER_SINT32_TYPE`.
    let p = unsafe { CFNumberCreate(ptr::null(), CF_NUMBER_SINT32_TYPE, &v as *const i32 as *const c_void) };
    Cf::from_owned(p).ok_or(CryptoError)
}

fn cf_dict(keys: &[CFTypeRef], vals: &[CFTypeRef]) -> Result<Cf, CryptoError> {
    debug_assert_eq!(keys.len(), vals.len());
    // SAFETY: `keys` and `vals` have identical length and point to valid CFTypeRefs; standard callbacks retain them.
    let p = unsafe {
        CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            vals.as_ptr(),
            keys.len() as isize,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
    };
    Cf::from_owned(p).ok_or(CryptoError)
}

fn generate_p256_key() -> Result<(Cf, [u8; 65]), CryptoError> {
    let bits = cf_num_i32(256)?;
    // SAFETY: extern Security/CF constants are valid CFTypeRefs.
    let attrs = unsafe {
        cf_dict(
            &[kSecAttrKeyType, kSecAttrKeySizeInBits, kSecAttrIsPermanent],
            &[kSecAttrKeyTypeECSECPrimeRandom, bits.as_ptr(), kCFBooleanFalse],
        )?
    };
    let mut err: CFTypeRef = ptr::null();
    // SAFETY: `attrs` is a valid CFDictionary; `err` receives an owned CFErrorRef on failure.
    let priv_key = unsafe { SecKeyCreateRandomKey(attrs.as_ptr(), &mut err) };
    let _err_guard = Cf::from_owned(err);
    let priv_key = Cf::from_owned(priv_key).ok_or(CryptoError)?;

    // SAFETY: `priv_key` is a valid SecKeyRef.
    let pub_key = Cf::from_owned(unsafe { SecKeyCopyPublicKey(priv_key.as_ptr()) }).ok_or(CryptoError)?;
    let mut err2: CFTypeRef = ptr::null();
    // SAFETY: `pub_key` is a valid SecKeyRef.
    let raw = unsafe { SecKeyCopyExternalRepresentation(pub_key.as_ptr(), &mut err2) };
    let _err2_guard = Cf::from_owned(err2);
    let raw = Cf::from_owned(raw).ok_or(CryptoError)?;
    let bytes = raw.data_to_vec();
    if bytes.len() != 65 || bytes[0] != 0x04 {
        return Err(CryptoError);
    }
    Ok((priv_key, bytes.try_into().unwrap()))
}

fn import_p256_public(point: &[u8; 65]) -> Result<Cf, CryptoError> {
    if point[0] != 0x04 {
        return Err(CryptoError);
    }
    let data = cf_data(point)?;
    let bits = cf_num_i32(256)?;
    // SAFETY: extern Security constants are valid CFTypeRefs.
    let attrs = unsafe {
        cf_dict(
            &[kSecAttrKeyType, kSecAttrKeyClass, kSecAttrKeySizeInBits],
            &[kSecAttrKeyTypeECSECPrimeRandom, kSecAttrKeyClassPublic, bits.as_ptr()],
        )?
    };
    let mut err: CFTypeRef = ptr::null();
    // SAFETY: `data` and `attrs` are valid CF objects.
    let key = unsafe { SecKeyCreateWithData(data.as_ptr(), attrs.as_ptr(), &mut err) };
    let _err_guard = Cf::from_owned(err);
    Cf::from_owned(key).ok_or(CryptoError)
}

fn sign_with_key(priv_key: &Cf, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
    let data = cf_data(message)?;
    let mut err: CFTypeRef = ptr::null();
    // SAFETY: `priv_key`, `kSecKeyAlgorithmECDSASignatureMessageX962SHA256` and `data` are valid.
    let sig = unsafe {
        SecKeyCreateSignature(
            priv_key.as_ptr(),
            kSecKeyAlgorithmECDSASignatureMessageX962SHA256,
            data.as_ptr(),
            &mut err,
        )
    };
    let _err_guard = Cf::from_owned(err);
    let sig = Cf::from_owned(sig).ok_or(CryptoError)?;
    Ok(sig.data_to_vec())
}

/// An in-memory P-256 identity + ephemeral ECDH provider backed by macOS `Security.framework`.
pub struct AppleCrypto {
    identity_priv: Cf,
    identity_pub: [u8; 65],
    cert_der: Vec<u8>,
    ephemeral_priv: Option<Cf>,
}

impl AppleCrypto {
    /// Creates a fresh in-memory P-256 keypair and self-signed X.509 v3 certificate.
    pub fn generate(common_name: &str) -> Result<Self, CryptoError> {
        let (priv_key, pub_key) = generate_p256_key()?;
        let mut serial = [0u8; 16];
        fill_random(&mut serial)?;
        let cert_der = x509::make_self_signed_cert(
            &pub_key,
            common_name,
            &serial,
            "250101000000Z",
            "350101000000Z",
            |tbs| sign_with_key(&priv_key, tbs),
        )?;
        Ok(AppleCrypto {
            identity_priv: priv_key,
            identity_pub: pub_key,
            cert_der,
            ephemeral_priv: None,
        })
    }

    pub fn cert_der(&self) -> &[u8] {
        &self.cert_der
    }

    pub fn public_key(&self) -> &[u8; 65] {
        &self.identity_pub
    }

    pub fn key_id(&self) -> [u8; 32] {
        x509::spki_key_id(&self.identity_pub)
    }

    pub fn key_id_hex(&self) -> String {
        x509::key_id_hex(&self.key_id())
    }
}

pub fn fill_random(out: &mut [u8]) -> Result<(), CryptoError> {
    if out.is_empty() {
        return Ok(());
    }
    // SAFETY: `out` is writable for `out.len()` bytes; `null` selects `kSecRandomDefault`.
    let status = unsafe { SecRandomCopyBytes(ptr::null(), out.len(), out.as_mut_ptr()) };
    if status == 0 { Ok(()) } else { Err(CryptoError) }
}

impl Crypto for AppleCrypto {
    fn random(&mut self, out: &mut [u8]) {
        fill_random(out).expect("SecRandomCopyBytes failed");
    }

    fn ecdh_generate(&mut self) -> Result<[u8; 65], CryptoError> {
        let (priv_key, pub_key) = generate_p256_key()?;
        self.ephemeral_priv = Some(priv_key);
        Ok(pub_key)
    }

    fn ecdh_agree(&mut self, peer_public: &[u8; 65]) -> Result<[u8; 32], CryptoError> {
        let priv_key = self.ephemeral_priv.as_ref().ok_or(CryptoError)?;
        let peer = import_p256_public(peer_public)?;
        let empty = cf_dict(&[], &[])?;
        let mut err: CFTypeRef = ptr::null();
        // SAFETY: `priv_key`, `peer` and `empty` are valid CF objects.
        let secret = unsafe {
            SecKeyCopyKeyExchangeResult(
                priv_key.as_ptr(),
                kSecKeyAlgorithmECDHKeyExchangeStandard,
                peer.as_ptr(),
                empty.as_ptr(),
                &mut err,
            )
        };
        let _err_guard = Cf::from_owned(err);
        let secret = Cf::from_owned(secret).ok_or(CryptoError)?;
        let bytes = secret.data_to_vec();
        bytes.try_into().map_err(|_| CryptoError)
    }

    fn sign(&mut self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        sign_with_key(&self.identity_priv, message)
    }

    fn verify(&mut self, public_key: &[u8; 65], message: &[u8], signature: &[u8]) -> bool {
        let Ok(key) = import_p256_public(public_key) else {
            return false;
        };
        let Ok(msg_cf) = cf_data(message) else { return false };
        let Ok(sig_cf) = cf_data(signature) else { return false };
        let mut err: CFTypeRef = ptr::null();
        // SAFETY: `key`, `msg_cf` and `sig_cf` are valid CF objects.
        let ok = unsafe {
            SecKeyVerifySignature(
                key.as_ptr(),
                kSecKeyAlgorithmECDSASignatureMessageX962SHA256,
                msg_cf.as_ptr(),
                sig_cf.as_ptr(),
                &mut err,
            )
        };
        let _err_guard = Cf::from_owned(err);
        ok != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_p256_ecdh_and_ecdsa_roundtrip() {
        let mut a = AppleCrypto::generate("glassact-host").unwrap();
        let mut b = AppleCrypto::generate("glassact-viewer").unwrap();

        let pub_a = a.ecdh_generate().unwrap();
        let pub_b = b.ecdh_generate().unwrap();
        let sec_a = a.ecdh_agree(&pub_b).unwrap();
        let sec_b = b.ecdh_agree(&pub_a).unwrap();
        assert_eq!(sec_a, sec_b);

        // Invalid off-curve point must fail cleanly.
        let mut bad_pub = pub_b;
        bad_pub[64] ^= 0xff;
        assert!(a.ecdh_agree(&bad_pub).is_err());

        // ECDSA sign & verify.
        let msg = b"TLS 1.3 CertificateVerify test message";
        let sig = a.sign(msg).unwrap();
        let b_pub = *b.public_key();
        assert!(b.verify(a.public_key(), msg, &sig));
        assert!(!b.verify(&b_pub, msg, &sig));
        let mut bad_sig = sig.clone();
        let last = bad_sig.len() - 1;
        bad_sig[last] ^= 0x01;
        assert!(!b.verify(a.public_key(), msg, &bad_sig));

        // Certificate roundtrip + SPKI key ID.
        let parsed = x509::parse_peer_cert(a.cert_der()).unwrap();
        assert_eq!(parsed.key_id, a.key_id());
        assert_eq!(parsed.common_name, "glassact-host");
    }
}
