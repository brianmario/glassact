import CryptoKit
import Darwin
public import Foundation
import GlassActQUICC
public import Security

// MARK: - Domain-separated TLS 1.3 server handshake signer (#35)

/// Domain-separated signing oracle for TLS 1.3 `CertificateVerify` (RFC 8446 §4.4.3).
///
/// Allows a sandboxed network service to complete mutual-TLS handshakes using only
/// the Host's public certificate DER and a narrow signing callback: the sandboxed
/// process sends the 32-byte SHA-256 handshake transcript hash over XPC, and the
/// privileged Host app prepends the fixed 98-byte RFC 8446 server `CertificateVerify`
/// context itself before invoking `SecKeyCreateSignature`. A compromised network
/// service can never use the oracle to sign certificates, client proofs, or arbitrary data.
public enum HostHandshakeSigner {
    /// Fixed 98-byte RFC 8446 §4.4.3 prefix: 64 spaces + `"TLS 1.3, server CertificateVerify"` + `0x00`.
    public static let serverCertificateVerifyPrefix: [UInt8] = {
        var prefix = [UInt8](repeating: 0x20, count: 64)
        prefix.append(contentsOf: Array("TLS 1.3, server CertificateVerify".utf8))
        prefix.append(0x00)
        return prefix
    }()

    /// Exact byte length of RFC 8446 §4.4.3 `CertificateVerify` input (98-byte prefix + 32-byte SHA-256 hash).
    public static let certificateVerifyInputLength = 130
    /// Expected length of a SHA-256 TLS 1.3 transcript hash.
    public static let transcriptHashLength = 32

    /// Extracts the 32-byte transcript hash iff `message` is a valid 130-byte
    /// RFC 8446 §4.4.3 server `CertificateVerify` signing input.
    public static func extractServerTranscriptHash(from message: Data) -> Data? {
        guard message.count == certificateVerifyInputLength,
              message.prefix(serverCertificateVerifyPrefix.count).elementsEqual(serverCertificateVerifyPrefix)
        else { return nil }
        return Data(message.suffix(transcriptHashLength))
    }

    /// Signs a 32-byte TLS 1.3 transcript hash as a server `CertificateVerify`
    /// proof using `identity`'s private key (returns DER-encoded ECDSA P-256 signature).
    public static func signServerTranscriptHash(_ transcriptHash: Data, identity: SecIdentity) -> Data? {
        guard transcriptHash.count == transcriptHashLength else { return nil }
        var key: SecKey?
        guard SecIdentityCopyPrivateKey(identity, &key) == errSecSuccess, let key else { return nil }
        return signServerTranscriptHash(transcriptHash, privateKey: key)
    }

    /// Signs a 32-byte TLS 1.3 transcript hash using an already-extracted `SecKey`.
    public static func signServerTranscriptHash(_ transcriptHash: Data, privateKey: SecKey) -> Data? {
        guard transcriptHash.count == transcriptHashLength else { return nil }
        var input = Data(capacity: certificateVerifyInputLength)
        input.append(contentsOf: serverCertificateVerifyPrefix)
        input.append(transcriptHash)
        let digest = Data(SHA256.hash(data: input))
        return SecKeyCreateSignature(privateKey, .ecdsaSignatureDigestX962SHA256, digest as CFData, nil) as Data?
    }

    /// Public X.509 certificate DER of `identity` (safe to share with a sandboxed process).
    public static func certificateDER(of identity: SecIdentity) -> Data {
        QUICCryptoContext.certificateDER(of: identity)
    }
}

// MARK: - Crypto bridge (Apple CryptoKit + Security.framework ↔ rust/quic C API)

/// Handshake-lifetime context holding the local P-256 signing key (or external signing
/// callback), ephemeral ECDH key, and peer authorization closure. Owned by Rust via
/// `Unmanaged.passRetained` and released once via `drop_ctx` as soon as the TLS 1.3
/// handshake completes (or on connection free).
final class QUICCryptoContext {
    private let privateKey: SecKey?
    private let signCallback: (@Sendable (Data) -> Data?)?
    private var ephemeralKey: P256.KeyAgreement.PrivateKey?
    private var ephemeralX25519Key: Curve25519.KeyAgreement.PrivateKey?
    private var ephemeralMLKEMKey: Any?
    private let allowPostQuantum: Bool
    private let verifyPeer: (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool

    init(
        identity: SecIdentity?,
        allowPostQuantum: Bool = true,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) {
        if let identity {
            var key: SecKey?
            if SecIdentityCopyPrivateKey(identity, &key) == errSecSuccess {
                self.privateKey = key
            } else {
                self.privateKey = nil
            }
        } else {
            self.privateKey = nil
        }
        self.signCallback = nil
        self.allowPostQuantum = allowPostQuantum
        self.verifyPeer = verifyPeer
    }

    init(
        signCallback: @escaping @Sendable (Data) -> Data?,
        allowPostQuantum: Bool = true,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) {
        self.privateKey = nil
        self.signCallback = signCallback
        self.allowPostQuantum = allowPostQuantum
        self.verifyPeer = verifyPeer
    }

    static func certificateDER(of identity: SecIdentity?) -> Data {
        guard let identity else { return Data() }
        var cert: SecCertificate?
        guard SecIdentityCopyCertificate(identity, &cert) == errSecSuccess, let cert else {
            return Data()
        }
        return SecCertificateCopyData(cert) as Data
    }

    static func encodeALPNs(_ alpns: [String]) -> [UInt8] {
        var wire: [UInt8] = []
        for alpn in alpns {
            let bytes = Array(alpn.utf8)
            guard !bytes.isEmpty, bytes.count <= 255 else { continue }
            wire.append(UInt8(bytes.count))
            wire.append(contentsOf: bytes)
        }
        return wire
    }

    static func hexString(_ ptr: UnsafePointer<UInt8>, count: Int) -> String {
        let digits: [UInt8] = Array("0123456789abcdef".utf8)
        var out = [UInt8](repeating: 0, count: count * 2)
        for i in 0..<count {
            let b = ptr[i]
            out[i * 2] = digits[Int(b >> 4)]
            out[i * 2 + 1] = digits[Int(b & 0x0f)]
        }
        return String(decoding: out, as: UTF8.self)
    }

    @available(macOS 26, iOS 26, *)
    private func pqClientGenerate(shareOut: UnsafeMutablePointer<UInt8>) -> Bool {
        guard let mlkem = try? MLKEM768.PrivateKey() else { return false }
        let x25519 = Curve25519.KeyAgreement.PrivateKey()
        let ek = mlkem.publicKey.rawRepresentation
        let xPub = x25519.publicKey.rawRepresentation
        guard ek.count == 1184, xPub.count == 32 else { return false }
        ephemeralMLKEMKey = mlkem
        ephemeralX25519Key = x25519
        // X25519MLKEM768 (draft-ietf-tls-ecdhe-mlkem): mlkem768_ek (1184) || x25519_pub (32).
        ek.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return }
            memcpy(shareOut, base, 1184)
        }
        xPub.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return }
            memcpy(shareOut.advanced(by: 1184), base, 32)
        }
        return true
    }

    @available(macOS 26, iOS 26, *)
    private func pqClientDecapsulate(
        serverShare: UnsafePointer<UInt8>,
        secretOut: UnsafeMutablePointer<UInt8>
    ) -> Bool {
        defer {
            ephemeralMLKEMKey = nil
            ephemeralX25519Key = nil
            ephemeralKey = nil
        }
        guard let mlkem = ephemeralMLKEMKey as? MLKEM768.PrivateKey,
              let x25519 = ephemeralX25519Key
        else { return false }
        let ct = Data(bytes: serverShare, count: 1088)
        let peerXBytes = Data(bytes: serverShare.advanced(by: 1088), count: 32)
        guard let kemSS = try? mlkem.decapsulate(ct),
              let peerX = try? Curve25519.KeyAgreement.PublicKey(rawRepresentation: peerXBytes),
              let xSS = try? x25519.sharedSecretFromKeyAgreement(with: peerX)
        else { return false }
        // Shared secret: mlkem768_ss (32) || x25519_ss (32).
        var kemOK = false
        kemSS.withUnsafeBytes { src in
            guard src.count == 32, let base = src.baseAddress else { return }
            memcpy(secretOut, base, 32)
            kemOK = true
        }
        var xOK = false
        xSS.withUnsafeBytes { src in
            guard src.count == 32, let base = src.baseAddress else { return }
            memcpy(secretOut.advanced(by: 32), base, 32)
            xOK = true
        }
        return kemOK && xOK
    }

    @available(macOS 26, iOS 26, *)
    private static func pqServerEncapsulate(
        clientShare: UnsafePointer<UInt8>,
        shareOut: UnsafeMutablePointer<UInt8>,
        secretOut: UnsafeMutablePointer<UInt8>
    ) -> Bool {
        let ekData = Data(bytes: clientShare, count: 1184)
        let peerXData = Data(bytes: clientShare.advanced(by: 1184), count: 32)
        guard let ek = try? MLKEM768.PublicKey(rawRepresentation: ekData),
              let encap = try? ek.encapsulate(),
              encap.encapsulated.count == 1088,
              let peerX = try? Curve25519.KeyAgreement.PublicKey(rawRepresentation: peerXData)
        else { return false }
        let x25519 = Curve25519.KeyAgreement.PrivateKey()
        let xPub = x25519.publicKey.rawRepresentation
        guard xPub.count == 32,
              let xSS = try? x25519.sharedSecretFromKeyAgreement(with: peerX)
        else { return false }
        // Server key share: mlkem768_ct (1088) || x25519_pub (32).
        encap.encapsulated.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return }
            memcpy(shareOut, base, 1088)
        }
        xPub.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return }
            memcpy(shareOut.advanced(by: 1088), base, 32)
        }
        // Shared secret: mlkem768_ss (32) || x25519_ss (32).
        var kemOK = false
        encap.sharedSecret.withUnsafeBytes { src in
            guard src.count == 32, let base = src.baseAddress else { return }
            memcpy(secretOut, base, 32)
            kemOK = true
        }
        var xOK = false
        xSS.withUnsafeBytes { src in
            guard src.count == 32, let base = src.baseAddress else { return }
            memcpy(secretOut.advanced(by: 32), base, 32)
            xOK = true
        }
        return kemOK && xOK
    }

    func makeCallbacks() -> gq_callbacks_t {
        let ctx = Unmanaged.passRetained(self).toOpaque()
        let pqClientGen: (@convention(c) (UnsafeMutableRawPointer?, UnsafeMutablePointer<UInt8>?) -> Bool)?
        let pqClientDecap: (@convention(c) (UnsafeMutableRawPointer?, UnsafePointer<UInt8>?, UnsafeMutablePointer<UInt8>?) -> Bool)?
        let pqServerEncap: (@convention(c) (UnsafeMutableRawPointer?, UnsafePointer<UInt8>?, UnsafeMutablePointer<UInt8>?, UnsafeMutablePointer<UInt8>?) -> Bool)?
        if allowPostQuantum, #available(macOS 26, iOS 26, *) {
            pqClientGen = { raw, shareOut in
                guard let raw, let shareOut else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                return me.pqClientGenerate(shareOut: shareOut)
            }
            pqClientDecap = { raw, serverShare, secretOut in
                guard let raw, let serverShare, let secretOut else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                return me.pqClientDecapsulate(serverShare: serverShare, secretOut: secretOut)
            }
            pqServerEncap = { _, clientShare, shareOut, secretOut in
                guard let clientShare, let shareOut, let secretOut else { return false }
                return QUICCryptoContext.pqServerEncapsulate(
                    clientShare: clientShare, shareOut: shareOut, secretOut: secretOut)
            }
        } else {
            pqClientGen = nil
            pqClientDecap = nil
            pqServerEncap = nil
        }
        return gq_callbacks_t(
            ctx: ctx,
            drop_ctx: { raw in
                guard let raw else { return }
                Unmanaged<QUICCryptoContext>.fromOpaque(raw).release()
            },
            random: { _, out, len in
                guard let out, len > 0 else { return }
                if SecRandomCopyBytes(kSecRandomDefault, len, out) != errSecSuccess {
                    arc4random_buf(out, len)
                }
            },
            ecdh_generate: { raw, pubOut in
                guard let raw, let pubOut else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                let priv = P256.KeyAgreement.PrivateKey()
                me.ephemeralKey = priv
                let x963 = priv.publicKey.x963Representation
                guard x963.count == 65 else { return false }
                x963.withUnsafeBytes { src in
                    guard let base = src.baseAddress else { return }
                    memcpy(pubOut, base, 65)
                }
                return true
            },
            ecdh_agree: { raw, peerPub, secretOut in
                guard let raw, let peerPub, let secretOut else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                guard let priv = me.ephemeralKey else { return false }
                me.ephemeralKey = nil
                me.ephemeralMLKEMKey = nil
                me.ephemeralX25519Key = nil
                let peerData = Data(bytes: peerPub, count: 65)
                guard let peerKey = try? P256.KeyAgreement.PublicKey(x963Representation: peerData),
                      let shared = try? priv.sharedSecretFromKeyAgreement(with: peerKey)
                else { return false }
                var ok = false
                shared.withUnsafeBytes { src in
                    guard src.count == 32, let base = src.baseAddress else { return }
                    memcpy(secretOut, base, 32)
                    ok = true
                }
                return ok
            },
            sign: { raw, msg, msgLen, sigOut, sigLen in
                guard let raw, let msg, let sigOut, let sigLen else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                let sig: Data
                if let signCallback = me.signCallback {
                    guard let externalSig = signCallback(Data(bytes: msg, count: msgLen)) else { return false }
                    sig = externalSig
                } else {
                    guard let key = me.privateKey else { return false }
                    let digest = Data(SHA256.hash(data: Data(bytes: msg, count: msgLen)))
                    guard let localSig = SecKeyCreateSignature(key, .ecdsaSignatureDigestX962SHA256, digest as CFData, nil) as Data? else {
                        return false
                    }
                    sig = localSig
                }
                guard sig.count <= sigLen.pointee else { return false }
                sig.withUnsafeBytes { src in
                    guard let base = src.baseAddress else { return }
                    memcpy(sigOut, base, sig.count)
                }
                sigLen.pointee = sig.count
                return true
            },
            verify: { _, peerPub, msg, msgLen, sig, sigLen in
                guard let peerPub, let msg, let sig else { return false }
                let peerData = Data(bytes: peerPub, count: 65)
                let sigData = Data(bytes: sig, count: sigLen)
                let msgData = Data(bytes: msg, count: msgLen)
                guard let pubKey = try? P256.Signing.PublicKey(x963Representation: peerData),
                      let ecdsaSig = try? P256.Signing.ECDSASignature(derRepresentation: sigData)
                else { return false }
                return pubKey.isValidSignature(ecdsaSig, for: msgData)
            },
            verify_peer: { raw, keyID, cn, cnLen, alpn, alpnLen in
                guard let raw, let keyID else { return false }
                let me = Unmanaged<QUICCryptoContext>.fromOpaque(raw).takeUnretainedValue()
                let hex = QUICCryptoContext.hexString(keyID, count: 32)
                let commonName: String
                if let cn, cnLen > 0 {
                    commonName = String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer(cn).assumingMemoryBound(to: UInt8.self), count: cnLen), as: UTF8.self)
                } else {
                    commonName = ""
                }
                let proto: String
                if let alpn, alpnLen > 0 {
                    proto = String(decoding: UnsafeBufferPointer(start: alpn, count: alpnLen), as: UTF8.self)
                } else {
                    proto = ""
                }
                return me.verifyPeer(hex, commonName, proto)
            },
            pq_client_generate: pqClientGen,
            pq_client_decapsulate: pqClientDecap,
            pq_server_encapsulate: pqServerEncap
        )
    }
}

// MARK: - UDP Address & Socket

struct UDPAddress: Sendable {
    var storage: sockaddr_storage
    var length: socklen_t

    var family: sa_family_t { storage.ss_family }

    /// Host string with IPv4-mapped IPv6 (`::ffff:a.b.c.d`) normalized to IPv4 (`a.b.c.d`).
    var hostString: String {
        var copy = storage
        if Int32(copy.ss_family) == AF_INET {
            var addr = withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in.self).sin_addr }
            var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            guard inet_ntop(AF_INET, &addr, &buf, socklen_t(buf.count)) != nil else { return "" }
            return String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        if Int32(copy.ss_family) == AF_INET6 {
            var addr6 = withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in6.self).sin6_addr }
            let isV4Mapped = withUnsafeBytes(of: &addr6) { bytes -> Bool in
                bytes.count == 16
                    && bytes[0] == 0 && bytes[1] == 0 && bytes[2] == 0 && bytes[3] == 0
                    && bytes[4] == 0 && bytes[5] == 0 && bytes[6] == 0 && bytes[7] == 0
                    && bytes[8] == 0 && bytes[9] == 0 && bytes[10] == 0xff && bytes[11] == 0xff
            }
            if isV4Mapped {
                var v4 = in_addr()
                withUnsafeBytes(of: &addr6) { src in
                    withUnsafeMutableBytes(of: &v4) { dst in
                        dst.copyBytes(from: src[12..<16])
                    }
                }
                var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                guard inet_ntop(AF_INET, &v4, &buf, socklen_t(buf.count)) != nil else { return "" }
                return String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
            guard inet_ntop(AF_INET6, &addr6, &buf, socklen_t(buf.count)) != nil else { return "" }
            return String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        return ""
    }

    var port: UInt16 {
        var copy = storage
        if Int32(copy.ss_family) == AF_INET {
            return UInt16(bigEndian: withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in.self).sin_port })
        }
        if Int32(copy.ss_family) == AF_INET6 {
            return UInt16(bigEndian: withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in6.self).sin6_port })
        }
        return 0
    }

    var ipv4HostOrder: UInt32? {
        var copy = storage
        guard Int32(copy.ss_family) == AF_INET else { return nil }
        let raw = withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in.self).sin_addr.s_addr }
        return UInt32(bigEndian: raw)
    }

    var ipv6Bytes: NetworkEndpoints.IPv6Bytes? {
        var copy = storage
        guard Int32(copy.ss_family) == AF_INET6 else { return nil }
        var addr6 = withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in6.self).sin6_addr }
        return withUnsafeBytes(of: &addr6) { buf in
            (
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15]
            )
        }
    }

    var ipv6ScopeID: UInt32 {
        var copy = storage
        guard Int32(copy.ss_family) == AF_INET6 else { return 0 }
        return withUnsafeBytes(of: &copy) { $0.load(as: sockaddr_in6.self).sin6_scope_id }
    }

    /// True when this socket address is a Tailscale CGNAT IPv4 address (`100.64.0.0/10`),
    /// including IPv4-mapped IPv6 (`::ffff:100.64.0.0/10`) on dual-stack `[::]` listeners.
    var isTailscaleIPv4: Bool {
        if let v4 = ipv4HostOrder {
            return (v4 & 0xFFC0_0000) == 0x6440_0000
        }
        guard let b = ipv6Bytes else { return false }
        let isV4Mapped = b.0 == 0 && b.1 == 0 && b.2 == 0 && b.3 == 0
            && b.4 == 0 && b.5 == 0 && b.6 == 0 && b.7 == 0
            && b.8 == 0 && b.9 == 0 && b.10 == 0xff && b.11 == 0xff
        return isV4Mapped && b.12 == 0x64 && (b.13 & 0xC0) == 0x40
    }

    /// True when this socket address is a Tailscale IPv6 ULA (`fd7a:115c:a1e0::/48`).
    var isTailscaleIPv6: Bool {
        guard let b = ipv6Bytes else { return false }
        return b.0 == 0xfd && b.1 == 0x7a && b.2 == 0x11
            && b.3 == 0x5c && b.4 == 0xa1 && b.5 == 0xe0
    }

    /// True when this socket address belongs to Tailscale (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
    var isTailscale: Bool {
        isTailscaleIPv4 || isTailscaleIPv6
    }

    /// Updates `self` only when `raw` differs, avoiding a 128-byte copy on steady-state packets.
    /// Returns `true` when the peer's address or port changed.
    @discardableResult
    @inline(__always)
    mutating func updateIfDifferent(from raw: UnsafePointer<sockaddr_storage>, length newLen: socklen_t) -> Bool {
        if self.length == newLen {
            let same = withUnsafePointer(to: &self.storage) { cur in
                memcmp(cur, raw, Int(newLen)) == 0
            }
            if same { return false }
        }
        self.storage = raw.pointee
        self.length = newLen
        return true
    }

    /// Allocation-free IP comparison across `AF_INET` and `AF_INET6` (ignoring port).
    @inline(__always)
    static func hasSameIP(_ a: UnsafePointer<sockaddr_storage>, _ b: UnsafePointer<sockaddr_storage>) -> Bool {
        let famA = Int32(a.pointee.ss_family)
        let famB = Int32(b.pointee.ss_family)
        guard famA == famB else { return false }
        if famA == AF_INET {
            return UnsafeRawPointer(a).withMemoryRebound(to: sockaddr_in.self, capacity: 1) { sinA in
                UnsafeRawPointer(b).withMemoryRebound(to: sockaddr_in.self, capacity: 1) { sinB in
                    sinA.pointee.sin_addr.s_addr == sinB.pointee.sin_addr.s_addr
                }
            }
        }
        if famA == AF_INET6 {
            return UnsafeRawPointer(a).withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { sin6A in
                UnsafeRawPointer(b).withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { sin6B in
                    withUnsafePointer(to: sin6A.pointee.sin6_addr) { addrA in
                        withUnsafePointer(to: sin6B.pointee.sin6_addr) { addrB in
                            memcmp(addrA, addrB, MemoryLayout<in6_addr>.size) == 0
                        }
                    }
                }
            }
        }
        return false
    }

    static func unbracketedHost(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("["), s.hasSuffix("]"), s.count >= 2 {
            s.removeFirst()
            s.removeLast()
        }
        return s
    }

    static func parseLiteral(host: String, port: UInt16) -> UDPAddress? {
        let clean = unbracketedHost(host)
        guard !clean.contains("%") else { return nil }
        var v4 = in_addr()
        if inet_pton(AF_INET, clean, &v4) == 1 {
            var sin = sockaddr_in()
            sin.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            sin.sin_family = sa_family_t(AF_INET)
            sin.sin_port = port.bigEndian
            sin.sin_addr = v4
            var storage = sockaddr_storage()
            withUnsafeMutableBytes(of: &storage) { dst in
                withUnsafeBytes(of: &sin) { src in
                    dst.copyMemory(from: src)
                }
            }
            return UDPAddress(storage: storage, length: socklen_t(MemoryLayout<sockaddr_in>.size))
        }
        var v6 = in6_addr()
        if inet_pton(AF_INET6, clean, &v6) == 1 {
            var sin6 = sockaddr_in6()
            sin6.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            sin6.sin6_family = sa_family_t(AF_INET6)
            sin6.sin6_port = port.bigEndian
            sin6.sin6_addr = v6
            var storage = sockaddr_storage()
            withUnsafeMutableBytes(of: &storage) { dst in
                withUnsafeBytes(of: &sin6) { src in
                    dst.copyMemory(from: src)
                }
            }
            return UDPAddress(storage: storage, length: socklen_t(MemoryLayout<sockaddr_in6>.size))
        }
        return nil
    }

    /// Picks the best `getaddrinfo` candidate for `boundInterfaceIndex` on multi-NIC systems:
    /// 1. Exact match with `boundInterfaceIndex` (`sin6_scope_id == boundInterfaceIndex` or IPv4 L2 subnet on that NIC),
    ///    preferring e.g. Gigabit Ethernet `en0` over Wi-Fi `en1` when mDNS lists `en1` first.
    /// 2. Any active physical LAN NIC match (`sin6_scope_id` on another physical NIC or IPv4 L2 subnet on another physical NIC).
    /// 3. First candidate not scoped to a `utun*` tunnel interface.
    static func selectPreferred(
        from candidates: [UDPAddress],
        boundInterfaceIndex: UInt32,
        physicalInterfaces: [NetworkEndpoints.PhysicalLANInterface] = NetworkEndpoints.activePhysicalLANInterfaces(),
        isPhysicalIndex: (UInt32) -> Bool = NetworkEndpoints.isPhysicalLANInterfaceIndex,
        isTunnelIndex: (UInt32) -> Bool = NetworkEndpoints.isTunnelInterfaceIndex
    ) -> UDPAddress? {
        guard let first = candidates.first else { return nil }
        guard boundInterfaceIndex > 0, candidates.count > 1 else { return first }

        // Tier 1: matches `boundInterfaceIndex` directly.
        let reqNIC = physicalInterfaces.first(where: { $0.index == boundInterfaceIndex })
        for addr in candidates {
            let fam = Int32(addr.family)
            if fam == AF_INET6, addr.ipv6ScopeID == boundInterfaceIndex {
                return addr
            }
            if fam == AF_INET,
               let v4 = addr.ipv4HostOrder,
               NetworkEndpoints.isDialableLANIPv4(v4),
               let reqNIC,
               reqNIC.ipv4Addresses.contains(where: { $0.netmask != 0 && ($0.address & $0.netmask) == (v4 & $0.netmask) }) {
                return addr
            }
        }

        // Tier 2: matches any active physical LAN NIC.
        for addr in candidates {
            let fam = Int32(addr.family)
            if fam == AF_INET6 {
                let scope = addr.ipv6ScopeID
                if scope != 0,
                   physicalInterfaces.contains(where: { $0.index == scope }) || isPhysicalIndex(scope) {
                    return addr
                }
            } else if fam == AF_INET,
                      let v4 = addr.ipv4HostOrder,
                      NetworkEndpoints.isDialableLANIPv4(v4),
                      physicalInterfaces.contains(where: { nic in
                          nic.ipv4Addresses.contains(where: { $0.netmask != 0 && ($0.address & $0.netmask) == (v4 & $0.netmask) })
                      }) {
                return addr
            }
        }

        // Tier 3: any candidate not scoped to a tunnel interface.
        for addr in candidates {
            if Int32(addr.family) == AF_INET6, addr.ipv6ScopeID != 0, isTunnelIndex(addr.ipv6ScopeID) {
                continue
            }
            return addr
        }
        return first
    }

    static func resolve(
        host: String, port: UInt16, boundInterfaceIndex: UInt32 = 0, queue: DispatchQueue,
        completion: @escaping @Sendable (UDPAddress?) -> Void
    ) {
        let clean = unbracketedHost(host)
        if let literal = parseLiteral(host: clean, port: port) {
            completion(literal)
            return
        }
        DispatchQueue.global(qos: .userInitiated).async {
            var hints = addrinfo()
            hints.ai_family = AF_UNSPEC
            hints.ai_socktype = SOCK_DGRAM
            hints.ai_protocol = IPPROTO_UDP
            var res: UnsafeMutablePointer<addrinfo>?
            let rc = getaddrinfo(clean, "\(port)", &hints, &res)
            defer { if let res { freeaddrinfo(res) } }
            var candidates: [UDPAddress] = []
            if rc == 0 {
                var cur = res
                while let info = cur {
                    let fam = info.pointee.ai_family
                    if (fam == AF_INET || fam == AF_INET6), let aiAddr = info.pointee.ai_addr {
                        var storage = sockaddr_storage()
                        let len = Int(info.pointee.ai_addrlen)
                        if len <= MemoryLayout<sockaddr_storage>.size {
                            withUnsafeMutableBytes(of: &storage) { dst in
                                _ = memcpy(dst.baseAddress!, aiAddr, len)
                            }
                            candidates.append(UDPAddress(storage: storage, length: socklen_t(len)))
                        }
                    }
                    cur = info.pointee.ai_next
                }
            }
            let resolved = selectPreferred(from: candidates, boundInterfaceIndex: boundInterfaceIndex)
            queue.async { completion(resolved) }
        }
    }
}

/// The listener's own address a datagram was sent to (IPv4 as `::ffff:a.b.c.d`). Replies must
/// come from it: a client's connected socket drops anything from another address, and a Mac
/// on Ethernet and Wi-Fi in one subnet otherwise answers both from one of them (§6).
struct UDPLocalAddress: Sendable {
    /// `nil` leaves the choice of source to the system.
    var address: in6_addr?

    static let unspecified = UDPLocalAddress(address: nil)
}

/// Non-blocking POSIX UDP socket driven by a `DispatchSourceRead` on `queue`, with one
/// pre-allocated receive buffer (zero per-packet heap allocation).
final class UDPSocket: @unchecked Sendable {
    private static let rxBufferSize = 4096
    private static let maxPacketsPerDrain = 64
    // `<netinet6/in6.h>` hides the RFC 3542 values behind `__APPLE_USE_RFC_3542`, and
    // Swift can't import the `CMSG_*` macros: a `cmsghdr` is 12 bytes, padded to 4.
    private static let ipv6RecvPktInfo: Int32 = 61
    private static let ipv6PktInfo: Int32 = 46
    private static let controlHeaderSize = MemoryLayout<cmsghdr>.size
    private static let controlBufferSize = 128

    let boundPort: UInt16
    private(set) var activeBoundInterfaceIndex: UInt32
    private let fd: Int32
    private let family: Int32
    private let allowUnboundFallback: Bool
    private let queue: DispatchQueue
    private let rxBuf: UnsafeMutablePointer<UInt8>
    private let rxControl: UnsafeMutableRawPointer
    private let txControl: UnsafeMutableRawPointer
    private var readSource: (any DispatchSourceRead)?
    private var started = false
    private var closed = false
    private let connected: Bool

    /// Connected client sockets receive packets without per-packet sockaddr copies.
    var onClientPacket: ((UnsafeMutablePointer<UInt8>, Int, UInt64) -> Void)?
    /// Unconnected listener sockets pass the source sockaddr by pointer (valid for the call),
    /// and the local address the packet was sent to.
    var onServerPacket: ((UnsafeMutablePointer<UInt8>, Int, UnsafePointer<sockaddr_storage>, socklen_t, UDPLocalAddress, UInt64) -> Void)?
    /// Fires once at the end of a `drainReadable()` batch when at least one packet was read.
    var onDrainComplete: ((UInt64) -> Void)?

    private init(
        fd: Int32,
        family: Int32,
        boundPort: UInt16,
        connected: Bool,
        activeBoundInterfaceIndex: UInt32 = 0,
        allowUnboundFallback: Bool = false,
        queue: DispatchQueue
    ) {
        self.fd = fd
        self.family = family
        self.boundPort = boundPort
        self.connected = connected
        self.activeBoundInterfaceIndex = activeBoundInterfaceIndex
        self.allowUnboundFallback = allowUnboundFallback
        self.queue = queue
        self.rxBuf = .allocate(capacity: Self.rxBufferSize)
        self.rxControl = .allocate(byteCount: Self.controlBufferSize, alignment: 8)
        self.txControl = .allocate(byteCount: Self.controlBufferSize, alignment: 8)
    }

    deinit {
        if !closed {
            if let src = readSource {
                src.cancel()
            } else {
                Darwin.close(fd)
            }
        }
        rxBuf.deallocate()
        rxControl.deallocate()
        txControl.deallocate()
    }

    private static func configureCommon(_ fd: Int32) {
        let flags = fcntl(fd, F_GETFL, 0)
        if flags >= 0 { _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK) }
        var one: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        for opt in [SO_SNDBUF, SO_RCVBUF] {
            for sz: Int32 in [4 << 20, 2 << 20, 1 << 20] {
                var val = sz
                if setsockopt(fd, SOL_SOCKET, opt, &val, socklen_t(MemoryLayout<Int32>.size)) == 0 {
                    break
                }
            }
        }
    }

    /// Dual-stack (`[::]` with `IPV6_V6ONLY = 0`) UDP listener accepting both IPv4 and IPv6,
    /// and reporting the local address of each packet so replies can come from it.
    static func listen(port: UInt16, queue: DispatchQueue) throws -> UDPSocket {
        let fd = Darwin.socket(AF_INET6, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        var zero: Int32 = 0
        _ = setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &zero, socklen_t(MemoryLayout<Int32>.size))
        var one: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, IPPROTO_IPV6, ipv6RecvPktInfo, &one, socklen_t(MemoryLayout<Int32>.size))
        configureCommon(fd)

        var addr = sockaddr_in6()
        addr.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
        addr.sin6_family = sa_family_t(AF_INET6)
        addr.sin6_port = port.bigEndian
        let bindRC = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(fd, sa, socklen_t(MemoryLayout<sockaddr_in6>.size))
            }
        }
        guard bindRC == 0 else {
            let err = errno
            Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        var actual = sockaddr_in6()
        var actualLen = socklen_t(MemoryLayout<sockaddr_in6>.size)
        let nameRC = withUnsafeMutablePointer(to: &actual) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.getsockname(fd, sa, &actualLen)
            }
        }
        guard nameRC == 0 else {
            let err = errno
            Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }
        return UDPSocket(fd: fd, family: AF_INET6, boundPort: UInt16(bigEndian: actual.sin6_port), connected: false, queue: queue)
    }

    private static func setBoundInterface(fd: Int32, family: Int32, interfaceIndex: UInt32) -> Int32 {
        var ifIndex = interfaceIndex
        if family == AF_INET {
            return setsockopt(
                fd, IPPROTO_IP, IP_BOUND_IF,
                &ifIndex, socklen_t(MemoryLayout<UInt32>.size)
            )
        } else if family == AF_INET6 {
            return setsockopt(
                fd, IPPROTO_IPV6, IPV6_BOUND_IF,
                &ifIndex, socklen_t(MemoryLayout<UInt32>.size)
            )
        }
        return 0
    }

    /// Client UDP socket bound to an ephemeral port (optionally pinned to `boundInterfaceIndex`
    /// via `IP_BOUND_IF` / `IPV6_BOUND_IF` to bypass `utun*` default routes) and associated with `address`.
    /// Reconciles `boundInterfaceIndex` against the resolved `address` (`sin6_scope_id` and L2 IPv4 subnet)
    /// so multi-NIC devices never bind `IPV6_BOUND_IF` against a conflicting link-local scope.
    static func dial(
        to address: UDPAddress,
        boundInterfaceIndex: UInt32 = 0,
        allowUnboundFallback: Bool = false,
        queue: DispatchQueue
    ) throws -> UDPSocket {
        let family = Int32(address.family)
        guard let reconciled = NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: family,
            ipv4HostOrder: address.ipv4HostOrder,
            ipv6Bytes: address.ipv6Bytes,
            ipv6ScopeID: address.ipv6ScopeID,
            requested: boundInterfaceIndex,
            allowUnboundFallback: allowUnboundFallback
        ) else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(EHOSTUNREACH))
        }

        let fd = Darwin.socket(family, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        configureCommon(fd)

        var effectiveIfIndex = reconciled
        if effectiveIfIndex > 0 {
            let bindRC = setBoundInterface(fd: fd, family: family, interfaceIndex: effectiveIfIndex)
            if bindRC != 0 {
                if allowUnboundFallback {
                    effectiveIfIndex = 0
                } else {
                    let err = errno
                    Darwin.close(fd)
                    throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
                }
            }
        }

        var copy = address.storage
        var rc = withUnsafePointer(to: &copy) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(fd, sa, address.length)
            }
        }
        if rc != 0, effectiveIfIndex > 0, allowUnboundFallback {
            _ = setBoundInterface(fd: fd, family: family, interfaceIndex: 0)
            effectiveIfIndex = 0
            rc = withUnsafePointer(to: &copy) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    Darwin.connect(fd, sa, address.length)
                }
            }
        }
        guard rc == 0 else {
            let err = errno
            Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }
        return UDPSocket(
            fd: fd,
            family: family,
            boundPort: 0,
            connected: true,
            activeBoundInterfaceIndex: effectiveIfIndex,
            allowUnboundFallback: allowUnboundFallback,
            queue: queue
        )
    }

    func start() {
        guard !started, !closed else { return }
        started = true
        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        source.setEventHandler { [weak self] in
            self?.drainReadable()
        }
        let closeFD = fd
        source.setCancelHandler {
            Darwin.close(closeFD)
        }
        readSource = source
        source.resume()
    }

    func cancel() {
        guard !closed else { return }
        closed = true
        onClientPacket = nil
        onServerPacket = nil
        onDrainComplete = nil
        if let src = readSource {
            readSource = nil
            src.cancel()
        } else {
            Darwin.close(fd)
        }
    }

    private func unbindAndReconnect(to destination: inout UDPAddress) -> Bool {
        activeBoundInterfaceIndex = 0
        guard Self.setBoundInterface(fd: fd, family: family, interfaceIndex: 0) == 0 else {
            return false
        }
        let len = destination.length
        let rc = withUnsafePointer(to: &destination.storage) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(fd, sa, len)
            }
        }
        return rc == 0
    }

    /// Sends from `source` on a listener socket; a connected socket ignores it.
    func send(
        _ bytes: UnsafePointer<UInt8>, count: Int,
        toAddress destination: inout UDPAddress, from source: UDPLocalAddress = .unspecified
    ) {
        guard !closed, count > 0 else { return }
        if connected {
            let sent = Darwin.send(fd, bytes, count, 0)
            if sent < 0, activeBoundInterfaceIndex > 0, allowUnboundFallback {
                let err = errno
                if err == EHOSTUNREACH || err == ENETUNREACH || err == ENETDOWN || err == EADDRNOTAVAIL {
                    if unbindAndReconnect(to: &destination) {
                        _ = Darwin.send(fd, bytes, count, 0)
                    }
                }
            }
        } else {
            if let address = source.address {
                if sendMessage(bytes, count: count, to: &destination, from: address) >= 0 { return }
                // A full buffer drops the packet, as `sendto` would. Any other failure means the
                // system refused the source (an address since removed): let it pick one.
                let err = errno
                if err == EAGAIN || err == ENOBUFS { return }
            }
            let len = destination.length
            _ = withUnsafePointer(to: &destination.storage) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    Darwin.sendto(fd, bytes, count, 0, sa, len)
                }
            }
        }
    }

    /// `sendto` with the source address set. The interface stays 0, so the system still routes
    /// the packet; naming one can force a reply out of a path the peer isn't on.
    private func sendMessage(
        _ bytes: UnsafePointer<UInt8>, count: Int, to destination: inout UDPAddress, from source: in6_addr
    ) -> Int {
        let payload = txControl + Self.controlHeaderSize
        let v4 = withUnsafeBytes(of: source) { raw -> in_addr? in
            let mapped = raw.loadUnaligned(as: UInt64.self) == 0
                && raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self) == UInt32(bigEndian: 0xFFFF)
            return mapped ? raw.loadUnaligned(fromByteOffset: 12, as: in_addr.self) : nil
        }
        let level: Int32, type: Int32, size: Int
        // An IPv4 peer needs the IPv4 option, even on this IPv6 socket: with the IPv6 one the
        // send succeeds but the source is ignored.
        if let v4 {
            (level, type, size) = (IPPROTO_IP, IP_PKTINFO, MemoryLayout<in_pktinfo>.size)
            payload.storeBytes(
                of: in_pktinfo(ipi_ifindex: 0, ipi_spec_dst: v4, ipi_addr: in_addr()), as: in_pktinfo.self)
        } else {
            (level, type, size) = (IPPROTO_IPV6, Self.ipv6PktInfo, MemoryLayout<in6_pktinfo>.size)
            payload.storeBytes(of: in6_pktinfo(ipi6_addr: source, ipi6_ifindex: 0), as: in6_pktinfo.self)
        }
        let controlLength = socklen_t(Self.controlHeaderSize + size)
        txControl.storeBytes(
            of: cmsghdr(cmsg_len: controlLength, cmsg_level: level, cmsg_type: type), as: cmsghdr.self)

        var vector = iovec(iov_base: UnsafeMutableRawPointer(mutating: bytes), iov_len: count)
        let length = destination.length
        return withUnsafeMutablePointer(to: &destination.storage) { name in
            withUnsafeMutablePointer(to: &vector) { iov in
                var message = msghdr(
                    msg_name: name, msg_namelen: length, msg_iov: iov, msg_iovlen: 1,
                    msg_control: txControl, msg_controllen: controlLength, msg_flags: 0)
                return Darwin.sendmsg(fd, &message, 0)
            }
        }
    }

    /// `recvfrom` that also returns the local address the packet was sent to.
    private func receiveMessage(
        from: inout sockaddr_storage, length: inout socklen_t, local: inout UDPLocalAddress
    ) -> Int {
        var vector = iovec(iov_base: rxBuf, iov_len: Self.rxBufferSize)
        var controlLength = 0
        let received = withUnsafeMutablePointer(to: &from) { name in
            withUnsafeMutablePointer(to: &vector) { iov in
                var message = msghdr(
                    msg_name: name, msg_namelen: length, msg_iov: iov, msg_iovlen: 1,
                    msg_control: rxControl, msg_controllen: socklen_t(Self.controlBufferSize), msg_flags: 0)
                let n = Darwin.recvmsg(fd, &message, 0)
                length = message.msg_namelen
                controlLength = Int(message.msg_controllen)
                return n
            }
        }
        local = .unspecified
        guard received > 0 else { return received }
        var offset = 0
        while offset + Self.controlHeaderSize <= controlLength {
            let header = rxControl.load(fromByteOffset: offset, as: cmsghdr.self)
            let size = Int(header.cmsg_len)
            guard size >= Self.controlHeaderSize, offset + size <= controlLength else { break }
            if header.cmsg_level == IPPROTO_IPV6, header.cmsg_type == Self.ipv6PktInfo,
               size >= Self.controlHeaderSize + MemoryLayout<in6_pktinfo>.size {
                local.address = rxControl.load(
                    fromByteOffset: offset + Self.controlHeaderSize, as: in6_pktinfo.self).ipi6_addr
                break
            }
            offset += (size + 3) & ~3
        }
        return received
    }

    private func drainReadable() {
        guard !closed else { return }
        var readAny = false
        if connected {
            for _ in 0..<Self.maxPacketsPerDrain {
                let n = Darwin.recv(fd, rxBuf, Self.rxBufferSize, 0)
                if n <= 0 {
                    if n < 0 && errno == EINTR { continue }
                    break
                }
                readAny = true
                // Sample a fresh timestamp per packet: during handshake `receiveOnly`
                // steps and transmits synchronously inside the loop, so a loopback ACK
                // read on a later iteration must not see a timestamp earlier than the
                // packet it acknowledges.
                onClientPacket?(rxBuf, n, MonotonicClock.nowUS)
                if closed { return }
            }
        } else {
            var from = sockaddr_storage()
            var local = UDPLocalAddress.unspecified
            for _ in 0..<Self.maxPacketsPerDrain {
                var fromLen = socklen_t(MemoryLayout<sockaddr_storage>.size)
                let n = receiveMessage(from: &from, length: &fromLen, local: &local)
                if n <= 0 {
                    if n < 0 && errno == EINTR { continue }
                    break
                }
                readAny = true
                let packetNowUS = MonotonicClock.nowUS
                withUnsafePointer(to: &from) { ptr in
                    onServerPacket?(rxBuf, n, ptr, fromLen, local, packetNowUS)
                }
                if closed { return }
            }
        }
        if readAny && !closed {
            onDrainComplete?(MonotonicClock.nowUS)
        }
    }
}

// MARK: - Rust QUIC connection wrapper

/// Serial-queue-confined wrapper around `gq_conn_t`, handling packet transmission,
/// loss/ACK/idle timers, keepalive PINGs, and stream/datagram event delivery without
/// per-packet heap allocations.
final class RustQUICConnection: @unchecked Sendable {
    static let defaultMaxPacket = 1232
    /// Conservative RFC 9000 §14.1 minimum QUIC UDP payload size (`1,200 B`) for all Tailscale
    /// peers (`100.64.0.0/10` and `fd7a:115c:a1e0::/48`, keeping IPv4-first dial ordering), so
    /// inner `utun` (`1,228..1,248 B <= 1,280 B`) plus WireGuard outer encapsulation (`+60 B` IPv4 /
    /// `+80 B` IPv6 underlay -> `1,260..1,328 B`) stays safely clear of cellular/PPPoE drops.
    static let tunnelMaxPacket = 1200
    static let ipv6TunnelMaxPacket = tunnelMaxPacket
    static let localCIDLength = 8

    static func maxPacketSize(for peerAddress: UDPAddress) -> Int {
        peerAddress.isTailscale ? tunnelMaxPacket : defaultMaxPacket
    }

    private static let txBufferSize = 2048
    private static let streamReadBufferSize = 65_536
    private static let maxPolledStreams = 32

    let queue: DispatchQueue
    let localCID: Data
    /// First 8 bytes of `localCID` as an unaligned little-endian `UInt64` for zero-alloc
    /// short-header demux on `QUICServer`.
    let localCID64: UInt64
    var peerAddress: UDPAddress
    /// Server side: the address the peer reaches this Host on, and so the source of every reply.
    /// Set before the first packet is processed, then alongside `peerAddress`.
    var localAddress = UDPLocalAddress.unspecified

    private var raw: OpaquePointer?
    private let txBuf: UnsafeMutablePointer<UInt8>
    private let streamReadBuf: UnsafeMutablePointer<UInt8>
    /// Stream ID whose read chunks should be scrubbed in `streamReadBuf` with
    /// `memset_s` immediately after delivery (set to the control stream ID so
    /// sensitive frames like `UNLOCK_TYPE` don't linger in the reusable buffer).
    var scrubReadStreamID: UInt64?
    private let streamIDsBuf: UnsafeMutablePointer<UInt64>
    private weak var socket: UDPSocket?

    private var protocolTimer: (any DispatchSourceTimer)?
    private var scheduledDeadlineUS: UInt64 = .max
    private var keepAliveTimer: (any DispatchSourceTimer)?
    private var keepAliveArmed = false
    private var notifiedEstablished = false
    private var notifiedConfirmed = false
    private var notifiedClosed = false
    private var batchDirty = false
    private var endedRecvStreams: Set<UInt64> = []

    var onEstablished: (() -> Void)?
    var onConfirmed: (() -> Void)?
    var onClosed: ((_ info: gq_close_info_t, _ reason: String) -> Void)?
    var onStreamData: ((_ streamID: UInt64, _ data: Data) -> Void)?
    var onStreamFinished: ((_ streamID: UInt64, _ wasReset: Bool) -> Void)?
    var onDatagram: ((_ data: Data) -> Void)?
    var onAfterStep: (() -> Void)?

    private init(
        raw: OpaquePointer,
        peerAddress: UDPAddress,
        queue: DispatchQueue,
        socket: UDPSocket
    ) {
        self.raw = raw
        self.peerAddress = peerAddress
        self.queue = queue
        self.socket = socket
        self.txBuf = .allocate(capacity: Self.txBufferSize)
        self.streamReadBuf = .allocate(capacity: Self.streamReadBufferSize)
        self.streamIDsBuf = .allocate(capacity: Self.maxPolledStreams)

        var cidBytes = [UInt8](repeating: 0, count: 20)
        let cidLen = cidBytes.withUnsafeMutableBufferPointer { buf in
            gq_local_cid(raw, buf.baseAddress)
        }
        self.localCID = Data(cidBytes.prefix(cidLen))
        if cidLen >= 8 {
            self.localCID64 = cidBytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        } else {
            self.localCID64 = 0
        }
    }

    deinit {
        invalidate()
        txBuf.deallocate()
        if scrubReadStreamID != nil {
            _ = memset_s(streamReadBuf, Self.streamReadBufferSize, 0, Self.streamReadBufferSize)
        }
        streamReadBuf.deallocate()
        streamIDsBuf.deallocate()
    }

    static func makeClient(
        alpns: [String],
        identity: SecIdentity?,
        serverName: String?,
        idleTimeoutMS: UInt64 = UInt64(QUICTransport.idleTimeoutMS),
        allowPostQuantum: Bool = true,
        peerAddress: UDPAddress,
        queue: DispatchQueue,
        socket: UDPSocket,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) -> RustQUICConnection? {
        let alpnsWire = QUICCryptoContext.encodeALPNs(alpns)
        let certDER = QUICCryptoContext.certificateDER(of: identity)
        let sniBytes = serverName.map { Array($0.utf8) } ?? []
        let cryptoCtx = QUICCryptoContext(
            identity: identity, allowPostQuantum: allowPostQuantum, verifyPeer: verifyPeer)
        let callbacks = cryptoCtx.makeCallbacks()

        let ptr: OpaquePointer? = alpnsWire.withUnsafeBufferPointer { alpnBuf in
            certDER.withUnsafeBytes { certBuf in
                sniBytes.withUnsafeBufferPointer { sniBuf in
                    var cfg = gq_config_t(
                        alpns_wire: alpnBuf.baseAddress,
                        alpns_wire_len: alpnBuf.count,
                        cert_der: certBuf.baseAddress?.assumingMemoryBound(to: UInt8.self),
                        cert_der_len: certBuf.count,
                        server_name: sniBuf.baseAddress.map { UnsafeRawPointer($0).assumingMemoryBound(to: CChar.self) },
                        server_name_len: sniBuf.count,
                        require_client_auth: false,
                        max_packet: Self.maxPacketSize(for: peerAddress),
                        max_idle_timeout_ms: idleTimeoutMS,
                        initial_max_data: 0,
                        initial_max_stream_data_bidi: 0,
                        initial_max_stream_data_uni: 0,
                        initial_max_streams_bidi: 0,
                        initial_max_streams_uni: 0,
                        max_datagram_frame_size: UInt64(QUICTransport.requestedDatagramFrameSize)
                    )
                    return gq_client_new(&cfg, callbacks)
                }
            }
        }
        guard let ptr else { return nil }
        return RustQUICConnection(raw: ptr, peerAddress: peerAddress, queue: queue, socket: socket)
    }

    static func makeServer(
        alpns: [String],
        identity: SecIdentity,
        requireClientAuth: Bool,
        idleTimeoutMS: UInt64 = UInt64(QUICTransport.idleTimeoutMS),
        allowPostQuantum: Bool = true,
        peerAddress: UDPAddress,
        queue: DispatchQueue,
        socket: UDPSocket,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) -> RustQUICConnection? {
        let certDER = QUICCryptoContext.certificateDER(of: identity)
        guard !certDER.isEmpty else { return nil }
        let cryptoCtx = QUICCryptoContext(
            identity: identity, allowPostQuantum: allowPostQuantum, verifyPeer: verifyPeer)
        return makeServerWithContext(
            alpns: alpns, certDER: certDER, cryptoCtx: cryptoCtx,
            requireClientAuth: requireClientAuth, idleTimeoutMS: idleTimeoutMS,
            peerAddress: peerAddress, queue: queue, socket: socket)
    }

    static func makeServer(
        alpns: [String],
        certificateDER certDER: Data,
        signHandshake: @escaping @Sendable (Data) -> Data?,
        requireClientAuth: Bool,
        idleTimeoutMS: UInt64 = UInt64(QUICTransport.idleTimeoutMS),
        allowPostQuantum: Bool = true,
        peerAddress: UDPAddress,
        queue: DispatchQueue,
        socket: UDPSocket,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) -> RustQUICConnection? {
        guard !certDER.isEmpty else { return nil }
        let cryptoCtx = QUICCryptoContext(
            signCallback: signHandshake, allowPostQuantum: allowPostQuantum, verifyPeer: verifyPeer)
        return makeServerWithContext(
            alpns: alpns, certDER: certDER, cryptoCtx: cryptoCtx,
            requireClientAuth: requireClientAuth, idleTimeoutMS: idleTimeoutMS,
            peerAddress: peerAddress, queue: queue, socket: socket)
    }

    private static func makeServerWithContext(
        alpns: [String],
        certDER: Data,
        cryptoCtx: QUICCryptoContext,
        requireClientAuth: Bool,
        idleTimeoutMS: UInt64,
        peerAddress: UDPAddress,
        queue: DispatchQueue,
        socket: UDPSocket
    ) -> RustQUICConnection? {
        let alpnsWire = QUICCryptoContext.encodeALPNs(alpns)
        let callbacks = cryptoCtx.makeCallbacks()

        let ptr: OpaquePointer? = alpnsWire.withUnsafeBufferPointer { alpnBuf in
            certDER.withUnsafeBytes { certBuf in
                var cfg = gq_config_t(
                    alpns_wire: alpnBuf.baseAddress,
                    alpns_wire_len: alpnBuf.count,
                    cert_der: certBuf.baseAddress?.assumingMemoryBound(to: UInt8.self),
                    cert_der_len: certBuf.count,
                    server_name: nil,
                    server_name_len: 0,
                    require_client_auth: requireClientAuth,
                    max_packet: Self.maxPacketSize(for: peerAddress),
                    max_idle_timeout_ms: idleTimeoutMS,
                    initial_max_data: 0,
                    initial_max_stream_data_bidi: 0,
                    initial_max_stream_data_uni: 0,
                    initial_max_streams_bidi: 0,
                    initial_max_streams_uni: 0,
                    max_datagram_frame_size: UInt64(QUICTransport.requestedDatagramFrameSize)
                )
                return gq_server_new(&cfg, callbacks)
            }
        }
        guard let ptr else { return nil }
        return RustQUICConnection(raw: ptr, peerAddress: peerAddress, queue: queue, socket: socket)
    }

    static func peekDCID(_ pkt: UnsafePointer<UInt8>, count: Int) -> (dcid: Data, isInitial: Bool)? {
        var cidBuf = [UInt8](repeating: 0, count: 20)
        var cidLen = 0
        var isInitial = false
        let ok = cidBuf.withUnsafeMutableBufferPointer { buf in
            gq_peek_dcid(pkt, count, Self.localCIDLength, buf.baseAddress, &cidLen, &isInitial)
        }
        guard ok else { return nil }
        return (Data(cidBuf.prefix(cidLen)), isInitial)
    }

    // MARK: - State inspection

    var isEstablished: Bool {
        guard let raw else { return false }
        return gq_is_established(raw)
    }

    var isConfirmed: Bool {
        guard let raw else { return false }
        return gq_is_confirmed(raw)
    }

    var isClosed: Bool {
        guard let raw else { return true }
        return gq_is_closed(raw)
    }

    var negotiatedALPN: String? {
        guard let raw else { return nil }
        var buf = [UInt8](repeating: 0, count: 64)
        let n = buf.withUnsafeMutableBufferPointer { ptr in
            gq_negotiated_alpn(raw, ptr.baseAddress, ptr.count)
        }
        guard n > 0 else { return nil }
        return String(decoding: buf.prefix(min(n, buf.count)), as: UTF8.self)
    }

    static let groupSecp256r1 = UInt16(GQ_GROUP_SECP256R1)
    static let groupX25519MLKEM768 = UInt16(GQ_GROUP_X25519_MLKEM768)

    /// TLS 1.3 NamedGroup codepoint negotiated for key exchange (`0x11ec` = X25519MLKEM768,
    /// `0x0017` = secp256r1, `0` before negotiation).
    var negotiatedGroup: UInt16 {
        guard let raw else { return 0 }
        return gq_negotiated_group(raw)
    }

    static func groupName(_ group: UInt16) -> String {
        switch group {
        case groupX25519MLKEM768: return "X25519MLKEM768"
        case groupSecp256r1: return "secp256r1"
        case 0: return "none"
        default: return String(format: "0x%04x", group)
        }
    }

    var peerCertificate: QUICTransport.PeerCertificate? {
        guard let raw else { return nil }
        var keyID = [UInt8](repeating: 0, count: 32)
        var cn = [CChar](repeating: 0, count: 256)
        var cnLen = 0
        let ok = keyID.withUnsafeMutableBufferPointer { keyBuf in
            cn.withUnsafeMutableBufferPointer { cnBuf in
                gq_peer_cert(raw, keyBuf.baseAddress, cnBuf.baseAddress, cnBuf.count, &cnLen)
            }
        }
        guard ok else { return nil }
        let fp = keyID.withUnsafeBufferPointer { QUICCryptoContext.hexString($0.baseAddress!, count: 32) }
        let nameLen = min(cnLen, cn.count - 1)
        let commonName = String(decoding: cn.prefix(nameLen).map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return QUICTransport.PeerCertificate(fingerprint: fp, commonName: commonName)
    }

    var maxDatagramPayload: Int {
        guard let raw else { return 0 }
        return gq_max_datagram_payload(raw)
    }

    var datagramRoom: UInt64 {
        guard let raw else { return 0 }
        return gq_datagram_room(raw)
    }

    var rtt: (smoothedUS: UInt64, minUS: UInt64)? {
        guard let raw else { return nil }
        var smoothed: UInt64 = 0
        var minRTT: UInt64 = 0
        guard gq_rtt(raw, &smoothed, &minRTT) else { return nil }
        return (smoothed, minRTT)
    }

    // MARK: - Stream & datagram operations

    func openStream(bidi: Bool, controlPriority: Bool) -> UInt64? {
        guard let raw else { return nil }
        var id: UInt64 = 0
        guard gq_open_stream(raw, bidi, controlPriority, &id) else { return nil }
        return id
    }

    func setStreamPriority(_ streamID: UInt64, controlPriority: Bool) {
        guard let raw else { return }
        gq_set_stream_priority(raw, streamID, controlPriority)
    }

    func writeStream(_ streamID: UInt64, data: Data) {
        guard let raw, !data.isEmpty else { return }
        data.withUnsafeBytes { buf in
            guard let base = buf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            gq_stream_write(raw, streamID, base, buf.count)
        }
    }

    func finishStream(_ streamID: UInt64) {
        guard let raw else { return }
        gq_stream_finish(raw, streamID)
    }

    func resetStream(_ streamID: UInt64, error: UInt64 = 0) {
        guard let raw else { return }
        gq_stream_reset(raw, streamID, error)
    }

    func streamUnacked(_ streamID: UInt64) -> UInt64 {
        guard let raw else { return 0 }
        return gq_stream_unacked(raw, streamID)
    }

    func streamUnsent(_ streamID: UInt64) -> UInt64 {
        guard let raw else { return 0 }
        return gq_stream_unsent(raw, streamID)
    }

    var videoAbortCredits: UInt64 {
        guard let raw else { return 0 }
        return gq_video_abort_credits(raw)
    }

    @discardableResult
    func sendDatagram(_ data: Data, nowUS: UInt64 = MonotonicClock.nowUS) -> Bool {
        guard let raw else { return false }
        return data.withUnsafeBytes { buf in
            let base = buf.baseAddress?.assumingMemoryBound(to: UInt8.self)
            return gq_send_datagram(raw, nowUS, base, buf.count)
        }
    }

    func sendAudioDatagram(_ data: Data, createdUS: UInt64) -> Bool {
        guard let raw else { return false }
        return data.withUnsafeBytes { bytes in
            gq_send_audio_datagram(raw, createdUS, bytes.baseAddress?.assumingMemoryBound(to: UInt8.self), bytes.count)
        }
    }

    func discardAudio() {
        if let raw { gq_discard_audio(raw) }
    }

    func discardDatagrams() {
        if let raw { gq_discard_datagrams(raw) }
    }

    var queuedDatagramPayloadBytes: UInt64 {
        guard let raw else { return 0 }
        return gq_queued_datagram_bytes(raw)
    }

    var datagramsDroppedSend: UInt64 {
        guard let raw else { return 0 }
        return gq_datagrams_dropped_send(raw)
    }

    func setDatagramMaxWaitUS(_ us: UInt64) {
        guard let raw else { return }
        gq_set_dg_max_wait_us(raw, us)
    }

    /// Rebinds outbound transmission to a new UDP socket and peer address for live 1-RTT
    /// connection migration (e.g. Tailnet `utun*` -> physical LAN NIC).
    func rebindSocket(_ newSocket: UDPSocket, peerAddress newPeer: UDPAddress) {
        self.socket = newSocket
        self.peerAddress = newPeer
    }

    /// Queues an immediate full-MTU (`1,200 B`) 1-RTT `PING + PADDING` packet and resets
    /// RTT estimators for the newly migrated path.
    func sendMTUPing() {
        guard let raw else { return }
        gq_send_mtu_ping(raw)
    }

    func notePathMigration() {
        guard let raw else { return }
        gq_note_path_migration(raw)
    }

    // MARK: - Packet I/O & timers

    @discardableResult
    func receive(_ bytes: UnsafeMutablePointer<UInt8>, count: Int, nowUS: UInt64 = MonotonicClock.nowUS) -> Bool {
        guard let raw else { return false }
        let accepted = gq_recv(raw, nowUS, bytes, count)
        if accepted {
            stepAfterInput(nowUS: nowUS)
        }
        return accepted
    }

    /// Feeds one incoming packet without flushing or delivering app callbacks until
    /// `finishReceiveBatch(nowUS:)` runs at the end of `UDPSocket.drainReadable()`.
    /// During the handshake (or on close), steps immediately so server classification
    /// and state transitions observe the packet right away.
    @discardableResult
    func receiveOnly(_ bytes: UnsafeMutablePointer<UInt8>, count: Int, nowUS: UInt64) -> Bool {
        guard let raw else { return false }
        let accepted = gq_recv(raw, nowUS, bytes, count)
        if accepted {
            if !notifiedEstablished || !notifiedConfirmed || gq_is_closed(raw) {
                batchDirty = false
                stepAfterInput(nowUS: nowUS)
            } else {
                batchDirty = true
            }
        }
        return accepted
    }

    /// Server-side packet ingest: updates `peerAddress` and `localAddress` strictly AFTER `gq_recv` authenticates
    /// the packet (preventing off-path address hijacking) and BEFORE `stepAfterInput` /
    /// `finishReceiveBatch` transmits any reply, resetting RTT estimators if the peer's IP migrated.
    @discardableResult
    func receiveServerPacket(
        _ bytes: UnsafeMutablePointer<UInt8>, count: Int,
        from: UnsafePointer<sockaddr_storage>, fromLen: socklen_t, local: UDPLocalAddress,
        nowUS: UInt64
    ) -> Bool {
        guard let raw else { return false }
        let accepted = gq_recv(raw, nowUS, bytes, count)
        if accepted {
            let ipChanged = withUnsafePointer(to: &peerAddress.storage) { cur in
                !UDPAddress.hasSameIP(cur, from)
            }
            if peerAddress.updateIfDifferent(from: from, length: fromLen), ipChanged {
                gq_note_path_migration(raw)
            }
            localAddress = local
            if !notifiedEstablished || !notifiedConfirmed || gq_is_closed(raw) {
                batchDirty = false
                stepAfterInput(nowUS: nowUS)
            } else {
                batchDirty = true
            }
        }
        return accepted
    }

    func finishReceiveBatch(nowUS: UInt64) {
        guard batchDirty, raw != nil else { return }
        batchDirty = false
        stepAfterInput(nowUS: nowUS)
    }

    func flush(nowUS: UInt64 = MonotonicClock.nowUS) {
        guard let raw else { return }
        if let sock = socket {
            while true {
                let n = gq_poll_transmit(raw, nowUS, txBuf, Self.txBufferSize)
                if n == 0 { break }
                sock.send(txBuf, count: n, toAddress: &peerAddress, from: localAddress)
            }
        }
        updateTimer(nowUS: nowUS)
    }

    func closeAndFlush(app: Bool = true, error: UInt64 = 0, reason: String = "") {
        guard let raw else { return }
        let bytes = Array(reason.utf8)
        bytes.withUnsafeBufferPointer { buf in
            gq_close(raw, app, error, buf.baseAddress, buf.count)
        }
        flush()
    }

    func enableKeepAlive(intervalSeconds: Int = QUICTransport.keepAliveS) {
        guard !keepAliveArmed, raw != nil else { return }
        keepAliveArmed = true
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .seconds(intervalSeconds),
                       repeating: .seconds(intervalSeconds),
                       leeway: .milliseconds(250))
        timer.setEventHandler { [weak self] in
            guard let self, let raw = self.raw, !gq_is_closed(raw) else { return }
            gq_send_ping(raw)
            self.flush()
        }
        keepAliveTimer = timer
        timer.resume()
    }

    /// Re-delivers any already-buffered stream data/FINs (useful when ownership transfers
    /// from `QUICServer` classification to `SignInExchange` or `QUICTransport`).
    func drainPendingAppEvents() {
        guard raw != nil else { return }
        drainStreamsAndDatagrams()
    }

    func invalidate() {
        protocolTimer?.cancel()
        protocolTimer = nil
        scheduledDeadlineUS = .max
        keepAliveTimer?.cancel()
        keepAliveTimer = nil
        keepAliveArmed = false
        batchDirty = false
        socket = nil
        onEstablished = nil
        onConfirmed = nil
        onClosed = nil
        onStreamData = nil
        onStreamFinished = nil
        onDatagram = nil
        onAfterStep = nil
        if let raw {
            self.raw = nil
            gq_conn_free(raw)
        }
    }

    private func stepAfterInput(nowUS: UInt64) {
        guard let raw else { return }
        if !notifiedEstablished && gq_is_established(raw) {
            notifiedEstablished = true
            onEstablished?()
        }
        guard self.raw != nil else { return }
        if !notifiedConfirmed && gq_is_confirmed(raw) {
            notifiedConfirmed = true
            onConfirmed?()
        }
        guard self.raw != nil else { return }
        drainStreamsAndDatagrams()
        guard self.raw != nil else { return }
        flush(nowUS: nowUS)
        guard self.raw != nil else { return }
        onAfterStep?()
        guard self.raw != nil else { return }
        checkClosed()
    }

    private func drainStreamsAndDatagrams() {
        guard let raw else { return }
        if onStreamData != nil || onStreamFinished != nil {
            let nStreams = gq_poll_streams(raw, streamIDsBuf, Self.maxPolledStreams)
            for i in 0..<nStreams {
                guard self.raw != nil else { return }
                let id = streamIDsBuf[i]
                if let onData = onStreamData {
                    while true {
                        let n = gq_stream_read(raw, id, streamReadBuf, Self.streamReadBufferSize)
                        if n == 0 { break }
                        onData(id, Data(bytes: streamReadBuf, count: n))
                        if id == scrubReadStreamID {
                            _ = memset_s(streamReadBuf, n, 0, n)
                        }
                        if self.raw == nil { return }
                    }
                }
                if !endedRecvStreams.contains(id) {
                    let reset = gq_stream_was_reset(raw, id)
                    let fin = gq_stream_finished(raw, id)
                    if reset || fin {
                        endedRecvStreams.insert(id)
                        gq_stream_ack_end(raw, id)
                        onStreamFinished?(id, reset)
                        if self.raw == nil { return }
                    }
                }
            }
        }
        if let onDg = onDatagram {
            while self.raw != nil {
                let n = gq_recv_datagram(raw, txBuf, Self.txBufferSize)
                if n < 0 { break }
                onDg(Data(bytes: txBuf, count: Int(n)))
            }
        }
    }

    private func checkClosed() {
        guard let raw, !notifiedClosed, gq_is_closed(raw) else { return }
        notifiedClosed = true
        var reasonBuf = [CChar](repeating: 0, count: 256)
        var reasonLen = 0
        let info = reasonBuf.withUnsafeMutableBufferPointer { buf in
            gq_close_info(raw, buf.baseAddress, buf.count, &reasonLen)
        }
        let n = min(reasonLen, reasonBuf.count - 1)
        let reason = String(decoding: reasonBuf.prefix(n).map { UInt8(bitPattern: $0) }, as: UTF8.self)
        onClosed?(info, reason)
    }

    private func updateTimer(nowUS: UInt64) {
        guard let raw else { return }
        let deadline = gq_timeout(raw)
        if deadline == UInt64.max {
            if scheduledDeadlineUS != .max {
                scheduledDeadlineUS = .max
                protocolTimer?.schedule(deadline: .distantFuture)
            }
            return
        }
        // Coalesce small forward deadline slides (PTO/idle moving slightly later on every
        // ACK/send during a burst) so we don't pay a kernel kevent syscall per packet.
        // Earlier deadlines always schedule immediately so ACK/loss timers never slip.
        if scheduledDeadlineUS != .max && deadline >= scheduledDeadlineUS && deadline &- scheduledDeadlineUS <= 2_000 {
            return
        }
        let timer: any DispatchSourceTimer
        if let existing = protocolTimer {
            timer = existing
        } else {
            timer = DispatchSource.makeTimerSource(queue: queue)
            timer.setEventHandler { [weak self] in
                self?.onTimerFired()
            }
            timer.schedule(deadline: .distantFuture)
            timer.resume()
            protocolTimer = timer
        }
        scheduledDeadlineUS = deadline
        let deltaUS = deadline > nowUS ? deadline - nowUS : 0
        let clampedUS = Int(min(deltaUS, 60_000_000))
        let leewayUS = min(max(clampedUS / 4, 100), 1_000)
        timer.schedule(deadline: .now() + .microseconds(clampedUS), leeway: .microseconds(leewayUS))
    }

    private func onTimerFired() {
        guard let raw else { return }
        scheduledDeadlineUS = .max
        let now = MonotonicClock.nowUS
        gq_on_timeout(raw, now)
        flush(nowUS: now)
        guard self.raw != nil else { return }
        onAfterStep?()
        guard self.raw != nil else { return }
        checkClosed()
    }
}
