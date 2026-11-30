// Gate 4 interop oracle: exercises glassact-quic's `examples/interop` BOTH WAYS against Apple's
// Network.framework QUIC (NWListener / NWConnectionGroup / NWConnection):
//   1. Apple Server  <-> Rust Client  (mTLS, SPKI key IDs, streams, 256 KiB video, datagrams, 2 key updates)
//   2. Rust Server   <-> Apple Client (same + HelloRetryRequest if Apple offers x25519 first)
//   3. Rust Server   rejects unapproved Apple Client (CRYPTO_ERROR bad_certificate = 0x12a)
//   4. Apple Server  rejects unapproved Rust Client
//   5. Rust Server   <-> Apple datagram-only NWConnection (legacy two-tunnel datagram peer)
//
// Run:
//   swift rust/quic/tests/interop/oracle.swift <path-to-target/release/examples/interop>

import CommonCrypto
import CryptoKit
import Foundation
import Network
import Security

let interopBin = CommandLine.arguments.count > 1
    ? CommandLine.arguments[1]
    : "rust/quic/target/release/examples/interop"

// MARK: - Self-signed P-256 identity & DESIGN §13 SPKI key ID (matches SelfSignedIdentity.swift & Identity.swift)

let p256SPKIPrefix = Data([
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
    0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
])

func hex(_ data: some Sequence<UInt8>) -> String {
    data.map { String(format: "%02x", $0) }.joined()
}

func spkiFingerprint(of cert: SecCertificate) -> String? {
    guard let key = SecCertificateCopyKey(cert),
          let point = SecKeyCopyExternalRepresentation(key, nil) as Data?,
          point.count == 65, point.first == 0x04 else { return nil }
    return hex(SHA256.hash(data: p256SPKIPrefix + point))
}

func leafPeer(of trust: sec_trust_t) -> (fingerprint: String, cn: String)? {
    let secTrust = sec_trust_copy_ref(trust).takeRetainedValue()
    guard let chain = SecTrustCopyCertificateChain(secTrust) as? [SecCertificate],
          let leaf = chain.first,
          let fp = spkiFingerprint(of: leaf) else { return nil }
    var cn: CFString?
    SecCertificateCopyCommonName(leaf, &cn)
    return (fp, (cn as String?) ?? "")
}

enum DER {
    static func tlv(_ tag: UInt8, _ value: [UInt8]) -> [UInt8] {
        var out = [tag]
        let n = value.count
        if n < 0x80 {
            out.append(UInt8(n))
        } else {
            var len: [UInt8] = []
            var m = n
            while m > 0 { len.insert(UInt8(m & 0xFF), at: 0); m >>= 8 }
            out.append(0x80 | UInt8(len.count))
            out += len
        }
        return out + value
    }
    static func seq(_ items: [[UInt8]]) -> [UInt8] { tlv(0x30, items.flatMap { $0 }) }
    static func set(_ items: [[UInt8]]) -> [UInt8] { tlv(0x31, items.flatMap { $0 }) }
    static func oct(_ b: [UInt8]) -> [UInt8] { tlv(0x04, b) }
    static func bits(_ b: [UInt8]) -> [UInt8] { tlv(0x03, [0] + b) }
    static func utf8(_ s: String) -> [UInt8] { tlv(0x0C, Array(s.utf8)) }
    static func explicit(_ tag: UInt8, _ inner: [UInt8]) -> [UInt8] { tlv(0xA0 | tag, inner) }
    static func bmp(_ s: String) -> [UInt8] {
        var b: [UInt8] = []
        for u in s.utf16 { b.append(UInt8(u >> 8)); b.append(UInt8(u & 0xFF)) }
        return tlv(0x1E, b)
    }
    static func int(_ mag: [UInt8]) -> [UInt8] {
        var v = mag
        while v.count > 1 && v[0] == 0 && v[1] & 0x80 == 0 { v.removeFirst() }
        if let f = v.first, f & 0x80 != 0 { v.insert(0, at: 0) }
        return tlv(0x02, v.isEmpty ? [0] : v)
    }
    static func int(minimal val: Int) -> [UInt8] {
        var b: [UInt8] = []; var m = val
        repeat { b.insert(UInt8(m & 0xFF), at: 0); m >>= 8 } while m > 0
        return int(b)
    }
    static func oid(_ dotted: String) -> [UInt8] {
        let a = dotted.split(separator: ".").map { Int($0)! }
        var body = [UInt8(a[0] * 40 + a[1])]
        for arc in a.dropFirst(2) {
            var c = [UInt8(arc & 0x7F)]; var m = arc >> 7
            while m > 0 { c.insert(UInt8(0x80 | (m & 0x7F)), at: 0); m >>= 7 }
            body += c
        }
        return tlv(0x06, body)
    }
}

func makeIdentity(commonName: String) -> (secIdentity: sec_identity_t, keyID: String) {
    let key = P256.Signing.PrivateKey()
    let pub = key.publicKey.x963Representation
    var serial = [UInt8](repeating: 0, count: 16)
    _ = SecRandomCopyBytes(kSecRandomDefault, serial.count, &serial)
    serial[0] &= 0x7F; if serial[0] == 0 { serial[0] = 1 }
    let name = DER.seq([DER.set([DER.seq([DER.oid("2.5.4.3"), DER.utf8(commonName)])])])
    let sigAlg = DER.seq([DER.oid("1.2.840.10045.4.3.2")])
    let spki = [UInt8](p256SPKIPrefix) + [UInt8](pub)
    let validity = DER.seq([DER.tlv(0x17, Array("250101000000Z".utf8)), DER.tlv(0x17, Array("350101000000Z".utf8))])
    let tbs = DER.seq([DER.explicit(0, DER.int([2])), DER.int(serial), sigAlg, name, validity, name, spki])
    let sig = try! key.signature(for: Data(tbs)).derRepresentation
    let cert = DER.seq([tbs, sigAlg, DER.bits([UInt8](sig))])

    // Package as PKCS#12 and import memory-only (no keychain).
    let pw = "glassact"
    let localKeyID = [UInt8](SHA256.hash(data: Data(cert)).prefix(20))
    let attrs = DER.set([
        DER.seq([DER.oid("1.2.840.113549.1.9.20"), DER.set([DER.bmp(commonName)])]),
        DER.seq([DER.oid("1.2.840.113549.1.9.21"), DER.set([DER.oct(localKeyID)])]),
    ])
    var salt = [UInt8](repeating: 0, count: 16), iv = [UInt8](repeating: 0, count: 16)
    _ = SecRandomCopyBytes(kSecRandomDefault, 16, &salt)
    _ = SecRandomCopyBytes(kSecRandomDefault, 16, &iv)
    var aesKey = [UInt8](repeating: 0, count: kCCKeySizeAES256)
    let pwBytes = Array(pw.utf8)
    _ = pwBytes.withUnsafeBufferPointer { p in
        CCKeyDerivationPBKDF(CCPBKDFAlgorithm(kCCPBKDF2),
                             p.baseAddress.map { UnsafeRawPointer($0).assumingMemoryBound(to: CChar.self) },
                             p.count, salt, salt.count, CCPseudoRandomAlgorithm(kCCPRFHmacAlgSHA256),
                             2048, &aesKey, aesKey.count)
    }
    let pkcs8 = [UInt8](key.derRepresentation)
    var ct = [UInt8](repeating: 0, count: pkcs8.count + kCCBlockSizeAES128)
    var written = 0
    _ = CCCrypt(CCOperation(kCCEncrypt), CCAlgorithm(kCCAlgorithmAES), CCOptions(kCCOptionPKCS7Padding),
                aesKey, aesKey.count, iv, pkcs8, pkcs8.count, &ct, ct.count, &written)
    let pbes2 = DER.seq([
        DER.seq([
            DER.oid("1.2.840.113549.1.5.13"),
            DER.seq([
                DER.seq([DER.oid("1.2.840.113549.1.5.12"),
                         DER.seq([DER.oct(salt), DER.int(minimal: 2048),
                                  DER.seq([DER.oid("1.2.840.113549.2.9"), [0x05, 0x00]])])]),
                DER.seq([DER.oid("2.16.840.1.101.3.4.1.42"), DER.oct(iv)]),
            ]),
        ]),
        DER.oct(Array(ct.prefix(written))),
    ])
    let keyBag = DER.seq([DER.oid("1.2.840.113549.1.12.10.1.2"), DER.explicit(0, pbes2), attrs])
    let certBag = DER.seq([DER.oid("1.2.840.113549.1.12.10.1.3"),
                           DER.explicit(0, DER.seq([DER.oid("1.2.840.113549.1.9.22.1"),
                                                    DER.explicit(0, DER.oct(cert))])), attrs])
    func dataCI(_ c: [UInt8]) -> [UInt8] { DER.seq([DER.oid("1.2.840.113549.1.7.1"), DER.explicit(0, DER.oct(c))]) }
    let authSafe = DER.seq([dataCI(DER.seq([certBag])), dataCI(DER.seq([keyBag]))])
    var macSalt = [UInt8](repeating: 0, count: 16)
    _ = SecRandomCopyBytes(kSecRandomDefault, 16, &macSalt)
    // RFC 7292 KDF (id=3, SHA-256)
    var pw16: [UInt8] = []
    for u in pw.utf16 { pw16.append(UInt8(u >> 8)); pw16.append(UInt8(u & 0xFF)) }
    pw16 += [0, 0]
    func stretch(_ b: [UInt8]) -> [UInt8] {
        let n = 64 * ((b.count + 63) / 64)
        return (0..<n).map { b[$0 % b.count] }
    }
    var a = [UInt8](SHA256.hash(data: Data([UInt8](repeating: 3, count: 64) + stretch(macSalt) + stretch(pw16))))
    for _ in 1..<2048 { a = [UInt8](SHA256.hash(data: Data(a))) }
    let mac = HMAC<SHA256>.authenticationCode(for: authSafe, using: SymmetricKey(data: a))
    let macData = DER.seq([
        DER.seq([DER.seq([DER.oid("2.16.840.1.101.3.4.2.1"), [0x05, 0x00]]), DER.oct([UInt8](mac))]),
        DER.oct(macSalt), DER.int(minimal: 2048),
    ])
    let p12 = Data(DER.seq([DER.int([3]), dataCI(authSafe), macData]))
    var items: CFArray?
    let opts: [String: Any] = [
        kSecImportExportPassphrase as String: pw,
        kSecImportToMemoryOnly as String: true,
    ]
    let st = SecPKCS12Import(p12 as CFData, opts as CFDictionary, &items)
    precondition(st == errSecSuccess, "SecPKCS12Import failed: \(st)")
    let ident = ((items as! [[String: Any]])[0][kSecImportItemIdentity as String]) as! SecIdentity
    let secIdent = sec_identity_create(ident)!
    let keyID = hex(SHA256.hash(data: p256SPKIPrefix + pub))
    return (secIdent, keyID)
}

func videoByte(_ i: Int) -> UInt8 {
    UInt8(((i &* 31) ^ (i >> 7)) & 0xFF)
}

func quicOptions(
    identity: sec_identity_t,
    queue: DispatchQueue,
    datagram: Bool,
    advertiseDatagram: Bool,
    requirePeerAuth: Bool,
    verify: @escaping (sec_trust_t) -> Bool
) -> NWProtocolQUIC.Options {
    let o = NWProtocolQUIC.Options(alpn: ["glassact"])
    o.idleTimeout = 15_000
    o.maxUDPPayloadSize = 1452
    if datagram {
        o.isDatagram = true
        o.maxDatagramFrameSize = 1400
    } else {
        if advertiseDatagram { o.maxDatagramFrameSize = 1400 }
        o.initialMaxStreamsBidirectional = 64
        o.initialMaxData = 64 * 1024 * 1024
        o.initialMaxStreamDataBidirectionalLocal = 24 * 1024 * 1024
        o.initialMaxStreamDataBidirectionalRemote = 24 * 1024 * 1024
    }
    sec_protocol_options_set_local_identity(o.securityProtocolOptions, identity)
    if requirePeerAuth {
        sec_protocol_options_set_peer_authentication_required(o.securityProtocolOptions, true)
    }
    sec_protocol_options_set_verify_block(o.securityProtocolOptions, { _, trust, done in
        done(verify(trust))
    }, queue)
    return o
}

// MARK: - Subprocess helpers

final class Child {
    let proc = Process()
    let outPipe = Pipe()
    let errPipe = Pipe()
    let inPipe = Pipe()
    private var outBuf = Data()

    init(args: [String], env: [String: String] = [:]) {
        proc.executableURL = URL(fileURLWithPath: interopBin)
        proc.arguments = args
        var fullEnv = ProcessInfo.processInfo.environment
        for (k, v) in env { fullEnv[k] = v }
        proc.environment = fullEnv
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        proc.standardInput = inPipe
        try! proc.run()
    }

    func readLine(timeoutSec: Double = 10) -> String? {
        let fh = outPipe.fileHandleForReading
        let deadline = Date().addingTimeInterval(timeoutSec)
        while Date() < deadline {
            if let nl = outBuf.firstIndex(of: 0x0A) {
                let s = String(decoding: outBuf[outBuf.startIndex..<nl], as: UTF8.self)
                outBuf.removeSubrange(outBuf.startIndex...nl)
                return s
            }
            var pfd = pollfd(fd: fh.fileDescriptor, events: Int16(POLLIN), revents: 0)
            let r = poll(&pfd, 1, 50)
            if r > 0 {
                let chunk = fh.availableData
                if chunk.isEmpty { break }
                outBuf.append(chunk)
            }
        }
        return nil
    }

    func writeLine(_ s: String) {
        inPipe.fileHandleForWriting.write(Data((s + "\n").utf8))
    }

    func wait(timeoutSec: Double = 15) -> (status: Int32, stdout: String, stderr: String) {
        let deadline = Date().addingTimeInterval(timeoutSec)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.02)
        }
        if proc.isRunning { proc.terminate() }
        proc.waitUntilExit()
        outBuf.append(outPipe.fileHandleForReading.readDataToEndOfFile())
        let err = String(decoding: errPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        return (proc.terminationStatus, String(decoding: outBuf, as: UTF8.self), err)
    }
}

func readLines(_ c: NWConnection, initial: Data = Data(), onLine: @escaping (String) -> Void) {
    var buf = initial
    func drain() {
        while let i = buf.firstIndex(of: 0x0A) {
            let line = String(decoding: buf[buf.startIndex..<i], as: UTF8.self)
            buf.removeSubrange(buf.startIndex...i)
            onLine(line)
        }
    }
    func more() {
        c.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, isComplete, err in
            if let data { buf.append(data); drain() }
            if err == nil && !isComplete { more() }
        }
    }
    drain()
    more()
}

func fail(_ msg: String) -> Never {
    fputs("FAIL: \(msg)\n", stderr)
    exit(1)
}

// MARK: - Case 1: Apple Server <-> Rust Client

func testAppleServerRustClient(rejectClient: Bool) {
    let label = rejectClient ? "Case 4 (Apple Server rejects unapproved Rust Client)" : "Case 1 (Apple Server <-> Rust Client)"
    print("=== \(label) ===")
    let q = DispatchQueue(label: "apple-server")
    let hostID = makeIdentity(commonName: "glassact-host")
    var expectedClientKey = ""
    var verifiedPeer: (fingerprint: String, cn: String)?
    var appleDgRx = 0
    var activeGroup: NWConnectionGroup?
    var activeCtl: NWConnection?
    var activeDG: NWConnection?
    var activeVid: NWConnection?

    let opts = quicOptions(
        identity: hostID.secIdentity,
        queue: q,
        datagram: false,
        advertiseDatagram: true,
        requirePeerAuth: true
    ) { trust in
        verifiedPeer = leafPeer(of: trust)
        guard let p = verifiedPeer else { return false }
        if rejectClient { return false }
        return p.fingerprint == expectedClientKey && p.cn == "glassact-viewer"
    }
    let listener = try! NWListener(using: NWParameters(quic: opts), on: .any)
    let readySem = DispatchSemaphore(value: 0)
    var listenPort: UInt16 = 0
    listener.stateUpdateHandler = { st in
        if case .ready = st, let p = listener.port {
            listenPort = p.rawValue
            readySem.signal()
        }
    }
    listener.newConnectionGroupHandler = { group in
        activeGroup = group
        group.newConnectionHandler = { c in c.start(queue: q) }
        group.stateUpdateHandler = { st in
            if case .ready = st {
                let dgOpts = quicOptions(identity: hostID.secIdentity, queue: q, datagram: true,
                                         advertiseDatagram: false, requirePeerAuth: false) { _ in true }
                let dg = group.extract(connectionTo: nil, using: dgOpts)!
                activeDG = dg
                func recvDG() {
                    dg.receiveMessage { data, _, _, err in
                        if err != nil { return }
                        if let data {
                            appleDgRx += 1
                            if let s = String(data: data, encoding: .utf8), s.hasPrefix("KU_DG:") {
                                let k = s.dropFirst("KU_DG:".count)
                                dg.send(content: Data("KU_DG_ACK:\(k)".utf8), completion: .idempotent)
                            }
                        }
                        recvDG()
                    }
                }
                dg.stateUpdateHandler = { s in
                    if case .ready = s {
                        recvDG()
                        for i in 0..<10 {
                            dg.send(content: Data(String(format: "SDG:%04d", i).utf8), completion: .idempotent)
                        }
                    }
                }
                dg.start(queue: q)

                let ctl = group.extract(connectionTo: nil, using: nil)!
                activeCtl = ctl
                ctl.stateUpdateHandler = { s in
                    if case .ready = s {
                        ctl.send(content: Data("HELLO\n".utf8), completion: .contentProcessed { _ in })
                        readLines(ctl) { line in
                            if line == "HELLO_OK" {
                                let vid = group.extract(connectionTo: nil, using: nil)!
                                activeVid = vid
                                vid.stateUpdateHandler = { vs in
                                    if case .ready = vs {
                                        var payload = Data(capacity: 1 + 262_144)
                                        payload.append(0x56)
                                        for i in 0..<262_144 { payload.append(videoByte(i)) }
                                        vid.send(content: payload, contentContext: .finalMessage, isComplete: true,
                                                 completion: .contentProcessed { _ in })
                                    }
                                }
                                vid.start(queue: q)
                            } else if line.hasPrefix("KU_PING:") {
                                let k = line.dropFirst("KU_PING:".count)
                                ctl.send(content: Data("KU_PONG:\(k)\n".utf8), completion: .contentProcessed { _ in })
                            }
                        }
                    }
                }
                ctl.start(queue: q)
            }
        }
        group.start(queue: q)
    }
    listener.start(queue: q)
    guard readySem.wait(timeout: .now() + 5) == .success else { fail("\(label): listener did not become ready") }

    let child = Child(
        args: ["client", "127.0.0.1:\(listenPort)", hostID.keyID, "glassact", "2"],
        env: ["INTEROP_WAIT_GO": "1"]
    )
    guard let keyLine = child.readLine(), keyLine.hasPrefix("LOCAL_KEY_ID=") else {
        fail("\(label): rust client didn't print LOCAL_KEY_ID")
    }
    expectedClientKey = String(keyLine.dropFirst("LOCAL_KEY_ID=".count))
    child.writeLine("GO")

    let res = child.wait(timeoutSec: 15)
    activeVid?.cancel(); activeCtl?.cancel(); activeDG?.cancel(); activeGroup?.cancel(); listener.cancel()

    if rejectClient {
        guard res.status != 0, res.stdout.contains("INTEROP_CLOSED") else {
            fail("\(label): expected rejection, got status=\(res.status) out=\(res.stdout) err=\(res.stderr)")
        }
        print("PASS \(label): rust client cleanly rejected (\(res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)))")
    } else {
        guard res.status == 0, res.stdout.contains("INTEROP_OK") else {
            fail("\(label): status=\(res.status)\nstdout: \(res.stdout)\nstderr: \(res.stderr)")
        }
        guard let p = verifiedPeer, p.fingerprint == expectedClientKey, p.cn == "glassact-viewer" else {
            fail("\(label): peer verification mismatch: \(String(describing: verifiedPeer))")
        }
        guard res.stdout.contains("ku=2"), res.stdout.contains("video=262144"), appleDgRx >= 10 else {
            fail("\(label): unexpected metrics appleDgRx=\(appleDgRx) out=\(res.stdout)")
        }
        print("PASS \(label): appleDgRx=\(appleDgRx) | \(res.stdout.trimmingCharacters(in: .whitespacesAndNewlines))")
    }
}

// MARK: - Case 2 & 3: Rust Server <-> Apple Client (NWConnectionGroup)

func testRustServerAppleClient(rejectClient: Bool) {
    let label = rejectClient ? "Case 3 (Rust Server rejects unapproved Apple Client)" : "Case 2 (Rust Server <-> Apple Client)"
    print("=== \(label) ===")
    let q = DispatchQueue(label: "apple-client")
    let viewerID = makeIdentity(commonName: "glassact-viewer")
    let expected = rejectClient ? "deny" : viewerID.keyID

    let child = Child(args: ["server", "0", expected, "glassact", "2"])
    guard let portLine = child.readLine(), portLine.hasPrefix("LISTEN_PORT="),
          let keyLine = child.readLine(), keyLine.hasPrefix("LOCAL_KEY_ID=") else {
        let r = child.wait(timeoutSec: 2)
        fail("\(label): rust server didn't print port/key: out=\(r.stdout) err=\(r.stderr)")
    }
    let port = UInt16(portLine.dropFirst("LISTEN_PORT=".count))!
    let rustHostKey = String(keyLine.dropFirst("LOCAL_KEY_ID=".count))

    var verifiedHost: (fingerprint: String, cn: String)?
    var appleDgRx = 0
    var appleVideoBytes = 0
    var groupFailed = false
    var groupReady = false
    var ctlConn: NWConnection?
    var dgConn: NWConnection?

    let opts = quicOptions(
        identity: viewerID.secIdentity,
        queue: q,
        datagram: false,
        advertiseDatagram: true,
        requirePeerAuth: false
    ) { trust in
        verifiedHost = leafPeer(of: trust)
        guard let p = verifiedHost else { return false }
        return p.fingerprint == rustHostKey && p.cn == "glassact-host"
    }
    let desc = NWMultiplexGroup(to: .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!))
    let group = NWConnectionGroup(with: desc, using: NWParameters(quic: opts))

    group.stateUpdateHandler = { st in
        switch st {
        case .ready:
            groupReady = true
            let dgOpts = quicOptions(identity: viewerID.secIdentity, queue: q, datagram: true,
                                     advertiseDatagram: false, requirePeerAuth: false) { _ in true }
            let dg = group.extract(connectionTo: nil, using: dgOpts)!
            dgConn = dg
            func recvDG() {
                dg.receiveMessage { data, _, _, err in
                    if err != nil { return }
                    if let data {
                        appleDgRx += 1
                        if let s = String(data: data, encoding: .utf8), s.hasPrefix("KU_DG:") {
                            let k = s.dropFirst("KU_DG:".count)
                            dg.send(content: Data("KU_DG_ACK:\(k)".utf8), completion: .idempotent)
                        }
                    }
                    recvDG()
                }
            }
            dg.stateUpdateHandler = { s in
                if case .ready = s {
                    recvDG()
                    for i in 0..<10 {
                        dg.send(content: Data(String(format: "CDG:%04d", i).utf8), completion: .idempotent)
                    }
                }
            }
            dg.start(queue: q)
        case .failed:
            groupFailed = true
        default:
            break
        }
    }

    group.newConnectionHandler = { conn in
        conn.stateUpdateHandler = { st in
            if case .ready = st {
                conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { first, _, isComplete, err in
                    guard let first, !first.isEmpty, err == nil else { return }
                    if first[first.startIndex] == 0x56 {
                        // Video stream!
                        func verifySlice(_ data: Data) {
                            for b in data {
                                let want = videoByte(appleVideoBytes)
                                if b != want { fail("\(label): video byte mismatch at \(appleVideoBytes)") }
                                appleVideoBytes += 1
                            }
                        }
                        verifySlice(first.dropFirst())
                        func moreVid() {
                            conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { d, _, done, e in
                                if let d { verifySlice(d) }
                                if done || e != nil {
                                    ctlConn?.send(content: Data("VIDEO_OK:\(appleVideoBytes)\n".utf8),
                                                  completion: .contentProcessed { _ in })
                                } else {
                                    moreVid()
                                }
                            }
                        }
                        if isComplete {
                            ctlConn?.send(content: Data("VIDEO_OK:\(appleVideoBytes)\n".utf8),
                                          completion: .contentProcessed { _ in })
                        } else {
                            moreVid()
                        }
                    } else {
                        // Control stream!
                        ctlConn = conn
                        readLines(conn, initial: first) { line in
                            if line == "HELLO" {
                                conn.send(content: Data("HELLO_OK\n".utf8), completion: .contentProcessed { _ in })
                            } else if line.hasPrefix("KU_PING:") {
                                let k = line.dropFirst("KU_PING:".count)
                                conn.send(content: Data("KU_PONG:\(k)\n".utf8), completion: .contentProcessed { _ in })
                            }
                        }
                    }
                }
            }
        }
        conn.start(queue: q)
    }

    group.start(queue: q)
    let res = child.wait(timeoutSec: 15)
    // Give NWConnectionGroup a brief moment to observe CONNECTION_CLOSE in reject case.
    if rejectClient { Thread.sleep(forTimeInterval: 0.1) }
    dgConn?.cancel(); ctlConn?.cancel(); group.cancel()

    if rejectClient {
        guard res.status != 0, res.stdout.contains("error: 298") else {
            fail("\(label): expected CRYPTO_ERROR 298 (0x12a), got status=\(res.status) out=\(res.stdout) err=\(res.stderr)")
        }
        print("PASS \(label): rust server rejected with 0x12a (apple groupReady=\(groupReady) groupFailed=\(groupFailed))")
    } else {
        guard res.status == 0, res.stdout.contains("INTEROP_OK") else {
            fail("\(label): status=\(res.status)\nstdout: \(res.stdout)\nstderr: \(res.stderr)")
        }
        guard let h = verifiedHost, h.fingerprint == rustHostKey, h.cn == "glassact-host" else {
            fail("\(label): host verify mismatch: \(String(describing: verifiedHost))")
        }
        guard res.stdout.contains("ku=2"), appleVideoBytes == 262_144, appleDgRx >= 10 else {
            fail("\(label): metrics mismatch appleVideo=\(appleVideoBytes) appleDgRx=\(appleDgRx) out=\(res.stdout)")
        }
        print("PASS \(label): appleVideo=\(appleVideoBytes) appleDgRx=\(appleDgRx) | \(res.stdout.trimmingCharacters(in: .whitespacesAndNewlines))")
    }
}

// MARK: - Case 5: Rust Server <-> Apple Legacy Datagram-Only NWConnection

func testRustServerAppleDatagramOnly() {
    let label = "Case 5 (Rust Server <-> Apple legacy datagram-only NWConnection)"
    print("=== \(label) ===")
    let q = DispatchQueue(label: "apple-dg")
    let viewerID = makeIdentity(commonName: "glassact-viewer")

    let child = Child(
        args: ["server", "0", viewerID.keyID, "glassact", "0"],
        env: ["INTEROP_DG_ONLY": "1"]
    )
    guard let portLine = child.readLine(), portLine.hasPrefix("LISTEN_PORT="),
          let keyLine = child.readLine(), keyLine.hasPrefix("LOCAL_KEY_ID=") else {
        fail("\(label): rust server didn't print port/key")
    }
    let port = UInt16(portLine.dropFirst("LISTEN_PORT=".count))!
    let rustHostKey = String(keyLine.dropFirst("LOCAL_KEY_ID=".count))

    var appleDgRx = 0
    let opts = quicOptions(
        identity: viewerID.secIdentity,
        queue: q,
        datagram: true,
        advertiseDatagram: true,
        requirePeerAuth: false
    ) { trust in
        guard let p = leafPeer(of: trust) else { return false }
        return p.fingerprint == rustHostKey && p.cn == "glassact-host"
    }
    let conn = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!, using: NWParameters(quic: opts))
    func recvDG() {
        conn.receiveMessage { data, _, _, err in
            if err != nil { return }
            if data != nil { appleDgRx += 1 }
            recvDG()
        }
    }
    conn.stateUpdateHandler = { st in
        if case .ready = st {
            recvDG()
            for i in 0..<10 {
                conn.send(content: Data(String(format: "CDG:%04d", i).utf8), completion: .idempotent)
            }
        }
    }
    conn.start(queue: q)

    let res = child.wait(timeoutSec: 15)
    conn.cancel()
    guard res.status == 0, res.stdout.contains("INTEROP_OK"), appleDgRx >= 5 else {
        fail("\(label): status=\(res.status) appleDgRx=\(appleDgRx)\nout: \(res.stdout)\nerr: \(res.stderr)")
    }
    print("PASS \(label): appleDgRx=\(appleDgRx) | \(res.stdout.trimmingCharacters(in: .whitespacesAndNewlines))")
}

testAppleServerRustClient(rejectClient: false)
testRustServerAppleClient(rejectClient: false)
testRustServerAppleClient(rejectClient: true)
testAppleServerRustClient(rejectClient: true)
testRustServerAppleDatagramOnly()
print("ALL 5 APPLE NETWORK.FRAMEWORK INTEROP CASES PASSED")
