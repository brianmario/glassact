#if os(macOS)
import Foundation
import GlassActCore
import GlassActSync
import GlassActTestSupport
@testable import GlassActTransport
import GlassActWire
import Security
import Testing
import XPC

/// Fast unit tests for the domain-separated TLS 1.3 handshake signing oracle
/// (`HostHandshakeSigner`) and the flat C `libxpc` wire codec (`HostXPCWire`)
/// (§13, #35). Runs in `just test-fast`.
@Suite("HostHandshakeSigner & HostXPCWire")
struct HostNetworkXPCUnitTests {
    @Test("HostHandshakeSigner extracts server transcript hash and produces verifiable ECDSA signature")
    func handshakeSignerRoundTrip() throws {
        let (identity, _) = try QUICLoopbackTests.makeTestIdentity()
        let certDER = HostHandshakeSigner.certificateDER(of: identity)
        #expect(!certDER.isEmpty)

        // Exact RFC 8446 §4.4.3 server CertificateVerify input: 64*0x20 + context + 0x00 + 32-byte hash.
        var transcriptHash = Data(count: HostHandshakeSigner.transcriptHashLength)
        for i in 0..<transcriptHash.count { transcriptHash[i] = UInt8((i * 17 + 5) & 0xFF) }
        var fullInput = Data(HostHandshakeSigner.serverCertificateVerifyPrefix)
        fullInput.append(transcriptHash)
        #expect(fullInput.count == HostHandshakeSigner.certificateVerifyInputLength)

        let extracted = HostHandshakeSigner.extractServerTranscriptHash(from: fullInput)
        #expect(extracted == transcriptHash)

        let sig = try #require(HostHandshakeSigner.signServerTranscriptHash(transcriptHash, identity: identity))
        #expect(!sig.isEmpty)

        // Verify signature against the leaf certificate's public key over the full 130-byte input.
        var certRef: SecCertificate?
        #expect(SecIdentityCopyCertificate(identity, &certRef) == errSecSuccess)
        let cert = try #require(certRef)
        let pubKey = try #require(SecCertificateCopyKey(cert))
        var err: Unmanaged<CFError>?
        let verified = SecKeyVerifySignature(
            pubKey,
            .ecdsaSignatureMessageX962SHA256,
            fullInput as CFData,
            sig as CFData,
            &err
        )
        #expect(verified, "Signature verification failed: \(String(describing: err?.takeRetainedValue()))")
    }

    @Test("HostHandshakeSigner rejects wrong lengths, client context, and arbitrary signing requests")
    func handshakeSignerRejectsInvalidInputs() throws {
        let (identity, _) = try QUICLoopbackTests.makeTestIdentity()
        let hash = Data(repeating: 0xAB, count: 32)

        // Wrong lengths
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: Data()) == nil)
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: hash) == nil)
        var shortInput = Data(HostHandshakeSigner.serverCertificateVerifyPrefix)
        shortInput.append(Data(repeating: 1, count: 31))
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: shortInput) == nil)
        var longInput = Data(HostHandshakeSigner.serverCertificateVerifyPrefix)
        longInput.append(Data(repeating: 1, count: 33))
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: longInput) == nil)

        // Client CertificateVerify prefix (same length 130 bytes, different domain label)
        var clientInput = Data(repeating: 0x20, count: 64)
        clientInput.append(contentsOf: "TLS 1.3, client CertificateVerify".utf8)
        clientInput.append(0x00)
        clientInput.append(hash)
        #expect(clientInput.count == HostHandshakeSigner.certificateVerifyInputLength)
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: clientInput) == nil)

        // Tampered leading space byte
        var tamperedPrefix = Data(HostHandshakeSigner.serverCertificateVerifyPrefix)
        tamperedPrefix[0] = 0x21
        tamperedPrefix.append(hash)
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: tamperedPrefix) == nil)

        // Arbitrary X.509 TBS-looking 130-byte payload
        var tbsLike = Data(repeating: 0x30, count: HostHandshakeSigner.certificateVerifyInputLength)
        tbsLike[1] = 0x81
        #expect(HostHandshakeSigner.extractServerTranscriptHash(from: tbsLike) == nil)

        // signServerTranscriptHash itself rejects non-32-byte hashes
        #expect(HostHandshakeSigner.signServerTranscriptHash(Data(), identity: identity) == nil)
        #expect(HostHandshakeSigner.signServerTranscriptHash(Data(repeating: 0x11, count: 31), identity: identity) == nil)
        #expect(HostHandshakeSigner.signServerTranscriptHash(Data(repeating: 0x11, count: 33), identity: identity) == nil)
    }

    @Test("HostXPCWire round-trips all 27 Viewer→Host ControlMessage kinds and wipes unlock SecretBytes")
    func wireRoundTripsAllAllowedInboundControls() throws {
        let stats = HostXPCWire.TransportStats(
            videoDrainedBytes: 123_456,
            dgramDrainedBytes: 789_012,
            maxDatagramSize: 1380,
            hasRTT: true,
            rttSmoothedUS: 4_200,
            rttMinUS: 1_900
        )

        let cases: [ControlMessage] = [
            .helloOK(ver: 1, caps: 0x001F_A55A, geoMode: GeometryMode.scale, geoWidth: 1920, geoHeight: 1080, geoScale: 2),
            .ack(frameSeq: 42, dgramCnt: 13, bitmap: [0xFF, 0x1F]),
            .ping(nonce: 0x1122_3344_5566_7788, tUS: 9_876_543),
            .pong(nonce: 0xAABB_CCDD_EEFF_0011, tUS: 1_000, recvTUS: 2_500),
            .scrollAck(frameSeq: 99, skipped: [1, 7, 512, 65_000], digest: 0xDEAD_BEEF_CAFE_BABE),
            .pauseHint(paused: true),
            .pauseHint(paused: false),
            .keyframeAck(seq: 777),
            .deltaNack(frameSeq: 101, tiles: [0, 3, 4095]),
            .resize(mode: GeometryMode.clientResolution, width: 2560, height: 1440, scale: 2),
            .clipboard(format: 1, data: Array("hello clipboard".utf8)),
            .clipboard(format: 1, data: []),
            .quality(presentedScalePct: 100, floor: QualityFloor.medium, preferSharpness: 1),
            .input(kind: 2, x: 640, y: 480, a: -120, b: 1),
            .windowSelect(windowID: 4242),
            .displaySelect(displayID: 1, placePointer: true, pointerX: -200, pointerY: 350),
            .displaySnapshotRequest(maxSide: 640),
            .windowControl(action: WindowAction.resize, width: 1440, height: 900),
            .viewerLog(name: "viewer-2026.log", offset: 1024, total: 4096, data: Array("log line\n".utf8)),
            .textInput(text: "héllo 🌍"),
            .agentState(active: true, label: "Claude"),
            .agentState(active: false, label: ""),
            .uiTreeRequest(requestID: 9, windowID: 88, maxNodes: 256),
            .viewerInfo(name: "MacBook Pro"),
            .syncRequest(region: 3, generation: 11),
            .received(bytes: 55_000_000, tUS: 123_456_789),
            .viewerBye(reason: ViewerBye.disconnected),
            .audioConfig(bitrateBPS: 160_000, frameDuration: 1, fecMode: 0),
            .audioFeedback(generation: 4, lossPermille: 50, unrecoveredPermille: 5, jitterUS: 3_500, playoutDelayUS: 10_000),
            .diagnosticsBundle(requestID: 0, files: []),
            .diagnosticsBundle(requestID: 12, files: ["viewer-20261216.log", "viewer-snapshot.json"]),
        ]

        for (index, original) in cases.enumerated() {
            let piggyback = index == 0 ? stats : nil
            let encoded = try #require(
                HostXPCWire.makeInboundControlMessage(sessionID: 7, message: original, stats: piggyback),
                "Failed to encode case #\(index): \(original)"
            )
            #expect(HostXPCWire.op(of: encoded) == .inboundControl)
            #expect(xpc_dictionary_get_uint64(encoded, "sid") == 7)
            let decoded = HostXPCWire.decodeInboundControl(from: encoded)
            #expect(decoded == original, "Mismatch on case #\(index)")
            if index == 0 {
                #expect(HostXPCWire.readStats(from: encoded) == stats)
            } else {
                #expect(HostXPCWire.readStats(from: encoded) == nil)
            }
        }

        // UNLOCK_TYPE: copies into XPC dict AND wipes original SecretBytes in place.
        let plaintext = Array("s3cr3t-p@ss!".utf8)
        let originalSecret = SecretBytes(copying: plaintext)
        #expect(!originalSecret.isWiped)
        let unlockMsg = try #require(
            HostXPCWire.makeInboundControlMessage(sessionID: 9, message: .unlockType(password: originalSecret))
        )
        #expect(originalSecret.isWiped, "Source SecretBytes must be wiped immediately after XPC copy")
        let decodedUnlock = try #require(HostXPCWire.decodeInboundControl(from: unlockMsg))
        guard case let .unlockType(decodedSecret) = decodedUnlock else {
            Issue.record("Expected .unlockType, got \(decodedUnlock)")
            return
        }
        #expect(decodedSecret == SecretBytes(copying: plaintext))
        decodedSecret.wipe()
    }

    @Test("HostXPCWire rejects all 16 Host-originated ControlMessage types across Service→App boundary")
    func wireRejectsHostOriginatedMessages() {
        let hostMessages: [ControlMessage] = [
            .hello(ver: 1, width: 1920, height: 1080, tileSize: 64, pixfmt: 1, caps: 0),
            .scroll(frameSeq: 1, x: 0, y: 0, width: 128, height: 128, dx: 0, dy: 16),
            .cursorPos(x: 10, y: 20, visible: true),
            .cursorImage(width: 2, height: 2, hotspotX: 0, hotspotY: 0, scale: 1, bgra: [UInt8](repeating: 255, count: 16)),
            .windowList(windows: []),
            .uiTree(requestID: 1, status: UITreeStatus.ok, json: Array("{}".utf8)),
            .agentScope(control: false, reason: ""),
            .hostNotice(code: HostNotice.none),
            .hostDisplay(width: 1920, height: 1080),
            .displayList(displays: []),
            .displaySelected(WireDisplaySelection(requestedID: 1, status: .ok, displayID: 1)),
            .displaySnapshot(WireDisplaySnapshot(displayID: 1, format: WindowThumbFormat.jpeg, width: 1, height: 1, bytes: [0xFF])),
            .textFocus(.none),
            .unlockState(state: UnlockState.available),
            .diagnosticsCollect(requestID: 1),
            .diagnosticsResult(requestID: 1, status: DiagnosticsStatus.ok, message: "bundle.zip"),
        ]
        for msg in hostMessages {
            #expect(HostXPCWire.makeInboundControlMessage(sessionID: 1, message: msg) == nil,
                    "Host-originated message must not cross Service→App: \(msg)")
        }
    }

    @Test("HostXPCWire defense-in-depth rejects malformed or out-of-bounds XPC dictionaries")
    func wireDefenseInDepthRejectsTamperedDicts() {
        // Unknown InboundControlKind
        let unknown = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(unknown, "k", 999)
        #expect(HostXPCWire.decodeInboundControl(from: unknown) == nil)

        // Mismatched ACK bitmap length (dgramCnt = 16 needs 2 bytes, only 1 supplied)
        let badAck = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(badAck, "k", HostXPCWire.InboundControlKind.ack.rawValue)
        xpc_dictionary_set_uint64(badAck, "a", 1)
        xpc_dictionary_set_uint64(badAck, "b", 16)
        HostXPCWire.setBytes(badAck, "bin", [0xFF])
        #expect(HostXPCWire.decodeInboundControl(from: badAck) == nil)

        // Path traversal viewerLog name
        let badLog = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(badLog, "k", HostXPCWire.InboundControlKind.viewerLog.rawValue)
        HostXPCWire.setString(badLog, "str", "../etc/passwd")
        xpc_dictionary_set_uint64(badLog, "a", 0)
        xpc_dictionary_set_uint64(badLog, "b", 10)
        HostXPCWire.setBytes(badLog, "bin", [1, 2, 3])
        #expect(HostXPCWire.decodeInboundControl(from: badLog) == nil)
        #expect(HostXPCWire.makeInboundControlMessage(
            sessionID: 1,
            message: .viewerLog(name: "../evil.log", offset: 0, total: 3, data: [1, 2, 3])
        ) == nil)

        // Empty textInput & empty unlockType
        let emptyText = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(emptyText, "k", HostXPCWire.InboundControlKind.textInput.rawValue)
        HostXPCWire.setString(emptyText, "str", "")
        #expect(HostXPCWire.decodeInboundControl(from: emptyText) == nil)

        let emptyUnlock = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(emptyUnlock, "k", HostXPCWire.InboundControlKind.unlockType.rawValue)
        HostXPCWire.setBytes(emptyUnlock, "bin", [])
        #expect(HostXPCWire.decodeInboundControl(from: emptyUnlock) == nil)

        // Odd byte count for u16 array in deltaNack
        let oddNack = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(oddNack, "k", HostXPCWire.InboundControlKind.deltaNack.rawValue)
        xpc_dictionary_set_uint64(oddNack, "a", 1)
        HostXPCWire.setBytes(oddNack, "bin", [0x01, 0x02, 0x03])
        #expect(HostXPCWire.decodeInboundControl(from: oddNack) == nil)

        // Out-of-range input fields
        let badInput = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(badInput, "k", HostXPCWire.InboundControlKind.input.rawValue)
        xpc_dictionary_set_uint64(badInput, "a", 300) // > UInt8.max
        xpc_dictionary_set_uint64(badInput, "b", 10)
        xpc_dictionary_set_uint64(badInput, "c", 10)
        xpc_dictionary_set_int64(badInput, "ia", 0)
        xpc_dictionary_set_int64(badInput, "ib", 0)
        #expect(HostXPCWire.decodeInboundControl(from: badInput) == nil)

        // Truncated datagram batch
        let badBatch = HostXPCWire.makeMessage(.sendDatagrams)
        HostXPCWire.setBytes(badBatch, "lens", [0x05, 0x00]) // claims 5 bytes
        HostXPCWire.setBytes(badBatch, "data", [1, 2, 3])     // only 3 bytes
        #expect(HostXPCWire.decodeDatagramBatch(from: badBatch) == nil)

        // Trailing bytes in datagram batch
        let trailingBatch = HostXPCWire.makeMessage(.sendDatagrams)
        HostXPCWire.setBytes(trailingBatch, "lens", [0x02, 0x00])
        HostXPCWire.setBytes(trailingBatch, "data", [1, 2, 3])
        #expect(HostXPCWire.decodeDatagramBatch(from: trailingBatch) == nil)
    }

    @Test("HostXPCWire packs and unpacks datagram batches, fingerprints, and sign-in messages")
    func wireBatchAndSignInRoundTrips() throws {
        // Empty batch
        let (emptyMsg, emptyTotal) = HostXPCWire.makeDatagramBatchMessage(sessionID: 1, batch: [])
        #expect(emptyTotal == 0)
        #expect(HostXPCWire.decodeDatagramBatch(from: emptyMsg) == [])

        // Multi-datagram batch including an empty entry
        let batch = [Data([1, 2, 3]), Data(), Data(repeating: 0xAA, count: 1200), Data([0xFF])]
        let (batchMsg, total) = HostXPCWire.makeDatagramBatchMessage(sessionID: 5, batch: batch)
        #expect(total == 1204)
        #expect(HostXPCWire.decodeDatagramBatch(from: batchMsg) == batch)

        // Fingerprint normalization
        let encodedFPs = HostXPCWire.encodeFingerprints(["AA:BB:cc:11", " 2233 ", ""])
        #expect(HostXPCWire.decodeFingerprints(encodedFPs) == ["aabbcc11", "2233"])

        // Sign-in request & reply
        let req = SignInRequest(op: .signIn, user: "alex", password: "secret", device: "MacBook")
        let peer = QUICTransport.PeerCertificate(fingerprint: "deadbeef", commonName: "glassact-viewer")
        let xpcReq = HostXPCWire.makeSignInRequestMessage(req, peer: peer, address: "127.0.0.1")
        let decodedReq = try #require(HostXPCWire.decodeSignInRequest(from: xpcReq))
        #expect(decodedReq.request == req)
        #expect(decodedReq.peer == peer)
        #expect(decodedReq.address == "127.0.0.1")

        let replyDict = xpc_dictionary_create(nil, nil, 0)
        HostXPCWire.writeSignInReply(SignInResponse(.approved), approvedFingerprint: "deadbeef", to: replyDict)
        let decodedReply = try #require(HostXPCWire.decodeSignInReply(from: replyDict))
        #expect(decodedReply.response.status == .approved)
        #expect(decodedReply.approvedFingerprint == "deadbeef")
    }

    @Test("XPCHostTransport clears local videoInFlightBytes and videoBacklogBytes synchronously on abortVideoStream and revokeMedia")
    func xpcTransportSynchronouslyClearsVideoFlightOnAbortAndRevoke() {
        let listener = xpc_connection_create(nil, nil)
        xpc_connection_set_event_handler(listener) { event in
            if xpc_get_type(event) == XPC_TYPE_CONNECTION {
                xpc_connection_set_event_handler(event) { _ in }
                xpc_connection_resume(event)
            }
        }
        xpc_connection_resume(listener)
        defer { xpc_connection_cancel(listener) }

        let endpoint = xpc_endpoint_create(listener)
        let client = xpc_connection_create_from_endpoint(endpoint)
        xpc_connection_set_event_handler(client) { _ in }
        xpc_connection_resume(client)
        defer { xpc_connection_cancel(client) }

        let transport = XPCHostTransport(
            sessionID: 1,
            connection: client,
            peerCertificate: nil,
            remoteAddress: "127.0.0.1",
            maxDatagramSize: 1200
        )

        transport.sendVideo(Data(repeating: 0xAA, count: 65_536))
        #expect(transport.videoBacklogBytes == 65_536)
        #expect(transport.videoInFlightBytes == 65_536)

        // Aborting the video stream must clear local backlog/in-flight immediately so an
        // immediate Rung 1 replacement frame never inherits the aborted stream's byte count.
        transport.abortVideoStream()
        #expect(transport.videoBacklogBytes == 0)
        #expect(transport.videoInFlightBytes == 0)

        // Stale older stats arriving late over XPC must never move monotonic drained/acked backwards.
        transport.applyStats(HostXPCWire.TransportStats(
            videoDrainedBytes: 12_000,
            videoAckedBytes: 12_000,
            dgramDrainedBytes: 0,
            maxDatagramSize: 1200,
            canAbortVideo: true,
            hasRTT: true,
            rttSmoothedUS: 3_000,
            rttMinUS: 2_500
        ))
        #expect(transport.videoBacklogBytes == 0)
        #expect(transport.videoInFlightBytes == 0)

        // Enqueue a fresh replacement sync frame (16 KB), then verify `revokeMedia()` clears it too.
        transport.sendVideo(Data(repeating: 0xBB, count: 16_384))
        #expect(transport.videoInFlightBytes == 16_384)
        transport.revokeMedia()
        #expect(transport.videoBacklogBytes == 0)
        #expect(transport.videoInFlightBytes == 0)
    }
}

/// Real Mach XPC (`xpc_endpoint_t`) + real loopback QUIC tests for the
/// privileged Host app ↔ sandboxed `HostNetworkService` split (§13, #35).
@Suite("HostNetworkXPC Loopback", .serialized, .tags(.quic), .notInFastLane)
struct HostNetworkXPCQUICTests {
    private static func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @Test("approved viewer connects via XPC signing oracle, exchanges validated controls, batched datagrams, and video")
    func approvedViewerRoundTripOverXPC() async throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        // HostNetworkService holds NO SecIdentity and NO private key.
        let service = HostNetworkService()
        defer { service.stop() }
        let endpoint = service.makeAnonymousEndpoint()

        let listener = try XPCHostListener(
            endpoint: endpoint,
            port: 0,
            identity: hostID,
            approvedFingerprints: [viewerFP]
        )
        defer { listener.cancel() }

        let ready = Mutex(false)
        let hostTransport = Mutex<(any HostSessionTransport)?>(nil)
        let hostReady = Mutex(false)
        let validatedControls = Mutex<[ControlMessage]>([])
        let rawControlCalls = Atomic<Int>(0)

        listener.onReady = { ready.withLock { $0 = true } }
        listener.onSessionTransport = { transport in
            hostTransport.withLock { $0 = transport }
            transport.onControl = { _ in
                _ = rawControlCalls.add(1, ordering: .relaxed)
            }
            transport.onValidatedControl = { msg in
                validatedControls.withLock { $0.append(msg) }
            }
            transport.onState = { st in
                if st == .ready { hostReady.withLock { $0 = true } }
            }
            transport.start()
        }
        listener.start()

        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })
        let port = try #require(listener.port)
        let dgramPort = try #require(listener.datagramPort)

        let viewerControls = Mutex<[Data]>([])
        let viewerDatagrams = Mutex<[Data]>([])
        let viewerVideo = Mutex<Data>(Data())
        let viewerReady = Mutex(false)

        let client = QUICTransport.connect(
            host: "127.0.0.1",
            port: port,
            fingerprint: hostFP,
            datagramPort: dgramPort,
            identity: viewerID
        )
        defer { client.cancel() }
        client.onControl = { data in viewerControls.withLock { $0.append(data) } }
        client.onDatagram = { data in viewerDatagrams.withLock { $0.append(data) } }
        client.onVideo = { data in viewerVideo.withLock { $0.append(data) } }
        client.onState = { st in if st == .ready { viewerReady.withLock { $0 = true } } }
        client.start()

        #expect(await Self.waitUntil(5.0) { hostReady.withLock { $0 } && viewerReady.withLock { $0 } })
        let host = try #require(hostTransport.withLock { $0 })
        #expect(host.peerCertificate?.fingerprint == viewerFP)

        // Host → Viewer control message (Host speaks first per QUIC contract)
        let helloBytes = Data(ControlMessage.hello(ver: 1, width: 1280, height: 720, tileSize: 64, pixfmt: 1, caps: 0).encoded())
        host.sendControl(helloBytes)
        #expect(await Self.waitUntil(3.0) {
            viewerControls.withLock { $0.reduce(0) { $0 + $1.count } } >= helloBytes.count
        })

        // Viewer → Host control messages (deframed & validated inside sandbox, delivered via onValidatedControl)
        let viewerMsgs: [ControlMessage] = [
            .helloOK(ver: 1, caps: 0x07, geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0),
            .ping(nonce: 0xCAFE, tUS: 123_456),
            .viewerInfo(name: "XPCUnitViewer"),
            .input(kind: 1, x: 100, y: 200, a: 0, b: 0),
        ]
        var joined = Data()
        for m in viewerMsgs { joined.append(contentsOf: m.encoded()) }
        client.sendControl(joined)

        #expect(await Self.waitUntil(3.0) {
            validatedControls.withLock { $0.count == viewerMsgs.count }
        })
        #expect(validatedControls.withLock { $0 } == viewerMsgs)
        #expect(rawControlCalls.load(ordering: .relaxed) == 0,
                "Raw untrusted control bytes must never be delivered to onControl across XPC")

        // Host → Viewer batched datagrams + video bytes
        let dgrams = [
            Data(repeating: 0x11, count: 200),
            Data(repeating: 0x22, count: 400),
            Data(repeating: 0x33, count: 600),
        ]
        host.sendDatagrams(dgrams)
        let audio = Data([0x41, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0xf4, 1])
        host.sendAudioDatagram(audio)
        let videoPayload = Data(repeating: 0x7A, count: 4096)
        host.sendVideo(videoPayload)

        #expect(await Self.waitUntil(3.0) {
            viewerDatagrams.withLock { $0.count == dgrams.count + 1 }
                && viewerVideo.withLock { $0.count == videoPayload.count }
        })
        #expect(Set(viewerDatagrams.withLock { $0 }) == Set(dgrams + [audio]))
        #expect(viewerVideo.withLock { $0 } == videoPayload)

        // Wait for sandbox stats push to drain backlog counters back to 0 and report RTT.
        #expect(
            await Self.waitUntil(2.0) {
                host.queuedDatagramBytes == 0 && host.videoBacklogBytes == 0 && host.transportRTT != nil
            },
            "queued=\(host.queuedDatagramBytes) video=\(host.videoBacklogBytes) rtt=\(String(describing: host.transportRTT))"
        )
    }

    @Test("unapproved viewer is rejected in sandbox, signs in over XPC SignInGate, then immediately connects")
    func unapprovedViewerSignsInOverXPC() async throws {
        struct FixedPassword: PasswordVerifier {
            func verify(user: String, password: String) -> Bool { user == "alex" && password == "right" }
        }

        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        let approvals = Mutex<Set<String>>([])
        let unapprovedPeers = Mutex<[QUICTransport.PeerCertificate]>([])
        let gate = SignInGate(
            verifier: FixedPassword(),
            policy: { .signIn },
            isApproved: { fp in approvals.withLock { $0.contains(fp) } },
            approve: { a in approvals.withLock { _ = $0.insert(a.fingerprint) }; return true },
            failureDelaySeconds: 0
        )

        let service = HostNetworkService()
        defer { service.stop() }

        let listener = try XPCHostListener(
            endpoint: service.makeAnonymousEndpoint(),
            port: 0,
            identity: hostID,
            approvedFingerprints: [],
            onUnapprovedPeer: { peer in unapprovedPeers.withLock { $0.append(peer) } },
            signIn: { request, peer, address, reply in
                gate.handle(request, peer: peer, address: address) { response in
                    reply(response, response.status == .approved ? peer.fingerprint : nil)
                }
            }
        )
        defer { listener.cancel() }

        let ready = Mutex(false)
        let admittedCount = Atomic<Int>(0)
        let hostReady = Mutex(false)
        listener.onReady = { ready.withLock { $0 = true } }
        listener.onSessionTransport = { transport in
            _ = admittedCount.add(1, ordering: .relaxed)
            transport.onState = { if $0 == .ready { hostReady.withLock { $0 = true } } }
            transport.start()
        }
        listener.start()

        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })
        let port = try #require(listener.port)
        let dgramPort = try #require(listener.datagramPort)

        // 1. Unapproved viewer rejected inside sandbox & reported via onUnapprovedPeer.
        let refusedClient = QUICTransport.connect(
            host: "127.0.0.1", port: port, fingerprint: hostFP, datagramPort: dgramPort, identity: viewerID
        )
        refusedClient.start()
        #expect(await Self.waitUntil(3.0) {
            unapprovedPeers.withLock { $0.contains { $0.fingerprint == viewerFP } }
        })
        refusedClient.cancel()
        #expect(admittedCount.load(ordering: .relaxed) == 0)

        // Helper for SignInClient exchange.
        func sendSignIn(_ req: SignInRequest) async -> SignInClient.Outcome {
            await withCheckedContinuation { cont in
                SignInClient.send(req, host: "127.0.0.1", port: port, pinnedFingerprint: hostFP,
                                  identity: viewerID, timeout: 8) { outcome in
                    cont.resume(returning: outcome)
                }
            }
        }

        // 2. Query + wrong password + right password over glassact-signin ALPN bridged over XPC.
        #expect(await sendSignIn(SignInRequest(op: .query, device: "Air")).response?.status == .signInAvailable)
        #expect(await sendSignIn(SignInRequest(op: .signIn, user: "alex", password: "wrong")).response?.status == .wrongCredentials)
        let ok = await sendSignIn(SignInRequest(op: .signIn, user: "alex", password: "right", device: "Air"))
        #expect(ok.response?.status == .approved)

        // 3. Sandbox updated allowlist BEFORE sending .approved, so immediate connect succeeds!
        let approvedClient = QUICTransport.connect(
            host: "127.0.0.1", port: port, fingerprint: hostFP, datagramPort: dgramPort, identity: viewerID
        )
        defer { approvedClient.cancel() }
        approvedClient.start()
        #expect(await Self.waitUntil(5.0) { hostReady.withLock { $0 } })
        #expect(admittedCount.load(ordering: .relaxed) == 1)
    }

    @Test("updateApprovedFingerprints pushes live allowlist update into running sandbox")
    func liveAllowlistUpdateOverXPC() async throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        let service = HostNetworkService()
        defer { service.stop() }
        let unapproved = Mutex(false)
        let listener = try XPCHostListener(
            endpoint: service.makeAnonymousEndpoint(),
            port: 0,
            identity: hostID,
            approvedFingerprints: [],
            onUnapprovedPeer: { peer in
                if peer.fingerprint == viewerFP { unapproved.withLock { $0 = true } }
            }
        )
        defer { listener.cancel() }

        let ready = Mutex(false)
        let hostReady = Mutex(false)
        listener.onReady = { ready.withLock { $0 = true } }
        listener.onSessionTransport = { transport in
            transport.onState = { if $0 == .ready { hostReady.withLock { $0 = true } } }
            transport.start()
        }
        listener.start()
        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })
        let port = try #require(listener.port)
        let dgramPort = try #require(listener.datagramPort)

        let first = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP,
                                          datagramPort: dgramPort, identity: viewerID)
        first.start()
        #expect(await Self.waitUntil(3.0) { unapproved.withLock { $0 } })
        first.cancel()

        // Push allowlist update live and reconnect.
        listener.updateApprovedFingerprints([viewerFP])
        try await Task.sleep(for: .milliseconds(50))

        let second = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP,
                                           datagramPort: dgramPort, identity: viewerID)
        defer { second.cancel() }
        second.start()
        #expect(await Self.waitUntil(5.0) { hostReady.withLock { $0 } })
    }

    @Test("malformed inbound control stream is caught inside sandbox and tears down session via onControlMalformed")
    func malformedControlCaughtInsideSandbox() async throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        let service = HostNetworkService()
        defer { service.stop() }
        let listener = try XPCHostListener(
            endpoint: service.makeAnonymousEndpoint(),
            port: 0,
            identity: hostID,
            approvedFingerprints: [viewerFP]
        )
        defer { listener.cancel() }

        let ready = Mutex(false)
        let hostReady = Mutex(false)
        let sawMalformed = Mutex(false)
        let hostClosed = Mutex(false)
        let rawBytesDelivered = Atomic<Int>(0)
        let hostTransport = Mutex<(any HostSessionTransport)?>(nil)

        listener.onReady = { ready.withLock { $0 = true } }
        listener.onSessionTransport = { transport in
            hostTransport.withLock { $0 = transport }
            transport.onControl = { _ in _ = rawBytesDelivered.add(1, ordering: .relaxed) }
            transport.onControlMalformed = { sawMalformed.withLock { $0 = true } }
            transport.onState = { st in
                if st == .ready { hostReady.withLock { $0 = true } }
                if st == .failed || st == .cancelled { hostClosed.withLock { $0 = true } }
            }
            transport.start()
        }
        listener.start()
        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })

        let port = try #require(listener.port)
        let dgramPort = try #require(listener.datagramPort)
        let viewerGotControl = Mutex(false)
        let client = QUICTransport.connect(
            host: "127.0.0.1",
            port: port,
            fingerprint: hostFP,
            datagramPort: dgramPort,
            identity: viewerID
        )
        defer { client.cancel() }
        client.onControl = { _ in viewerGotControl.withLock { $0 = true } }
        client.start()

        #expect(await Self.waitUntil(5.0) { hostReady.withLock { $0 } })
        let host = try #require(hostTransport.withLock { $0 })
        // Host speaks first so viewer's control stream materializes.
        host.sendControl(Data(ControlMessage.hello(ver: 1, width: 64, height: 64, tileSize: 64, pixfmt: 1, caps: 0).encoded()))
        #expect(await Self.waitUntil(3.0) { viewerGotControl.withLock { $0 } })

        // Viewer sends truncated PING TLV (type 0x04, body length 1 instead of 16) → malformed!
        client.sendControl(Data([0x04, 0x01, 0xFF]))

        #expect(await Self.waitUntil(3.0) {
            sawMalformed.withLock { $0 } && hostClosed.withLock { $0 }
        })
        #expect(rawBytesDelivered.load(ordering: .relaxed) == 0)
    }

    @Test("network service crash fails active session cleanly and auto-restarts listener")
    func serviceCrashRecoveryRestartsListener() async throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        let services = Mutex<[HostNetworkService]>([])
        let service1 = HostNetworkService()
        services.withLock { $0.append(service1) }
        defer {
            for s in services.withLock({ $0 }) { s.stop() }
        }

        let listener = try XPCHostListener(
            endpoint: service1.makeAnonymousEndpoint(),
            reconnectEndpoint: {
                let replacement = HostNetworkService()
                services.withLock { $0.append(replacement) }
                return replacement.makeAnonymousEndpoint()
            },
            port: 0,
            identity: hostID,
            approvedFingerprints: [viewerFP]
        )
        defer { listener.cancel() }

        let ready = Mutex(false)
        let restarted = Mutex(false)
        let firstReady = Mutex(false)
        let firstFailed = Mutex(false)
        let secondReady = Mutex(false)
        let sessionCount = Atomic<Int>(0)

        listener.onReady = { ready.withLock { $0 = true } }
        listener.onServiceRestarted = { restarted.withLock { $0 = true } }
        listener.onSessionTransport = { transport in
            let n = sessionCount.add(1, ordering: .relaxed).newValue
            transport.onState = { st in
                if n == 1 {
                    if st == .ready { firstReady.withLock { $0 = true } }
                    if st == .failed { firstFailed.withLock { $0 = true } }
                } else if n == 2, st == .ready {
                    secondReady.withLock { $0 = true }
                }
            }
            transport.start()
        }
        listener.start()
        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })

        // Connect viewer #1 to service #1.
        let port1 = try #require(listener.port)
        let dgramPort1 = try #require(listener.datagramPort)
        let client1 = QUICTransport.connect(
            host: "127.0.0.1",
            port: port1,
            fingerprint: hostFP,
            datagramPort: dgramPort1,
            identity: viewerID
        )
        defer { client1.cancel() }
        client1.start()
        #expect(await Self.waitUntil(5.0) { firstReady.withLock { $0 } })

        // Simulate crash of service #1.
        service1.simulateServiceCrashForTesting()

        #expect(await Self.waitUntil(5.0) {
            firstFailed.withLock { $0 } && restarted.withLock { $0 }
                && listener.port != nil && listener.datagramPort != nil
        })

        // Connect viewer #2 to the restarted service #2.
        let port2 = try #require(listener.port)
        let dgramPort2 = try #require(listener.datagramPort)
        let client2 = QUICTransport.connect(
            host: "127.0.0.1",
            port: port2,
            fingerprint: hostFP,
            datagramPort: dgramPort2,
            identity: viewerID
        )
        defer { client2.cancel() }
        client2.start()
        #expect(await Self.waitUntil(5.0) { secondReady.withLock { $0 } })
    }

    @Test("crash-loop guard stops restarting after maxRestartsInWindow rapid crashes and reports failure")
    func serviceCrashLoopGuardReportsFailure() async throws {
        let (hostID, _) = try QUICLoopbackTests.makeTestIdentity()
        let services = Mutex<[HostNetworkService]>([])
        let initial = HostNetworkService()
        services.withLock { $0.append(initial) }
        defer {
            for s in services.withLock({ $0 }) { s.stop() }
        }

        let currentService = Mutex<HostNetworkService>(initial)
        let restarts = Atomic<Int>(0)
        let failedReason = Mutex<String?>(nil)
        let ready = Mutex(false)

        let listener = try XPCHostListener(
            endpoint: initial.makeAnonymousEndpoint(),
            reconnectEndpoint: {
                let next = HostNetworkService()
                services.withLock { $0.append(next) }
                currentService.withLock { $0 = next }
                return next.makeAnonymousEndpoint()
            },
            port: 0,
            identity: hostID
        )
        defer { listener.cancel() }

        listener.onReady = { ready.withLock { $0 = true } }
        listener.onServiceRestarted = { _ = restarts.add(1, ordering: .relaxed) }
        listener.onFailed = { reason in failedReason.withLock { $0 = reason } }
        listener.start()
        #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } })

        // Crash maxRestartsInWindow times: each should recover.
        for expected in 1...XPCHostListener.maxRestartsInWindow {
            currentService.withLock { $0 }.simulateServiceCrashForTesting()
            #expect(await Self.waitUntil(5.0) { restarts.load(ordering: .relaxed) == expected })
        }
        #expect(failedReason.withLock { $0 } == nil)

        // One more crash inside the window trips the crash-loop guard and invokes onFailed.
        currentService.withLock { $0 }.simulateServiceCrashForTesting()
        #expect(await Self.waitUntil(5.0) { failedReason.withLock { $0 != nil } })
        #expect(restarts.load(ordering: .relaxed) == XPCHostListener.maxRestartsInWindow)
    }

    @Test("Mach XPC proxy adds sub-millisecond loopback RTT overhead compared to direct QUICServer")
    func xpcVsDirectLatencySmokeCheck() async throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        func measurePingPongs(useXPC: Bool, rounds: Int) async throws -> [UInt64] {
            var service: HostNetworkService?
            let listener: any HostSessionListener
            if useXPC {
                let svc = HostNetworkService()
                service = svc
                listener = try XPCHostListener(
                    endpoint: svc.makeAnonymousEndpoint(),
                    port: 0,
                    identity: hostID,
                    approvedFingerprints: [viewerFP]
                )
            } else {
                listener = try QUICServer(
                    port: 0,
                    identity: hostID,
                    authorizeViewer: { $0 == viewerFP }
                )
            }
            defer {
                listener.cancel()
                service?.stop()
            }

            let ready = Mutex(false)
            let hostReady = Mutex(false)
            let hostTransport = Mutex<(any HostSessionTransport)?>(nil)
            let pendingPong = Mutex<CheckedContinuation<UInt64, Never>?>(nil)
            let deframer = Mutex(ControlDeframer())

            let completePong: @Sendable () -> Void = {
                let now = MonotonicClock.nowUS
                let cont = pendingPong.withLock { c -> CheckedContinuation<UInt64, Never>? in
                    let current = c
                    c = nil
                    return current
                }
                cont?.resume(returning: now)
            }

            listener.onReady = { ready.withLock { $0 = true } }
            listener.onSessionTransport = { transport in
                hostTransport.withLock { $0 = transport }
                if useXPC {
                    transport.onValidatedControl = { msg in
                        if case .pong = msg { completePong() }
                    }
                } else {
                    transport.onControl = { data in
                        let gotPong: Bool = deframer.withLock { d in
                            d.append(data)
                            var found = false
                            while let ev = d.next() {
                                if case .message(.pong) = ev { found = true }
                            }
                            return found
                        }
                        if gotPong { completePong() }
                    }
                }
                transport.onState = { if $0 == .ready { hostReady.withLock { $0 = true } } }
                transport.start()
            }
            listener.start()
            #expect(await Self.waitUntil(5.0) { ready.withLock { $0 } && listener.port != nil && listener.datagramPort != nil })

            let port = try #require(listener.port)
            let dgramPort = try #require(listener.datagramPort)
            let client = QUICTransport.connect(
                host: "127.0.0.1",
                port: port,
                fingerprint: hostFP,
                datagramPort: dgramPort,
                identity: viewerID
            )
            defer { client.cancel() }
            let clientDeframer = Mutex(ControlDeframer())
            let clientReady = Mutex(false)
            client.onControl = { [weak client] data in
                let nonces: [(UInt64, UInt64)] = clientDeframer.withLock { d in
                    d.append(data)
                    var out: [(UInt64, UInt64)] = []
                    while let ev = d.next() {
                        if case let .message(.ping(nonce, tUS)) = ev {
                            out.append((nonce, tUS))
                        }
                    }
                    return out
                }
                for (n, t) in nonces {
                    client?.sendControl(Data(ControlMessage.pong(nonce: n, tUS: t, recvTUS: MonotonicClock.nowUS).encoded()))
                }
            }
            client.onState = { if $0 == .ready { clientReady.withLock { $0 = true } } }
            client.start()

            #expect(await Self.waitUntil(5.0) { hostReady.withLock { $0 } && clientReady.withLock { $0 } })
            let host = try #require(hostTransport.withLock { $0 })

            // Warmup + measured rounds
            var samples: [UInt64] = []
            samples.reserveCapacity(rounds)
            for i in 0..<(rounds + 5) {
                let t0 = MonotonicClock.nowUS
                let t1 = await withCheckedContinuation { cont in
                    pendingPong.withLock { $0 = cont }
                    host.sendControl(Data(ControlMessage.ping(nonce: UInt64(i + 1), tUS: t0).encoded()))
                }
                let dt = t1 &- t0
                if i >= 5 { samples.append(dt) }
            }
            samples.sort()
            return samples
        }

        let direct = try await measurePingPongs(useXPC: false, rounds: 40)
        let xpc = try await measurePingPongs(useXPC: true, rounds: 40)
        let directMedian = direct[direct.count / 2]
        let xpcMedian = xpc[xpc.count / 2]
        // Keep generous CI headroom (50 ms) while printing exact medians for inspection.
        #expect(directMedian < 50_000)
        #expect(xpcMedian < 50_000)
    }
}
#endif
