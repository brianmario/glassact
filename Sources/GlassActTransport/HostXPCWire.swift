#if os(macOS)
import Darwin
import Dispatch
import Foundation
import GlassActWire
import XPC

/// Wraps an `xpc_object_t` (connection, endpoint, or dictionary) for safe
/// capture across `@Sendable` closures on `libxpc` (which is thread-safe for
/// concurrent `xpc_connection_send_message*` calls and queue-confined elsewhere).
struct XPCBox: @unchecked Sendable {
    let raw: xpc_object_t
    init(_ raw: xpc_object_t) { self.raw = raw }
}

/// Flat C `libxpc` wire codec for the privileged Host app ↔ sandboxed network
/// XPC service boundary (§13, #35).
///
/// Security rules:
/// - Zero `NSKeyedArchiver` / `NSSecureCoding`: every message is a flat
///   `xpc_dictionary_t` carrying only primitive scalars, UTF-8 strings, and
///   raw byte buffers.
/// - Inbound control messages are parsed and validated inside the sandbox, then
///   re-checked on the privileged app side against an explicit Viewer→Host
///   allowlist and size/UTF-8/filename limits (defense in depth against a
///   compromised network process).
/// - Handshake signing requests carry only a 32-byte SHA-256 transcript hash;
///   the Host app prepends the fixed 98-byte RFC 8446 server `CertificateVerify`
///   context itself (`HostHandshakeSigner`).
enum HostXPCWire {
    /// Top-level XPC operation codes under key `"op"`.
    enum Op: UInt64 {
        // App → Service
        case startListener = 1
        case updateApproved = 2
        case resetSession = 3
        case stopListener = 4
        case sendControl = 5
        case sendDatagrams = 6
        case sendVideo = 7
        case setPaceRate = 8
        case revokeMedia = 9
        case closeSession = 10
        case cancelSession = 11
        case startSession = 12
        case sendAudio = 13
        case abortVideo = 14

        // Service → App
        case signHandshake = 100
        case signInRequest = 101
        case unapprovedPeer = 102
        case sessionAdopted = 103
        case sessionState = 104
        case inboundControl = 105
        case controlMalformed = 106
        case videoReset = 107
        case transportStats = 108
        case listenerFailed = 109
    }

    /// Explicit allowlist of Viewer→Host control message kinds allowed across XPC.
    enum InboundControlKind: UInt64 {
        case helloOK = 1
        case ack = 2
        case ping = 3
        case pong = 4
        case scrollAck = 5
        case pauseHint = 6
        case keyframeAck = 7
        case deltaNack = 8
        case resize = 9
        case clipboard = 10
        case quality = 11
        case input = 12
        case windowSelect = 13
        case displaySelect = 14
        case displaySnapshotRequest = 15
        case unlockType = 16
        case windowControl = 17
        case viewerLog = 18
        case textInput = 19
        case agentState = 20
        case uiTreeRequest = 21
        case viewerInfo = 22
        case syncRequest = 23
        case received = 24
        case viewerBye = 25
        case audioConfig = 26
        case audioFeedback = 27
        case diagnosticsBundle = 28
    }

    struct TransportStats: Equatable, Sendable {
        var videoDrainedBytes: UInt64 = 0
        var videoAckedBytes: UInt64 = 0
        var dgramDrainedBytes: UInt64 = 0
        var maxDatagramSize: Int = 1200
        var canAbortVideo: Bool = true
        var hasRTT: Bool = false
        var rttSmoothedUS: UInt64 = 0
        var rttMinUS: UInt64 = 0
    }

    // MARK: - Low-level XPC dictionary helpers

    @inline(__always)
    private static func cKey(_ key: StaticString) -> UnsafePointer<CChar> {
        UnsafeRawPointer(key.utf8Start).assumingMemoryBound(to: CChar.self)
    }

    static func makeMessage(_ op: Op) -> xpc_object_t {
        let dict = xpc_dictionary_create(nil, nil, 0)
        xpc_dictionary_set_uint64(dict, "op", op.rawValue)
        return dict
    }

    static func op(of dict: xpc_object_t) -> Op? {
        Op(rawValue: xpc_dictionary_get_uint64(dict, "op"))
    }

    static func setData(_ dict: xpc_object_t, _ key: StaticString, _ data: Data) {
        let k = cKey(key)
        if data.isEmpty {
            var empty: UInt8 = 0
            xpc_dictionary_set_data(dict, k, &empty, 0)
            return
        }
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            xpc_dictionary_set_data(dict, k, base, raw.count)
        }
    }

    static func setBytes(_ dict: xpc_object_t, _ key: StaticString, _ bytes: [UInt8]) {
        let k = cKey(key)
        if bytes.isEmpty {
            var empty: UInt8 = 0
            xpc_dictionary_set_data(dict, k, &empty, 0)
            return
        }
        bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            xpc_dictionary_set_data(dict, k, base, raw.count)
        }
    }

    static func setString(_ dict: xpc_object_t, _ key: StaticString, _ value: String) {
        let k = cKey(key)
        value.withCString { cstr in
            xpc_dictionary_set_string(dict, k, cstr)
        }
    }

    static func getString(_ dict: xpc_object_t, _ key: StaticString) -> String? {
        guard let cstr = xpc_dictionary_get_string(dict, cKey(key)) else { return nil }
        return String(cString: cstr)
    }

    static func getData(_ dict: xpc_object_t, _ key: StaticString) -> Data? {
        let k = cKey(key)
        var len = 0
        guard let ptr = xpc_dictionary_get_data(dict, k, &len) else {
            // An empty data field stored via xpc_dictionary_set_data(..., 0) may return non-nil or nil with len == 0.
            if xpc_dictionary_get_value(dict, k) != nil, len == 0 {
                return Data()
            }
            return nil
        }
        return Data(bytes: ptr, count: len)
    }

    static func getBytes(_ dict: xpc_object_t, _ key: StaticString, maxBytes: Int) -> [UInt8]? {
        let k = cKey(key)
        var len = 0
        guard let ptr = xpc_dictionary_get_data(dict, k, &len) else {
            if xpc_dictionary_get_value(dict, k) != nil, len == 0 {
                return []
            }
            return nil
        }
        guard len <= maxBytes else { return nil }
        return Array(UnsafeBufferPointer(start: ptr.assumingMemoryBound(to: UInt8.self), count: len))
    }

    // MARK: - Transport state & stats

    static func encodeState(_ state: TransportState) -> UInt64 {
        switch state {
        case .connecting: 0
        case .ready: 1
        case .failed: 2
        case .cancelled: 3
        }
    }

    static func decodeState(_ raw: UInt64) -> TransportState? {
        switch raw {
        case 0: .connecting
        case 1: .ready
        case 2: .failed
        case 3: .cancelled
        default: nil
        }
    }

    static func writeStats(_ stats: TransportStats, to dict: xpc_object_t) {
        xpc_dictionary_set_bool(dict, "hasStats", true)
        xpc_dictionary_set_uint64(dict, "vDrained", stats.videoDrainedBytes)
        xpc_dictionary_set_uint64(dict, "vAcked", stats.videoAckedBytes)
        xpc_dictionary_set_uint64(dict, "dDrained", stats.dgramDrainedBytes)
        xpc_dictionary_set_uint64(dict, "maxDgram", UInt64(max(0, stats.maxDatagramSize)))
        xpc_dictionary_set_bool(dict, "canAbortV", stats.canAbortVideo)
        xpc_dictionary_set_bool(dict, "hasRTT", stats.hasRTT)
        if stats.hasRTT {
            xpc_dictionary_set_uint64(dict, "rttS", stats.rttSmoothedUS)
            xpc_dictionary_set_uint64(dict, "rttM", stats.rttMinUS)
        }
    }

    static func readStats(from dict: xpc_object_t) -> TransportStats? {
        guard xpc_dictionary_get_bool(dict, "hasStats") else { return nil }
        let maxD = Int(min(UInt64(65535), xpc_dictionary_get_uint64(dict, "maxDgram")))
        let hasRTT = xpc_dictionary_get_bool(dict, "hasRTT")
        let vDrained = xpc_dictionary_get_uint64(dict, "vDrained")
        let vAcked = xpc_dictionary_get_value(dict, "vAcked") != nil
            ? xpc_dictionary_get_uint64(dict, "vAcked")
            : vDrained
        let canAbort = xpc_dictionary_get_value(dict, "canAbortV") != nil
            ? xpc_dictionary_get_bool(dict, "canAbortV")
            : true
        return TransportStats(
            videoDrainedBytes: vDrained,
            videoAckedBytes: vAcked,
            dgramDrainedBytes: xpc_dictionary_get_uint64(dict, "dDrained"),
            maxDatagramSize: maxD > 0 ? maxD : 1200,
            canAbortVideo: canAbort,
            hasRTT: hasRTT,
            rttSmoothedUS: hasRTT ? xpc_dictionary_get_uint64(dict, "rttS") : 0,
            rttMinUS: hasRTT ? xpc_dictionary_get_uint64(dict, "rttM") : 0
        )
    }

    // MARK: - Approved fingerprints allowlist

    static func encodeFingerprints(_ fingerprints: Set<String>) -> Data {
        guard !fingerprints.isEmpty else { return Data() }
        let joined = fingerprints.map { QUICIdentity.normalize($0) }.filter { !$0.isEmpty }.joined(separator: "\n")
        return Data(joined.utf8)
    }

    static func decodeFingerprints(_ data: Data) -> Set<String> {
        guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return [] }
        var out: Set<String> = []
        for line in text.split(separator: "\n") {
            let norm = QUICIdentity.normalize(String(line))
            if !norm.isEmpty { out.insert(norm) }
        }
        return out
    }

    // MARK: - Batched datagrams (App → Service)

    /// Packs a whole tick's datagram batch into one XPC message:
    /// `"lens"` = packed little-endian `UInt16` lengths, `"data"` = concatenated bytes.
    /// Single-copy into a `dispatch_data_t` (no zero-fill, no second copy in `libxpc`).
    static func makeDatagramBatchMessage(sessionID: UInt64, batch: [Data]) -> (message: xpc_object_t, totalBytes: Int) {
        let msg = makeMessage(.sendDatagrams)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        var total = 0
        var count = 0
        for d in batch where d.count <= Int(UInt16.max) {
            total += d.count
            count += 1
        }
        if count == 0 {
            var empty: UInt8 = 0
            xpc_dictionary_set_data(msg, "lens", &empty, 0)
            xpc_dictionary_set_data(msg, "data", &empty, 0)
            return (msg, 0)
        }

        let rawPayload: UnsafeMutableRawPointer? = total > 0 ? malloc(total) : nil

        withUnsafeTemporaryAllocation(of: UInt8.self, capacity: count * 2) { lengths in
            var lenIdx = 0
            var offset = 0
            for d in batch where d.count <= Int(UInt16.max) {
                let n = UInt16(d.count)
                lengths[lenIdx] = UInt8(n & 0xFF)
                lengths[lenIdx + 1] = UInt8(n >> 8)
                lenIdx += 2
                if !d.isEmpty, let dst = rawPayload {
                    d.withUnsafeBytes { src in
                        if let s = src.baseAddress {
                            memcpy(dst.advanced(by: offset), s, d.count)
                        }
                    }
                    offset += d.count
                }
            }
            if let base = lengths.baseAddress {
                xpc_dictionary_set_data(msg, "lens", base, count * 2)
            }
        }

        if let rawPayload {
            let dd = DispatchData(
                bytesNoCopy: UnsafeRawBufferPointer(start: rawPayload, count: total),
                deallocator: .free
            )
            let xpcData = xpc_data_create_with_dispatch_data(dd as __DispatchData)
            xpc_dictionary_set_value(msg, "data", xpcData)
        } else {
            var empty: UInt8 = 0
            xpc_dictionary_set_data(msg, "data", &empty, 0)
        }
        return (msg, total)
    }

    static func decodeDatagramBatch(from dict: xpc_object_t) -> [Data]? {
        var lensLen = 0
        let lensPtr = xpc_dictionary_get_data(dict, "lens", &lensLen)
        guard lensLen % 2 == 0 else { return nil }
        let count = lensLen / 2
        if count == 0 { return [] }
        guard let lensPtr else { return nil }

        var dataLen = 0
        let dataPtr = xpc_dictionary_get_data(dict, "data", &dataLen)
        let lensBuf = UnsafeBufferPointer(start: lensPtr.assumingMemoryBound(to: UInt8.self), count: lensLen)
        let storage: Data
        if dataLen == 0 {
            storage = Data()
        } else if let dataPtr {
            storage = Data(bytes: dataPtr, count: dataLen)
        } else {
            return nil
        }

        var batch: [Data] = []
        batch.reserveCapacity(count)
        var offset = 0
        for i in 0..<count {
            let n = Int(lensBuf[i * 2]) | (Int(lensBuf[i * 2 + 1]) << 8)
            guard offset + n <= dataLen else { return nil }
            if n == 0 {
                batch.append(Data())
            } else {
                batch.append(storage[offset ..< offset + n])
            }
            offset += n
        }
        guard offset == dataLen else { return nil }
        return batch
    }

    // MARK: - Sign-in exchange (Service → App)

    static func makeSignInRequestMessage(
        _ request: SignInRequest,
        peer: QUICTransport.PeerCertificate,
        address: String
    ) -> xpc_object_t {
        let msg = makeMessage(.signInRequest)
        xpc_dictionary_set_uint64(msg, "sOp", UInt64(request.op.rawValue))
        setString(msg, "user", request.user)
        setString(msg, "pwd", request.password)
        setString(msg, "dev", request.device)
        setString(msg, "fp", peer.fingerprint)
        setString(msg, "cn", peer.commonName)
        setString(msg, "addr", address)
        return msg
    }

    static func decodeSignInRequest(from dict: xpc_object_t)
        -> (request: SignInRequest, peer: QUICTransport.PeerCertificate, address: String)?
    {
        let rawOp = xpc_dictionary_get_uint64(dict, "sOp")
        guard rawOp <= UInt64(UInt8.max), let op = SignInRequest.Op(rawValue: UInt8(rawOp)),
              let user = getString(dict, "user"), user.utf8.count <= SignInRequest.maxUserBytes,
              let password = getString(dict, "pwd"), password.utf8.count <= SignInRequest.maxPasswordBytes,
              let device = getString(dict, "dev"), device.utf8.count <= SignInRequest.maxDeviceBytes,
              let fp = getString(dict, "fp"), !fp.isEmpty, fp.utf8.count <= 128,
              let cn = getString(dict, "cn"), cn.utf8.count <= 128,
              let addr = getString(dict, "addr"), addr.utf8.count <= 128
        else { return nil }
        return (
            SignInRequest(op: op, user: user, password: password, device: device),
            QUICTransport.PeerCertificate(fingerprint: fp, commonName: cn),
            addr
        )
    }

    static func writeSignInReply(
        _ response: SignInResponse,
        approvedFingerprint: String?,
        to reply: xpc_object_t
    ) {
        xpc_dictionary_set_uint64(reply, "status", UInt64(response.status.rawValue))
        xpc_dictionary_set_uint64(reply, "retry", UInt64(response.retryAfterSeconds))
        if let approvedFingerprint, !approvedFingerprint.isEmpty {
            setString(reply, "approvedFP", approvedFingerprint)
        }
    }

    static func decodeSignInReply(from reply: xpc_object_t)
        -> (response: SignInResponse, approvedFingerprint: String?)?
    {
        let rawStatus = xpc_dictionary_get_uint64(reply, "status")
        let rawRetry = xpc_dictionary_get_uint64(reply, "retry")
        guard rawStatus <= UInt64(UInt8.max),
              let status = SignInResponse.Status(rawValue: UInt8(rawStatus)),
              rawRetry <= UInt64(UInt16.max)
        else { return nil }
        return (SignInResponse(status, retryAfterSeconds: UInt16(rawRetry)), getString(reply, "approvedFP"))
    }

    // MARK: - Validated inbound control messages (Service → App)

    /// Encodes a sandbox-parsed `ControlMessage` into a typed flat XPC message.
    /// Returns `nil` for any Host-originated message type (explicit Viewer→Host allowlist).
    /// Wipes `SecretBytes` in place after copying `.unlockType` into the XPC message.
    static func makeInboundControlMessage(
        sessionID: UInt64,
        message: ControlMessage,
        stats: TransportStats? = nil
    ) -> xpc_object_t? {
        let dict = makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(dict, "sid", sessionID)
        if let stats { writeStats(stats, to: dict) }

        switch message {
        case let .helloOK(ver, caps, geoMode, geoWidth, geoHeight, geoScale):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.helloOK.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(ver))
            xpc_dictionary_set_uint64(dict, "b", UInt64(caps))
            xpc_dictionary_set_uint64(dict, "c", UInt64(geoMode))
            xpc_dictionary_set_uint64(dict, "d", UInt64(geoWidth))
            xpc_dictionary_set_uint64(dict, "e", UInt64(geoHeight))
            xpc_dictionary_set_uint64(dict, "f", UInt64(geoScale))

        case let .ack(frameSeq, dgramCnt, bitmap):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.ack.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(frameSeq))
            xpc_dictionary_set_uint64(dict, "b", UInt64(dgramCnt))
            setBytes(dict, "bin", bitmap)

        case let .ping(nonce, tUS):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.ping.rawValue)
            xpc_dictionary_set_uint64(dict, "a", nonce)
            xpc_dictionary_set_uint64(dict, "b", tUS)

        case let .pong(nonce, tUS, recvTUS):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.pong.rawValue)
            xpc_dictionary_set_uint64(dict, "a", nonce)
            xpc_dictionary_set_uint64(dict, "b", tUS)
            xpc_dictionary_set_uint64(dict, "c", recvTUS)

        case let .scrollAck(frameSeq, skipped, digest):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.scrollAck.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(frameSeq))
            xpc_dictionary_set_uint64(dict, "b", digest)
            setBytes(dict, "bin", packU16s(skipped))

        case let .pauseHint(paused):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.pauseHint.rawValue)
            xpc_dictionary_set_bool(dict, "flag", paused)

        case let .keyframeAck(seq):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.keyframeAck.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(seq))

        case let .deltaNack(frameSeq, tiles):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.deltaNack.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(frameSeq))
            setBytes(dict, "bin", packU16s(tiles))

        case let .resize(mode, width, height, scale):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.resize.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(mode))
            xpc_dictionary_set_uint64(dict, "b", UInt64(width))
            xpc_dictionary_set_uint64(dict, "c", UInt64(height))
            xpc_dictionary_set_uint64(dict, "d", UInt64(scale))

        case let .clipboard(format, data):
            guard data.count <= ControlMessage.maxClipboardBytes else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.clipboard.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(format))
            setBytes(dict, "bin", data)

        case let .quality(scale, floor, pref):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.quality.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(scale))
            xpc_dictionary_set_uint64(dict, "b", UInt64(floor))
            xpc_dictionary_set_uint64(dict, "c", UInt64(pref))

        case let .input(kind, x, y, a, b):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.input.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(kind))
            xpc_dictionary_set_uint64(dict, "b", UInt64(x))
            xpc_dictionary_set_uint64(dict, "c", UInt64(y))
            xpc_dictionary_set_int64(dict, "ia", Int64(a))
            xpc_dictionary_set_int64(dict, "ib", Int64(b))

        case let .windowSelect(windowID):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.windowSelect.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(windowID))

        case let .displaySelect(displayID, placePointer, pointerX, pointerY):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.displaySelect.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(displayID))
            xpc_dictionary_set_bool(dict, "flag", placePointer)
            xpc_dictionary_set_int64(dict, "ia", Int64(pointerX))
            xpc_dictionary_set_int64(dict, "ib", Int64(pointerY))

        case let .displaySnapshotRequest(maxSide):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.displaySnapshotRequest.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(maxSide))

        case let .unlockType(password):
            guard (1...UnlockState.maxPasswordBytes).contains(password.count) else {
                password.wipe()
                return nil
            }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.unlockType.rawValue)
            password.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    xpc_dictionary_set_data(dict, "bin", base, raw.count)
                }
            }
            password.wipe()

        case let .windowControl(action, width, height):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.windowControl.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(action))
            xpc_dictionary_set_uint64(dict, "b", UInt64(width))
            xpc_dictionary_set_uint64(dict, "c", UInt64(height))

        case let .viewerLog(name, offset, total, data):
            guard ControlMessage.isSafeLogName(name),
                  total <= ControlMessage.maxViewerLogTotal,
                  data.count <= ControlMessage.maxViewerLogChunk
            else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.viewerLog.rawValue)
            setString(dict, "str", name)
            xpc_dictionary_set_uint64(dict, "a", UInt64(offset))
            xpc_dictionary_set_uint64(dict, "b", UInt64(total))
            setBytes(dict, "bin", data)

        case let .textInput(text):
            guard (1...ControlMessage.maxTextInputBytes).contains(text.utf8.count) else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.textInput.rawValue)
            setString(dict, "str", text)

        case let .agentState(active, label):
            guard label.utf8.count <= ControlMessage.maxAgentLabelBytes else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.agentState.rawValue)
            xpc_dictionary_set_bool(dict, "flag", active)
            setString(dict, "str", label)

        case let .uiTreeRequest(requestID, windowID, maxNodes):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.uiTreeRequest.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(requestID))
            xpc_dictionary_set_uint64(dict, "b", UInt64(windowID))
            xpc_dictionary_set_uint64(dict, "c", UInt64(maxNodes))

        case let .viewerInfo(name):
            guard (1...ControlMessage.maxViewerNameBytes).contains(name.utf8.count) else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.viewerInfo.rawValue)
            setString(dict, "str", name)

        case let .syncRequest(region, generation):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.syncRequest.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(region))
            xpc_dictionary_set_uint64(dict, "b", UInt64(generation))

        case let .received(bytes, tUS):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.received.rawValue)
            xpc_dictionary_set_uint64(dict, "a", bytes)
            xpc_dictionary_set_uint64(dict, "b", tUS)

        case let .viewerBye(reason):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.viewerBye.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(reason))

        case let .audioConfig(bitrateBPS, frameDuration, fecMode):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.audioConfig.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(bitrateBPS))
            xpc_dictionary_set_uint64(dict, "b", UInt64(frameDuration))
            xpc_dictionary_set_uint64(dict, "c", UInt64(fecMode))

        case let .audioFeedback(generation, lossPermille, unrecoveredPermille, jitterUS, playoutDelayUS):
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.audioFeedback.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(generation))
            xpc_dictionary_set_uint64(dict, "b", UInt64(lossPermille))
            xpc_dictionary_set_uint64(dict, "c", UInt64(unrecoveredPermille))
            xpc_dictionary_set_uint64(dict, "d", UInt64(jitterUS))
            xpc_dictionary_set_uint64(dict, "e", UInt64(playoutDelayUS))

        case let .diagnosticsBundle(requestID, files):
            guard files.count <= ControlMessage.maxDiagnosticsBundleFiles,
                  files.allSatisfy(ControlMessage.isSafeLogName)
            else { return nil }
            xpc_dictionary_set_uint64(dict, "k", InboundControlKind.diagnosticsBundle.rawValue)
            xpc_dictionary_set_uint64(dict, "a", UInt64(requestID))
            setString(dict, "str", files.joined(separator: "\n"))

        // Host-originated messages are strictly disallowed from Service → App.
        case .hello, .scroll, .cursorPos, .cursorImage, .windowList, .uiTree, .agentScope,
             .hostNotice, .hostDisplay, .displayList, .displaySelected, .displaySnapshot,
             .textFocus, .unlockState, .diagnosticsCollect, .diagnosticsResult, .hostEndpoints:
            return nil
        }

        return dict
    }

    /// Decodes and defense-in-depth validates an inbound control XPC dictionary
    /// on the privileged Host app side.
    static func decodeInboundControl(from dict: xpc_object_t) -> ControlMessage? {
        guard let kind = InboundControlKind(rawValue: xpc_dictionary_get_uint64(dict, "k")) else {
            return nil
        }
        switch kind {
        case .helloOK:
            let ver = xpc_dictionary_get_uint64(dict, "a")
            let caps = xpc_dictionary_get_uint64(dict, "b")
            let geoMode = xpc_dictionary_get_uint64(dict, "c")
            let geoW = xpc_dictionary_get_uint64(dict, "d")
            let geoH = xpc_dictionary_get_uint64(dict, "e")
            let geoS = xpc_dictionary_get_uint64(dict, "f")
            guard ver <= UInt64(UInt8.max), caps <= UInt64(UInt32.max),
                  geoMode <= UInt64(UInt8.max), geoW <= UInt64(UInt16.max),
                  geoH <= UInt64(UInt16.max), geoS <= UInt64(UInt8.max)
            else { return nil }
            return .helloOK(ver: UInt8(ver), caps: UInt32(caps), geoMode: UInt8(geoMode),
                            geoWidth: UInt16(geoW), geoHeight: UInt16(geoH), geoScale: UInt8(geoS))

        case .ack:
            let seq = xpc_dictionary_get_uint64(dict, "a")
            let cnt = xpc_dictionary_get_uint64(dict, "b")
            guard seq <= UInt64(UInt32.max), cnt <= UInt64(UInt16.max) else { return nil }
            let expectedBytes = (Int(cnt) + 7) / 8
            guard let bitmap = getBytes(dict, "bin", maxBytes: expectedBytes),
                  bitmap.count == expectedBytes
            else { return nil }
            return .ack(frameSeq: UInt32(seq), dgramCnt: UInt16(cnt), bitmap: bitmap)

        case .ping:
            return .ping(nonce: xpc_dictionary_get_uint64(dict, "a"),
                         tUS: xpc_dictionary_get_uint64(dict, "b"))

        case .pong:
            return .pong(nonce: xpc_dictionary_get_uint64(dict, "a"),
                         tUS: xpc_dictionary_get_uint64(dict, "b"),
                         recvTUS: xpc_dictionary_get_uint64(dict, "c"))

        case .scrollAck:
            let seq = xpc_dictionary_get_uint64(dict, "a")
            let digest = xpc_dictionary_get_uint64(dict, "b")
            guard seq <= UInt64(UInt32.max),
                  let raw = getBytes(dict, "bin", maxBytes: Int(ControlMessage.maxBodyLength)),
                  let skipped = unpackU16s(raw)
            else { return nil }
            return .scrollAck(frameSeq: UInt32(seq), skipped: skipped, digest: digest)

        case .pauseHint:
            return .pauseHint(paused: xpc_dictionary_get_bool(dict, "flag"))

        case .keyframeAck:
            let seq = xpc_dictionary_get_uint64(dict, "a")
            guard seq <= UInt64(UInt32.max) else { return nil }
            return .keyframeAck(seq: UInt32(seq))

        case .deltaNack:
            let seq = xpc_dictionary_get_uint64(dict, "a")
            guard seq <= UInt64(UInt32.max),
                  let raw = getBytes(dict, "bin", maxBytes: Int(ControlMessage.maxBodyLength)),
                  let tiles = unpackU16s(raw)
            else { return nil }
            return .deltaNack(frameSeq: UInt32(seq), tiles: tiles)

        case .resize:
            let mode = xpc_dictionary_get_uint64(dict, "a")
            let w = xpc_dictionary_get_uint64(dict, "b")
            let h = xpc_dictionary_get_uint64(dict, "c")
            let s = xpc_dictionary_get_uint64(dict, "d")
            guard mode <= UInt64(UInt8.max), w <= UInt64(UInt16.max),
                  h <= UInt64(UInt16.max), s <= UInt64(UInt8.max)
            else { return nil }
            return .resize(mode: UInt8(mode), width: UInt16(w), height: UInt16(h), scale: UInt8(s))

        case .clipboard:
            let fmt = xpc_dictionary_get_uint64(dict, "a")
            guard fmt <= UInt64(UInt8.max),
                  let bytes = getBytes(dict, "bin", maxBytes: ControlMessage.maxClipboardBytes)
            else { return nil }
            return .clipboard(format: UInt8(fmt), data: bytes)

        case .quality:
            let scale = xpc_dictionary_get_uint64(dict, "a")
            let floor = xpc_dictionary_get_uint64(dict, "b")
            let pref = xpc_dictionary_get_uint64(dict, "c")
            guard scale <= UInt64(UInt8.max), floor <= UInt64(UInt8.max), pref <= UInt64(UInt8.max) else {
                return nil
            }
            return .quality(presentedScalePct: UInt8(scale), floor: UInt8(floor), preferSharpness: UInt8(pref))

        case .input:
            let k = xpc_dictionary_get_uint64(dict, "a")
            let x = xpc_dictionary_get_uint64(dict, "b")
            let y = xpc_dictionary_get_uint64(dict, "c")
            let a = xpc_dictionary_get_int64(dict, "ia")
            let b = xpc_dictionary_get_int64(dict, "ib")
            guard k <= UInt64(UInt8.max), x <= UInt64(UInt16.max), y <= UInt64(UInt16.max),
                  a >= Int64(Int32.min), a <= Int64(Int32.max),
                  b >= Int64(Int32.min), b <= Int64(Int32.max)
            else { return nil }
            return .input(kind: UInt8(k), x: UInt16(x), y: UInt16(y), a: Int32(a), b: Int32(b))

        case .windowSelect:
            let id = xpc_dictionary_get_uint64(dict, "a")
            guard id <= UInt64(UInt32.max) else { return nil }
            return .windowSelect(windowID: UInt32(id))

        case .displaySelect:
            let id = xpc_dictionary_get_uint64(dict, "a")
            let place = xpc_dictionary_get_bool(dict, "flag")
            let px = xpc_dictionary_get_int64(dict, "ia")
            let py = xpc_dictionary_get_int64(dict, "ib")
            guard id <= UInt64(UInt32.max),
                  px >= Int64(Int32.min), px <= Int64(Int32.max),
                  py >= Int64(Int32.min), py <= Int64(Int32.max)
            else { return nil }
            return .displaySelect(displayID: UInt32(id), placePointer: place,
                                  pointerX: Int32(px), pointerY: Int32(py))

        case .displaySnapshotRequest:
            let maxSide = xpc_dictionary_get_uint64(dict, "a")
            guard maxSide <= UInt64(UInt16.max) else { return nil }
            return .displaySnapshotRequest(maxSide: UInt16(maxSide))

        case .unlockType:
            var len = 0
            guard let ptr = xpc_dictionary_get_data(dict, "bin", &len),
                  (1...UnlockState.maxPasswordBytes).contains(len)
            else { return nil }
            let secret = SecretBytes(copying: UnsafeRawBufferPointer(start: ptr, count: len))
            return .unlockType(password: secret)

        case .windowControl:
            let action = xpc_dictionary_get_uint64(dict, "a")
            let w = xpc_dictionary_get_uint64(dict, "b")
            let h = xpc_dictionary_get_uint64(dict, "c")
            guard action <= UInt64(UInt8.max), w <= UInt64(UInt16.max), h <= UInt64(UInt16.max) else {
                return nil
            }
            return .windowControl(action: UInt8(action), width: UInt16(w), height: UInt16(h))

        case .viewerLog:
            let offset = xpc_dictionary_get_uint64(dict, "a")
            let total = xpc_dictionary_get_uint64(dict, "b")
            guard let name = getString(dict, "str"), ControlMessage.isSafeLogName(name),
                  offset <= UInt64(UInt32.max), total <= UInt64(ControlMessage.maxViewerLogTotal),
                  let bytes = getBytes(dict, "bin", maxBytes: ControlMessage.maxViewerLogChunk)
            else { return nil }
            return .viewerLog(name: name, offset: UInt32(offset), total: UInt32(total), data: bytes)

        case .textInput:
            guard let text = getString(dict, "str"),
                  (1...ControlMessage.maxTextInputBytes).contains(text.utf8.count)
            else { return nil }
            return .textInput(text: text)

        case .agentState:
            let active = xpc_dictionary_get_bool(dict, "flag")
            guard let label = getString(dict, "str"),
                  label.utf8.count <= ControlMessage.maxAgentLabelBytes
            else { return nil }
            return .agentState(active: active, label: label)

        case .uiTreeRequest:
            let reqID = xpc_dictionary_get_uint64(dict, "a")
            let winID = xpc_dictionary_get_uint64(dict, "b")
            let maxNodes = xpc_dictionary_get_uint64(dict, "c")
            guard reqID <= UInt64(UInt32.max), winID <= UInt64(UInt32.max), maxNodes <= UInt64(UInt16.max) else {
                return nil
            }
            return .uiTreeRequest(requestID: UInt32(reqID), windowID: UInt32(winID), maxNodes: UInt16(maxNodes))

        case .viewerInfo:
            guard let name = getString(dict, "str"),
                  (1...ControlMessage.maxViewerNameBytes).contains(name.utf8.count)
            else { return nil }
            return .viewerInfo(name: name)

        case .syncRequest:
            let region = xpc_dictionary_get_uint64(dict, "a")
            let gen = xpc_dictionary_get_uint64(dict, "b")
            guard region <= UInt64(UInt8.max), gen <= UInt64(UInt32.max) else { return nil }
            return .syncRequest(region: UInt8(region), generation: UInt32(gen))

        case .received:
            return .received(bytes: xpc_dictionary_get_uint64(dict, "a"),
                             tUS: xpc_dictionary_get_uint64(dict, "b"))

        case .viewerBye:
            let reason = xpc_dictionary_get_uint64(dict, "a")
            guard reason <= UInt64(UInt8.max) else { return nil }
            return .viewerBye(reason: UInt8(reason))

        case .audioConfig:
            let bitrate = xpc_dictionary_get_uint64(dict, "a")
            let duration = xpc_dictionary_get_uint64(dict, "b")
            let fec = xpc_dictionary_get_uint64(dict, "c")
            guard bitrate <= UInt64(UInt32.max),
                  duration <= UInt64(UInt8.max),
                  fec <= UInt64(UInt8.max)
            else { return nil }
            return .audioConfig(bitrateBPS: UInt32(bitrate), frameDuration: UInt8(duration), fecMode: UInt8(fec))

        case .audioFeedback:
            let gen = xpc_dictionary_get_uint64(dict, "a")
            let loss = xpc_dictionary_get_uint64(dict, "b")
            let unrec = xpc_dictionary_get_uint64(dict, "c")
            let jitter = xpc_dictionary_get_uint64(dict, "d")
            let delay = xpc_dictionary_get_uint64(dict, "e")
            guard gen <= UInt64(UInt16.max),
                  loss <= 1_000,
                  unrec <= 1_000,
                  jitter <= UInt64(UInt32.max),
                  delay <= UInt64(UInt32.max)
            else { return nil }
            return .audioFeedback(generation: UInt16(gen), lossPermille: UInt16(loss),
                                  unrecoveredPermille: UInt16(unrec),
                                  jitterUS: UInt32(jitter), playoutDelayUS: UInt32(delay))

        case .diagnosticsBundle:
            let reqID = xpc_dictionary_get_uint64(dict, "a")
            guard reqID <= UInt64(UInt32.max),
                  let joined = getString(dict, "str")
            else { return nil }
            let files = joined.isEmpty ? [] : joined.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            guard files.count <= ControlMessage.maxDiagnosticsBundleFiles,
                  files.allSatisfy(ControlMessage.isSafeLogName)
            else { return nil }
            return .diagnosticsBundle(requestID: UInt32(reqID), files: files)
        }
    }

    private static func packU16s(_ values: [UInt16]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: values.count * 2)
        for (i, v) in values.enumerated() {
            out[i * 2] = UInt8(v & 0xFF)
            out[i * 2 + 1] = UInt8(v >> 8)
        }
        return out
    }

    private static func unpackU16s(_ bytes: [UInt8]) -> [UInt16]? {
        guard bytes.count % 2 == 0 else { return nil }
        let count = bytes.count / 2
        var out = [UInt16](repeating: 0, count: count)
        for i in 0..<count {
            out[i] = UInt16(bytes[i * 2]) | (UInt16(bytes[i * 2 + 1]) << 8)
        }
        return out
    }
}
#endif
