import Darwin
import Foundation
import GlassActSync
import GlassActTestSupport
import Testing
@testable import GlassActTransport

/// A Host answers from the address it was reached on (§6). A Mac on Ethernet and Wi-Fi in one
/// subnet otherwise answers both from one of them, and the Viewer's connected socket drops what
/// comes from the other. One machine shows the same thing: a client bound to loopback that dials
/// another of its own addresses is answered from loopback unless the listener names the source.
private enum Endpoint {
    static func v4(_ address: in_addr, port: UInt16 = 0) -> UDPAddress {
        var sin = sockaddr_in()
        sin.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        sin.sin_family = sa_family_t(AF_INET)
        sin.sin_port = port.bigEndian
        sin.sin_addr = address
        return UDPAddress(sin)
    }

    static func v6(_ literal: String, scope: String? = nil, port: UInt16 = 0) -> UDPAddress {
        var sin6 = sockaddr_in6()
        sin6.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
        sin6.sin6_family = sa_family_t(AF_INET6)
        sin6.sin6_port = port.bigEndian
        inet_pton(AF_INET6, literal, &sin6.sin6_addr)
        if let scope { sin6.sin6_scope_id = if_nametoindex(scope) }
        return UDPAddress(sin6)
    }

    static let loopbackV4 = in_addr(s_addr: INADDR_LOOPBACK.bigEndian)

    /// An IPv4 address of this Mac's that isn't loopback or a tunnel's, if it has one.
    static let otherV4: in_addr? = {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0 else { return nil }
        defer { freeifaddrs(list) }
        var next = list
        while let entry = next {
            next = entry.pointee.ifa_next
            let flags = Int32(entry.pointee.ifa_flags)
            guard flags & (IFF_LOOPBACK | IFF_POINTOPOINT) == 0, flags & IFF_UP != 0,
                  let sa = entry.pointee.ifa_addr, Int32(sa.pointee.sa_family) == AF_INET else { continue }
            return UnsafeRawPointer(sa).loadUnaligned(as: sockaddr_in.self).sin_addr
        }
        return nil
    }()

    /// A socket bound to `source` and connected to `destination`, like a Viewer's.
    static func connected(from source: UDPAddress, to destination: UDPAddress) throws -> Int32 {
        let fd = socket(Int32(destination.family), SOCK_DGRAM, 0)
        try #require(fd >= 0)
        try #require(source.withSockaddr { bind(fd, $0, $1) } == 0)
        try #require(destination.withSockaddr { connect(fd, $0, $1) } == 0)
        return fd
    }
}

private extension UDPAddress {
    init<T>(_ address: T) {
        var storage = sockaddr_storage()
        withUnsafeMutableBytes(of: &storage) { dst in
            withUnsafeBytes(of: address) { dst.copyMemory(from: $0) }
        }
        self.init(storage: storage, length: socklen_t(MemoryLayout<T>.size))
    }

    func withSockaddr<R>(_ body: (UnsafePointer<sockaddr>, socklen_t) -> R) -> R {
        withUnsafePointer(to: storage) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { body($0, length) }
        }
    }
}

@Suite(.serialized) struct ListenerReplySourceTests {
    /// Sends one packet to a `UDPSocket` listener that echoes it, and returns what the
    /// connected client receives within a second.
    private func echo(
        from source: UDPAddress, to destination: (UInt16) -> UDPAddress, replyFrom: UDPLocalAddress? = nil
    ) throws -> [UInt8] {
        let queue = DispatchQueue(label: "test.listener")
        let listener = try UDPSocket.listen(port: 0, queue: queue)
        listener.onServerPacket = { [unowned listener] bytes, count, from, fromLen, local, _ in
            var peer = UDPAddress(storage: from.pointee, length: fromLen)
            listener.send(bytes, count: count, toAddress: &peer, from: replyFrom ?? local)
        }
        queue.sync { listener.start() }
        defer { queue.sync { listener.cancel() } }

        let fd = try Endpoint.connected(from: source, to: destination(listener.boundPort))
        defer { close(fd) }
        var timeout = timeval(tv_sec: 1, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        try #require(send(fd, [1, 2, 3] as [UInt8], 3, 0) == 3)
        var buffer = [UInt8](repeating: 0, count: 16)
        let count = recv(fd, &buffer, buffer.count, 0)
        if count < 0 { Issue.record("recv: \(String(cString: strerror(errno)))") }
        return Array(buffer.prefix(max(0, count)))
    }

    @Test func answersFromTheIPv6AddressItWasReachedOn() throws {
        let reply = try echo(
            from: Endpoint.v6("::1"), to: { Endpoint.v6("fe80::1", scope: "lo0", port: $0) })
        #expect(reply == [1, 2, 3])
    }

    @Test(.enabled(if: Endpoint.otherV4 != nil, "needs a non-loopback IPv4 address"))
    func answersFromTheIPv4AddressItWasReachedOn() throws {
        let other = try #require(Endpoint.otherV4)
        let reply = try echo(
            from: Endpoint.v4(Endpoint.loopbackV4), to: { Endpoint.v4(other, port: $0) })
        #expect(reply == [1, 2, 3])
    }

    /// An address the system refuses as a source must not silence the Host.
    @Test func fallsBackWhenTheSourceIsRefused() throws {
        var gone = in6_addr()
        inet_pton(AF_INET6, "fe80::dead", &gone)
        let reply = try echo(
            from: Endpoint.v6("::1"), to: { Endpoint.v6("::1", port: $0) },
            replyFrom: UDPLocalAddress(address: gone))
        #expect(reply == [1, 2, 3])
    }
}

/// Carries one QUIC client on loopback to a server at a chosen address, which can change
/// mid-session as when a Viewer migrates to another of the Host's addresses.
private final class AddressRelay: @unchecked Sendable {
    private let queue = DispatchQueue(label: "test.address-relay")
    private let inbound: UDPSocket
    private var outbound: UDPSocketPump?
    private var client: UDPAddress?

    var port: UInt16 { inbound.boundPort }

    init(from source: UDPAddress, to destination: UDPAddress) throws {
        inbound = try UDPSocket.listen(port: 0, queue: queue)
        inbound.onServerPacket = { [unowned self] bytes, count, from, fromLen, _, _ in
            client = UDPAddress(storage: from.pointee, length: fromLen)
            outbound?.send(bytes, count: count)
        }
        try retarget(from: source, to: destination)
        queue.sync { inbound.start() }
    }

    func retarget(from source: UDPAddress, to destination: UDPAddress) throws {
        let fd = try Endpoint.connected(from: source, to: destination)
        queue.sync {
            outbound?.cancel()
            outbound = UDPSocketPump(fd: fd, queue: queue) { [unowned self] bytes, count in
                guard var client else { return }
                inbound.send(bytes, count: count, toAddress: &client)
            }
        }
    }

    func cancel() {
        queue.sync {
            inbound.cancel()
            outbound?.cancel()
            outbound = nil
        }
    }
}

private final class UDPSocketPump {
    private let fd: Int32
    private let source: any DispatchSourceRead

    init(fd: Int32, queue: DispatchQueue, onPacket: @escaping (UnsafePointer<UInt8>, Int) -> Void) {
        self.fd = fd
        source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        source.setEventHandler {
            var buffer = [UInt8](repeating: 0, count: 2048)
            let count = recv(fd, &buffer, buffer.count, MSG_DONTWAIT)
            if count > 0 { onPacket(buffer, count) }
        }
        source.setCancelHandler { close(fd) }
        source.resume()
    }

    func send(_ bytes: UnsafePointer<UInt8>, count: Int) { _ = Darwin.send(fd, bytes, count, 0) }
    func cancel() { source.cancel() }
}

@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICReplySourceTests {
    /// The handshake completes on an address the system wouldn't answer from, and the session
    /// carries on when the client moves to another.
    @Test func sessionFollowsTheAddressTheClientDials() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let server = try QUICServer(port: 0, identity: identity, queue: DispatchQueue(label: "test.server"))
        defer { server.cancel() }
        let listening = DispatchSemaphore(value: 0)
        let hostReady = DispatchSemaphore(value: 0)
        let host = Mutex<QUICTransport?>(nil)
        server.onReady = { listening.signal() }
        server.onTransport = { transport in
            host.withLock { $0 = transport }
            transport.onState = { if $0 == .ready { hostReady.signal() } }
            transport.onControl = { [unowned transport] in transport.sendControl($0) }
            transport.start()
        }
        server.start()
        try #require(listening.wait(timeout: .now() + 5) == .success)
        let port = try #require(server.port)

        let relay = try AddressRelay(
            from: Endpoint.v6("::1"), to: Endpoint.v6("fe80::1", scope: "lo0", port: port))
        defer { relay.cancel() }
        let client = QUICTransport.connect(
            host: "127.0.0.1", port: relay.port, fingerprint: fingerprint,
            queue: DispatchQueue(label: "test.client"))
        defer { client.cancel() }
        let clientReady = DispatchSemaphore(value: 0)
        let arrived = DispatchSemaphore(value: 0)
        let received = Mutex(Data())
        client.onState = { if $0 == .ready { clientReady.signal() } }
        client.onControl = { data in
            received.withLock { $0.append(data) }
            arrived.signal()
        }
        client.start()
        try #require(clientReady.wait(timeout: .now() + 10) == .success)
        try #require(hostReady.wait(timeout: .now() + 10) == .success)

        host.withLock { $0 }?.sendControl(Data("a".utf8))
        #expect(arrived.wait(timeout: .now() + 5) == .success)

        try relay.retarget(from: Endpoint.v6("::1"), to: Endpoint.v6("::1", port: port))
        client.sendControl(Data("b".utf8))
        #expect(arrived.wait(timeout: .now() + 5) == .success)

        try relay.retarget(from: Endpoint.v6("::1"), to: Endpoint.v6("fe80::1", scope: "lo0", port: port))
        client.sendControl(Data("c".utf8))
        #expect(arrived.wait(timeout: .now() + 5) == .success)
        #expect(received.withLock { $0 } == Data("abc".utf8))
    }
}
