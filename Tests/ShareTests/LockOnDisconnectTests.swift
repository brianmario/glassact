import Foundation
import GlassActCore
@testable import GlassActShare
import GlassActTestSupport
import GlassActTransport
import Testing

/// Lock Screen When Viewer Leaves (§13), across Host restarts. The screen here is a
/// stand-in: these tests never lock the Mac they run on.
@Suite("LockOnDisconnect")
@MainActor
struct LockOnDisconnectTests {
    private final class FakeMac: @unchecked Sendable {
        private struct State {
            var locked: Bool
            var locks = 0
            var login = "boot/1"
            var now = Date(timeIntervalSince1970: 1_800_000_000)
        }
        private let lock = NSLock()
        private var state: State

        init(locked: Bool) { state = State(locked: locked) }

        var locked: Bool {
            get { lock.withLock { state.locked } }
            set { lock.withLock { state.locked = newValue } }
        }
        var locks: Int { lock.withLock { state.locks } }
        func newLogin() { lock.withLock { state.login = "boot/2" } }
        func pass(_ seconds: TimeInterval) { lock.withLock { state.now += seconds } }

        var screenLock: HostScreenLock {
            HostScreenLock(
                reading: { self.locked },
                lock: { _, done in
                    self.lock.withLock {
                        self.state.locked = true
                        self.state.locks += 1
                    }
                    done(true)
                },
                loginSession: { self.lock.withLock { self.state.login } },
                now: { self.lock.withLock { self.state.now } }
            )
        }
    }

    private final class Box: @unchecked Sendable {
        private let lock = NSLock()
        private var count: Int
        init(_ count: Int) { self.count = count }
        var value: Int { lock.withLock { count } }
        func add() { lock.withLock { count += 1 } }
    }

    /// One Host process: a new one on the same data directory is a relaunch.
    @MainActor
    private final class Host {
        let server: HostShareServer
        private let listener: InProcHostListener
        private var links: [InProcLink] = []

        init(_ mac: FakeMac, _ dir: URL, lockOnDisconnect: Bool = true) async {
            var options = HostShareServer.Options(
                videoEncoders: .tileOnly,
                capabilities: [.lockOnDisconnect, .screenLockObservation, .agentControl],
                dataDirectory: dir,
                viewerLogsDirectory: dir.appendingPathComponent("logs"),
                lockOnDisconnect: lockOnDisconnect,
                lockGraceSeconds: 1,
                startCaptureOnConnect: false,
                requireScreenRecordingPreflight: false,
                agentPolicyStore: InMemoryAgentPolicyStore()
            )
            options.screenLock = mac.screenLock
            let listener = InProcHostListener()
            self.listener = listener
            server = HostShareServer(options: options) { listener }
            server.startListening()
            let server = server
            #expect(await until { server.phase == .listening })
        }

        func connect(agent: Bool = false) async {
            server.admitReadyPeer = { _ in .init(isAgent: agent) }
            let connected = Box(0)
            server.onStatus = { if $0 == "viewer connected" || $0 == "agent connected" { connected.add() } }
            let link = InProcLink()
            links.append(link)
            listener.accept(link: link, peer: .init(fingerprint: "aabbccddeeff0011", commonName: "glassact-viewer"),
                            autoEstablishOnStart: true)
            #expect(await until { connected.value == 1 && self.server.hasViewer })
        }

        func viewerLeaves() async {
            listener.currentTransport?.cancel()
            #expect(await until { !self.server.hasViewer })
        }
    }

    private static func until(_ seconds: Double = 5, _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    private func withDirectory(_ body: (URL) async throws -> Void) async rethrows {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("glassact-lock-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try await body(dir)
    }

    private func owed(_ dir: URL) -> Bool { LockDebtStore(dataDirectory: dir).load() != nil }

    private func staysUnlocked(_ mac: FakeMac) async -> Bool {
        try? await Task.sleep(for: .milliseconds(1800)) // past the 1 s grace
        return mac.locks == 0
    }

    @Test func locksWhenTheViewerLeavesOnlyIfItFoundTheScreenLocked() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            #expect(owed(dir))
            mac.locked = false
            await host.viewerLeaves()
            #expect(await Self.until { mac.locks == 1 })
            #expect(await Self.until { !owed(dir) })

            mac.locked = false
            await host.connect()
            #expect(!owed(dir))
            await host.viewerLeaves()
            try? await Task.sleep(for: .milliseconds(1800))
            #expect(mac.locks == 1)
            host.server.stop()
        }
    }

    /// The report: an update installed through the session restarts the Host, the viewer
    /// reconnects to a screen it unlocked itself, and leaving must still lock. Twice in a
    /// row, as happened.
    @Test func hostRestartsMidSessionStillLockWhenTheViewerLeaves() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            var host = await Host(mac, dir)
            await host.connect()
            mac.locked = false
            for _ in 0..<2 {
                host.server.stop()
                #expect(owed(dir))
                host = await Host(mac, dir)
                await host.connect()
            }
            #expect(await staysUnlocked(mac), "locked under a viewer that had reconnected")
            await host.viewerLeaves()
            #expect(await Self.until { mac.locks == 1 })
            host.server.stop()
        }
    }

    @Test func locksAfterTheGraceIfNobodyReconnectsToTheNewHost() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let old = await Host(mac, dir)
            await old.connect()
            mac.locked = false
            // (no stop(): a crash leaves only what was written when the viewer arrived)
            let new = await Host(mac, dir)
            #expect(await Self.until { mac.locks == 1 })
            #expect(await Self.until { !owed(dir) })
            old.server.stop()
            new.server.stop()
        }
    }

    @Test func aQuitDuringTheGraceKeepsTheLockOwed() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let old = await Host(mac, dir)
            await old.connect()
            mac.locked = false
            await old.viewerLeaves()
            old.server.stop()
            #expect(mac.locks == 0)
            let new = await Host(mac, dir)
            #expect(await Self.until { mac.locks == 1 })
            new.server.stop()
        }
    }

    @Test func anOldRecordOrANewLoginDoesNotLock() async {
        for change in [{ (mac: FakeMac) in mac.pass(LockDebt.maxAge + 1) }, { $0.newLogin() }] {
            await withDirectory { dir in
                let mac = FakeMac(locked: true)
                let old = await Host(mac, dir)
                await old.connect()
                mac.locked = false
                old.server.stop()
                change(mac)
                let new = await Host(mac, dir)
                #expect(!owed(dir))
                #expect(await staysUnlocked(mac))
                new.server.stop()
            }
        }
    }

    @Test func aLongSessionKeepsItsRecordFresh() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            let first = LockDebtStore(dataDirectory: dir).load()
            mac.pass(3600)
            host.server.checkCaptureHealth()
            let later = LockDebtStore(dataDirectory: dir).load()
            #expect(later != nil && later != first)
            host.server.stop()
        }
    }

    @Test func endingItFromTheHostTurningItOffOrAnAgentOwesNothing() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            host.server.lockOnDisconnect = false
            #expect(!owed(dir))
            host.server.lockOnDisconnect = true
            #expect(owed(dir))
            mac.locked = false
            host.server.disconnectViewer()
            host.server.stop() // before the transport has closed
            #expect(!owed(dir))

            mac.locked = true
            let agentHost = await Host(mac, dir)
            await agentHost.connect(agent: true)
            #expect(!owed(dir))
            agentHost.server.stop()
            #expect(!owed(dir))
        }
    }

    @Test func aReconnectWithinTheGraceKeepsTheLockOwed() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            mac.locked = false
            await host.viewerLeaves()
            await host.connect()
            #expect(owed(dir))
            #expect(await staysUnlocked(mac))
            await host.viewerLeaves()
            #expect(await Self.until { mac.locks == 1 })
            host.server.stop()
        }
    }

    @Test func anAgentConnectingInTheGraceDoesNotForgetTheLock() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let old = await Host(mac, dir)
            await old.connect()
            mac.locked = false
            old.server.stop()
            let new = await Host(mac, dir)
            await new.connect(agent: true)
            #expect(owed(dir))
            #expect(await staysUnlocked(mac), "locked under an agent at work")
            await new.viewerLeaves()
            #expect(await Self.until { mac.locks == 1 })
            new.server.stop()
        }
    }

    /// Someone at the Mac locks it and signs in again during the grace: it's theirs now.
    @Test func aLockByAnyoneInTheGraceSettlesIt() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let old = await Host(mac, dir)
            await old.connect()
            mac.locked = false
            old.server.stop()
            let new = await Host(mac, dir)
            mac.locked = true
            new.server.checkCaptureHealth()
            #expect(!owed(dir))
            mac.locked = false
            new.server.checkCaptureHealth()
            #expect(await staysUnlocked(mac))
            new.server.stop()
        }
    }

    @Test func quittingAfterALongSessionKeepsTheLockOwed() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let old = await Host(mac, dir)
            await old.connect()
            mac.locked = false
            mac.pass(3600)
            old.server.stop()
            let new = await Host(mac, dir)
            #expect(await Self.until { mac.locks == 1 })
            new.server.stop()
        }
    }

    @Test func leavingAScreenThatIsLockedOwesNothingMore() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            await host.viewerLeaves()
            #expect(await Self.until { !owed(dir) })
            mac.locked = false // someone signs in at the Mac during the grace
            #expect(await staysUnlocked(mac))
            host.server.stop()
        }
    }

    @Test func aSessionTheHostCouldNotGoOnWithStillLocks() async {
        await withDirectory { dir in
            let mac = FakeMac(locked: true)
            let host = await Host(mac, dir)
            await host.connect()
            mac.locked = false
            host.server.endViewerSession(status: "capture failed")
            #expect(await Self.until { mac.locks == 1 })
            host.server.stop()
        }
    }
}
