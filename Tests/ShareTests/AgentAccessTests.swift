import Foundation
import GlassActCore
import GlassActShare
import GlassActTransport
import Testing

/// `AgentAccess`: thread-safe policy wrapper, injectable store, local-human HID
/// grace vs self-injection, time-limit expiry, and transport binding.
@Suite struct AgentAccessTests {
    private final class DummyTransport {}

    private final class Box<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var _value: T
        init(_ value: T) { _value = value }
        var value: T {
            get { lock.withLock { _value } }
            set { lock.withLock { _value = newValue } }
        }
    }

    @Test func sessionBindingViewOnlyAgentStateAndPauseResume() {
        let store = InMemoryAgentPolicyStore(allowControl: true, timeLimitMinutes: 60)
        let changes = Box(0)
        let access = AgentAccess(
            store: store,
            localHIDAge: { .infinity },
            notify: { block in block() }
        )
        access.onChange = { changes.value += 1 }

        let t1 = DummyTransport()
        let t2 = DummyTransport()
        let id1 = ObjectIdentifier(t1)
        let id2 = ObjectIdentifier(t2)

        // No active session -> denied.
        #expect(access.admit(transportID: id1, agentInput: false) != nil)

        let peer = QUICTransport.PeerCertificate(fingerprint: "aa:bb", commonName: "viewer")
        access.beginSession(transportID: id1, peer: peer, viewOnly: false)
        #expect(access.matches(transportID: id1))
        #expect(!access.matches(transportID: id2))
        #expect(!access.sessionIsAgent)
        #expect(access.admit(transportID: id1, agentInput: false) == nil)
        #expect(access.admit(transportID: id2, agentInput: false) != nil)

        // Agent starts driving on the human viewer session.
        let started = access.agentState(transportID: id1, active: true, label: "claude")
        #expect(started.changed && started.accepted)
        #expect(access.isAgentDriving(for: id1))
        #expect(access.snapshot.label == "claude")

        // Stale transport cannot mutate agent state or end active session.
        let stale = access.agentState(transportID: id2, active: false, label: "other")
        #expect(!stale.accepted)
        access.endSession(transportID: id2)
        #expect(access.matches(transportID: id1))

        // Pause blocks agent input/read/share; resume restores them.
        access.pause("paused by user")
        #expect(access.admit(transportID: id1, agentInput: true) != nil)
        #expect(access.admitShare(transportID: id1) != nil)
        #expect(access.admitRead(transportID: id1) != nil)
        access.resume()
        #expect(access.admit(transportID: id1, agentInput: true) == nil)

        // View Only blocks input/share, while allowing non-agent read.
        access.agentState(transportID: id1, active: false, label: "")
        access.setViewOnly(true, for: id1)
        #expect(access.admit(transportID: id1, agentInput: false) != nil)
        #expect(access.admitShare(transportID: id1) != nil)
        #expect(access.admitRead(transportID: id1) == nil)

        access.endSession(transportID: id1)
        #expect(!access.matches(transportID: id1))
        #expect(changes.value > 0)
    }

    @Test func localHumanGraceHoldsOffAgentWithoutBlockingSelfInjection() {
        let store = InMemoryAgentPolicyStore(allowControl: true, timeLimitMinutes: 0)
        let hidAge = Box<TimeInterval>(0.5)
        let uptime = Box<TimeInterval>(100.0)
        let access = AgentAccess(
            store: store,
            localHIDAge: { hidAge.value },
            uptime: { uptime.value },
            notify: { $0() }
        )

        let t = DummyTransport()
        let tid = ObjectIdentifier(t)
        let agentPeer = QUICTransport.PeerCertificate(fingerprint: "aa:bb", commonName: "glassact-agent")
        access.beginSession(transportID: tid, peer: agentPeer, viewOnly: false)
        #expect(access.isSessionAgent(for: tid))

        // Recent local human HID event (0.5 s ago) while last agent inject was at 0 -> denied.
        #expect(access.admit(transportID: tid, agentInput: true) != nil)

        // Human idle (> 2 s) -> admitted and records lastInjectUptime = 100.0.
        hidAge.value = 5.0
        #expect(access.admit(transportID: tid, agentInput: true) == nil)

        // 0.1 s later, HID reports age 0.1 s (our own injected event!): since + 0.25 >= sinceOurs -> admitted!
        uptime.value = 100.1
        hidAge.value = 0.1
        #expect(access.admit(transportID: tid, agentInput: true) == nil)

        // 1.0 s later, a fresh local human event 0.2 s ago (0.2 + 0.25 < 1.0) -> denied!
        uptime.value = 101.1
        hidAge.value = 0.2
        #expect(access.admit(transportID: tid, agentInput: true) != nil)
    }

    @Test func timeLimitExpiryPausesAgentAndResumeResetsBudget() {
        let store = InMemoryAgentPolicyStore(allowControl: true, timeLimitMinutes: 15)
        let clock = Box(Date(timeIntervalSince1970: 1_700_000_000))
        let changes = Box(0)
        let access = AgentAccess(
            store: store,
            now: { clock.value },
            localHIDAge: { .infinity },
            notify: { $0() }
        )
        access.onChange = { changes.value += 1 }

        let t = DummyTransport()
        let tid = ObjectIdentifier(t)
        let agentPeer = QUICTransport.PeerCertificate(fingerprint: "aa:bb", commonName: "glassact-agent")
        access.beginSession(transportID: tid, peer: agentPeer, viewOnly: false)
        #expect(access.admit(transportID: tid, agentInput: true) == nil)

        let beforeExpiryChanges = changes.value
        clock.value = clock.value.addingTimeInterval(16 * 60)
        #expect(access.admit(transportID: tid, agentInput: true) != nil)
        #expect(access.snapshot.paused)
        #expect(changes.value > beforeExpiryChanges)

        access.resume()
        #expect(!access.snapshot.paused)
        #expect(access.admit(transportID: tid, agentInput: true) == nil)
    }
}
