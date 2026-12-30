import CoreGraphics
public import Foundation
public import GlassActCore
public import GlassActTransport

/// Backing preference store for `AgentAccess` (`allowControl` and `timeLimitMinutes`).
///
/// The macOS Host app uses `UserDefaultsAgentPolicyStore`; embedders and tests
/// can supply `InMemoryAgentPolicyStore` or a custom store.
public protocol AgentPolicyStore: AnyObject, Sendable {
    var allowControl: Bool { get set }
    var timeLimitMinutes: Int { get set }
}

/// Default `AgentPolicyStore` backed by `UserDefaults`.
public final class UserDefaultsAgentPolicyStore: AgentPolicyStore, @unchecked Sendable {
    private let defaults: UserDefaults

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        defaults.register(defaults: [
            AgentAccess.allowControlKey: true,
            AgentAccess.timeLimitKey: 60,
        ])
    }

    public var allowControl: Bool {
        get { defaults.bool(forKey: AgentAccess.allowControlKey) }
        set { defaults.set(newValue, forKey: AgentAccess.allowControlKey) }
    }

    public var timeLimitMinutes: Int {
        get { defaults.integer(forKey: AgentAccess.timeLimitKey) }
        set { defaults.set(newValue, forKey: AgentAccess.timeLimitKey) }
    }
}

/// Thread-safe in-memory `AgentPolicyStore` for embedders and unit tests.
public final class InMemoryAgentPolicyStore: AgentPolicyStore, @unchecked Sendable {
    private let lock = NSLock()
    private var _allowControl: Bool
    private var _timeLimitMinutes: Int

    public init(allowControl: Bool = true, timeLimitMinutes: Int = 60) {
        _allowControl = allowControl
        _timeLimitMinutes = timeLimitMinutes
    }

    public var allowControl: Bool {
        get { lock.withLock { _allowControl } }
        set { lock.withLock { _allowControl = newValue } }
    }

    public var timeLimitMinutes: Int {
        get { lock.withLock { _timeLimitMinutes } }
        set { lock.withLock { _timeLimitMinutes = newValue } }
    }
}

/// What agents may do on this Mac, decided per input. An agent is either a
/// headless Glass Act agent (its certificate says so or its key was approved as
/// an agent) or the agent side of a person's viewer (its input arrives flagged
/// `InputFlags.agent`). Rules:
/// - a key approved View Only sends no input, clipboard or window changes;
/// - agent input needs Allow Agent Control on (Settings › Agents), the
///   session not paused, and the agent time limit not reached;
/// - the person at this Mac always wins: agent input waits while they're
///   using the mouse or keyboard;
/// - with no session loaded (before `beginSession`, after `endSession`), or
///   when a queued callback belongs to a different transport than the active
///   session, nothing is admitted.
///
/// Thread-safe (NSLock): decisions run on the engine queue; UI/menus read and
/// mutate it on main.
public final class AgentAccess: @unchecked Sendable {
    public static let allowControlKey = "glassact.host.agentControl"
    public static let timeLimitKey = "glassact.host.agentTimeLimitMinutes"
    /// Minutes; 0 = no limit.
    public static let timeLimitChoices = [0, 15, 60, 240]
    /// How long local mouse or keyboard use holds agents off.
    public static let humanGraceSeconds = 2.0

    public typealias Denial = HostSessionPolicy.Denial
    public typealias Snapshot = HostSessionPolicy.Snapshot

    /// Main thread (by default): something the menu or indicator shows changed.
    public var onChange: (() -> Void)?

    private let store: any AgentPolicyStore
    private let nowProvider: @Sendable () -> Date
    private let localHIDAge: @Sendable () -> TimeInterval
    private let uptimeProvider: @Sendable () -> TimeInterval
    private let notifyDispatcher: @Sendable (@escaping @Sendable () -> Void) -> Void
    private let lock = NSLock()
    private var policy = HostSessionPolicy()
    private var peer: QUICTransport.PeerCertificate?
    private var lastInjectUptime: TimeInterval = 0

    public init(
        store: any AgentPolicyStore = UserDefaultsAgentPolicyStore(),
        now: @escaping @Sendable () -> Date = Date.init,
        localHIDAge: @escaping @Sendable () -> TimeInterval = AgentAccess.secondsSinceLocalHIDEvent,
        uptime: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        notify: @escaping @Sendable (@escaping @Sendable () -> Void) -> Void = { DispatchQueue.main.async(execute: $0) }
    ) {
        self.store = store
        self.nowProvider = now
        self.localHIDAge = localHIDAge
        self.uptimeProvider = uptime
        self.notifyDispatcher = notify
    }

    public var allowControl: Bool {
        get { store.allowControl }
        set { store.allowControl = newValue; changed() }
    }

    public var timeLimitMinutes: Int {
        get { store.timeLimitMinutes }
        set { store.timeLimitMinutes = newValue; changed() }
    }

    public var snapshot: Snapshot {
        lock.withLock { policy.snapshot }
    }

    /// A viewer's session went live. Bound to `transportID` so queued work from
    /// any retiring transport is rejected immediately even before `encodeQueue`
    /// drains its teardown block.
    public func beginSession(transportID: ObjectIdentifier, peer: QUICTransport.PeerCertificate?,
                             viewOnly: Bool, isAgent: Bool? = nil) {
        let now = nowProvider()
        lock.withLock {
            self.peer = peer
            policy.begin(transportID: transportID, viewOnly: viewOnly,
                         isAgent: isAgent ?? (peer?.isAgent == true), now: now)
        }
        changed()
    }

    public func endSession(transportID: ObjectIdentifier? = nil) {
        let ended = lock.withLock { () -> Bool in
            let ok = policy.end(transportID: transportID)
            if ok { peer = nil }
            return ok
        }
        if ended { changed() }
    }

    public var sessionIsAgent: Bool { lock.withLock { policy.sessionAgent } }

    /// A headless agent, or a person's viewer while its agent drives.
    public var agentDriving: Bool { lock.withLock { policy.agentActive } }

    public func matches(transportID: ObjectIdentifier?) -> Bool {
        lock.withLock { policy.matches(transportID) }
    }

    public func isSessionAgent(for transportID: ObjectIdentifier) -> Bool {
        lock.withLock { policy.isSessionAgent(for: transportID) }
    }

    public func isAgentDriving(for transportID: ObjectIdentifier) -> Bool {
        lock.withLock { policy.isAgentDriving(for: transportID) }
    }

    /// AGENT_STATE from the viewer. Returns `(changed, accepted)`.
    @discardableResult
    public func agentState(transportID: ObjectIdentifier, active: Bool, label newLabel: String) -> (changed: Bool, accepted: Bool) {
        let now = nowProvider()
        let result = lock.withLock {
            policy.agentState(transportID: transportID, active: active, label: newLabel, now: now)
        }
        if result.accepted { changed() }
        return result
    }

    /// What to tell the viewer (AGENT_SCOPE).
    public func scope(transportID: ObjectIdentifier? = nil) -> (control: Bool, reason: String) {
        let allow = allowControl
        let limit = timeLimitMinutes
        let now = nowProvider()
        let result = lock.withLock {
            policy.scope(transportID: transportID, allowControl: allow, timeLimitMinutes: limit, now: now)
        }
        if result.expired { changed() }
        return (result.control, result.reason)
    }

    /// Admit one input for `transportID`. `agentInput`: flagged, or from an
    /// agent's key. Nil = go.
    public func admit(transportID: ObjectIdentifier, agentInput: Bool) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        let now = nowProvider()
        // Query WindowServer HID ages outside `lock` so `main` UI snapshots
        // never block on 8 WindowServer IPC calls per agent event.
        let humanAge: TimeInterval? = agentInput ? localHIDAge() : nil
        let (denial, expired) = lock.withLock { () -> (Denial?, Bool) in
            let lastOurs = lastInjectUptime
            let nowUptime = uptimeProvider()
            let result = policy.admit(transportID: transportID, agentInput: agentInput,
                                      allowControl: allow, timeLimitMinutes: limit,
                                      localHumanActive: {
                                          guard let since = humanAge else { return false }
                                          let sinceOurs = nowUptime - lastOurs
                                          return since < Self.humanGraceSeconds && since + 0.25 < sinceOurs
                                      },
                                      now: now)
            if result.denial == nil, agentInput {
                lastInjectUptime = nowUptime
            }
            return result
        }
        if expired { changed() }
        return denial
    }

    /// Whether this session may have this Mac's clipboard, display/window
    /// lists, snapshots, or display switches: not a View Only key, nor an agent
    /// whose control is off, paused or out of time.
    public func admitShare(transportID: ObjectIdentifier) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        let now = nowProvider()
        let (denial, expired) = lock.withLock {
            policy.admitShare(transportID: transportID, allowControl: allow, timeLimitMinutes: limit, now: now)
        }
        if expired { changed() }
        return denial
    }

    /// Reading the accessibility tree (UI_TREE_REQUEST): a View Only key may
    /// read the shared surface; an agent may not while its control is off,
    /// paused or out of time.
    public func admitRead(transportID: ObjectIdentifier) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        let now = nowProvider()
        let (denial, expired) = lock.withLock {
            policy.admitRead(transportID: transportID, allowControl: allow, timeLimitMinutes: limit, now: now)
        }
        if expired { changed() }
        return denial
    }

    /// The connected key's approval switched between control and view only.
    public func setViewOnly(_ viewOnly: Bool, for transportID: ObjectIdentifier? = nil) {
        let updated = lock.withLock { policy.setViewOnly(viewOnly, for: transportID) }
        if updated { changed() }
    }

    public func pause(_ reason: String) {
        lock.withLock { policy.pause(reason) }
        changed()
    }

    public func resume() {
        let now = nowProvider()
        lock.withLock { policy.resume(now: now) }
        changed()
    }

    /// Seconds since the most recent local HID mouse or keyboard event.
    public static func secondsSinceLocalHIDEvent() -> TimeInterval {
        let types: [CGEventType] = [.mouseMoved, .leftMouseDown, .rightMouseDown, .otherMouseDown,
                                    .leftMouseDragged, .keyDown, .flagsChanged, .scrollWheel]
        return types.map { CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) }.min() ?? .infinity
    }

    public static func describe(minutes: Int) -> String {
        HostSessionPolicy.describe(minutes: minutes)
    }

    private func changed() {
        notifyDispatcher { [weak self] in self?.onChange?() }
    }
}
