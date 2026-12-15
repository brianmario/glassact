public import Foundation

/// Session-bound agent and View-Only policy (§13).
///
/// Bound to one delivering transport (`ObjectIdentifier`) so queued input or
/// async replies from a retiring session can never execute under a newly
/// adopted viewer's permissions — even if the retiring control block runs on
/// `encodeQueue` after `main` has switched sessions and before `encodeQueue`
/// has processed the teardown block.
public struct HostSessionPolicy: Sendable {
    public enum Denial: Equatable, Sendable {
        case noSession, viewOnly, controlOff, paused(String), humanActive

        public var reason: String {
            switch self {
            case .noSession: "the session isn't set up yet"
            case .viewOnly: "approved to watch only"
            case .controlOff: "agent control is switched off on this Mac"
            case let .paused(why): why
            case .humanActive: "the person at this Mac is using it"
            }
        }
    }

    public struct Snapshot: Equatable, Sendable {
        public var agentActive = false
        public var label = ""
        public var viewOnly = false
        public var paused = false
        public var pauseReason = ""
        public var since: Date?

        public init(agentActive: Bool = false, label: String = "", viewOnly: Bool = false,
                    paused: Bool = false, pauseReason: String = "", since: Date? = nil) {
            self.agentActive = agentActive
            self.label = label
            self.viewOnly = viewOnly
            self.paused = paused
            self.pauseReason = pauseReason
            self.since = since
        }
    }

    public private(set) var transportID: ObjectIdentifier?
    public private(set) var viewOnly = false
    public private(set) var sessionAgent = false
    public private(set) var agentActive = false
    public private(set) var label = ""
    public private(set) var activeSince: Date?
    private var accumulatedActiveSeconds: TimeInterval = 0
    public private(set) var paused = false
    public private(set) var pauseReason = ""

    public init() {}

    public var isLoaded: Bool { transportID != nil }

    public var snapshot: Snapshot {
        Snapshot(agentActive: agentActive, label: label, viewOnly: viewOnly,
                 paused: paused, pauseReason: pauseReason, since: activeSince)
    }

    public mutating func begin(transportID: ObjectIdentifier, viewOnly: Bool, isAgent: Bool, now: Date = Date()) {
        self.transportID = transportID
        self.viewOnly = viewOnly
        sessionAgent = isAgent
        agentActive = isAgent
        label = isAgent ? "agent" : ""
        activeSince = isAgent ? now : nil
        accumulatedActiveSeconds = 0
        paused = false
        pauseReason = ""
    }

    /// Ends the active session. When `transportID` is provided, only ends if
    /// it matches the active session (so a late teardown never clears a
    /// replacement session's policy).
    @discardableResult
    public mutating func end(transportID expected: ObjectIdentifier? = nil) -> Bool {
        if let expected, transportID != expected { return false }
        transportID = nil
        viewOnly = false
        sessionAgent = false
        agentActive = false
        activeSince = nil
        accumulatedActiveSeconds = 0
        paused = false
        pauseReason = ""
        return true
    }

    public func matches(_ expected: ObjectIdentifier?) -> Bool {
        guard let expected, let transportID else { return false }
        return transportID == expected
    }

    public func isSessionAgent(for expected: ObjectIdentifier) -> Bool {
        matches(expected) && sessionAgent
    }

    public func isAgentDriving(for expected: ObjectIdentifier) -> Bool {
        matches(expected) && agentActive
    }

    @discardableResult
    public mutating func setViewOnly(_ newValue: Bool, for expected: ObjectIdentifier? = nil) -> Bool {
        guard let transportID else { return false }
        if let expected, transportID != expected { return false }
        viewOnly = newValue
        return true
    }

    public mutating func pause(_ reason: String) {
        paused = true
        pauseReason = reason
    }

    public mutating func resume(now: Date = Date()) {
        paused = false
        pauseReason = ""
        accumulatedActiveSeconds = 0
        activeSince = agentActive ? now : nil
    }

    /// Applies `AGENT_STATE` for `expected`. Returns `(changed, accepted)`:
    /// stale transports are ignored without mutating state. Never clears a
    /// host-imposed pause or resets accumulated active time across toggles.
    public mutating func agentState(transportID expected: ObjectIdentifier, active: Bool,
                                    label newLabel: String, now: Date = Date()) -> (changed: Bool, accepted: Bool) {
        guard matches(expected) else { return (false, false) }
        let wasActive = agentActive
        // A headless agent stays an agent; a viewer's agent comes and goes.
        agentActive = active || sessionAgent
        if !newLabel.isEmpty { label = newLabel }
        if agentActive && !wasActive {
            activeSince = now
        } else if !agentActive && wasActive {
            if let since = activeSince {
                accumulatedActiveSeconds += max(0, now.timeIntervalSince(since))
            }
            activeSince = nil
        }
        return (wasActive != agentActive, true)
    }

    private func totalActiveSeconds(now: Date) -> TimeInterval {
        let current = activeSince.map { max(0, now.timeIntervalSince($0)) } ?? 0
        return accumulatedActiveSeconds + current
    }

    /// Agent-specific restrictions (control off, paused, time limit expired),
    /// evaluated independently of View Only so a View-Only agent cannot bypass
    /// agent restrictions on read-only surfaces like `UI_TREE_REQUEST`.
    private mutating func agentDenial(allowControl: Bool, timeLimitMinutes: Int,
                                      now: Date) -> (denial: Denial?, expired: Bool) {
        var expired = false
        if !paused, timeLimitMinutes > 0, activeSince != nil,
           totalActiveSeconds(now: now) > Double(timeLimitMinutes * 60) {
            paused = true
            pauseReason = "the \(Self.describe(minutes: timeLimitMinutes)) agent time limit was reached — resume from the Glass Act Host menu"
            expired = true
        }
        if !allowControl { return (.controlOff, expired) }
        if paused { return (.paused(pauseReason), expired) }
        return (nil, expired)
    }

    /// Standing denial (view-only, control off, paused, time limit expired).
    /// Returns `(denial, expired)`.
    public mutating func standingDenial(transportID expected: ObjectIdentifier? = nil,
                                        allowControl: Bool, timeLimitMinutes: Int,
                                        now: Date = Date()) -> (denial: Denial?, expired: Bool) {
        guard let current = transportID, expected == nil || expected == current else {
            return (.noSession, false)
        }
        let (agentDeny, expired) = agentDenial(allowControl: allowControl,
                                               timeLimitMinutes: timeLimitMinutes, now: now)
        if viewOnly { return (.viewOnly, expired) }
        return (agentDeny, expired)
    }

    /// Admit one input for `expected`. `agentInput` should be true if the
    /// packet carries `InputFlags.agent` or the session is an agent (and false
    /// only for releasing a key/button held by this session).
    public mutating func admit(transportID expected: ObjectIdentifier, agentInput: Bool,
                               allowControl: Bool, timeLimitMinutes: Int,
                               localHumanActive: () -> Bool,
                               now: Date = Date()) -> (denial: Denial?, expired: Bool) {
        guard matches(expected) else { return (.noSession, false) }
        if viewOnly { return (.viewOnly, false) }
        guard agentInput else { return (nil, false) }
        let (denial, expired) = agentDenial(allowControl: allowControl,
                                            timeLimitMinutes: timeLimitMinutes, now: now)
        if let denial { return (denial, expired) }
        if localHumanActive() { return (.humanActive, expired) }
        return (nil, expired)
    }

    /// Admit sharing host-side surfaces (clipboard, window/display lists,
    /// display snapshots, display/mode changes).
    public mutating func admitShare(transportID expected: ObjectIdentifier,
                                    allowControl: Bool, timeLimitMinutes: Int,
                                    now: Date = Date()) -> (denial: Denial?, expired: Bool) {
        guard matches(expected) else { return (.noSession, false) }
        if viewOnly { return (.viewOnly, false) }
        guard agentActive else { return (nil, false) }
        return agentDenial(allowControl: allowControl, timeLimitMinutes: timeLimitMinutes, now: now)
    }

    /// Admit reading the accessibility tree (`UI_TREE_REQUEST`): View Only
    /// human viewers may read the shared surface; agents (including View-Only
    /// agents) may not while control is off, paused, or expired.
    public mutating func admitRead(transportID expected: ObjectIdentifier,
                                   allowControl: Bool, timeLimitMinutes: Int,
                                   now: Date = Date()) -> (denial: Denial?, expired: Bool) {
        guard matches(expected) else { return (.noSession, false) }
        guard agentActive else { return (nil, false) }
        return agentDenial(allowControl: allowControl, timeLimitMinutes: timeLimitMinutes, now: now)
    }

    public mutating func scope(transportID expected: ObjectIdentifier? = nil,
                               allowControl: Bool, timeLimitMinutes: Int,
                               now: Date = Date()) -> (control: Bool, reason: String, expired: Bool) {
        let (denial, expired) = standingDenial(transportID: expected, allowControl: allowControl,
                                               timeLimitMinutes: timeLimitMinutes, now: now)
        if let denial { return (false, denial.reason, expired) }
        return (true, "", expired)
    }

    public static func describe(minutes: Int) -> String {
        minutes == 0 ? "no" : minutes % 60 == 0 ? "\(minutes / 60)-hour" : "\(minutes)-minute"
    }
}

/// Capture scope enforced on `UI_TREE_REQUEST` (§13): single-window sessions
/// may only read the shared window (never an unshared frontmost window);
/// full-display sessions may only read windows intersecting the shared display.
public enum UITreeAccessScope: Equatable, Sendable {
    case display(minX: Double, minY: Double, width: Double, height: Double)
    case window(UInt32)

    public enum Target: Equatable, Sendable {
        case frontmostOnDisplay(minX: Double, minY: Double, width: Double, height: Double)
        case windowOnDisplay(UInt32, minX: Double, minY: Double, width: Double, height: Double)
        case exactWindow(UInt32)
        case refused
    }

    public func resolve(requestedWindowID: UInt32) -> Target {
        switch self {
        case let .window(sharedID):
            guard sharedID != 0 else { return .refused }
            if requestedWindowID == 0 || requestedWindowID == sharedID {
                return .exactWindow(sharedID)
            }
            return .refused
        case let .display(x, y, w, h):
            guard w > 0, h > 0 else { return .refused }
            if requestedWindowID == 0 {
                return .frontmostOnDisplay(minX: x, minY: y, width: w, height: h)
            }
            return .windowOnDisplay(requestedWindowID, minX: x, minY: y, width: w, height: h)
        }
    }

    /// True when the candidate window frame has non-empty intersection with the
    /// shared display rect (and all coordinates are finite).
    public static func windowIntersectsDisplay(axMinX: Double, axMinY: Double, axWidth: Double, axHeight: Double,
                                               displayMinX: Double, displayMinY: Double,
                                               displayWidth: Double, displayHeight: Double) -> Bool {
        guard axMinX.isFinite, axMinY.isFinite, axWidth.isFinite, axHeight.isFinite,
              displayMinX.isFinite, displayMinY.isFinite, displayWidth.isFinite, displayHeight.isFinite,
              axWidth > 0, axHeight > 0, displayWidth > 0, displayHeight > 0 else { return false }
        let axMaxX = axMinX + axWidth, axMaxY = axMinY + axHeight
        let dMaxX = displayMinX + displayWidth, dMaxY = displayMinY + displayHeight
        return axMinX < dMaxX && axMaxX > displayMinX && axMinY < dMaxY && axMaxY > displayMinY
    }

    /// Whether `kAXValueAttribute` may be queried on an accessibility element.
    /// Secure password fields must never have their value queried at all, any
    /// AX metadata failure on `subrole` or `focused` fails closed, and while
    /// Secure Event Input is active an element whose focus is unknown (`nil`)
    /// or `true` is refused (only explicitly unfocused elements may be read).
    public static func mayReadValue(subrole: String?, focused: Bool?, secureInputEnabled: Bool,
                                    subroleKnown: Bool = true, focusedKnown: Bool = true) -> Bool {
        guard subroleKnown, focusedKnown else { return false }
        if subrole == "AXSecureTextField" { return false }
        if secureInputEnabled, focused != false { return false }
        return true
    }
}

/// Encode-queue slot recording the most recent `VIEWER_BYE` reason keyed by the
/// delivering transport so teardown can still classify an intentional viewer
/// disconnect even if the transport's `.cancelled`/`.failed` notification
/// reached `main` before the `VIEWER_BYE` control hop did.
public struct HostViewerByeSlot: Sendable {
    private var entry: (transportID: ObjectIdentifier, reason: UInt8)?

    public init() {}

    public mutating func record(transportID: ObjectIdentifier, reason: UInt8) {
        entry = (transportID, reason)
    }

    public mutating func consume(for transportID: ObjectIdentifier?) -> UInt8? {
        guard let transportID, let current = entry, current.transportID == transportID else { return nil }
        entry = nil
        return current.reason
    }

    public mutating func clear(for transportID: ObjectIdentifier? = nil) {
        if let transportID {
            if entry?.transportID == transportID { entry = nil }
        } else {
            entry = nil
        }
    }
}
