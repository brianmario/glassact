import AppKit
import ApplicationServices
import Carbon.HIToolbox
import Foundation
import GlassActCore
import GlassActTransport
import GlassActWire

/// What agents may do on this Mac, decided per input. An agent is either a
/// headless Glass Act agent (its certificate says so or its key was approved as
/// an agent) or the agent side of a person's viewer (its input arrives flagged
/// `InputFlags.agent`). Rules:
/// - a key approved View Only sends no input, clipboard or window changes;
/// - agent input needs Allow Agent Control on (Options › Agents), the
///   session not paused, and the agent time limit not reached;
/// - the person at this Mac always wins: agent input waits while they're
///   using the mouse or keyboard;
/// - with no session loaded (before `beginSession`, after `endSession`), or
///   when a queued callback belongs to a different transport than the active
///   session, nothing is admitted.
///
/// Thread-safe (NSLock): decisions run on the engine queue; the menu reads
/// and changes it on main.
final class AgentAccess: @unchecked Sendable {
    static let allowControlKey = "glassact.host.agentControl"
    static let timeLimitKey = "glassact.host.agentTimeLimitMinutes"
    /// Minutes; 0 = no limit.
    static let timeLimitChoices = [0, 15, 60, 240]
    /// How long local mouse or keyboard use holds agents off.
    static let humanGraceSeconds = 2.0

    typealias Denial = HostSessionPolicy.Denial
    typealias Snapshot = HostSessionPolicy.Snapshot

    /// Main: something the menu or indicator shows changed.
    var onChange: (() -> Void)?

    private let lock = NSLock()
    private var policy = HostSessionPolicy()
    private var peer: QUICTransport.PeerCertificate?
    private var lastInjectUptime: TimeInterval = 0

    init() {
        UserDefaults.standard.register(defaults: [Self.allowControlKey: true, Self.timeLimitKey: 60])
    }

    var allowControl: Bool {
        get { UserDefaults.standard.bool(forKey: Self.allowControlKey) }
        set { UserDefaults.standard.set(newValue, forKey: Self.allowControlKey); changed() }
    }

    var timeLimitMinutes: Int {
        get { UserDefaults.standard.integer(forKey: Self.timeLimitKey) }
        set { UserDefaults.standard.set(newValue, forKey: Self.timeLimitKey); changed() }
    }

    var snapshot: Snapshot {
        lock.withLock { policy.snapshot }
    }

    /// A viewer's session went live. Bound to `transportID` so queued work from
    /// any retiring transport is rejected immediately even before `encodeQueue`
    /// drains its teardown block.
    func beginSession(transportID: ObjectIdentifier, peer: QUICTransport.PeerCertificate?,
                      viewOnly: Bool, isAgent: Bool? = nil) {
        lock.withLock {
            self.peer = peer
            policy.begin(transportID: transportID, viewOnly: viewOnly,
                         isAgent: isAgent ?? (peer?.isAgent == true))
        }
        changed()
    }

    func endSession(transportID: ObjectIdentifier? = nil) {
        let ended = lock.withLock { () -> Bool in
            let ok = policy.end(transportID: transportID)
            if ok { peer = nil }
            return ok
        }
        if ended { changed() }
    }

    var sessionIsAgent: Bool { lock.withLock { policy.sessionAgent } }

    /// A headless agent, or a person's viewer while its agent drives.
    var agentDriving: Bool { lock.withLock { policy.agentActive } }

    func matches(transportID: ObjectIdentifier?) -> Bool {
        lock.withLock { policy.matches(transportID) }
    }

    func isSessionAgent(for transportID: ObjectIdentifier) -> Bool {
        lock.withLock { policy.isSessionAgent(for: transportID) }
    }

    func isAgentDriving(for transportID: ObjectIdentifier) -> Bool {
        lock.withLock { policy.isAgentDriving(for: transportID) }
    }

    /// AGENT_STATE from the viewer. Returns `(changed, accepted)`.
    @discardableResult
    func agentState(transportID: ObjectIdentifier, active: Bool, label newLabel: String) -> (changed: Bool, accepted: Bool) {
        let result = lock.withLock {
            policy.agentState(transportID: transportID, active: active, label: newLabel)
        }
        if result.accepted { changed() }
        return result
    }

    /// What to tell the viewer (AGENT_SCOPE).
    func scope(transportID: ObjectIdentifier? = nil) -> (control: Bool, reason: String) {
        let allow = allowControl
        let limit = timeLimitMinutes
        let result = lock.withLock {
            policy.scope(transportID: transportID, allowControl: allow, timeLimitMinutes: limit)
        }
        if result.expired { changed() }
        return (result.control, result.reason)
    }

    /// Admit one input for `transportID`. `agentInput`: flagged, or from an
    /// agent's key. Nil = go.
    func admit(transportID: ObjectIdentifier, agentInput: Bool) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        // Query WindowServer HID ages outside `lock` so `main` UI snapshots
        // never block on 8 WindowServer IPC calls per agent event.
        let humanAge: TimeInterval? = agentInput ? Self.secondsSinceLocalHIDEvent() : nil
        let (denial, expired) = lock.withLock { () -> (Denial?, Bool) in
            let lastOurs = lastInjectUptime
            let result = policy.admit(transportID: transportID, agentInput: agentInput,
                                      allowControl: allow, timeLimitMinutes: limit,
                                      localHumanActive: {
                                          guard let since = humanAge else { return false }
                                          let sinceOurs = ProcessInfo.processInfo.systemUptime - lastOurs
                                          return since < Self.humanGraceSeconds && since + 0.25 < sinceOurs
                                      })
            if result.denial == nil, agentInput {
                lastInjectUptime = ProcessInfo.processInfo.systemUptime
            }
            return result
        }
        if expired { changed() }
        return denial
    }

    /// Whether this session may have this Mac's clipboard, display/window
    /// lists, snapshots, or display switches: not a View Only key, nor an agent
    /// whose control is off, paused or out of time.
    func admitShare(transportID: ObjectIdentifier) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        let (denial, expired) = lock.withLock {
            policy.admitShare(transportID: transportID, allowControl: allow, timeLimitMinutes: limit)
        }
        if expired { changed() }
        return denial
    }

    /// Reading the accessibility tree (UI_TREE_REQUEST): a View Only key may
    /// read the shared surface; an agent may not while its control is off,
    /// paused or out of time.
    func admitRead(transportID: ObjectIdentifier) -> Denial? {
        let allow = allowControl
        let limit = timeLimitMinutes
        let (denial, expired) = lock.withLock {
            policy.admitRead(transportID: transportID, allowControl: allow, timeLimitMinutes: limit)
        }
        if expired { changed() }
        return denial
    }

    /// The connected key's approval switched between control and view only.
    func setViewOnly(_ viewOnly: Bool, for transportID: ObjectIdentifier? = nil) {
        let updated = lock.withLock { policy.setViewOnly(viewOnly, for: transportID) }
        if updated { changed() }
    }

    func pause(_ reason: String) {
        lock.withLock { policy.pause(reason) }
        changed()
    }

    func resume() {
        lock.withLock { policy.resume() }
        changed()
    }

    /// Seconds since the most recent local HID mouse or keyboard event.
    private static func secondsSinceLocalHIDEvent() -> TimeInterval {
        let types: [CGEventType] = [.mouseMoved, .leftMouseDown, .rightMouseDown, .otherMouseDown,
                                    .leftMouseDragged, .keyDown, .flagsChanged, .scrollWheel]
        return types.map { CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) }.min() ?? .infinity
    }

    static func describe(minutes: Int) -> String {
        HostSessionPolicy.describe(minutes: minutes)
    }

    private func changed() {
        DispatchQueue.main.async { [weak self] in self?.onChange?() }
    }
}

/// Append-only record of what agents did (~/Library/Application Support/Glass Act/agent-audit.log, 0600,
/// one line per action, rotated at 4 MB). Typed text is counted, never
/// written down — it may be a password.
final class AgentAudit: @unchecked Sendable {
    private let url: URL
    private let queue = DispatchQueue(label: "glassact.host.agent-audit")
    private let formatter = ISO8601DateFormatter()
    private var lastDenial = Date.distantPast
    private var closed = false

    init(directory: URL) {
        url = directory.appendingPathComponent("agent-audit.log")
    }

    var fileURL: URL { url }

    func log(_ line: String) {
        let now = Date()
        queue.async { [self] in
            writeLine(line, at: now)
        }
    }

    /// Stops accepting writes and waits for queued writes to finish (uninstall).
    func close() {
        queue.sync { closed = true }
    }

    /// At most one denial line a second (an agent retrying shouldn't flood it).
    /// Throttling runs on `queue` so callers from `main` and `encodeQueue`
    /// never race on `lastDenial` or `formatter`.
    func denied(_ what: String, _ reason: String) {
        let now = Date()
        queue.async { [self] in
            guard now.timeIntervalSince(lastDenial) >= 1 else { return }
            lastDenial = now
            writeLine("denied \(what): \(reason)", at: now)
        }
    }

    /// `queue` only.
    private func writeLine(_ line: String, at now: Date) {
        guard !closed else { return }
        let stamp = formatter.string(from: now)
        let fm = FileManager.default
        if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int, size > 4 << 20 {
            let old = url.appendingPathExtension("1")
            try? fm.removeItem(at: old)
            try? fm.moveItem(at: url, to: old)
        }
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        guard let handle = try? FileHandle(forWritingTo: url) else { return }
        defer { try? handle.close() }
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: Data("\(stamp) \(line)\n".utf8))
    }
}

/// The accessibility tree of one window, flattened for agents: each node's
/// role, subrole, title, description, value, enabled/focused state and
/// frame (canvas pixels), with its parent's index. Breadth-first, so a
/// node budget keeps the outer structure.
enum UITreeBuilder {
    /// Cached AX identity of the single shared window, bound when capture picks
    /// the window so `.exactWindow` walks only that window (never guessing by
    /// origin among stacked windows of the same app).
    struct PinnedWindow {
        let windowID: UInt32
        let app: AXUIElement
        let window: AXUIElement
        let appName: String
    }

    /// Runs AX queries — call off main and off the engine queue.
    /// `scope` restricts which window may be walked (single-window sessions may
    /// never read an unshared window; full-display sessions only walk windows
    /// intersecting the shared display).
    /// `toCanvas` maps a global (top-left origin) rect in points to canvas pixels.
    static func build(windowID: UInt32, scope: UITreeAccessScope,
                      pinnedWindow: PinnedWindow? = nil, maxNodes: Int,
                      toCanvas: @escaping (CGRect) -> CGRect) -> (status: UInt8, json: [UInt8]) {
        guard AXIsProcessTrusted() else { return (UITreeStatus.notPermitted, []) }
        let resolved = scope.resolve(requestedWindowID: windowID)
        guard resolved != .refused else { return (UITreeStatus.refused, []) }
        guard let (app, window, appName) = target(resolved, pinnedWindow: pinnedWindow) else {
            return (UITreeStatus.noWindow, [])
        }
        AXUIElementSetMessagingTimeout(app, 0.3)

        var nodes: [[String: Any]] = []
        var queue: [(AXUIElement, Int, Int)] = [(window, -1, 0)]
        var head = 0
        var truncated = false
        let budget = max(1, min(maxNodes, 2000))
        while head < queue.count {
            guard nodes.count < budget else { truncated = true; break }
            let (element, parent, depth) = queue[head]
            head += 1
            let index = nodes.count
            nodes.append(describe(element, index: index, parent: parent, toCanvas: toCanvas))
            guard depth < 40 else { continue }
            var children: CFTypeRef?
            if AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &children) == .success,
               let list = children as? [AXUIElement] {
                for child in list { queue.append((child, index, depth + 1)) }
            }
        }
        var windowTitle: CFTypeRef?
        AXUIElementCopyAttributeValue(window, kAXTitleAttribute as CFString, &windowTitle)
        let doc: [String: Any] = ["app": appName, "window": (windowTitle as? String) ?? "",
                                  "nodes": nodes, "truncated": truncated]
        guard let data = try? JSONSerialization.data(withJSONObject: doc) else { return (UITreeStatus.noWindow, []) }
        return (UITreeStatus.ok, [UInt8](data))
    }

    private static func target(_ resolved: UITreeAccessScope.Target,
                               pinnedWindow: PinnedWindow?) -> (AXUIElement, AXUIElement, String)? {
        switch resolved {
        case .refused:
            return nil
        case let .frontmostOnDisplay(dx, dy, dw, dh):
            guard let front = NSWorkspace.shared.frontmostApplication else { return nil }
            let app = AXUIElementCreateApplication(front.processIdentifier)
            AXUIElementSetMessagingTimeout(app, 0.3)
            var focused: CFTypeRef?
            guard AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute as CFString, &focused) == .success,
                  let focused, CFGetTypeID(focused) == AXUIElementGetTypeID() else { return nil }
            let win = focused as! AXUIElement
            guard let f = frame(of: win),
                  UITreeAccessScope.windowIntersectsDisplay(axMinX: f.minX, axMinY: f.minY,
                                                            axWidth: f.width, axHeight: f.height,
                                                            displayMinX: dx, displayMinY: dy,
                                                            displayWidth: dw, displayHeight: dh) else { return nil }
            return (app, win, front.localizedName ?? "")
        case let .windowOnDisplay(windowID, dx, dy, dw, dh):
            return windowByID(windowID, requiredDisplay: (dx, dy, dw, dh))
        case let .exactWindow(windowID):
            guard let pinned = pinnedWindow, pinned.windowID == windowID else { return nil }
            AXUIElementSetMessagingTimeout(pinned.app, 0.3)
            var role: CFTypeRef?
            guard AXUIElementCopyAttributeValue(pinned.window, kAXRoleAttribute as CFString, &role) == .success else {
                return nil
            }
            return (pinned.app, pinned.window, pinned.appName)
        }
    }

    private static func windowByID(_ windowID: UInt32,
                                   requiredDisplay: (Double, Double, Double, Double)) -> (AXUIElement, AXUIElement, String)? {
        // A specific on-screen window intersecting the shared display: match
        // origin + size within 2 pt, disambiguate ties by title, and refuse if
        // the AX match is still ambiguous.
        guard let info = (CGWindowListCopyWindowInfo([.optionIncludingWindow], CGWindowID(windowID)) as? [[String: Any]])?.first,
              (info[kCGWindowIsOnscreen as String] as? NSNumber)?.boolValue == true,
              let pid = info[kCGWindowOwnerPID as String] as? pid_t,
              let boundsDict = info[kCGWindowBounds as String] as? NSDictionary,
              let bounds = CGRect(dictionaryRepresentation: boundsDict) else { return nil }
        let (dx, dy, dw, dh) = requiredDisplay
        guard UITreeAccessScope.windowIntersectsDisplay(axMinX: bounds.minX, axMinY: bounds.minY,
                                                        axWidth: bounds.width, axHeight: bounds.height,
                                                        displayMinX: dx, displayMinY: dy,
                                                        displayWidth: dw, displayHeight: dh) else {
            return nil
        }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.3)
        var windows: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &windows) == .success,
              let list = windows as? [AXUIElement] else { return nil }
        let name = (info[kCGWindowOwnerName as String] as? String) ?? ""
        var matches = list.filter {
            guard let f = frame(of: $0) else { return false }
            return abs(f.minX - bounds.minX) < 2 && abs(f.minY - bounds.minY) < 2
                && abs(f.width - bounds.width) < 2 && abs(f.height - bounds.height) < 2
        }
        if matches.count > 1, let cgTitle = info[kCGWindowName as String] as? String, !cgTitle.isEmpty {
            let titled = matches.filter { candidate in
                var t: CFTypeRef?
                return AXUIElementCopyAttributeValue(candidate, kAXTitleAttribute as CFString, &t) == .success
                    && (t as? String) == cgTitle
            }
            if !titled.isEmpty { matches = titled }
        }
        guard matches.count == 1, let match = matches.first else { return nil }
        return (app, match, name)
    }

    private static func frame(of element: AXUIElement) -> CGRect? {
        var pos: CFTypeRef?, size: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &pos) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &size) == .success,
              let pos, let size,
              CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(size) == AXValueGetTypeID() else { return nil }
        var p = CGPoint.zero, s = CGSize.zero
        guard AXValueGetValue(pos as! AXValue, .cgPoint, &p),
              AXValueGetValue(size as! AXValue, .cgSize, &s),
              p.x.isFinite, p.y.isFinite, s.width.isFinite, s.height.isFinite else { return nil }
        return CGRect(origin: p, size: s)
    }

    private static func clampedFrameInts(_ c: CGRect) -> [Int]? {
        guard c.minX.isFinite, c.minY.isFinite, c.width.isFinite, c.height.isFinite else { return nil }
        func clamp(_ v: CGFloat) -> Int {
            Int(min(max(v.rounded(), -1_000_000), 1_000_000))
        }
        return [clamp(c.minX), clamp(c.minY), clamp(c.width), clamp(c.height)]
    }

    private static func describe(_ element: AXUIElement, index: Int, parent: Int,
                                 toCanvas: (CGRect) -> CGRect) -> [String: Any] {
        // Query non-value attributes first so `kAXValueAttribute` is never even
        // requested on secure password fields or when AX metadata fails.
        let names = [kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute,
                     kAXEnabledAttribute, kAXFocusedAttribute, kAXIdentifierAttribute] as [CFString]
        var values: CFArray?
        var node: [String: Any] = ["i": index, "p": parent]
        var subroleStatus: AXError = .failure
        var focusedStatus: AXError = .failure
        let batchStatus = AXUIElementCopyMultipleAttributeValues(element, names as CFArray, [], &values)
        if batchStatus == .success, let values = values as? [Any], values.count == names.count {
            let keys = ["role", "subrole", "title", "description", "enabled", "focused", "identifier"]
            for (idx, (key, value)) in zip(keys, values).enumerated() {
                if CFGetTypeID(value as AnyObject) == AXValueGetTypeID(),
                   AXValueGetType(value as! AXValue) == .axError {
                    var err: AXError = .failure
                    AXValueGetValue(value as! AXValue, .axError, &err)
                    if idx == 1 { subroleStatus = err }
                    if idx == 5 { focusedStatus = err }
                    continue
                }
                if idx == 1 { subroleStatus = .success }
                if idx == 5 { focusedStatus = .success }
                switch value {
                case let s as String where !s.isEmpty: node[key] = String(s.prefix(200))
                case let n as NSNumber: node[key] = (key == "enabled" || key == "focused") ? n.boolValue as Any : n
                default: break
                }
            }
        }
        let subroleKnown = batchStatus == .success
            && (subroleStatus == .success || subroleStatus == .noValue || subroleStatus == .attributeUnsupported)
        let focusedKnown = batchStatus == .success
            && (focusedStatus == .success || focusedStatus == .noValue || focusedStatus == .attributeUnsupported)
        let subrole = node["subrole"] as? String
        // Keep focus tri-state (`Bool?`): only explicitly known `false` passes
        // when Secure Event Input is active; `.noValue`/`.attributeUnsupported`
        // yields `nil`, which fails closed under Secure Event Input.
        let focused: Bool? = (focusedStatus == .success) ? (node["focused"] as? Bool) : nil
        if UITreeAccessScope.mayReadValue(subrole: subrole, focused: focused,
                                          secureInputEnabled: IsSecureEventInputEnabled(),
                                          subroleKnown: subroleKnown, focusedKnown: focusedKnown) {
            var val: CFTypeRef?
            if AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &val) == .success, let val {
                switch val {
                case let s as String where !s.isEmpty: node["value"] = String(s.prefix(200))
                case let n as NSNumber: node["value"] = n
                default: break
                }
            }
        }
        if let f = frame(of: element), let clamped = clampedFrameInts(toCanvas(f)) {
            node["frame"] = clamped
        }
        return node
    }
}
