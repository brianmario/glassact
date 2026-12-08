// Text focus (§4.10): tells a controlling viewer where typing goes on this Mac
// (TEXT_FOCUS, 0x64).
//
// Privacy rule: only role-level facts and geometry are read. No value, title,
// description, selected text, or any other string of the focused element is
// ever read or sent. Secure password fields (`AXSecureTextField`) and active
// Secure Event Input are suppressed before querying selection or caret bounds.
//
// Scope rule: runs only while a controlling viewer session is running, not
// paused, not locked, on console, and sharing a full display (suppressed in
// single-window mode and whenever focus lies outside the shared display's
// bounds).
import AppKit
import ApplicationServices
import Carbon.HIToolbox
public import CoreGraphics
import Darwin
public import Foundation
import GlassActCore
public import GlassActTransport
public import GlassActWire

public final class TextFocusWatch: @unchecked Sendable {
    public enum Gate: @unchecked Sendable {
        /// No active session (or engine mid-rebuild with policy still permitting
        /// focus): skip AX queries without clearing the engine's focus state.
        case inactive
        /// Bound session where reporting is suppressed (locked, off console,
        /// paused, single-window mode, capture inactive, or View Only): clear to
        /// `.none` on the engine and skip AX queries.
        case suppressed(any HostSessionTransport)
        /// Running, eligible full-display session: query AX, clip results to
        /// `displayBounds` (global points), and tag delivery with `generation`.
        case active(any HostSessionTransport, CGRect, UInt64)
    }

    private let queue = DispatchQueue(label: "glassact.host.text-focus")
    /// Queries eligibility on the Host's engine queue and replies with `Gate`.
    private let queryGate: @Sendable (@escaping @Sendable (Gate) -> Void) -> Void
    /// Delivers `WireTextFocus` to the bound transport's engine via
    /// `HostControlDelivery` (`engine.setTextFocus`), verifying `generation`
    /// (nil for suppression) and live eligibility on `encodeQueue`.
    private let deliver: @Sendable (any HostSessionTransport, UInt64?, WireTextFocus) -> Void
    private let focusReader: @Sendable (CGRect) -> WireTextFocus
    private let uptimeProvider: @Sendable () -> TimeInterval

    private var lastDeliveredFocus: WireTextFocus?
    private var lastTransport: ObjectIdentifier?
    private var lastGeneration: UInt64?
    private var lastQueryUptime: TimeInterval = 0
    private var queryPending = false
    private var sessionActive = false
    private var timer: (any DispatchSourceTimer)?
    private var workspaceObserver: (any NSObjectProtocol)?
    private static let minGap: TimeInterval = 0.15

    public init(
        queryGate: @escaping @Sendable (@escaping @Sendable (Gate) -> Void) -> Void,
        deliver: @escaping @Sendable (any HostSessionTransport, UInt64?, WireTextFocus) -> Void,
        focusReader: @escaping @Sendable (CGRect) -> WireTextFocus = TextFocusWatch.currentFocus,
        uptime: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        observeWorkspaceActivation: Bool = true
    ) {
        self.queryGate = queryGate
        self.deliver = deliver
        self.focusReader = focusReader
        self.uptimeProvider = uptime
        if observeWorkspaceActivation {
            workspaceObserver = NSWorkspace.shared.notificationCenter.addObserver(
                forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: nil
            ) { [weak self] _ in
                self?.poke()
            }
        }
    }

    deinit {
        if let obs = workspaceObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(obs)
        }
        timer?.cancel()
    }

    /// A viewer session went live: reset cached state, start the 1 s fallback
    /// timer, and query immediately.
    public func sessionStarted() {
        queue.async { [weak self] in
            guard let self else { return }
            self.sessionActive = true
            self.lastDeliveredFocus = nil
            self.lastTransport = nil
            self.lastGeneration = nil
            if self.timer == nil {
                let t = DispatchSource.makeTimerSource(queue: self.queue)
                t.schedule(deadline: .now() + 1.0, repeating: 1.0)
                t.setEventHandler { [weak self] in self?.query() }
                t.resume()
                self.timer = t
            }
        }
        poke()
    }

    /// The viewer session ended: stop the fallback timer and clear cached state.
    public func sessionEnded() {
        queue.async { [weak self] in
            guard let self else { return }
            self.sessionActive = false
            self.lastDeliveredFocus = nil
            self.lastTransport = nil
            self.lastGeneration = nil
            self.queryPending = false
            self.timer?.cancel()
            self.timer = nil
        }
    }

    /// The viewer clicked (button up), typed (key up), switched apps, or host
    /// gating state changed. Uses monotonic `systemUptime` so NTP / wall-clock
    /// steps can never stall debouncing.
    public func poke() {
        queue.async { [weak self] in
            guard let self, self.sessionActive, !self.queryPending else { return }
            self.queryPending = true
            let elapsed = max(0, self.uptimeProvider() - self.lastQueryUptime)
            let wait = max(0.08, min(Self.minGap, Self.minGap - elapsed))
            self.queue.asyncAfter(deadline: .now() + wait) { [weak self] in
                guard let self else { return }
                self.queryPending = false
                guard self.sessionActive else { return }
                self.query()
            }
        }
    }

    /// Immediately re-check gating (e.g. lock, pause, single-window entry,
    /// View Only or agent policy change) so a suppressed session clears to
    /// `.none` without waiting for debounce.
    public func refreshGateNow() {
        queue.async { [weak self] in
            guard let self, self.sessionActive else { return }
            self.query()
        }
    }

    /// Tests: drains both the queued `query()` call and the reply hop back onto `queue`.
    func flushForTesting() {
        queue.sync {}
        queue.sync {}
    }

    // MARK: - queue

    private func query() {
        queryGate { [weak self] gate in
            guard let self else { return }
            self.queue.async { [weak self] in
                guard let self, self.sessionActive else { return }
                switch gate {
                case .inactive:
                    self.lastDeliveredFocus = nil
                    self.lastTransport = nil
                    self.lastGeneration = nil
                case let .suppressed(transport):
                    let id = ObjectIdentifier(transport)
                    if self.lastTransport != id || self.lastDeliveredFocus != WireTextFocus.none {
                        self.lastTransport = id
                        self.lastGeneration = nil
                        self.lastDeliveredFocus = WireTextFocus.none
                        self.deliver(transport, nil, WireTextFocus.none)
                    }
                case let .active(transport, displayBounds, generation):
                    let id = ObjectIdentifier(transport)
                    if self.lastTransport != id || self.lastGeneration != generation {
                        self.lastTransport = id
                        self.lastGeneration = generation
                        self.lastDeliveredFocus = nil
                    }
                    self.lastQueryUptime = self.uptimeProvider()
                    let focus = self.focusReader(displayBounds)
                    // Let `HostEngine.setTextFocus` own deduplication so a
                    // focus result dropped during an engine swap never sticks
                    // the watcher's cache ahead of the live engine.
                    self.lastDeliveredFocus = focus
                    self.deliver(transport, generation, focus)
                }
            }
        }
    }

    // MARK: - Accessibility queries (numbers & roles only; never text content)

    /// Roles that accept typed text.
    public static let textRoles: Set<String> = [
        kAXTextFieldRole as String,
        kAXTextAreaRole as String,
        kAXComboBoxRole as String,
        "AXSearchField",
        "AXWebArea", // only when a caret range is also available (contenteditable)
    ]

    /// Queries the frontmost application's focused element directly (never
    /// setting a process-global timeout on the system-wide element), suppresses
    /// secure password fields and Secure Event Input before reading caret
    /// geometry, and filters results to `displayBounds` (global points).
    public static func currentFocus(within displayBounds: CGRect) -> WireTextFocus {
        guard AXIsProcessTrusted(),
              !IsSecureEventInputEnabled(),
              ConsoleSession.sessionIsOnConsole,
              !ConsoleSession.screenIsLocked,
              displayBounds.width > 0, displayBounds.height > 0 else { return .none }
        guard let front = NSWorkspace.shared.frontmostApplication else { return .none }
        let app = AXUIElementCreateApplication(front.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 0.3)
        guard let el = copyElement(app, kAXFocusedUIElementAttribute as String) else { return .none }
        AXUIElementSetMessagingTimeout(el, 0.3)

        // Suppress secure password fields BEFORE querying selection/caret
        // geometry so password length / bullet progression is never leaked.
        // Fail closed on AX errors other than `.noValue`/`.attributeUnsupported`.
        let subrole = copyOptionalString(el, kAXSubroleAttribute as String)
        guard subrole.ok, subrole.value != (kAXSecureTextFieldSubrole as String) else { return .none }
        guard !IsSecureEventInputEnabled() else { return .none }

        // Role is an Apple constant naming the element kind, never its content.
        let role = copyString(el, kAXRoleAttribute as String) ?? ""
        let caret = caretFrame(el)
        let takesText = (textRoles.contains(role) && (role != "AXWebArea" || caret != nil))
            || (caret != nil && isEditable(el))
        guard takesText else { return .none }

        return clipToDisplay(field: frame(el), caret: caret, displayBounds: displayBounds)
    }

    /// Clips field and caret rects independently to `displayBounds` (global
    /// points). If a caret exists and lies wholly on an unshared display
    /// (straddling window), suppresses completely so off-display keystroke
    /// movement never leaks over `TEXT_FOCUS`.
    static func clipToDisplay(field: CGRect?, caret: CGRect?, displayBounds: CGRect) -> WireTextFocus {
        guard displayBounds.width > 0, displayBounds.height > 0 else { return .none }
        let clippedField: CGRect? = field.flatMap { f in
            guard UITreeAccessScope.windowIntersectsDisplay(
                axMinX: f.minX, axMinY: f.minY,
                axWidth: max(f.width, 1), axHeight: max(f.height, 1),
                displayMinX: displayBounds.minX, displayMinY: displayBounds.minY,
                displayWidth: displayBounds.width, displayHeight: displayBounds.height) else { return nil }
            let inter = f.intersection(displayBounds)
            return inter.isNull ? nil : inter
        }
        let clippedCaret: CGRect?
        if let c = caret {
            guard UITreeAccessScope.windowIntersectsDisplay(
                axMinX: c.minX, axMinY: c.minY,
                axWidth: max(c.width, 1), axHeight: max(c.height, 1),
                displayMinX: displayBounds.minX, displayMinY: displayBounds.minY,
                displayWidth: displayBounds.width, displayHeight: displayBounds.height) else {
                return .none
            }
            let probe = CGRect(x: c.minX, y: c.minY, width: max(c.width, 1), height: c.height)
            let inter = probe.intersection(displayBounds)
            clippedCaret = inter.isNull ? nil : inter
        } else {
            clippedCaret = nil
        }
        guard clippedField != nil || clippedCaret != nil else { return .none }

        let f = clippedField ?? .zero
        let c = clippedCaret ?? .zero
        return WireTextFocus(
            hasText: true,
            fieldX: clampI(f.minX), fieldY: clampI(f.minY),
            fieldW: clampU(f.width), fieldH: clampU(f.height),
            caretX: clampI(c.minX), caretY: clampI(c.minY),
            caretW: clampU(clippedCaret == nil ? 0 : max(c.width, 1)),
            caretH: clampU(c.height))
    }

    private static let loginwindowExecutablePath =
        "/System/Library/CoreServices/loginwindow.app/Contents/MacOS/loginwindow"

    /// Strict, fail-closed lock-screen password-field readiness signal (no
    /// extra TCC grant). Requires ALL of:
    /// 1. `IsSecureEventInputEnabled() == true`;
    /// 2. `CGSessionCopyCurrentDictionary()` reports BOTH
    ///    `CGSSessionScreenIsLocked == true` AND `kCGSSessionOnConsoleKey == true`;
    /// 3. `kCGSSessionSecureInputPID` is present and `> 0` (fails closed if absent);
    /// 4. `proc_pidpath(securePID)` equals Apple's system `loginwindow` binary
    ///    path (so an unprivileged process named `"loginwindow"` cannot spoof it);
    /// 5. An on-screen window owned by that exact `securePID` sits at or above
    ///    `CGWindowLevelForKey(.screenSaverWindow)` (1000).
    public static func lockScreenFieldSignal() -> String? {
        guard IsSecureEventInputEnabled() else { return nil }
        guard let info = CGSessionCopyCurrentDictionary() as? [String: Any],
              (info["CGSSessionScreenIsLocked"] as? Bool) == true,
              (info["kCGSSessionOnConsoleKey"] as? Bool) == true else { return nil }
        guard let rawPID = (info["kCGSSessionSecureInputPID"] ?? info["CGSSessionSecureInputPID"]) as? NSNumber else {
            return nil
        }
        let securePID = pid_t(rawPID.int32Value)
        guard securePID > 0 else { return nil }
        guard executablePath(for: securePID) == loginwindowExecutablePath else { return nil }
        guard let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]]
        else { return nil }
        let minLayer = Int(CGWindowLevelForKey(.screenSaverWindow))
        let hasShieldWindow = windows.contains { w in
            guard let layer = w[kCGWindowLayer as String] as? Int, layer >= minLayer else { return false }
            let ownerPID: pid_t
            if let pid = w[kCGWindowOwnerPID as String] as? pid_t {
                ownerPID = pid
            } else if let num = w[kCGWindowOwnerPID as String] as? NSNumber {
                ownerPID = pid_t(num.int32Value)
            } else {
                return false
            }
            return ownerPID == securePID
        }
        guard hasShieldWindow else { return nil }
        return "loginwindow secure entry (pid verified)"
    }

    private static func executablePath(for pid: pid_t) -> String? {
        var buf = [CChar](repeating: 0, count: Int(MAXPATHLEN) * 4)
        let len = proc_pidpath(pid, &buf, UInt32(buf.count))
        guard len > 0 else { return nil }
        return String(decoding: buf.prefix(Int(len)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    private static func copyOptionalString(_ el: AXUIElement, _ attr: String) -> (ok: Bool, value: String?) {
        var v: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(el, attr as CFString, &v)
        switch err {
        case .success:
            return (true, v as? String)
        case .noValue, .attributeUnsupported:
            return (true, nil)
        default:
            return (false, nil)
        }
    }

    private static func isEditable(_ el: AXUIElement) -> Bool {
        var settable: DarwinBoolean = false
        return AXUIElementIsAttributeSettable(el, kAXValueAttribute as CFString, &settable) == .success
            && settable.boolValue
    }

    private static func copyElement(_ el: AXUIElement, _ attr: String) -> AXUIElement? {
        var v: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr as CFString, &v) == .success, let v,
              CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return (v as! AXUIElement)
    }

    private static func copyString(_ el: AXUIElement, _ attr: String) -> String? {
        var v: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr as CFString, &v) == .success else { return nil }
        return v as? String
    }

    private static func frame(_ el: AXUIElement) -> CGRect? {
        var p: CFTypeRef?, s: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &p) == .success,
              AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &s) == .success,
              let p, let s,
              CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
        var pt = CGPoint.zero, sz = CGSize.zero
        guard AXValueGetValue((p as! AXValue), .cgPoint, &pt),
              AXValueGetValue((s as! AXValue), .cgSize, &sz),
              pt.x.isFinite, pt.y.isFinite, sz.width.isFinite, sz.height.isFinite,
              sz.width >= 0, sz.height >= 0 else { return nil }
        return CGRect(origin: pt, size: sz)
    }

    /// Caret bounds for the selected range (range + rect only; never text).
    private static func caretFrame(_ el: AXUIElement) -> CGRect? {
        var r: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, &r) == .success,
              let r, CFGetTypeID(r) == AXValueGetTypeID() else { return nil }
        var b: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(
                el, kAXBoundsForRangeParameterizedAttribute as CFString, r, &b) == .success,
              let b, CFGetTypeID(b) == AXValueGetTypeID() else { return nil }
        var rect = CGRect.zero
        guard AXValueGetValue((b as! AXValue), .cgRect, &rect),
              rect.origin.x.isFinite, rect.origin.y.isFinite,
              rect.width.isFinite, rect.height.isFinite,
              rect.height > 0, rect.height < 400 else { return nil }
        return rect
    }

    private static func clampI(_ v: CGFloat) -> Int32 {
        guard v.isFinite else { return 0 }
        return Int32(max(-1_000_000, min(1_000_000, v.rounded())))
    }
    private static func clampU(_ v: CGFloat) -> UInt16 {
        guard v.isFinite else { return 0 }
        return UInt16(max(0, min(65_535, v.rounded())))
    }
}
