import AppKit
public import ApplicationServices
public import CoreGraphics
import Foundation
import GlassActCore
public import GlassActTransport
public import GlassActWire
public import ScreenCaptureKit

/// Coordinates Host single-window sharing (`WINDOW_SELECT`, `WINDOW_LIST`,
/// `WINDOW_CONTROL`, §4.10): window enumeration & thumbnailing, swapping capture
/// to a desktop-independent window filter, Accessibility-driven resize/fullscreen,
/// pinned-AX window handoff for `UI_TREE_REQUEST`, and frame restoration on
/// revert/disconnect.
///
/// Concurrency (§8.8): primary state is main-thread confined; `pinnedAXWindow`
/// is mirrored behind a small lock for off-main `UI_TREE_REQUEST` reads;
/// `handleWindowSelectFromEngine` and `handleWindowControlFromEngine` perform
/// immediate `encodeQueue` admission/lock gating before hopping to `main`.
public final class HostWindowController: @unchecked Sendable {
    /// Value snapshot of a candidate `SCWindow` for deterministic filtering and sorting.
    public struct WindowCandidate: Sendable, Equatable {
        public static let maxEnumeratedWindows = 24
        public static let minDimensionPoints: CGFloat = 80

        public let windowID: UInt32
        public let ownerPID: pid_t
        public let windowLayer: Int
        public let frame: CGRect
        public let isOnScreen: Bool
        public let title: String

        public init(
            windowID: UInt32,
            ownerPID: pid_t,
            windowLayer: Int,
            frame: CGRect,
            isOnScreen: Bool,
            title: String
        ) {
            self.windowID = windowID
            self.ownerPID = ownerPID
            self.windowLayer = windowLayer
            self.frame = frame
            self.isOnScreen = isOnScreen
            self.title = title
        }
    }

    /// Value snapshot of an AX window candidate for deterministic exact matching.
    public struct AXWindowCandidate: Sendable, Equatable {
        public let frame: CGRect
        public let title: String?

        public init(frame: CGRect, title: String?) {
            self.frame = frame
            self.title = title
        }
    }

    /// External callbacks connecting `HostWindowController` to capture, display
    /// restoration, engine delivery, permissions, and status reporting.
    public struct Environment: @unchecked Sendable {
        public var isRunning: () -> Bool
        public var isLiveSession: ((any HostSessionTransport)?) -> Bool
        public var isScreenLocked: () -> Bool
        public var isSessionOffScreen: () -> Bool
        public var refreshScreenLockState: () -> Void
        public var hasScreenCaptureAccess: () -> Bool
        public var ensureAccessibility: () -> Bool
        public var onPermissionProblem: () -> Void
        public var onScopeChanged: () -> Void
        public var onRefreshTextFocusGate: () -> Void
        public var runOnEncodeQueue: (@escaping @Sendable () -> Void) -> Void
        public var isLiveEngine: (any HostSessionTransport) -> Bool
        public var sendWindowListOnEncodeQueue: ([WireWindow], any HostSessionTransport) -> Void
        public var currentLastFilter: () -> SCContentFilter?
        public var setLastFilter: (SCContentFilter?) -> Void
        public var invalidateVirtualDisplayRequests: () -> Void
        public var restartCapture: (_ pixelWidth: Int, _ pixelHeight: Int, _ pointScale: CGFloat, _ origin: CGPoint?, _ inSession: Bool) -> Bool
        public var restoreDisplayAfterWindow: (_ savedDisplayFilter: SCContentFilter?, _ reason: String) -> Void
        public var onStatus: (String) -> Void

        public init(
            isRunning: @escaping () -> Bool,
            isLiveSession: @escaping ((any HostSessionTransport)?) -> Bool,
            isScreenLocked: @escaping () -> Bool,
            isSessionOffScreen: @escaping () -> Bool,
            refreshScreenLockState: @escaping () -> Void,
            hasScreenCaptureAccess: @escaping () -> Bool = { CGPreflightScreenCaptureAccess() },
            ensureAccessibility: @escaping () -> Bool,
            onPermissionProblem: @escaping () -> Void,
            onScopeChanged: @escaping () -> Void,
            onRefreshTextFocusGate: @escaping () -> Void,
            runOnEncodeQueue: @escaping (@escaping @Sendable () -> Void) -> Void,
            isLiveEngine: @escaping (any HostSessionTransport) -> Bool,
            sendWindowListOnEncodeQueue: @escaping ([WireWindow], any HostSessionTransport) -> Void,
            currentLastFilter: @escaping () -> SCContentFilter?,
            setLastFilter: @escaping (SCContentFilter?) -> Void,
            invalidateVirtualDisplayRequests: @escaping () -> Void,
            restartCapture: @escaping (_ pixelWidth: Int, _ pixelHeight: Int, _ pointScale: CGFloat, _ origin: CGPoint?, _ inSession: Bool) -> Bool,
            restoreDisplayAfterWindow: @escaping (_ savedDisplayFilter: SCContentFilter?, _ reason: String) -> Void,
            onStatus: @escaping (String) -> Void
        ) {
            self.isRunning = isRunning
            self.isLiveSession = isLiveSession
            self.isScreenLocked = isScreenLocked
            self.isSessionOffScreen = isSessionOffScreen
            self.refreshScreenLockState = refreshScreenLockState
            self.hasScreenCaptureAccess = hasScreenCaptureAccess
            self.ensureAccessibility = ensureAccessibility
            self.onPermissionProblem = onPermissionProblem
            self.onScopeChanged = onScopeChanged
            self.onRefreshTextFocusGate = onRefreshTextFocusGate
            self.runOnEncodeQueue = runOnEncodeQueue
            self.isLiveEngine = isLiveEngine
            self.sendWindowListOnEncodeQueue = sendWindowListOnEncodeQueue
            self.currentLastFilter = currentLastFilter
            self.setLastFilter = setLastFilter
            self.invalidateVirtualDisplayRequests = invalidateVirtualDisplayRequests
            self.restartCapture = restartCapture
            self.restoreDisplayAfterWindow = restoreDisplayAfterWindow
            self.onStatus = onStatus
        }
    }

    private let captureScope: CaptureScopeState
    private let agentAccess: AgentAccess
    private let agentAudit: AgentAudit
    private let environment: Environment

    /// Main thread: windows from the most recent enumeration.
    private var enumeratedWindows: [SCWindow] = []
    /// Main thread: full-display filter saved before switching to a single window.
    public private(set) var savedDisplayFilter: SCContentFilter?
    /// Main thread: active single-window ID (`0` = full display).
    public private(set) var singleWindowID: UInt32 = 0 {
        didSet {
            if captureScope.setSingleWindowID(singleWindowID) {
                environment.onScopeChanged()
            }
        }
    }
    /// Main thread: cached Accessibility element + original frame before resize.
    private var sharedAXWindow: AXUIElement? {
        didSet {
            if sharedAXWindow == nil {
                pinnedLock.withLock { _pinnedAXWindow = nil }
            }
        }
    }
    private var originalWindowFrame: CGRect?

    /// Thread-safe mirror of `sharedAXWindow` for single-window `UI_TREE_REQUEST`.
    private let pinnedLock = NSLock()
    private var _pinnedAXWindow: UITreeBuilder.PinnedWindow?

    public init(
        captureScope: CaptureScopeState,
        agentAccess: AgentAccess,
        agentAudit: AgentAudit,
        environment: Environment
    ) {
        self.captureScope = captureScope
        self.agentAccess = agentAccess
        self.agentAudit = agentAudit
        self.environment = environment
    }

    /// Any thread: pinned Accessibility window snapshot for single-window `UI_TREE_REQUEST`.
    public var pinnedAXWindow: UITreeBuilder.PinnedWindow? {
        pinnedLock.withLock { _pinnedAXWindow }
    }

    /// Main thread: current single-window restore snapshot for `HostDisplayController.scheduleRestore`.
    public var restoreState: HostDisplayController.WindowRestoreState {
        HostDisplayController.WindowRestoreState(
            singleWindowID: singleWindowID,
            hasOriginalWindowFrame: originalWindowFrame != nil,
            hasSavedDisplayFilter: savedDisplayFilter != nil
        )
    }

    // MARK: - Pure filtering, geometry, and AX matching helpers

    /// Filters shareable window candidates: excludes own PID, requires layer 0
    /// (real app windows), requires >= 80×80 pt, requires off-screen windows to
    /// be titled, orders on-screen before off-screen then descending area, and
    /// caps to `limit` (24) so the TLV fits under `ControlMessage.maxBodyLength`.
    public static func filterAndSortCandidates(
        _ candidates: [WindowCandidate],
        ownPID: pid_t,
        limit: Int = WindowCandidate.maxEnumeratedWindows
    ) -> [WindowCandidate] {
        let filtered = candidates.filter { w in
            if w.ownerPID == ownPID { return false }
            guard w.windowLayer == 0 else { return false }
            guard w.frame.width >= WindowCandidate.minDimensionPoints,
                  w.frame.height >= WindowCandidate.minDimensionPoints else { return false }
            return w.isOnScreen || !w.title.isEmpty
        }.sorted {
            if $0.isOnScreen != $1.isOnScreen { return $0.isOnScreen }
            return $0.frame.width * $0.frame.height > $1.frame.width * $1.frame.height
        }
        return Array(filtered.prefix(max(0, limit)))
    }

    /// Matches an Accessibility window uniquely against live CGWindow metadata:
    /// all four frame edges within `tolerance` pt, exact match on any non-empty
    /// expected title, refusing ambiguous ties (`matches.count != 1`).
    public static func matchAXWindowIndex(
        targetFrame: CGRect,
        expectedTitle: String?,
        candidates: [AXWindowCandidate],
        tolerance: CGFloat = 2
    ) -> Int? {
        var matchedIndices: [Int] = []
        for (idx, candidate) in candidates.enumerated() {
            let frame = candidate.frame
            guard abs(frame.origin.x - targetFrame.origin.x) < tolerance,
                  abs(frame.origin.y - targetFrame.origin.y) < tolerance,
                  abs(frame.size.width - targetFrame.size.width) < tolerance,
                  abs(frame.size.height - targetFrame.size.height) < tolerance else { continue }
            matchedIndices.append(idx)
        }
        if let expectedTitle, !expectedTitle.isEmpty {
            matchedIndices = matchedIndices.filter { candidates[$0].title == expectedTitle }
        }
        guard matchedIndices.count == 1 else { return nil }
        return matchedIndices[0]
    }

    /// Computes even pixel dimensions (>= 2) for a window's logical `contentRect`
    /// and `pointPixelScale`.
    public static func windowCapturePixelSize(contentRect: CGRect, pointPixelScale: CGFloat) -> (width: Int, height: Int) {
        let pw = max(2, Int(contentRect.width * pointPixelScale)) & ~1
        let ph = max(2, Int(contentRect.height * pointPixelScale)) & ~1
        return (pw, ph)
    }

    // MARK: - Engine-queue entrypoints

    /// `encodeQueue` entrypoint for `HostEngine.onWindowSelect`.
    public func handleWindowSelectFromEngine(_ windowID: UInt32, transport: any HostSessionTransport) {
        let tid = ObjectIdentifier(transport)
        if environment.isScreenLocked() || environment.isSessionOffScreen() {
            if windowID == 0 {
                environment.onStatus("window list refused: the screen is locked or off console")
                environment.sendWindowListOnEncodeQueue([], transport)
            } else {
                environment.onStatus("window select \(windowID) refused: the screen is locked or off console")
            }
            DispatchQueue.main.async { [weak self] in self?.environment.refreshScreenLockState() }
            return
        }
        if windowID == 0, let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("window list", denial.reason)
            environment.sendWindowListOnEncodeQueue([], transport)
            return
        }
        if windowID != 0, let denial = agentAccess.admit(transportID: tid,
                                                         agentInput: agentAccess.isAgentDriving(for: tid)) {
            agentAudit.denied("window select", denial.reason)
            return
        }
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, let transport, self.environment.isLiveSession(transport) else { return }
            self.handleWindowSelect(windowID, for: transport)
        }
    }

    /// `encodeQueue` entrypoint for `HostEngine.onWindowControl`.
    public func handleWindowControlFromEngine(
        action: UInt8,
        width: UInt16,
        height: UInt16,
        transport: any HostSessionTransport
    ) {
        let tid = ObjectIdentifier(transport)
        guard agentAccess.matches(transportID: tid) else { return }
        if action == WindowAction.endSession {
            if let denial = agentAccess.admitShare(transportID: tid) {
                agentAudit.denied("window end-session", denial.reason)
                return
            }
            if agentAccess.isAgentDriving(for: tid) {
                if environment.isScreenLocked() || environment.isSessionOffScreen() {
                    agentAudit.denied("window end-session",
                                      "agents cannot broaden window capture while locked or off console")
                    return
                }
                if let denial = agentAccess.admit(transportID: tid, agentInput: true) {
                    agentAudit.denied("window end-session", denial.reason)
                    return
                }
            }
        } else {
            if environment.isScreenLocked() || environment.isSessionOffScreen() {
                environment.onStatus("window control \(action) ignored: the screen is locked or off console")
                DispatchQueue.main.async { [weak self] in self?.environment.refreshScreenLockState() }
                return
            }
            if let denial = agentAccess.admit(transportID: tid,
                                              agentInput: agentAccess.isAgentDriving(for: tid)) {
                agentAudit.denied("window control", denial.reason)
                return
            }
        }
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, let transport, self.environment.isLiveSession(transport) else { return }
            self.handleWindowControl(action, width: Int(width), height: Int(height), for: transport)
        }
    }

    // MARK: - Window selection & enumeration (main thread)

    /// Main thread. `id == 0` enumerates and sends the window list; non-zero swaps
    /// capture to that window.
    public func handleWindowSelect(_ id: UInt32, for targetTransport: any HostSessionTransport) {
        guard environment.isRunning(), environment.isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        if id == 0, let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("window list", denial.reason)
            environment.runOnEncodeQueue { [environment, weak targetTransport] in
                guard let targetTransport else { return }
                environment.sendWindowListOnEncodeQueue([], targetTransport)
            }
            return
        }
        if id != 0, let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("window select", denial.reason)
            return
        }
        environment.refreshScreenLockState()
        if environment.isScreenLocked() || environment.isSessionOffScreen() {
            enumeratedWindows.removeAll { $0.windowID != singleWindowID }
            if id == 0 {
                environment.onStatus("window list refused: the screen is locked or off console")
                environment.runOnEncodeQueue { [environment, weak targetTransport] in
                    guard let targetTransport else { return }
                    environment.sendWindowListOnEncodeQueue([], targetTransport)
                }
            } else {
                environment.onStatus("window select \(id) refused: the screen is locked or off console")
            }
            return
        }
        if id == 0 {
            enumerateAndSendWindows(for: targetTransport)
        } else if let window = enumeratedWindows.first(where: { $0.windowID == id }) {
            captureWindow(window)
        } else {
            environment.onStatus("window \(id) not found — re-enumerating")
            enumerateAndSendWindows(for: targetTransport)
        }
    }

    /// Enumerates shareable app windows, captures small WebP thumbnails, and sends
    /// `WINDOW_LIST` to the viewer.
    private func enumerateAndSendWindows(for targetTransport: any HostSessionTransport) {
        if environment.isScreenLocked() || environment.isSessionOffScreen() {
            enumeratedWindows.removeAll { $0.windowID != singleWindowID }
            environment.onStatus("window list refused: the screen is locked or off console")
            environment.runOnEncodeQueue { [environment, weak targetTransport] in
                guard let targetTransport else { return }
                environment.sendWindowListOnEncodeQueue([], targetTransport)
            }
            return
        }
        guard environment.hasScreenCaptureAccess() else {
            environment.onStatus("single-window needs Screen Recording — grant Glass Act in System Settings › Privacy, then reconnect")
            environment.onPermissionProblem()
            environment.runOnEncodeQueue { [environment, weak targetTransport] in
                guard let targetTransport else { return }
                environment.sendWindowListOnEncodeQueue([], targetTransport)
            }
            return
        }
        Task { [weak self, weak targetTransport] in
            guard let self, let targetTransport else { return }
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    true, onScreenWindowsOnly: false)
                guard !self.environment.isScreenLocked(), !self.environment.isSessionOffScreen() else {
                    await MainActor.run {
                        guard self.environment.isLiveSession(targetTransport) else { return }
                        self.enumeratedWindows.removeAll { $0.windowID != self.singleWindowID }
                        self.environment.refreshScreenLockState()
                    }
                    self.environment.onStatus("window list discarded: screen locked or off console during enumeration")
                    self.environment.runOnEncodeQueue { [environment = self.environment, weak targetTransport] in
                        guard let targetTransport else { return }
                        environment.sendWindowListOnEncodeQueue([], targetTransport)
                    }
                    return
                }
                let ownPID = ProcessInfo.processInfo.processIdentifier
                var byID: [UInt32: SCWindow] = [:]
                var rawCandidates: [WindowCandidate] = []
                rawCandidates.reserveCapacity(content.windows.count)
                for w in content.windows {
                    guard let app = w.owningApplication else { continue }
                    byID[w.windowID] = w
                    rawCandidates.append(WindowCandidate(
                        windowID: w.windowID,
                        ownerPID: app.processID,
                        windowLayer: w.windowLayer,
                        frame: w.frame,
                        isOnScreen: w.isOnScreen,
                        title: w.title ?? ""
                    ))
                }
                let selectedCandidates = Self.filterAndSortCandidates(rawCandidates, ownPID: ownPID)
                let capped = selectedCandidates.compactMap { byID[$0.windowID] }
                var wire: [WireWindow] = []
                wire.reserveCapacity(capped.count)
                for w in capped {
                    guard !self.environment.isScreenLocked(), !self.environment.isSessionOffScreen() else { break }
                    let thumb = (try? await Self.thumbnail(for: w)) ?? nil
                    wire.append(WireWindow(
                        windowID: w.windowID,
                        appName: w.owningApplication?.applicationName ?? "",
                        title: w.title ?? "",
                        thumbFormat: thumb?.format ?? WindowThumbFormat.none,
                        thumbWidth: UInt16(clamping: thumb?.width ?? 0),
                        thumbHeight: UInt16(clamping: thumb?.height ?? 0),
                        thumb: thumb?.bytes ?? []))
                }
                let boxed = ShareSendableBox(capped)
                enum Outcome { case send, locked, denied, stale }
                let tid = ObjectIdentifier(targetTransport)
                let outcome = await MainActor.run { () -> Outcome in
                    guard self.environment.isLiveSession(targetTransport) else { return .stale }
                    self.environment.refreshScreenLockState()
                    guard self.environment.isRunning(),
                          !self.environment.isScreenLocked(),
                          !self.environment.isSessionOffScreen() else {
                        self.enumeratedWindows.removeAll { $0.windowID != self.singleWindowID }
                        return .locked
                    }
                    guard self.agentAccess.admitShare(transportID: tid) == nil else {
                        self.enumeratedWindows.removeAll { $0.windowID != self.singleWindowID }
                        return .denied
                    }
                    self.enumeratedWindows = boxed.value
                    return .send
                }
                switch outcome {
                case .stale:
                    return
                case .locked:
                    self.environment.onStatus("window list discarded: screen locked or off console during enumeration")
                    self.environment.runOnEncodeQueue { [environment = self.environment, weak targetTransport] in
                        guard let targetTransport else { return }
                        environment.sendWindowListOnEncodeQueue([], targetTransport)
                    }
                    return
                case .denied:
                    self.environment.onStatus("window list discarded: session no longer permitted to list windows")
                    self.environment.runOnEncodeQueue { [environment = self.environment, weak targetTransport] in
                        guard let targetTransport else { return }
                        environment.sendWindowListOnEncodeQueue([], targetTransport)
                    }
                    return
                case .send:
                    self.environment.runOnEncodeQueue { [weak self, weak targetTransport, wire] in
                        guard let self, let targetTransport,
                              self.environment.isLiveEngine(targetTransport),
                              !self.environment.isScreenLocked(),
                              !self.environment.isSessionOffScreen(),
                              self.agentAccess.admitShare(transportID: tid) == nil else { return }
                        self.environment.sendWindowListOnEncodeQueue(wire, targetTransport)
                    }
                    self.environment.onStatus("sent \(wire.count) windows to viewer")
                }
            } catch {
                self.environment.onStatus("window enumeration failed: \(error.localizedDescription)")
            }
        }
    }

    private static func thumbnail(for window: SCWindow) async throws -> HostImageEncoder.EncodedThumbnail? {
        let (tw, th) = HostImageEncoder.thumbnailSize(sourceWidth: window.frame.width,
                                                      sourceHeight: window.frame.height)
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        config.width = tw
        config.height = th
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.colorSpaceName = CGColorSpace.sRGB
        config.showsCursor = false
        let cg = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        return HostImageEncoder.encodeThumbnail(cg)
    }

    // MARK: - Single-window capture, control, and AX manipulation (main thread)

    /// Swaps capture to a single desktop-independent window.
    private func captureWindow(_ window: SCWindow) {
        guard !environment.isScreenLocked(), !environment.isSessionOffScreen() else {
            environment.onStatus("window select \(window.windowID) refused: the screen is locked or off console")
            return
        }
        environment.invalidateVirtualDisplayRequests()
        let filter = SCContentFilter(desktopIndependentWindow: window)
        if savedDisplayFilter == nil { savedDisplayFilter = environment.currentLastFilter() }
        singleWindowID = window.windowID
        environment.onRefreshTextFocusGate()
        if !window.isOnScreen, let pid = window.owningApplication?.processID,
           let app = NSRunningApplication(processIdentifier: pid) {
            app.unhide()
            app.activate(options: [])
        }
        cacheSharedAXWindow(axWindow(for: window), for: window)
        if let ax = sharedAXWindow {
            if !window.isOnScreen {
                AXUIElementSetAttributeValue(ax, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
                AXUIElementPerformAction(ax, kAXRaiseAction as CFString)
            }
            originalWindowFrame = Self.axFrame(ax)
        }
        let scale = CGFloat(filter.pointPixelScale)
        let (pw, ph) = Self.windowCapturePixelSize(contentRect: filter.contentRect, pointPixelScale: scale)
        environment.setLastFilter(filter)
        let origin = originalWindowFrame?.origin ?? window.frame.origin
        environment.onStatus("sharing window: \(window.owningApplication?.applicationName ?? "?") — \(window.title ?? "")")
        _ = environment.restartCapture(pw, ph, scale, origin, true)
    }

    /// Main thread. Handles fullscreen, resize, and endSession window-chrome actions.
    public func handleWindowControl(
        _ action: UInt8,
        width: Int,
        height: Int,
        for targetTransport: any HostSessionTransport
    ) {
        guard environment.isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        if action == WindowAction.endSession {
            if let denial = agentAccess.admitShare(transportID: tid) {
                agentAudit.denied("window end-session", denial.reason)
                return
            }
            if agentAccess.isAgentDriving(for: tid) {
                if environment.isScreenLocked() || environment.isSessionOffScreen() {
                    agentAudit.denied("window end-session",
                                      "agents cannot broaden window capture while locked or off console")
                    return
                }
                if let denial = agentAccess.admit(transportID: tid, agentInput: true) {
                    agentAudit.denied("window end-session", denial.reason)
                    return
                }
            }
            revertToDisplay()
            return
        }
        environment.refreshScreenLockState()
        guard !environment.isScreenLocked(), !environment.isSessionOffScreen() else { return }
        if let denial = agentAccess.admit(transportID: tid, agentInput: agentAccess.isAgentDriving(for: tid)) {
            agentAudit.denied("window control", denial.reason)
            return
        }
        guard singleWindowID != 0,
              let window = enumeratedWindows.first(where: { $0.windowID == singleWindowID }) else { return }
        switch action {
        case WindowAction.fullscreen: toggleFullscreen(window)
        case WindowAction.resize: resizeHostWindow(window, toPoints: CGSize(width: width, height: height))
        default: break
        }
    }

    /// Main thread. Restores the shared window frame and reverts capture to full display.
    public func revertToDisplay(reason: String = "returned to full display") {
        guard singleWindowID != 0 || savedDisplayFilter != nil else { return }
        restoreSharedWindowFrame()
        singleWindowID = 0
        sharedAXWindow = nil
        originalWindowFrame = nil
        environment.onRefreshTextFocusGate()
        let saved = savedDisplayFilter
        savedDisplayFilter = nil
        environment.restoreDisplayAfterWindow(saved, reason)
    }

    private func toggleFullscreen(_ window: SCWindow) {
        guard environment.ensureAccessibility(), let ax = sharedAX(for: window) else {
            environment.onStatus("fullscreen: no accessible window"); return
        }
        var cur: AnyObject?
        let has = AXUIElementCopyAttributeValue(ax, "AXFullScreen" as CFString, &cur) == .success
        let target = !((cur as? Bool) ?? false)
        let r = AXUIElementSetAttributeValue(ax, "AXFullScreen" as CFString, target as CFTypeRef)
        environment.onStatus(r == .success && has ? "window fullscreen → \(target)" : "window does not support fullscreen")
        let boxed = ShareSendableBox((window, ax))
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            self?.recaptureShared(boxed.value.0, ax: boxed.value.1)
        }
    }

    private func resizeHostWindow(_ window: SCWindow, toPoints size: CGSize) {
        guard size.width >= 1, size.height >= 1 else { return }
        guard environment.ensureAccessibility() else {
            environment.onStatus("resize needs Device Control and Data Access — allow Glass Act Host in System Settings › Privacy & Security")
            return
        }
        guard let ax = sharedAX(for: window) else {
            environment.onStatus("resize: couldn't locate the window via Accessibility"); return
        }
        var s = size
        guard let v = AXValueCreate(.cgSize, &s) else { return }
        AXUIElementSetAttributeValue(ax, kAXSizeAttribute as CFString, v)
        environment.onStatus("window resize → \(Int(size.width))×\(Int(size.height)) pt")
        let boxed = ShareSendableBox((window, ax))
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in
            self?.recaptureShared(boxed.value.0, ax: boxed.value.1)
        }
    }

    private func recaptureShared(_ window: SCWindow, ax: AXUIElement) {
        guard !environment.isScreenLocked(), singleWindowID == window.windowID, let f = Self.axFrame(ax) else { return }
        let scale = CGFloat(SCContentFilter(desktopIndependentWindow: window).pointPixelScale)
        let (pw, ph) = Self.windowCapturePixelSize(contentRect: f, pointPixelScale: scale)
        let scope = captureScope.snapshot()
        guard pw != scope.captureWidth || ph != scope.captureHeight else { return }
        _ = environment.restartCapture(pw, ph, scale, f.origin, true)
    }

    private func sharedAX(for window: SCWindow) -> AXUIElement? {
        if sharedAXWindow == nil {
            cacheSharedAXWindow(axWindow(for: window), for: window)
            if originalWindowFrame == nil, let ax = sharedAXWindow { originalWindowFrame = Self.axFrame(ax) }
        }
        return sharedAXWindow
    }

    private func cacheSharedAXWindow(_ ax: AXUIElement?, for window: SCWindow) {
        sharedAXWindow = ax
        let pinned: UITreeBuilder.PinnedWindow? = ax.flatMap { element in
            guard let pid = window.owningApplication?.processID else { return nil }
            let app = AXUIElementCreateApplication(pid)
            let name = window.owningApplication?.applicationName ?? ""
            return UITreeBuilder.PinnedWindow(windowID: window.windowID, app: app,
                                              window: element, appName: name)
        }
        pinnedLock.withLock { _pinnedAXWindow = pinned }
    }

    /// Main thread. Restores the shared window to its pre-resize frame, if cached.
    public func restoreSharedWindowFrame() {
        guard let ax = sharedAXWindow, let frame = originalWindowFrame else { return }
        var pos = frame.origin
        var size = frame.size
        if let p = AXValueCreate(.cgPoint, &pos) {
            AXUIElementSetAttributeValue(ax, kAXPositionAttribute as CFString, p)
        }
        if let s = AXValueCreate(.cgSize, &size) {
            AXUIElementSetAttributeValue(ax, kAXSizeAttribute as CFString, s)
        }
        environment.onStatus("restored window to \(Int(size.width))×\(Int(size.height)) pt")
        sharedAXWindow = nil
        originalWindowFrame = nil
    }

    /// Exact AX window match for an `SCWindow`: refreshes live CGWindow metadata,
    /// checks all four frame edges within 2 pt, verifies any non-empty title, and
    /// refuses ambiguous matches.
    private func axWindow(for window: SCWindow) -> AXUIElement? {
        guard let info = (CGWindowListCopyWindowInfo([.optionIncludingWindow],
                                                     CGWindowID(window.windowID)) as? [[String: Any]])?.first,
              let cgPID = (info[kCGWindowOwnerPID as String] as? pid_t)
                  ?? (info[kCGWindowOwnerPID as String] as? NSNumber).map({ pid_t($0.int32Value) }),
              let boundsDict = info[kCGWindowBounds as String] as? NSDictionary,
              let target = CGRect(dictionaryRepresentation: boundsDict) else { return nil }
        if let scPID = window.owningApplication?.processID, scPID != cgPID { return nil }
        let app = AXUIElementCreateApplication(cgPID)
        AXUIElementSetMessagingTimeout(app, 0.3)
        var value: AnyObject?
        guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &value) == .success,
              let axWindows = value as? [AXUIElement] else { return nil }
        let expectedTitle = (info[kCGWindowName as String] as? String).flatMap { $0.isEmpty ? nil : $0 }
            ?? window.title.flatMap { $0.isEmpty ? nil : $0 }
        var paired: [(element: AXUIElement, candidate: AXWindowCandidate)] = []
        paired.reserveCapacity(axWindows.count)
        for element in axWindows {
            guard let frame = Self.axFrame(element) else { continue }
            var title: String?
            if expectedTitle != nil {
                var t: AnyObject?
                if AXUIElementCopyAttributeValue(element, kAXTitleAttribute as CFString, &t) == .success {
                    title = t as? String
                }
            }
            paired.append((element, AXWindowCandidate(frame: frame, title: title)))
        }
        guard let matchIdx = Self.matchAXWindowIndex(
            targetFrame: target,
            expectedTitle: expectedTitle,
            candidates: paired.map(\.candidate)
        ) else { return nil }
        return paired[matchIdx].element
    }

    public static func axFrame(_ ax: AXUIElement) -> CGRect? {
        var posVal: AnyObject?
        var sizeVal: AnyObject?
        guard AXUIElementCopyAttributeValue(ax, kAXPositionAttribute as CFString, &posVal) == .success,
              AXUIElementCopyAttributeValue(ax, kAXSizeAttribute as CFString, &sizeVal) == .success,
              let pv = posVal, CFGetTypeID(pv) == AXValueGetTypeID(),
              let sv = sizeVal, CFGetTypeID(sv) == AXValueGetTypeID()
        else { return nil }
        var pos = CGPoint.zero
        var size = CGSize.zero
        AXValueGetValue(pv as! AXValue, .cgPoint, &pos)
        AXValueGetValue(sv as! AXValue, .cgSize, &size)
        return CGRect(origin: pos, size: size)
    }

    // MARK: - Lifecycle hooks (main thread)

    /// Main thread: screen locked — drop cached window list and revert single-window capture.
    public func handleScreenLocked() {
        enumeratedWindows.removeAll()
        if singleWindowID != 0 {
            revertToDisplay(reason: "screen locked while sharing a single window — reverting to full display")
        }
    }

    /// Main thread: session went off console — drop non-active window cache entries.
    public func handleSessionOffScreen() {
        enumeratedWindows.removeAll { $0.windowID != singleWindowID }
    }

    /// Main thread: clears active single-window state when the shared window closed,
    /// leaving `savedDisplayFilter` intact for post-disconnect restore or reconnect.
    public func clearWindowForClosedSession() {
        singleWindowID = 0
        sharedAXWindow = nil
        originalWindowFrame = nil
    }

    /// Main thread: takes and clears `savedDisplayFilter` when restoring full-display
    /// capture at `.ready` after a closed-window teardown.
    public func takeSavedDisplayFilter() -> SCContentFilter? {
        let saved = savedDisplayFilter
        savedDisplayFilter = nil
        return saved
    }

    /// Main thread: restores the window frame, clears `singleWindowID`, and returns
    /// any saved full-display filter for `HostDisplayController.scheduleRestore`.
    public func completeDisconnectRestore() -> SCContentFilter? {
        restoreSharedWindowFrame()
        singleWindowID = 0
        let saved = savedDisplayFilter
        savedDisplayFilter = nil
        return saved
    }

    /// Main thread: full cleanup when capture stops (`stop()` or `stopCaptureIfIdle()`).
    public func resetForStop() {
        restoreSharedWindowFrame()
        singleWindowID = 0
        savedDisplayFilter = nil
        sharedAXWindow = nil
        originalWindowFrame = nil
        enumeratedWindows.removeAll()
        pinnedLock.withLock { _pinnedAXWindow = nil }
    }
}
