import AppKit
public import CoreGraphics
public import Foundation
import GlassActCore
public import GlassActTransport
public import GlassActWire
public import ScreenCaptureKit

/// Coordinates Host display geometry (`RESIZE`), VirtualDisplay bring-up/teardown,
/// multi-display selection & overview snapshots (§4.10), CoreGraphics display
/// reconfiguration reconciliation, display-mode reapply & disconnect restore,
/// and link-pressure auto-scale (§4.9).
///
/// Concurrency (§8.8): primary mutable state is main-thread confined; the small
/// `geometrySettled` / `appliedDisplaySize` pair is lock-guarded so `encodeQueue`
/// can safely check `resolveGeometryFinalForHello()`, and `pendingDisplaySelected` /
/// `pendingDisplayListAfterSwitch` are `encodeQueue`-confined. Marked
/// `@unchecked Sendable` for explicit queue and `Task` hops without introducing
/// actors into the pixel path.
public final class HostDisplayController: @unchecked Sendable {
    /// Value snapshot of a `CGDisplayMode` for deterministic mode selection tests.
    public struct DisplayModeDescriptor: Sendable, Equatable {
        public let width: Int
        public let height: Int
        public let pixelWidth: Int
        public let pixelHeight: Int
        public let isUsableForDesktopGUI: Bool

        public init(
            width: Int,
            height: Int,
            pixelWidth: Int,
            pixelHeight: Int,
            isUsableForDesktopGUI: Bool
        ) {
            self.width = width
            self.height = height
            self.pixelWidth = pixelWidth
            self.pixelHeight = pixelHeight
            self.isUsableForDesktopGUI = isUsableForDesktopGUI
        }

        public init(_ mode: CGDisplayMode) {
            self.width = mode.width
            self.height = mode.height
            self.pixelWidth = mode.pixelWidth
            self.pixelHeight = mode.pixelHeight
            self.isUsableForDesktopGUI = mode.isUsableForDesktopGUI()
        }
    }

    /// Snapshot of single-window restore state passed into `scheduleRestore`.
    public struct WindowRestoreState: Sendable, Equatable {
        public var singleWindowID: UInt32
        public var hasOriginalWindowFrame: Bool
        public var hasSavedDisplayFilter: Bool

        public init(
            singleWindowID: UInt32 = 0,
            hasOriginalWindowFrame: Bool = false,
            hasSavedDisplayFilter: Bool = false
        ) {
            self.singleWindowID = singleWindowID
            self.hasOriginalWindowFrame = hasOriginalWindowFrame
            self.hasSavedDisplayFilter = hasSavedDisplayFilter
        }

        public var needsWindowRestore: Bool {
            singleWindowID != 0 || hasOriginalWindowFrame || hasSavedDisplayFilter
        }

        public var isClosedWindowPendingRestore: Bool {
            singleWindowID == 0 && hasSavedDisplayFilter
        }
    }

    /// External callbacks connecting `HostDisplayController` to capture, engine
    /// delivery, session lifecycle, and status reporting.
    public struct Environment: @unchecked Sendable {
        public var isRunning: () -> Bool
        public var isLiveSession: ((any HostSessionTransport)?) -> Bool
        public var activeTransport: () -> (any HostSessionTransport)?
        public var hasNoActiveViewer: () -> Bool
        public var isCapturing: () -> Bool
        public var isScreenLocked: () -> Bool
        public var isSessionOffScreen: () -> Bool
        public var refreshScreenLockState: () -> Void
        public var restartCaptureStream: (SCContentFilter, Int, Int) -> Bool
        public var retryCaptureNow: () -> Void
        public var displayMayBeBack: () -> Void
        public var onScopeChanged: () -> Void
        public var runOnEncodeQueue: (@escaping @Sendable () -> Void) -> Void
        public var isLiveEngine: (any HostSessionTransport) -> Bool
        public var onCaptureRestartedOnEncodeQueue: (_ width: Int, _ height: Int, _ inSession: Bool) -> Void
        public var setAutoScaleRecoveryOnEncodeQueue: ((pixels: Int, holdUS: UInt64)?) -> Void
        public var updateAutoScaleRecoveryPixelsOnEncodeQueue: (Int) -> Void
        public var setHostDisplaySizeOnEncodeQueue: (Int, Int) -> Void
        public var sendDisplayListOnEncodeQueue: ([WireDisplay], any HostSessionTransport) -> Void
        public var sendDisplaySelectedOnEncodeQueue: (WireDisplaySelection, any HostSessionTransport) -> Void
        public var sendDisplaySnapshotOnEncodeQueue: (WireDisplaySnapshot, any HostSessionTransport) -> Void
        public var reofferGeometryFinalOnEncodeQueue: (any HostSessionTransport) -> Void
        public var placePointerOnEncodeQueue: (CGPoint) -> Void
        public var disconnectViewer: (String) -> Void
        public var onStatus: (String) -> Void
        public var scheduleMainAfter: (TimeInterval, DispatchWorkItem) -> Void
        public var activeCaptureColorMode: () -> ColorMode
        public var setCaptureColorMode: (ColorMode) -> Void
        public var displaySupportsHDR: (CGDirectDisplayID) -> Bool
        public var suspendCaptureStream: () -> Void
        public var isCaptureWanted: () -> Bool
        public var monotonicSeconds: () -> TimeInterval
        public var prewarmVideoEncoders: (_ width: Int, _ height: Int) -> Void

        public init(
            isRunning: @escaping () -> Bool,
            isLiveSession: @escaping ((any HostSessionTransport)?) -> Bool,
            activeTransport: @escaping () -> (any HostSessionTransport)?,
            hasNoActiveViewer: @escaping () -> Bool,
            isCapturing: @escaping () -> Bool,
            isScreenLocked: @escaping () -> Bool,
            isSessionOffScreen: @escaping () -> Bool,
            refreshScreenLockState: @escaping () -> Void,
            restartCaptureStream: @escaping (SCContentFilter, Int, Int) -> Bool,
            retryCaptureNow: @escaping () -> Void,
            displayMayBeBack: @escaping () -> Void,
            onScopeChanged: @escaping () -> Void,
            runOnEncodeQueue: @escaping (@escaping @Sendable () -> Void) -> Void,
            isLiveEngine: @escaping (any HostSessionTransport) -> Bool,
            onCaptureRestartedOnEncodeQueue: @escaping (_ width: Int, _ height: Int, _ inSession: Bool) -> Void,
            setAutoScaleRecoveryOnEncodeQueue: @escaping ((pixels: Int, holdUS: UInt64)?) -> Void,
            updateAutoScaleRecoveryPixelsOnEncodeQueue: @escaping (Int) -> Void,
            setHostDisplaySizeOnEncodeQueue: @escaping (Int, Int) -> Void,
            sendDisplayListOnEncodeQueue: @escaping ([WireDisplay], any HostSessionTransport) -> Void,
            sendDisplaySelectedOnEncodeQueue: @escaping (WireDisplaySelection, any HostSessionTransport) -> Void,
            sendDisplaySnapshotOnEncodeQueue: @escaping (WireDisplaySnapshot, any HostSessionTransport) -> Void,
            reofferGeometryFinalOnEncodeQueue: @escaping (any HostSessionTransport) -> Void,
            placePointerOnEncodeQueue: @escaping (CGPoint) -> Void,
            disconnectViewer: @escaping (String) -> Void,
            onStatus: @escaping (String) -> Void,
            scheduleMainAfter: @escaping (TimeInterval, DispatchWorkItem) -> Void = { delay, work in
                DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
            },
            activeCaptureColorMode: @escaping () -> ColorMode = { .sRGB8 },
            setCaptureColorMode: @escaping (ColorMode) -> Void = { _ in },
            displaySupportsHDR: @escaping (CGDirectDisplayID) -> Bool = HostDisplayController.displaySupportsHDR,
            suspendCaptureStream: @escaping () -> Void = {},
            isCaptureWanted: @escaping () -> Bool = { true },
            monotonicSeconds: @escaping () -> TimeInterval = { Double(MonotonicClock.nowUS) / 1_000_000 },
            prewarmVideoEncoders: @escaping (_ width: Int, _ height: Int) -> Void = { _, _ in }
        ) {
            self.isRunning = isRunning
            self.isLiveSession = isLiveSession
            self.activeTransport = activeTransport
            self.hasNoActiveViewer = hasNoActiveViewer
            self.isCapturing = isCapturing
            self.isScreenLocked = isScreenLocked
            self.isSessionOffScreen = isSessionOffScreen
            self.refreshScreenLockState = refreshScreenLockState
            self.restartCaptureStream = restartCaptureStream
            self.retryCaptureNow = retryCaptureNow
            self.displayMayBeBack = displayMayBeBack
            self.onScopeChanged = onScopeChanged
            self.runOnEncodeQueue = runOnEncodeQueue
            self.isLiveEngine = isLiveEngine
            self.onCaptureRestartedOnEncodeQueue = onCaptureRestartedOnEncodeQueue
            self.setAutoScaleRecoveryOnEncodeQueue = setAutoScaleRecoveryOnEncodeQueue
            self.updateAutoScaleRecoveryPixelsOnEncodeQueue = updateAutoScaleRecoveryPixelsOnEncodeQueue
            self.setHostDisplaySizeOnEncodeQueue = setHostDisplaySizeOnEncodeQueue
            self.sendDisplayListOnEncodeQueue = sendDisplayListOnEncodeQueue
            self.sendDisplaySelectedOnEncodeQueue = sendDisplaySelectedOnEncodeQueue
            self.sendDisplaySnapshotOnEncodeQueue = sendDisplaySnapshotOnEncodeQueue
            self.reofferGeometryFinalOnEncodeQueue = reofferGeometryFinalOnEncodeQueue
            self.placePointerOnEncodeQueue = placePointerOnEncodeQueue
            self.disconnectViewer = disconnectViewer
            self.onStatus = onStatus
            self.scheduleMainAfter = scheduleMainAfter
            self.activeCaptureColorMode = activeCaptureColorMode
            self.setCaptureColorMode = setCaptureColorMode
            self.displaySupportsHDR = displaySupportsHDR
            self.suspendCaptureStream = suspendCaptureStream
            self.isCaptureWanted = isCaptureWanted
            self.monotonicSeconds = monotonicSeconds
            self.prewarmVideoEncoders = prewarmVideoEncoders
        }
    }

    private let captureScope: CaptureScopeState
    private let agentAccess: AgentAccess
    private let agentAudit: AgentAudit
    private let environment: Environment

    /// Guards `geometrySettled` and `appliedDisplaySize`, which are updated on
    /// `main` and inspected from `encodeQueue` during `makeEngine`.
    private let geometryStateLock = NSLock()
    private var _geometrySettled = false
    private var _appliedDisplaySize: (width: Int, height: Int)?

    /// Main-thread: the physical display a full-display capture shows, set when
    /// capture starts on it (0: not known yet).
    public private(set) var sharedDisplayID: CGDirectDisplayID = 0
    /// Main-thread: current active capture filter.
    public var lastFilter: SCContentFilter?
    /// Main-thread: original display mode before Client Resolution switched it.
    public private(set) var originalDisplayMode: CGDisplayMode?
    /// Main-thread: the mode behind `appliedDisplaySize`, for re-applying it.
    public private(set) var appliedDisplayMode: CGDisplayMode?
    /// Main-thread: display switch OR capture downscale — restore on disconnect.
    public private(set) var captureModified = false
    /// Main-thread: the viewer's last "Scale" request, to re-fit on display changes.
    public private(set) var lastScaleRequest: (widthPoints: Int, heightPoints: Int, scale: Int)?
    /// Main-thread: virtual display created for `GeometryMode.virtualDisplay`.
    public private(set) var virtualDisplay: VirtualDisplay?
    /// Main-thread: monotonic generation invalidating stale virtual-display bring-ups.
    private var virtualDisplayRequestGen: UInt64 = 0
    /// Main-thread: the physical display's capture filter, kept for virtual-display teardown.
    public private(set) var physicalFilter: SCContentFilter?
    /// Main-thread: whether the viewer subscribed to live display-list updates.
    public var viewerWantsDisplayList = false
    /// Main-thread: color mode negotiated with the active viewer (before display/virtual/window clamping).
    public private(set) var requestedColorMode: ColorMode = .sRGB8

    /// Main-thread: whether `displayID` supports HDR/EDR capture on this Mac
    /// (macOS 15+ Apple Silicon + display EDR headroom > 1.0).
    public static func displaySupportsHDR(_ displayID: CGDirectDisplayID) -> Bool {
        #if arch(arm64)
        guard #available(macOS 15.0, *) else { return false }
        let key = NSDeviceDescriptionKey("NSScreenNumber")
        guard let screen = NSScreen.screens.first(where: {
            ($0.deviceDescription[key] as? NSNumber)?.uint32Value == displayID
        }) else { return false }
        return screen.maximumPotentialExtendedDynamicRangeColorComponentValue > 1.0
        #else
        return false
        #endif
    }

    /// Main-thread: whether any online display on this Mac supports HDR/EDR capture.
    public static var anyDisplaySupportsHDR: Bool {
        #if arch(arm64)
        guard #available(macOS 15.0, *) else { return false }
        return NSScreen.screens.contains { $0.maximumPotentialExtendedDynamicRangeColorComponentValue > 1.0 }
        #else
        return false
        #endif
    }

    /// Main-thread: clamps `requested` to what the current capture target can deliver
    /// (virtual displays, single-window mode, and SDR-only displays clamp `.p3HDR10 → .p3_10`).
    public func effectiveColorMode(for requested: ColorMode) -> ColorMode {
        guard requested == .p3HDR10 else { return requested }
        guard captureScope.singleWindowID == 0,
              virtualDisplay == nil,
              environment.displaySupportsHDR(physicalDisplay) else {
            return .p3_10
        }
        return .p3HDR10
    }
    /// Main-thread: at most one display switch in flight at a time.
    public private(set) var displaySwitchInProgress = false
    /// Main-thread: at most one overview snapshot round in flight at a time.
    private var snapshotInFlight = false
    /// Minimum WindowServer settle time between removing a `VirtualDisplay` and
    /// starting a replacement `SCStream` on the physical display.
    public static let virtualDisplayTeardownSettleSeconds: TimeInterval = 0.5

    /// Main-thread: pending post-disconnect restore work item.
    private var pendingDisplayRestore: DispatchWorkItem?
    /// Main-thread: capture was suspended during virtual-display teardown or idle
    /// post-disconnect restore and must be rebuilt at native size before the next
    /// viewer session can receive frames.
    public private(set) var needsNativeCaptureOnNextViewer = false
    /// Main-thread: monotonic timestamp when the last `VirtualDisplay` finished tearing down.
    private var lastVirtualDisplayTeardownTime: TimeInterval?
    /// Main-thread: delayed native capture rebuild waiting out a virtual-display settle window.
    private var pendingNativeCaptureRestart: DispatchWorkItem?
    /// Main-thread: rate-limited mode re-apply history and debounce flags.
    private var displayReapplies: [Date] = []
    private var displayReapplyPending = false
    private var displayReconcilePending = false
    private var displayWatchRegistered = false
    package struct VirtualDisplayWakeSlot {
        let generation: UInt64
        let fire: () -> Void
    }

    /// Main-thread: active `VirtualDisplay` bring-up wakeup closure + query-in-flight guard.
    private var pendingVirtualDisplayWake: VirtualDisplayWakeSlot?
    private var virtualDisplayLookupInFlightGen: UInt64 = 0
    /// Main-thread: auto-scale rung state.
    public private(set) var autoScaledDown = false
    private var autoScaleFull: (width: Int, height: Int, pointScale: CGFloat)?
    public private(set) var autoScaleRecoverHoldS: UInt64 = 60
    private var autoScaleRecovered = false
    /// `encodeQueue`-confined: answer to the last display pick + fresh list flag,
    /// flushed once the rebuilt in-session engine enters `.running`.
    private var pendingDisplaySelected: WireDisplaySelection?
    private var pendingDisplayListAfterSwitch = false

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

    deinit {
        if displayWatchRegistered {
            CGDisplayRemoveReconfigurationCallback(Self.reconfigurationCallback,
                                                   Unmanaged.passUnretained(self).toOpaque())
        }
    }

    // MARK: - Thread-safe geometry flags

    public var geometrySettled: Bool {
        get { geometryStateLock.withLock { _geometrySettled } }
        set { geometryStateLock.withLock { _geometrySettled = newValue } }
    }

    public var appliedDisplaySize: (width: Int, height: Int)? {
        get { geometryStateLock.withLock { _appliedDisplaySize } }
        set { geometryStateLock.withLock { _appliedDisplaySize = newValue } }
    }

    /// Thread-safe (called from `encodeQueue` when constructing a `HostEngine`):
    /// verifies `geometrySettled` still matches the live display mode. If macOS
    /// reverted the display off `appliedDisplaySize` between reconnects, clears
    /// `geometrySettled` so the viewer renegotiates.
    public func resolveGeometryFinalForHello() -> Bool {
        let (settled, applied) = geometryStateLock.withLock { (_geometrySettled, _appliedDisplaySize) }
        guard settled else { return false }
        if let applied {
            let snap = captureScope.snapshot()
            let display: CGDirectDisplayID = (snap.sharedDisplayID != 0 && CGDisplayIsOnline(snap.sharedDisplayID) != 0)
                ? snap.sharedDisplayID : CGMainDisplayID()
            let now = CGDisplayBounds(display).size
            if Int(now.width) != applied.width || Int(now.height) != applied.height {
                environment.onStatus(
                    "display is \(Int(now.width))×\(Int(now.height)), not the \(applied.width)×\(applied.height) "
                    + "set for the viewer — renegotiating geometry")
                geometryStateLock.withLock { _geometrySettled = false }
                return false
            }
        }
        return true
    }

    /// Main-thread: the physical display the Host shares (or main display before capture starts).
    public var physicalDisplay: CGDirectDisplayID {
        sharedDisplayID != 0 && CGDisplayIsOnline(sharedDisplayID) != 0 ? sharedDisplayID : CGMainDisplayID()
    }

    /// Main-thread: the display ID capture should target (virtual display if active, else physical).
    public var activeCaptureDisplayID: CGDirectDisplayID {
        virtualDisplay?.displayID ?? physicalDisplay
    }

    /// Main-thread: updates `sharedDisplayID` and mirrors it into `CaptureScopeState`.
    public func setSharedDisplayID(_ id: CGDirectDisplayID) {
        sharedDisplayID = id
        if captureScope.setSharedDisplayID(id) {
            environment.onScopeChanged()
        }
    }

    /// Main-thread: invalidates any in-flight virtual-display bring-up Task so it
    /// cannot overwrite a single-window filter or a newer session.
    public func invalidateVirtualDisplayRequests() {
        virtualDisplayRequestGen &+= 1
    }

    /// Thread-safe: pixel size of the shared full display's current mode for
    /// `HOST_DISPLAY`; nil while a single window is shared.
    public func sharedDisplayPixelSize() -> (width: Int, height: Int)? {
        let snap = captureScope.snapshot()
        guard snap.singleWindowID == 0 else { return nil }
        let fallback: CGDirectDisplayID = (snap.sharedDisplayID != 0 && CGDisplayIsOnline(snap.sharedDisplayID) != 0)
            ? snap.sharedDisplayID : CGMainDisplayID()
        var display = fallback
        var count: UInt32 = 0
        let probe = CGPoint(x: snap.contentOrigin.x + 1, y: snap.contentOrigin.y + 1)
        if CGGetDisplaysWithPoint(probe, 1, &display, &count) != .success || count == 0 {
            display = fallback
        }
        guard let mode = CGDisplayCopyDisplayMode(display), mode.pixelWidth > 0 else { return nil }
        return (mode.pixelWidth, mode.pixelHeight)
    }

    // MARK: - Pure policy & geometry helpers

    /// Picks the index of the largest desktop-usable mode fitting within
    /// `widthPoints × heightPoints`, preferring HiDPI (higher `pixelWidth`) on ties.
    public static func bestFittingModeIndex(
        in modes: [DisplayModeDescriptor],
        widthPoints: Int,
        heightPoints: Int
    ) -> Int? {
        var bestIndex: Int?
        var bestArea = -1
        var bestPixelWidth = -1
        for (idx, mode) in modes.enumerated() {
            guard mode.isUsableForDesktopGUI,
                  mode.width <= widthPoints,
                  mode.height <= heightPoints else { continue }
            let area = mode.width * mode.height
            if area > bestArea || (area == bestArea && mode.pixelWidth > bestPixelWidth) {
                bestIndex = idx
                bestArea = area
                bestPixelWidth = mode.pixelWidth
            }
        }
        return bestIndex
    }

    /// Clamps requested virtual-display point dimensions and backing scale to
    /// valid bounds (points may be odd at 2×; forced even at 1×).
    public static func virtualDisplaySize(
        widthPoints: Int,
        heightPoints: Int,
        scale: Int
    ) -> (width: Int, height: Int, scale: Int) {
        let s = max(1, min(2, scale))
        var w = max(320, min(widthPoints, TileGrid.maxDimension / s))
        var h = max(200, min(heightPoints, TileGrid.maxDimension / s))
        if s == 1 { w &= ~1; h &= ~1 }
        return (w, h, s)
    }

    /// Auto-scale rung halving: halves pixel dimensions (rounded down to even)
    /// and halves `pointScale`.
    public static func halvedSize(
        width: Int,
        height: Int,
        pointScale: CGFloat
    ) -> (width: Int, height: Int, pointScale: CGFloat) {
        ((width / 2) & ~1, (height / 2) & ~1, pointScale / 2)
    }

    /// Auto-scale recovery hold backoff: doubles after a prior recovery (flapping),
    /// capped at 960 s (16 minutes).
    public static func nextAutoScaleRecoverHoldSeconds(current: UInt64, didRecoverBefore: Bool) -> UInt64 {
        didRecoverBefore ? min(current * 2, 960) : current
    }

    /// Post-disconnect display/window restore grace: 0 s on intentional disconnect
    /// or closed shared window; 5 s on unexpected drop so a fast reconnect keeps state.
    public static func displayRestoreGraceSeconds(clean: Bool, closedSharedWindow: Bool) -> Int {
        (clean || closedSharedWindow) ? 0 : 5
    }

    /// Sliding-window rate limit for display-mode re-applies (default: 3 per 60 s).
    /// Returns `true` and records `now` if allowed; `false` when budget is exhausted.
    @discardableResult
    public static func pruneAndCheckReapplyBudget(
        _ timestamps: inout [Date],
        now: Date,
        windowSeconds: TimeInterval = 60,
        limit: Int = 3
    ) -> Bool {
        let cutoff = now.addingTimeInterval(-windowSeconds)
        timestamps.removeAll { $0 < cutoff }
        guard timestamps.count < limit else { return false }
        timestamps.append(now)
        return true
    }

    /// The display's current mode, pixels per point (2 for a Retina mode).
    public static func pixelsPerPoint(_ display: CGDirectDisplayID) -> CGFloat {
        guard let mode = CGDisplayCopyDisplayMode(display), mode.width > 0 else { return 2 }
        return CGFloat(mode.pixelWidth) / CGFloat(mode.width)
    }

    /// The display under the middle of `rect` (global points), or 0.
    public static func display(containing rect: CGRect) -> CGDirectDisplayID {
        var display: CGDirectDisplayID = 0
        var count: UInt32 = 0
        guard CGGetDisplaysWithPoint(CGPoint(x: rect.midX, y: rect.midY), 1, &display, &count) == .success,
              count > 0 else { return 0 }
        return display
    }

    /// Reliable display-mode switch via a `.forAppOnly` configuration transaction
    /// so macOS automatically reverts on process exit or crash.
    @discardableResult
    public static func setDisplayMode(_ mode: CGDisplayMode, on display: CGDirectDisplayID) -> Bool {
        var config: CGDisplayConfigRef?
        guard CGBeginDisplayConfiguration(&config) == .success, let config else { return false }
        CGConfigureDisplayWithDisplayMode(config, display, mode, nil)
        return CGCompleteDisplayConfiguration(config, .forAppOnly) == .success
    }

    // MARK: - CoreGraphics display reconfiguration watching

    private static let reconfigurationCallback: CGDisplayReconfigurationCallBack = { display, flags, info in
        guard let info, !flags.contains(.beginConfigurationFlag) else { return }
        let controller = Unmanaged<HostDisplayController>.fromOpaque(info).takeUnretainedValue()
        DispatchQueue.main.async { controller.displayReconfigured(display, flags: flags) }
    }

    /// Main thread: registers CoreGraphics display reconfiguration callback (idempotent).
    public func startWatchingDisplayReconfiguration() {
        guard !displayWatchRegistered else { return }
        displayWatchRegistered = true
        CGDisplayRegisterReconfigurationCallback(Self.reconfigurationCallback,
                                                 Unmanaged.passUnretained(self).toOpaque())
    }

    /// Main thread: removes CoreGraphics display reconfiguration callback if registered.
    public func stopWatchingDisplayReconfiguration() {
        guard displayWatchRegistered else { return }
        displayWatchRegistered = false
        CGDisplayRemoveReconfigurationCallback(Self.reconfigurationCallback,
                                               Unmanaged.passUnretained(self).toOpaque())
    }

    /// Main thread. One display's reconfiguration finished.
    public func displayReconfigured(_ display: CGDirectDisplayID, flags: CGDisplayChangeSummaryFlags) {
        environment.displayMayBeBack()
        _ = triggerVirtualDisplayWakeIfMatching(display: display, flags: flags)
        if flags.contains(.unMirrorFlag) || flags.contains(.mirrorFlag) {
            // A virtual display's mirroring can be undone by the system.
            reapplyViewerModeIfReverted()
        }
        if flags.contains(.setModeFlag), display == physicalDisplay {
            captureScope.bumpGeneration()
            environment.onScopeChanged()
            let b = CGDisplayBounds(display)
            environment.onStatus("display mode changed → \(Int(b.width))×\(Int(b.height)) pt")
            if let d = sharedDisplayPixelSize() {
                environment.runOnEncodeQueue { [environment] in
                    environment.setHostDisplaySizeOnEncodeQueue(d.width, d.height)
                }
            }
            reapplyViewerModeIfReverted()
        }
        // One reconcile per burst: a rearrangement reports every display,
        // and a mode switch reports itself and each display it moves.
        guard !displayReconcilePending else { return }
        displayReconcilePending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            guard let self else { return }
            self.displayReconcilePending = false
            self.reconcileSharedDisplay()
            self.refreshDisplayListIfSubscribed(statusPrefix: "displays changed — sending the viewer a fresh list")
        }
    }

    /// Main thread. Re-sends `DISPLAY_LIST` if the live viewer previously requested it
    /// and current lock/window/permission policy allows sharing the list.
    public func refreshDisplayListIfSubscribed(statusPrefix: String? = nil) {
        guard viewerWantsDisplayList,
              let targetTransport = environment.activeTransport(),
              environment.isLiveSession(targetTransport),
              captureScope.singleWindowID == 0,
              !environment.isScreenLocked(),
              !environment.isSessionOffScreen(),
              agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else { return }
        if let statusPrefix { environment.onStatus(statusPrefix) }
        sendDisplayList(for: targetTransport)
    }

    /// Main thread. Called when `ScreenCapture` recovers from an interruption.
    public func captureRecovered(filter: SCContentFilter, displayID: CGDirectDisplayID?, isCapturing: Bool) {
        lastFilter = filter
        if virtualDisplay == nil, let displayID {
            setSharedDisplayID(displayID)
            captureScope.setContentOrigin(CGDisplayBounds(displayID).origin)
        }
        captureScope.setCaptureActive(isCapturing)
        reconcileSharedDisplay()
    }

    /// Main thread. Brings a full-display capture back in line with its display
    /// after an external change (user changes resolution or display layout).
    public func reconcileSharedDisplay() {
        guard environment.isRunning(),
              captureScope.singleWindowID == 0,
              virtualDisplay == nil,
              environment.isCapturing(),
              pendingDisplayRestore == nil else { return }
        let display = physicalDisplay
        let bounds = CGDisplayBounds(display)
        guard bounds.width > 0 else { return }
        let scope = captureScope.snapshot()
        if bounds.origin != scope.contentOrigin {
            captureScope.setContentOrigin(bounds.origin)
            environment.onStatus("shared display moved to \(Int(bounds.minX)),\(Int(bounds.minY)) — input follows it")
        }
        guard appliedDisplayMode == nil else { return }
        if captureModified {
            guard let request = lastScaleRequest else { return }
            let size = CaptureGeometry.scaledSize(of: bounds.size, toFit: request,
                                                  maxPixelsPerPoint: Self.pixelsPerPoint(display))
            let clamped = CaptureGeometry.clamp(size.w, size.h)
            guard clamped.w != scope.captureWidth || clamped.h != scope.captureHeight else { return }
            environment.onStatus("display changed to \(Int(bounds.width))×\(Int(bounds.height)) — capture re-fit to \(size.w)×\(size.h) px")
            restartCapture(pixelWidth: size.w, pixelHeight: size.h, pointScale: CGFloat(size.w) / bounds.width,
                           origin: bounds.origin, inSession: true)
        } else {
            guard let mode = CGDisplayCopyDisplayMode(display) else { return }
            let clamped = CaptureGeometry.clamp(mode.pixelWidth, mode.pixelHeight)
            guard clamped.w != scope.captureWidth || clamped.h != scope.captureHeight else { return }
            environment.onStatus("display changed to \(Int(bounds.width))×\(Int(bounds.height)) — capture follows "
                                 + "(\(mode.pixelWidth)×\(mode.pixelHeight) px)")
            restartCapture(pixelWidth: mode.pixelWidth, pixelHeight: mode.pixelHeight,
                           pointScale: CGFloat(mode.pixelWidth) / bounds.width,
                           origin: bounds.origin, inSession: true)
        }
    }

    /// Main thread. Re-applies the viewer's virtual-display or Client Resolution
    /// mode if macOS reverted it mid-session (rate-limited to 3/min).
    private func reapplyViewerModeIfReverted() {
        if let vd = virtualDisplay {
            guard vd.isOnline, !vd.isMirrored || !vd.isInMode, !displayReapplyPending else { return }
            displayReapplyPending = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                guard let self else { return }
                self.displayReapplyPending = false
                guard self.virtualDisplay === vd, vd.isOnline, !vd.isMirrored || !vd.isInMode else { return }
                guard Self.pruneAndCheckReapplyBudget(&self.displayReapplies, now: Date()) else { return }
                if !vd.isInMode {
                    vd.selectMode()
                    self.environment.onStatus("virtual display left \(vd.widthPoints)×\(vd.heightPoints) @\(vd.scale)x — restored")
                }
                if !vd.isMirrored {
                    self.environment.onStatus(vd.mirror(true)
                        ? "mirroring to the virtual display was lost — restored"
                        : "mirroring to the virtual display was lost — re-mirror refused")
                }
            }
            return
        }
        guard let applied = appliedDisplaySize, appliedDisplayMode != nil, !displayReapplyPending else { return }
        let now = CGDisplayBounds(physicalDisplay).size
        guard Int(now.width) != applied.width || Int(now.height) != applied.height else { return }
        displayReapplyPending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
            guard let self else { return }
            self.displayReapplyPending = false
            guard let applied = self.appliedDisplaySize, let mode = self.appliedDisplayMode else { return }
            let display = self.physicalDisplay
            let now = CGDisplayBounds(display).size
            guard Int(now.width) != applied.width || Int(now.height) != applied.height else { return }
            guard Self.pruneAndCheckReapplyBudget(&self.displayReapplies, now: Date()) else {
                self.environment.onStatus(
                    "display left \(applied.width)×\(applied.height) again — leaving it at "
                    + "\(Int(now.width))×\(Int(now.height)) (3 re-applies this minute)")
                return
            }
            let ok = Self.setDisplayMode(mode, on: display)
            let after = CGDisplayBounds(display).size
            self.environment.onStatus(ok && Int(after.width) == applied.width
                ? "display reverted to \(Int(now.width))×\(Int(now.height)) — re-applied \(applied.width)×\(applied.height) for the viewer"
                : "display reverted to \(Int(now.width))×\(Int(now.height)) — re-applying \(applied.width)×\(applied.height) refused")
        }
    }

    // MARK: - RESIZE & capture rebuild (§3.5, §4.10)

    /// `encodeQueue` entrypoint for `HostEngine.onResizeRequested`.
    public func handleResizeRequestFromEngine(
        mode requested: Int,
        widthPoints w: Int,
        heightPoints h: Int,
        scale: Int,
        transport: any HostSessionTransport,
        highRefresh: Bool = false,
        colorMode: ColorMode = .sRGB8
    ) {
        let tid = ObjectIdentifier(transport)
        guard agentAccess.matches(transportID: tid) else { return }
        var mode = requested
        if mode == Int(GeometryMode.clientResolution) || mode == Int(GeometryMode.virtualDisplay),
           let denial = agentAccess.admitShare(transportID: tid) {
            environment.onStatus("geometry mode \(mode) refused (\(denial.reason)) — native instead")
            mode = Int(GeometryMode.native)
        }
        environment.onStatus("geometry requested: mode \(mode) \(w)×\(h) @\(scale)x")
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, let transport, self.environment.isLiveSession(transport) else { return }
            self.requestedColorMode = colorMode
            if mode == Int(GeometryMode.native) && !self.captureModified {
                self.geometrySettled = true
                self.environment.onStatus("already native — proceeding")
                self.reofferGeometryFinal(for: transport)
            } else {
                self.applyResize(mode: mode, widthPoints: w, heightPoints: h, scale: scale,
                                 highRefresh: highRefresh, for: transport)
            }
        }
    }

    /// `encodeQueue` entrypoint for `HostEngine.onColorModeRequested` (when a viewer
    /// negotiates a color upgrade with `geoMode == none`).
    public func handleColorModeRequestFromEngine(
        _ colorMode: ColorMode,
        transport: any HostSessionTransport
    ) {
        let tid = ObjectIdentifier(transport)
        guard agentAccess.matches(transportID: tid) else { return }
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, let transport, self.environment.isLiveSession(transport) else { return }
            self.requestedColorMode = colorMode
            self.geometrySettled = true
            self.reofferGeometryFinal(for: transport)
        }
    }

    /// Main thread. Apply a viewer RESIZE request and rebuild in session (or re-offer final HELLO).
    public func applyResize(
        mode requestedMode: Int,
        widthPoints: Int,
        heightPoints: Int,
        scale: Int,
        highRefresh: Bool = false,
        for targetTransport: any HostSessionTransport
    ) {
        guard environment.isLiveSession(targetTransport) else { return }
        if captureScope.singleWindowID != 0 {
            geometrySettled = true
            environment.onStatus("resize: ignored while sharing a single window — re-offering final")
            reofferGeometryFinal(for: targetTransport)
            return
        }
        var mode = requestedMode
        if (mode == Int(GeometryMode.clientResolution) || mode == Int(GeometryMode.virtualDisplay)),
           let denial = agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) {
            environment.onStatus("geometry mode \(mode) refused (\(denial.reason)) — native instead")
            mode = Int(GeometryMode.native)
        }
        geometrySettled = true // whatever happens, the next HELLO is final
        if mode != Int(GeometryMode.scale) { lastScaleRequest = nil }
        guard environment.isRunning() else { environment.onStatus("resize: ignored (not running)"); return }
        guard lastFilter != nil else { environment.onStatus("resize: ignored (no capture filter)"); return }
        if mode == Int(GeometryMode.virtualDisplay) {
            applyVirtualDisplay(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                highRefresh: highRefresh, for: targetTransport)
            return
        }
        if virtualDisplay != nil {
            tearDownVirtualDisplay()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.environment.isLiveSession(targetTransport) else { return }
                self.applyResize(mode: mode, widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                 for: targetTransport)
            }
            return
        }
        if mode == Int(GeometryMode.native) {
            restoreDisplayMode()
            captureModified = false
            let display = physicalDisplay
            let bounds = CGDisplayBounds(display)
            environment.onStatus("resize: restored to native")
            if let m = CGDisplayCopyDisplayMode(display) {
                restartCapture(pixelWidth: m.pixelWidth, pixelHeight: m.pixelHeight,
                               pointScale: CGFloat(m.pixelWidth) / bounds.width,
                               inSession: true)
            } else {
                reofferGeometryFinal(for: targetTransport)
            }
            return
        }
        captureModified = true
        let display = physicalDisplay
        let scope = captureScope.snapshot()
        if mode == Int(GeometryMode.clientResolution) {
            guard let modes = CGDisplayCopyAllDisplayModes(
                display, [kCGDisplayShowDuplicateLowResolutionModes: true] as CFDictionary)
                as? [CGDisplayMode] else {
                environment.onStatus("resize: no display modes")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            let descriptors = modes.map(DisplayModeDescriptor.init)
            guard let bestIdx = Self.bestFittingModeIndex(in: descriptors,
                                                          widthPoints: widthPoints,
                                                          heightPoints: heightPoints) else {
                environment.onStatus("resize: no mode fits \(widthPoints)×\(heightPoints) — staying native")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            let target = modes[bestIdx]
            let current = CGDisplayCopyDisplayMode(display)
            if target.pixelWidth == scope.captureWidth && target.pixelHeight == scope.captureHeight
                && current?.width == target.width && current?.height == target.height {
                captureModified = originalDisplayMode != nil
                environment.onStatus("resize: already at \(target.width)×\(target.height) — re-offering final")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            environment.onStatus("resize: best fit \(target.width)×\(target.height) (\(target.pixelWidth)×\(target.pixelHeight) px)")
            if originalDisplayMode == nil {
                originalDisplayMode = CGDisplayCopyDisplayMode(display)
            }
            let switched = Self.setDisplayMode(target, on: display)
            appliedDisplaySize = switched ? (target.width, target.height) : nil
            appliedDisplayMode = switched ? target : nil
            let pw = target.pixelWidth
            let ph = target.pixelHeight
            let now = CGDisplayBounds(display)
            if switched && Int(now.width) == target.width {
                environment.onStatus("resize: host display → \(target.width)×\(target.height) (\(pw)×\(ph) px)")
            } else {
                environment.onStatus("resize: display switch to \(target.width)×\(target.height) refused — display stays "
                                     + "\(Int(now.width))×\(Int(now.height)), capture scaled to \(pw)×\(ph) px")
            }
            restartCapture(pixelWidth: pw, pixelHeight: ph,
                           pointScale: CGFloat(pw) / max(1, now.width),
                           inSession: true)
        } else {
            let bounds = CGDisplayBounds(display)
            lastScaleRequest = (widthPoints, heightPoints, scale)
            let (pw, ph) = CaptureGeometry.scaledSize(of: bounds.size, toFit: (widthPoints, heightPoints, scale),
                                                      maxPixelsPerPoint: Self.pixelsPerPoint(display))
            if pw == scope.captureWidth && ph == scope.captureHeight {
                captureModified = CGDisplayCopyDisplayMode(display).map { $0.pixelWidth != pw } ?? false
                environment.onStatus("resize: capture already \(pw)×\(ph) — re-offering final")
                reofferGeometryFinal(for: targetTransport)
                return
            }
            environment.onStatus("resize: capture scaled → \(pw)×\(ph) px (display native)")
            restartCapture(pixelWidth: pw, pixelHeight: ph,
                           pointScale: CGFloat(pw) / bounds.width,
                           inSession: true)
        }
    }

    /// Main thread. Rebuilds the SCK stream at a new output size and reconfigures
    /// or resets the session. Preserves auto-scale's halved rung across geometry changes.
    @discardableResult
    public func restartCapture(
        pixelWidth: Int,
        pixelHeight: Int,
        pointScale: CGFloat,
        origin: CGPoint? = nil,
        inSession: Bool = false,
        atRung: Bool = false
    ) -> Bool {
        guard environment.isRunning(), let filter = lastFilter else { return false }
        var (pixelWidth, pixelHeight, pointScale) = (pixelWidth, pixelHeight, pointScale)
        if autoScaledDown, !atRung, captureScope.singleWindowID == 0 {
            autoScaleFull = (pixelWidth, pixelHeight, pointScale)
            captureModified = true
            let full = pixelWidth * pixelHeight
            environment.runOnEncodeQueue { [environment] in
                environment.updateAutoScaleRecoveryPixelsOnEncodeQueue(full)
            }
            (pixelWidth, pixelHeight, pointScale) = Self.halvedSize(width: pixelWidth, height: pixelHeight,
                                                                    pointScale: pointScale)
        }
        let size = CaptureGeometry.clamp(pixelWidth, pixelHeight)
        (pixelWidth, pixelHeight) = (size.w, size.h)
        let resolvedOrigin = origin ?? CGDisplayBounds(physicalDisplay).origin
        captureScope.setGeometry(origin: resolvedOrigin, pixelScale: pointScale * size.factor,
                                 captureWidth: pixelWidth, captureHeight: pixelHeight)
        let desiredColor = effectiveColorMode(for: requestedColorMode)
        environment.setCaptureColorMode(desiredColor)
        guard environment.restartCaptureStream(filter, pixelWidth, pixelHeight) else { return false }
        cancelPendingNativeCaptureRestart()
        needsNativeCaptureOnNextViewer = false
        lastVirtualDisplayTeardownTime = nil
        let finalW = pixelWidth, finalH = pixelHeight
        environment.runOnEncodeQueue { [environment] in
            environment.onCaptureRestartedOnEncodeQueue(finalW, finalH, inSession)
        }
        return true
    }

    /// Main thread. Re-offers HELLO with `geometryFinal` on the live connection.
    /// If the negotiated color mode requires switching capture format/color space
    /// (e.g. `sRGB8 → p3_8 / p3_10 / p3HDR10`), restarts capture in-session first
    /// so the final HELLO carries the exact active `pixfmt` and color caps.
    public func reofferGeometryFinal(for targetTransport: any HostSessionTransport) {
        let desiredColor = effectiveColorMode(for: requestedColorMode)
        if desiredColor != environment.activeCaptureColorMode(),
           environment.isRunning(), lastFilter != nil {
            let scope = captureScope.snapshot()
            if scope.captureWidth > 0 && scope.captureHeight > 0 {
                geometrySettled = true
                environment.onStatus("color mode → \(desiredColor)")
                if restartCapture(pixelWidth: scope.captureWidth, pixelHeight: scope.captureHeight,
                                  pointScale: max(1, scope.pixelScale), origin: scope.contentOrigin,
                                  inSession: true, atRung: true) {
                    return
                }
            }
        }
        environment.runOnEncodeQueue { [environment, weak targetTransport] in
            guard let targetTransport else { return }
            environment.reofferGeometryFinalOnEncodeQueue(targetTransport)
        }
    }

    // MARK: - Display choice & snapshots (§4.10)

    /// `encodeQueue` entrypoint for `HostEngine.onDisplaySelect`.
    public func handleDisplaySelectFromEngine(
        displayID: UInt32,
        placePointer place: Bool,
        x: Int32,
        y: Int32,
        transport: any HostSessionTransport
    ) {
        let tid = ObjectIdentifier(transport)
        if let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied(displayID == 0 ? "display list" : "display select", denial.reason)
            if displayID == 0 {
                environment.sendDisplayListOnEncodeQueue([], transport)
            } else {
                environment.sendDisplaySelectedOnEncodeQueue(
                    WireDisplaySelection(requestedID: displayID, status: .notOffered, displayID: 0),
                    transport)
            }
            return
        }
        if displayID != 0 {
            let isAgent = agentAccess.isAgentDriving(for: tid)
            if isAgent && (environment.isScreenLocked() || environment.isSessionOffScreen()) {
                agentAudit.denied("display select",
                                  "agents cannot switch displays while the screen is locked or off console")
                environment.sendDisplaySelectedOnEncodeQueue(
                    WireDisplaySelection(requestedID: displayID, status: .notNow, displayID: 0),
                    transport)
                return
            }
            if let denial = agentAccess.admit(transportID: tid, agentInput: isAgent) {
                agentAudit.denied("display select", denial.reason)
                environment.sendDisplaySelectedOnEncodeQueue(
                    WireDisplaySelection(requestedID: displayID, status: .notNow, displayID: 0),
                    transport)
                return
            }
        }
        DispatchQueue.main.async { [weak self, weak transport] in
            guard let self, let transport, self.environment.isLiveSession(transport) else { return }
            self.handleDisplaySelect(displayID, pointer: place ? CGPoint(x: Int(x), y: Int(y)) : nil,
                                     for: transport)
        }
    }

    /// `encodeQueue` entrypoint for `HostEngine.onDisplaySnapshotRequest`.
    public func handleDisplaySnapshotRequestFromEngine(
        maxSide: UInt16,
        transport: any HostSessionTransport
    ) {
        let tid = ObjectIdentifier(transport)
        if environment.isScreenLocked() || environment.isSessionOffScreen() {
            environment.onStatus("display snapshots refused: the screen is locked or off console")
            DispatchQueue.main.async { [weak self] in self?.environment.refreshScreenLockState() }
            return
        }
        if let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied("display snapshots", denial.reason)
            return
        }
        DispatchQueue.main.async { [weak self, weak transport] in
            self?.sendDisplaySnapshots(maxSide: Int(maxSide), transport: transport)
        }
    }

    /// Main thread. `DISPLAY_SELECT`: 0 sends the list; non-zero switches display in session.
    public func handleDisplaySelect(
        _ id: UInt32,
        pointer asked: CGPoint?,
        for targetTransport: any HostSessionTransport
    ) {
        guard environment.isLiveSession(targetTransport) else { return }
        let tid = ObjectIdentifier(targetTransport)
        func refuse(_ status: WireDisplaySelection.Status, _ why: String) {
            let shown = physicalDisplay, b = CGDisplayBounds(shown)
            let scope = captureScope.snapshot()
            let answer = WireDisplaySelection(requestedID: id, status: status, displayID: shown,
                                              x: Int32(b.minX), y: Int32(b.minY),
                                              width: UInt16(clamping: Int(b.width)), height: UInt16(clamping: Int(b.height)),
                                              pictureWidth: UInt16(clamping: scope.captureWidth),
                                              pictureHeight: UInt16(clamping: scope.captureHeight))
            environment.onStatus("display pick \(id) refused: \(why)")
            environment.runOnEncodeQueue { [environment, weak targetTransport] in
                guard let targetTransport else { return }
                environment.sendDisplaySelectedOnEncodeQueue(answer, targetTransport)
            }
        }
        if let denial = agentAccess.admitShare(transportID: tid) {
            agentAudit.denied(id == 0 ? "display list" : "display select", denial.reason)
            if id == 0 {
                environment.runOnEncodeQueue { [environment, weak targetTransport] in
                    guard let targetTransport else { return }
                    environment.sendDisplayListOnEncodeQueue([], targetTransport)
                }
            } else {
                refuse(.notOffered, denial.reason)
            }
            return
        }
        if id == 0 {
            if captureScope.singleWindowID != 0 {
                environment.runOnEncodeQueue { [environment, weak targetTransport] in
                    guard let targetTransport else { return }
                    environment.sendDisplayListOnEncodeQueue([], targetTransport)
                }
                return
            }
            viewerWantsDisplayList = true
            if environment.isScreenLocked() || environment.isSessionOffScreen() {
                environment.runOnEncodeQueue { [environment, weak targetTransport] in
                    guard let targetTransport else { return }
                    environment.sendDisplayListOnEncodeQueue([], targetTransport)
                }
                return
            }
            sendDisplayList(for: targetTransport)
            return
        }
        if agentAccess.isAgentDriving(for: tid), environment.isScreenLocked() || environment.isSessionOffScreen() {
            agentAudit.denied("display select", "agents cannot switch displays while the screen is locked or off console")
            refuse(.notNow, "agents cannot switch displays while the screen is locked or off console")
            return
        }
        guard environment.isRunning(), lastFilter != nil, captureScope.singleWindowID == 0, !displaySwitchInProgress else {
            refuse(.notNow, displaySwitchInProgress ? "another switch is under way" : "not sharing a whole display")
            return
        }
        guard virtualDisplay == nil, appliedDisplayMode == nil else {
            refuse(.notNow, virtualDisplay != nil ? "a virtual display mirrors every display into one"
                                                  : "Client Resolution has switched the shared display's mode")
            return
        }
        displaySwitchInProgress = true
        Task { [weak self, weak targetTransport] in
            let displays = try? await ShareableDisplays.fetch(requiring: id == 0 ? nil : CGDirectDisplayID(id))
            await MainActor.run {
                guard let self else { return }
                guard let targetTransport, self.environment.isLiveSession(targetTransport) else {
                    self.displaySwitchInProgress = false
                    return
                }
                guard self.agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
                    self.displaySwitchInProgress = false
                    refuse(.notOffered, "session no longer permitted to switch displays")
                    return
                }
                if self.agentAccess.isAgentDriving(for: tid),
                   self.environment.isScreenLocked() || self.environment.isSessionOffScreen() {
                    self.displaySwitchInProgress = false
                    self.agentAudit.denied("display select",
                                           "agents cannot switch displays while the screen is locked or off console")
                    refuse(.notNow, "agents cannot switch displays while the screen is locked or off console")
                    return
                }
                let offered = (displays ?? []).map(\.displayID)
                guard self.environment.isRunning(), self.captureScope.singleWindowID == 0,
                      DisplayChoice.displayToShare(requested: id, offered: offered, fallback: 0) == id,
                      let display = displays?.first(where: { $0.displayID == id }) else {
                    self.displaySwitchInProgress = false
                    refuse(.notOffered, "display \(id) isn't offered (offered: \(offered))")
                    return
                }
                self.switchDisplay(to: display, requested: id, pointer: asked, for: targetTransport)
            }
        }
    }

    /// `encodeQueue`. Live permission + lock/off-console guard before posting a
    /// synthetic pointer move/drag for a display pick.
    private func canPlacePointer(for transportID: ObjectIdentifier) -> Bool {
        let isAgent = agentAccess.isAgentDriving(for: transportID)
        if isAgent && (environment.isScreenLocked() || environment.isSessionOffScreen()) { return false }
        return agentAccess.admit(transportID: transportID, agentInput: isAgent) == nil
    }

    /// Main thread.
    private func switchDisplay(
        to display: SCDisplay,
        requested id: UInt32,
        pointer asked: CGPoint?,
        for targetTransport: any HostSessionTransport
    ) {
        guard environment.isLiveSession(targetTransport) else {
            displaySwitchInProgress = false
            return
        }
        let tid = ObjectIdentifier(targetTransport)
        let did = display.displayID
        let bounds = CGDisplayBounds(did)
        let rect = DisplayChoice.Rect(x: bounds.minX, y: bounds.minY, width: bounds.width, height: bounds.height)
        let placed = DisplayChoice.pointerPlacement(asked: asked.map { (Double($0.x), Double($0.y)) }, on: rect)
        let point = CGPoint(x: placed.x, y: placed.y)
        func answer(pointerPlaced: Bool = true) -> WireDisplaySelection {
            let scope = captureScope.snapshot()
            return WireDisplaySelection(
                requestedID: id, status: .ok, displayID: did,
                x: Int32(bounds.minX), y: Int32(bounds.minY),
                width: UInt16(clamping: Int(bounds.width)), height: UInt16(clamping: Int(bounds.height)),
                pictureWidth: UInt16(clamping: scope.captureWidth),
                pictureHeight: UInt16(clamping: scope.captureHeight),
                pointerPlaced: pointerPlaced,
                pointerX: Int32(placed.x.rounded()), pointerY: Int32(placed.y.rounded()))
        }
        if did == physicalDisplay {
            let scope = captureScope.snapshot()
            let okAnswer = answer(pointerPlaced: true)
            let refusedAnswer = WireDisplaySelection(
                requestedID: id, status: .notNow, displayID: did,
                x: Int32(bounds.minX), y: Int32(bounds.minY),
                width: UInt16(clamping: Int(bounds.width)), height: UInt16(clamping: Int(bounds.height)),
                pictureWidth: UInt16(clamping: scope.captureWidth),
                pictureHeight: UInt16(clamping: scope.captureHeight))
            let notOfferedAnswer = WireDisplaySelection(
                requestedID: id, status: .notOffered, displayID: did,
                x: Int32(bounds.minX), y: Int32(bounds.minY),
                width: UInt16(clamping: Int(bounds.width)), height: UInt16(clamping: Int(bounds.height)),
                pictureWidth: UInt16(clamping: scope.captureWidth),
                pictureHeight: UInt16(clamping: scope.captureHeight))
            environment.runOnEncodeQueue { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.environment.isLiveEngine(targetTransport) else { return }
                guard self.agentAccess.admitShare(transportID: tid) == nil else {
                    self.environment.sendDisplaySelectedOnEncodeQueue(notOfferedAnswer, targetTransport)
                    return
                }
                guard self.canPlacePointer(for: tid) else {
                    self.agentAudit.denied("display select", "pointer placement denied")
                    self.environment.sendDisplaySelectedOnEncodeQueue(refusedAnswer, targetTransport)
                    return
                }
                self.environment.placePointerOnEncodeQueue(point)
                self.environment.sendDisplaySelectedOnEncodeQueue(okAnswer, targetTransport)
            }
            displaySwitchInProgress = false
            return
        }
        let previous = (filter: lastFilter, display: sharedDisplayID)
        lastFilter = SCContentFilter(display: display, excludingWindows: [])
        setSharedDisplayID(did)
        var (pw, ph) = (Int(bounds.width), Int(bounds.height))
        if let request = lastScaleRequest {
            (pw, ph) = CaptureGeometry.scaledSize(of: bounds.size, toFit: request,
                                                  maxPixelsPerPoint: Self.pixelsPerPoint(did))
        } else if let mode = CGDisplayCopyDisplayMode(did) {
            (pw, ph) = (mode.pixelWidth, mode.pixelHeight)
        }
        environment.onStatus("display pick \(id): sharing display \(did) at \(Int(bounds.minX)),\(Int(bounds.minY)) "
                             + "\(Int(bounds.width))×\(Int(bounds.height)) pt")
        guard restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: CGFloat(pw) / max(1, bounds.width),
                             origin: bounds.origin, inSession: true) else {
            lastFilter = previous.filter
            setSharedDisplayID(previous.display)
            displaySwitchInProgress = false
            let failed = WireDisplaySelection(requestedID: id, status: .failed, displayID: physicalDisplay)
            environment.runOnEncodeQueue { [environment, weak targetTransport] in
                guard let targetTransport else { return }
                environment.sendDisplaySelectedOnEncodeQueue(failed, targetTransport)
            }
            if environment.isLiveSession(targetTransport) {
                environment.disconnectViewer("display pick \(id): the capture couldn't be rebuilt — viewer disconnected")
            }
            return
        }
        let placedAnswer = answer(pointerPlaced: true)
        let unplacedAnswer = answer(pointerPlaced: false)
        environment.runOnEncodeQueue { [weak self, weak targetTransport] in
            guard let self else { return }
            defer { DispatchQueue.main.async { self.displaySwitchInProgress = false } }
            guard let targetTransport, self.environment.isLiveEngine(targetTransport) else { return }
            let shareAllowed = self.agentAccess.admitShare(transportID: tid) == nil
            let mayPlace = shareAllowed && self.canPlacePointer(for: tid)
            if mayPlace {
                self.environment.placePointerOnEncodeQueue(point)
            } else {
                self.agentAudit.denied("display select", "pointer placement denied after display switch")
            }
            self.pendingDisplaySelected = mayPlace ? placedAnswer : unplacedAnswer
            if shareAllowed {
                self.pendingDisplayListAfterSwitch = true
            }
        }
    }

    /// `encodeQueue`: flushes any pending `DISPLAY_SELECTED` answer and follow-up
    /// `DISPLAY_LIST` once an in-session rebuilt engine transitions to `.running`.
    public func flushPendingDisplaySwitchOnHandshakeComplete(for transport: any HostSessionTransport) {
        if let answer = pendingDisplaySelected {
            pendingDisplaySelected = nil
            environment.sendDisplaySelectedOnEncodeQueue(answer, transport)
            environment.onStatus(
                "display pick \(answer.requestedID) answered: sharing display \(answer.displayID) "
                + "at \(answer.x),\(answer.y) \(answer.width)×\(answer.height) pt, picture "
                + "\(answer.pictureWidth)×\(answer.pictureHeight)")
        }
        if pendingDisplayListAfterSwitch {
            pendingDisplayListAfterSwitch = false
            DispatchQueue.main.async { [weak self, weak transport] in
                guard let self, let transport, self.environment.isLiveSession(transport) else { return }
                self.sendDisplayList(for: transport)
            }
        }
    }

    /// Configures `SCScreenshotManager` capture for SDR (`32BGRA` sRGB) or 10-bit
    /// Display P3 PQ HDR (`RGB10A2` + `.hdrCanonicalDisplay` on macOS 15+ Apple silicon).
    private static func configureScreenshot(_ config: SCStreamConfiguration, width: Int, height: Int, hdr: Bool) {
        config.width = width
        config.height = height
        config.showsCursor = false
        if hdr {
            // Set captureDynamicRange first: Apple's setter resets pixelFormat and
            // colorSpaceName when switching to HDR, after which we pin Display P3 PQ
            // without touching colorMatrix.
            #if arch(arm64)
            if #available(macOS 15.0, *) {
                config.captureDynamicRange = .hdrCanonicalDisplay
            }
            #else
            if #available(macOS 15.0, *) {
                config.captureDynamicRange = .SDR
            }
            #endif
            config.pixelFormat = kCVPixelFormatType_ARGB2101010LEPacked
            config.colorSpaceName = CGColorSpace.displayP3_PQ
        } else {
            if #available(macOS 15.0, *) {
                config.captureDynamicRange = .SDR
            }
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.colorSpaceName = CGColorSpace.sRGB
        }
    }

    /// Main thread. Returns online display IDs that should capture HDR stills
    /// (only when the active capture session itself is HDR and the display has EDR headroom).
    private func hdrStillDisplayIDs() -> Set<CGDirectDisplayID> {
        guard environment.activeCaptureColorMode().isHDR else { return [] }
        var ids: Set<CGDirectDisplayID> = []
        let key = NSDeviceDescriptionKey("NSScreenNumber")
        for screen in NSScreen.screens {
            if let n = screen.deviceDescription[key] as? NSNumber {
                let id = CGDirectDisplayID(n.uint32Value)
                if environment.displaySupportsHDR(id) { ids.insert(id) }
            }
        }
        return ids
    }

    /// Main thread. `DISPLAY_SNAPSHOT` (0x66): still of every offered physical display
    /// (HDR AVIF on HDR displays during HDR sessions, otherwise lossy WebP).
    public func sendDisplaySnapshots(maxSide: Int, transport: (any HostSessionTransport)?) {
        guard let transport, environment.isLiveSession(transport),
              !snapshotInFlight, captureScope.singleWindowID == 0,
              !environment.isScreenLocked(), !environment.isSessionOffScreen() else { return }
        let tid = ObjectIdentifier(transport)
        guard agentAccess.admitShare(transportID: tid) == nil else { return }
        snapshotInFlight = true
        let own = virtualDisplay?.displayID
        let hdrDisplays = hdrStillDisplayIDs()
        Task { [weak self, weak transport] in
            defer {
                DispatchQueue.main.async { [weak self] in self?.snapshotInFlight = false }
            }
            guard let self, let transport else { return }
            guard let displays = try? await ShareableDisplays.fetch()
            else { return }
            var total = 0, sent = 0, avifSent = 0, webpSent = 0
            for d in displays.prefix(16) where d.displayID != own {
                guard !self.environment.isScreenLocked(),
                      !self.environment.isSessionOffScreen(),
                      self.captureScope.singleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { break }
                let (tw, th) = HostImageEncoder.snapshotSize(
                    sourceWidth: CGFloat(d.width), sourceHeight: CGFloat(d.height), requestedMaxSide: maxSide)
                let filter = SCContentFilter(display: d, excludingWindows: [])
                var useHDR = hdrDisplays.contains(d.displayID)
                let config = SCStreamConfiguration()
                Self.configureScreenshot(config, width: tw, height: th, hdr: useHDR)
                var captured = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
                if captured == nil && useHDR {
                    useHDR = false
                    let sdrConfig = SCStreamConfiguration()
                    Self.configureScreenshot(sdrConfig, width: tw, height: th, hdr: false)
                    captured = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: sdrConfig)
                }
                guard let cg = captured,
                      let encoded = HostImageEncoder.encodeSnapshot(
                          cg, preferHDR: useHDR, quality: 65,
                          maxBytes: Int(ControlMessage.maxBodyLength) - 16)
                else { continue }
                let snap = WireDisplaySnapshot(displayID: d.displayID, format: encoded.format,
                                               width: UInt16(clamping: encoded.width),
                                               height: UInt16(clamping: encoded.height),
                                               bytes: encoded.bytes)
                total += encoded.bytes.count
                sent += 1
                if encoded.format == WindowThumbFormat.avif { avifSent += 1 } else { webpSent += 1 }
                self.environment.runOnEncodeQueue { [weak self, weak transport] in
                    guard let self, let transport,
                          self.environment.isLiveEngine(transport),
                          !self.environment.isScreenLocked(),
                          !self.environment.isSessionOffScreen(),
                          self.captureScope.singleWindowID == 0,
                          self.agentAccess.admitShare(transportID: tid) == nil else { return }
                    self.environment.sendDisplaySnapshotOnEncodeQueue(snap, transport)
                }
            }
            if sent > 0 {
                let codecLabel: String = switch (avifSent > 0, webpSent > 0) {
                case (true, false): "HDR AVIF"
                case (true, true): "HDR AVIF/WebP"
                default: "WebP"
                }
                self.environment.onStatus("sent display snapshots: \(sent) display(s), \(total) bytes (\(codecLabel))")
            }
        }
    }

    /// Main thread. `DISPLAY_LIST`: every display capture sees except the Host's virtual display.
    public func sendDisplayList(for targetTransport: any HostSessionTransport) {
        guard environment.isLiveSession(targetTransport),
              !environment.isScreenLocked(),
              !environment.isSessionOffScreen(),
              captureScope.singleWindowID == 0 else { return }
        let tid = ObjectIdentifier(targetTransport)
        guard agentAccess.admitShare(transportID: tid) == nil else { return }
        let shown = physicalDisplay, main = CGMainDisplayID(), own = virtualDisplay?.displayID
        let hdrDisplays = hdrStillDisplayIDs()
        var names: [CGDirectDisplayID: String] = [:]
        for screen in NSScreen.screens {
            if let n = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber {
                names[CGDirectDisplayID(n.uint32Value)] = screen.localizedName
            }
        }
        Task { [weak self, weak targetTransport] in
            guard let self, let targetTransport else { return }
            guard let displays = try? await ShareableDisplays.fetch()
            else { return }
            var list: [WireDisplay] = []
            for d in displays.prefix(16) where d.displayID != own {
                guard !self.environment.isScreenLocked(),
                      !self.environment.isSessionOffScreen(),
                      self.captureScope.singleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { return }
                let id = d.displayID
                let b = CGDisplayBounds(id)
                let thumb = await Self.displayThumbnail(d, preferHDR: hdrDisplays.contains(id))
                list.append(WireDisplay(displayID: id, name: names[id] ?? "Display \(id)",
                                        x: Int32(b.minX), y: Int32(b.minY),
                                        width: UInt16(clamping: Int(b.width)), height: UInt16(clamping: Int(b.height)),
                                        pixelsPerPoint100: UInt16(clamping: Int((Self.pixelsPerPoint(id) * 100).rounded())),
                                        rotation: UInt16(Int(CGDisplayRotation(id)) % 360),
                                        isMain: id == main, isShown: id == shown,
                                        thumbFormat: thumb?.format ?? WindowThumbFormat.none,
                                        thumbWidth: UInt16(clamping: thumb?.width ?? 0),
                                        thumbHeight: UInt16(clamping: thumb?.height ?? 0),
                                        thumb: thumb?.bytes ?? []))
            }
            self.environment.runOnEncodeQueue { [weak self, weak targetTransport, list] in
                guard let self, let targetTransport,
                      self.environment.isLiveEngine(targetTransport),
                      !self.environment.isScreenLocked(),
                      !self.environment.isSessionOffScreen(),
                      self.captureScope.singleWindowID == 0,
                      self.agentAccess.admitShare(transportID: tid) == nil else { return }
                self.environment.sendDisplayListOnEncodeQueue(list, targetTransport)
            }
            self.environment.onStatus("sent the viewer \(list.count) display(s): " + list.map {
                "\($0.displayID) \($0.width)×\($0.height) at \($0.x),\($0.y)\($0.isMain ? " main" : "")\($0.isShown ? " shown" : "")"
            }.joined(separator: "; "))
        }
    }

    /// A small still of a whole display (at most 320 × 200), matching window list thumbnails.
    private static func displayThumbnail(_ display: SCDisplay, preferHDR: Bool) async -> HostImageEncoder.EncodedThumbnail? {
        let (tw, th) = HostImageEncoder.thumbnailSize(sourceWidth: CGFloat(display.width),
                                                      sourceHeight: CGFloat(display.height))
        let filter = SCContentFilter(display: display, excludingWindows: [])
        var useHDR = preferHDR
        let config = SCStreamConfiguration()
        Self.configureScreenshot(config, width: tw, height: th, hdr: useHDR)
        var captured = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        if captured == nil && useHDR {
            useHDR = false
            let sdrConfig = SCStreamConfiguration()
            Self.configureScreenshot(sdrConfig, width: tw, height: th, hdr: false)
            captured = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: sdrConfig)
        }
        guard let cg = captured else { return nil }
        return HostImageEncoder.encodeThumbnail(cg, preferHDR: useHDR)
    }

    // MARK: - Single-window handoff helpers

    /// Main thread: restores full-display capture after single-window mode ends.
    public func restoreAfterSingleWindow(savedDisplayFilter: SCContentFilter?, reason: String) {
        if let vd = virtualDisplay {
            environment.onStatus(reason)
            if let active = environment.activeTransport(), environment.isLiveSession(active) {
                virtualDisplayRequestGen &+= 1
                shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen, for: active)
            } else if let fallback = physicalFilter {
                lastFilter = fallback
            }
            return
        }
        guard let display = savedDisplayFilter else {
            environment.onStatus(reason)
            if environment.isRunning() { environment.retryCaptureNow() }
            return
        }
        lastFilter = display
        let scale = CGFloat(display.pointPixelScale)
        let pw = max(2, Int(display.contentRect.width * scale)) & ~1
        let ph = max(2, Int(display.contentRect.height * scale)) & ~1
        environment.onStatus(reason)
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale,
                       origin: display.contentRect.origin, inSession: true)
    }

    /// Main thread: when a new session reaches `.ready` after a prior session's
    /// shared window closed, restores full-display capture before starting the
    /// engine. Returns `true` if capture is rebuilding and the engine must wait
    /// for its first fresh frame.
    public func prepareFullDisplayOnSessionReady(
        savedDisplayFilter: SCContentFilter,
        for activeTransport: any HostSessionTransport
    ) -> Bool {
        if let vd = virtualDisplay {
            virtualDisplayRequestGen &+= 1
            shareVirtualDisplayWhenReady(vd, attempt: 0, generation: virtualDisplayRequestGen, for: activeTransport)
            return true
        }
        lastFilter = savedDisplayFilter
        guard environment.isRunning() else { return false }
        let scale = CGFloat(savedDisplayFilter.pointPixelScale)
        let pw = max(2, Int(savedDisplayFilter.contentRect.width * scale)) & ~1
        let ph = max(2, Int(savedDisplayFilter.contentRect.height * scale)) & ~1
        let clamped = CaptureGeometry.clamp(pw, ph)
        captureScope.setGeometry(origin: savedDisplayFilter.contentRect.origin,
                                 pixelScale: scale * clamped.factor,
                                 captureWidth: clamped.w,
                                 captureHeight: clamped.h)
        guard environment.restartCaptureStream(savedDisplayFilter, clamped.w, clamped.h) else { return false }
        cancelPendingNativeCaptureRestart()
        needsNativeCaptureOnNextViewer = false
        lastVirtualDisplayTeardownTime = nil
        return true
    }

    /// Main thread: if capture was suspended during virtual-display teardown or idle
    /// post-disconnect restore without stopping capture yet, rebuilds native full-display
    /// capture (honouring any remaining 0.5 s virtual-display teardown settle window)
    /// and returns `true` so the caller waits for the rebuilt stream's first frame.
    public func prepareNativeDisplayOnSessionReadyIfNeeded() -> Bool {
        guard needsNativeCaptureOnNextViewer, environment.isRunning() else { return false }
        scheduleNativeCaptureAfterVirtualTeardown()
        return true
    }

    // MARK: - Post-disconnect restore & native reset

    /// Main thread: cancels any pending post-disconnect restore timer.
    public func cancelPendingRestore() {
        pendingDisplayRestore?.cancel()
        pendingDisplayRestore = nil
    }

    private func cancelPendingNativeCaptureRestart() {
        pendingNativeCaptureRestart?.cancel()
        pendingNativeCaptureRestart = nil
    }

    private func remainingVirtualTeardownSettleSeconds() -> TimeInterval {
        guard let teardownAt = lastVirtualDisplayTeardownTime else { return 0 }
        let elapsed = environment.monotonicSeconds() - teardownAt
        if elapsed >= Self.virtualDisplayTeardownSettleSeconds {
            lastVirtualDisplayTeardownTime = nil
            return 0
        }
        return max(0, Self.virtualDisplayTeardownSettleSeconds - elapsed)
    }

    private func scheduleNativeCaptureAfterVirtualTeardown() {
        cancelPendingNativeCaptureRestart()
        let remaining = remainingVirtualTeardownSettleSeconds()
        guard remaining > 0 else {
            restartCaptureAtNativeSize()
            return
        }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.pendingNativeCaptureRestart = nil
            guard self.needsNativeCaptureOnNextViewer, self.environment.isCaptureWanted() else { return }
            self.restartCaptureAtNativeSize()
        }
        pendingNativeCaptureRestart = work
        environment.scheduleMainAfter(remaining, work)
    }

    /// Main thread: puts the display (or shared window) back the way it was —
    /// immediately on intentional disconnect (`clean`) or closed shared window,
    /// else after a 5 s reconnect grace.
    public func scheduleRestore(
        clean: Bool,
        windowState: WindowRestoreState,
        onPerformWindowRestore: @escaping () -> SCContentFilter?
    ) {
        guard environment.hasNoActiveViewer() else { return }
        let closedWindow = windowState.isClosedWindowPendingRestore
        let grace = Self.displayRestoreGraceSeconds(clean: clean, closedSharedWindow: closedWindow)
        if windowState.needsWindowRestore {
            cancelPendingRestore()
            let performRestore = { [weak self] in
                guard let self, self.environment.hasNoActiveViewer() else { return }
                self.pendingDisplayRestore = nil
                let savedDisplay = onPerformWindowRestore()
                if let display = savedDisplay {
                    if self.virtualDisplay == nil {
                        self.lastFilter = display
                    }
                    if self.captureModified {
                        self.restoreToNative(status: "viewer gone — display/capture restored to native")
                        return
                    }
                    guard self.environment.isCaptureWanted() else {
                        self.environment.suspendCaptureStream()
                        self.needsNativeCaptureOnNextViewer = true
                        self.environment.setCaptureColorMode(.sRGB8)
                        return
                    }
                    let scale = CGFloat(display.pointPixelScale)
                    let pw = max(2, Int(display.contentRect.width * scale)) & ~1
                    let ph = max(2, Int(display.contentRect.height * scale)) & ~1
                    self.restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale,
                                        origin: display.contentRect.origin)
                } else if self.captureModified {
                    self.restoreToNative(status: "viewer gone — display/capture restored to native")
                }
            }
            if grace == 0 {
                environment.onStatus(closedWindow ? "closed shared window — restoring full display"
                                                  : "viewer gone — restoring window")
                performRestore()
            } else {
                environment.onStatus("viewer gone — restoring window in \(grace)s")
                let work = DispatchWorkItem(block: performRestore)
                pendingDisplayRestore = work
                environment.scheduleMainAfter(Double(grace), work)
            }
            return
        }
        guard captureModified else {
            if needsNativeCaptureOnNextViewer, pendingNativeCaptureRestart == nil, environment.isCaptureWanted() {
                scheduleNativeCaptureAfterVirtualTeardown()
            }
            return
        }
        cancelPendingRestore()
        if grace == 0 {
            restoreToNative(status: "viewer gone — display/capture restored to native")
            return
        }
        environment.onStatus("viewer gone — restoring in \(grace)s")
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.environment.hasNoActiveViewer() else { return }
            self.restoreToNative(status: "display/capture restored to native")
        }
        pendingDisplayRestore = work
        environment.scheduleMainAfter(Double(grace), work)
    }

    /// Main thread. Undoes a display switch / capture downscale and rebuilds
    /// capture at the native display size when capture is still wanted (or
    /// suspends it cleanly until idle stop / next viewer).
    public func restoreToNative(status: String) {
        cancelPendingRestore()
        cancelPendingNativeCaptureRestart()
        guard environment.isRunning(), captureModified, environment.hasNoActiveViewer() else { return }
        let hadVirtual = virtualDisplay != nil
        restoreDisplayMode()
        geometrySettled = false
        captureModified = false
        lastScaleRequest = nil
        autoScaledDown = false
        autoScaleFull = nil
        environment.runOnEncodeQueue { [environment] in
            environment.setAutoScaleRecoveryOnEncodeQueue(nil)
        }
        environment.onStatus(status)
        guard environment.isCaptureWanted() else {
            if !hadVirtual {
                environment.suspendCaptureStream()
                needsNativeCaptureOnNextViewer = true
            }
            environment.setCaptureColorMode(.sRGB8)
            return
        }
        if hadVirtual {
            scheduleNativeCaptureAfterVirtualTeardown()
        } else {
            restartCaptureAtNativeSize()
        }
    }

    /// Main thread. Rebuilds capture at the shared display's current mode.
    private func restartCaptureAtNativeSize() {
        cancelPendingNativeCaptureRestart()
        needsNativeCaptureOnNextViewer = false
        lastVirtualDisplayTeardownTime = nil
        guard environment.isRunning() else { return }
        let display = physicalDisplay
        let bounds = CGDisplayBounds(display)
        if let mode = CGDisplayCopyDisplayMode(display), bounds.width > 0 {
            if restartCapture(pixelWidth: mode.pixelWidth,
                              pixelHeight: mode.pixelHeight,
                              pointScale: CGFloat(mode.pixelWidth) / bounds.width,
                              origin: bounds.origin) {
                return
            }
        }
        if let filter = lastFilter {
            let scale = CGFloat(max(1, filter.pointPixelScale))
            let pw = max(2, Int(filter.contentRect.width * scale)) & ~1
            let ph = max(2, Int(filter.contentRect.height * scale)) & ~1
            if pw > 0, ph > 0,
               restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: scale,
                              origin: filter.contentRect.origin) {
                return
            }
        }
        environment.retryCaptureNow()
    }

    // MARK: - Virtual display (`GeometryMode.virtualDisplay`)

    /// Main thread. geoMode 4: share a display made at the viewer's size.
    private func applyVirtualDisplay(
        widthPoints: Int,
        heightPoints: Int,
        scale: Int,
        highRefresh: Bool,
        for targetTransport: any HostSessionTransport
    ) {
        guard environment.isLiveSession(targetTransport) else { return }
        if captureScope.singleWindowID != 0 {
            geometrySettled = true
            reofferGeometryFinal(for: targetTransport)
            return
        }
        guard agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
            applyResize(mode: Int(GeometryMode.native), widthPoints: widthPoints, heightPoints: heightPoints,
                        scale: scale, for: targetTransport)
            return
        }
        let (w, h, s) = Self.virtualDisplaySize(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale)
        let scope = captureScope.snapshot()
        if let vd = virtualDisplay, vd.widthPoints == w, vd.heightPoints == h, vd.scale == s,
           (vd.refreshRate == 120) == highRefresh, vd.isMirrored, vd.isInMode, scope.captureWidth == w * s, scope.captureHeight == h * s {
            captureModified = true
            environment.onStatus("resize: virtual display already \(w)×\(h) — re-offering final")
            reofferGeometryFinal(for: targetTransport)
            return
        }
        if let vd = virtualDisplay, vd.scale == s, vd.resize(widthPoints: w, heightPoints: h, highRefresh: highRefresh) {
            captureModified = true
            appliedDisplaySize = (w, h)
            vd.mirror(false)
            environment.onStatus("virtual display → \(w)×\(h)")
            environment.prewarmVideoEncoders(w * s, h * s)
            virtualDisplayRequestGen &+= 1
            shareVirtualDisplayWhenReady(vd, attempt: 0, startedAt: environment.monotonicSeconds(),
                                         fellBackTo60Hz: false, generation: virtualDisplayRequestGen,
                                         for: targetTransport)
            return
        }
        let hadVirtual = virtualDisplay != nil
        restoreDisplayMode()
        if hadVirtual {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.environment.isLiveSession(targetTransport) else { return }
                self.applyVirtualDisplay(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale,
                                         highRefresh: highRefresh, for: targetTransport)
            }
            return
        }
        guard let vd = VirtualDisplay.make(widthPoints: w, heightPoints: h, scale: s, highRefresh: highRefresh) else {
            environment.onStatus("virtual display unavailable — using Client Resolution")
            applyResize(mode: Int(GeometryMode.clientResolution), widthPoints: widthPoints,
                        heightPoints: heightPoints, scale: scale, for: targetTransport)
            return
        }
        if physicalFilter == nil { physicalFilter = lastFilter }
        virtualDisplay = vd
        captureModified = true
        appliedDisplaySize = (w, h)
        appliedDisplayMode = nil
        environment.onStatus("virtual display \(w)×\(h) @\(s)x created (id \(vd.displayID))")
        environment.prewarmVideoEncoders(w * s, h * s)
        virtualDisplayRequestGen &+= 1
        shareVirtualDisplayWhenReady(vd, attempt: 0, startedAt: environment.monotonicSeconds(),
                                     fellBackTo60Hz: false, generation: virtualDisplayRequestGen,
                                     for: targetTransport)
    }

    private static func virtualDisplayRetryDelay(attempt: Int) -> TimeInterval {
        switch attempt {
        case ..<2: 0.016
        case 2: 0.032
        case 3: 0.064
        default: 0.100
        }
    }

    private func clearPendingVirtualDisplayWake(forGeneration generation: UInt64) {
        if pendingVirtualDisplayWake?.generation == generation {
            pendingVirtualDisplayWake = nil
        }
    }

    @discardableResult
    package func armVirtualDisplayRetry(
        generation: UInt64,
        delay: TimeInterval,
        action: @escaping () -> Void
    ) -> DispatchWorkItem {
        var fired = false
        let advance: () -> Void = { [weak self] in
            guard !fired else { return }
            fired = true
            self?.clearPendingVirtualDisplayWake(forGeneration: generation)
            action()
        }
        let work = DispatchWorkItem(block: advance)
        pendingVirtualDisplayWake = VirtualDisplayWakeSlot(
            generation: generation,
            fire: {
                work.cancel()
                advance()
            }
        )
        environment.scheduleMainAfter(delay, work)
        return work
    }

    @discardableResult
    package func triggerVirtualDisplayWakeIfMatching(
        display: CGDirectDisplayID,
        flags: CGDisplayChangeSummaryFlags,
        virtualDisplayID: CGDirectDisplayID? = nil,
        expectedGeneration: UInt64? = nil
    ) -> Bool {
        let activeVDID = virtualDisplayID ?? virtualDisplay?.displayID
        let activeGen = expectedGeneration ?? virtualDisplayRequestGen
        guard let activeVDID,
              display == activeVDID || flags.contains(.addFlag) || flags.contains(.setModeFlag),
              let wake = pendingVirtualDisplayWake,
              wake.generation == activeGen else {
            return false
        }
        pendingVirtualDisplayWake = nil
        DispatchQueue.main.async { wake.fire() }
        return true
    }

    /// Main thread: once the virtual display is online, mirror the physical displays
    /// to it and move capture onto it.
    private func shareVirtualDisplayWhenReady(
        _ vd: VirtualDisplay,
        attempt: Int,
        startedAt: TimeInterval? = nil,
        fellBackTo60Hz: Bool = false,
        generation: UInt64,
        for targetTransport: any HostSessionTransport
    ) {
        let resolvedStart = startedAt ?? environment.monotonicSeconds()
        guard environment.isRunning(),
              captureScope.singleWindowID == 0,
              virtualDisplay === vd,
              virtualDisplayRequestGen == generation else {
            clearPendingVirtualDisplayWake(forGeneration: generation)
            return
        }
        guard environment.isLiveSession(targetTransport) else {
            clearPendingVirtualDisplayWake(forGeneration: generation)
            return
        }
        guard agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
            clearPendingVirtualDisplayWake(forGeneration: generation)
            applyResize(mode: Int(GeometryMode.native), widthPoints: vd.widthPoints,
                        heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
            return
        }
        let elapsed = max(0, environment.monotonicSeconds() - resolvedStart)
        var didFallbackTo60 = fellBackTo60Hz
        let scheduleNext = { [weak self, weak targetTransport] (nextFallback: Bool) in
            guard let self, let targetTransport else { return }
            let delay = Self.virtualDisplayRetryDelay(attempt: attempt)
            _ = self.armVirtualDisplayRetry(generation: generation, delay: delay) { [weak self, weak targetTransport] in
                guard let self, let targetTransport else { return }
                self.shareVirtualDisplayWhenReady(vd, attempt: attempt + 1, startedAt: resolvedStart,
                                                  fellBackTo60Hz: nextFallback, generation: generation,
                                                  for: targetTransport)
            }
        }
        guard elapsed < 3.0 && attempt < 120 else {
            clearPendingVirtualDisplayWake(forGeneration: generation)
            environment.onStatus("virtual display never came up — using Client Resolution")
            tearDownVirtualDisplay()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self, weak targetTransport] in
                guard let self, let targetTransport, self.environment.isLiveSession(targetTransport) else { return }
                self.applyResize(mode: Int(GeometryMode.clientResolution), widthPoints: vd.widthPoints,
                                 heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
            }
            return
        }
        // Settings can be accepted without the mode ever coming online.
        // Leave half of the 3.0 s bring-up deadline (1.5 s) for the 60 Hz mode.
        if !didFallbackTo60, elapsed >= 1.5, vd.refreshRate == 120, (!vd.isOnline || !vd.isInMode),
           vd.resize(widthPoints: vd.widthPoints, heightPoints: vd.heightPoints, highRefresh: false) {
            didFallbackTo60 = true
            environment.onStatus("virtual display 120 Hz unavailable — falling back to 60 Hz")
            scheduleNext(true)
            return
        }
        guard vd.isOnline, vd.selectMode() else { scheduleNext(didFallbackTo60); return }
        clearPendingVirtualDisplayWake(forGeneration: generation)
        if !vd.isMirrored { vd.mirror(true) }
        guard virtualDisplayLookupInFlightGen != generation else { return }
        virtualDisplayLookupInFlightGen = generation
        Task { @MainActor [weak self, weak targetTransport] in
            let displays = try? await ShareableDisplays.fetch(requiring: vd.displayID)
            guard let self else { return }
            if self.virtualDisplayLookupInFlightGen == generation {
                self.virtualDisplayLookupInFlightGen = 0
            }
            guard self.environment.isRunning(), self.captureScope.singleWindowID == 0,
                  self.virtualDisplay === vd, self.virtualDisplayRequestGen == generation else { return }
            guard let targetTransport, self.environment.isLiveSession(targetTransport) else { return }
            guard self.agentAccess.admitShare(transportID: ObjectIdentifier(targetTransport)) == nil else {
                self.applyResize(mode: Int(GeometryMode.native), widthPoints: vd.widthPoints,
                                 heightPoints: vd.heightPoints, scale: vd.scale, for: targetTransport)
                return
            }
            guard let display = displays?.first(where: { $0.displayID == vd.displayID }) else {
                scheduleNext(didFallbackTo60)
                return
            }
            self.lastFilter = SCContentFilter(display: display, excludingWindows: [])
            if !self.captureScope.setVirtualDisplayID(vd.displayID) {
                self.captureScope.bumpGeneration()
            }
            self.environment.onScopeChanged()
            let bounds = CGDisplayBounds(vd.displayID)
            self.environment.onStatus("virtual display \(vd.widthPoints)×\(vd.heightPoints) at \(vd.refreshRate) Hz online"
                                      + (vd.isMirrored ? ", desktop mirrored to it" : " (mirroring refused)")
                                      + " — sharing it")
            self.restartCapture(pixelWidth: vd.widthPoints * vd.scale, pixelHeight: vd.heightPoints * vd.scale,
                                pointScale: CGFloat(vd.scale), origin: bounds.origin, inSession: true)
        }
    }

    /// Main thread. Unmirrors, drops the virtual display, suspends any stream or
    /// in-flight restart targeting it, and points capture back at the physical
    /// display filter (caller rebuilds capture after WindowServer settles).
    public func tearDownVirtualDisplay() {
        virtualDisplayRequestGen &+= 1
        pendingVirtualDisplayWake = nil
        virtualDisplayLookupInFlightGen = 0
        if captureScope.setVirtualDisplayID(0) { environment.onScopeChanged() }
        guard let vd = virtualDisplay else { return }
        cancelPendingNativeCaptureRestart()
        environment.suspendCaptureStream()
        needsNativeCaptureOnNextViewer = true
        vd.mirror(false)
        virtualDisplay = nil
        lastVirtualDisplayTeardownTime = environment.monotonicSeconds()
        if captureScope.singleWindowID == 0 {
            captureScope.setCaptureSize(width: 0, height: 0)
            if let physicalFilter { lastFilter = physicalFilter }
        }
        physicalFilter = nil
        appliedDisplaySize = nil
        environment.onStatus("virtual display removed")
    }

    /// Package test hook: simulates the post-removal state of a virtual-display
    /// teardown without invoking `CGVirtualDisplay` on headless test runners.
    package func recordVirtualDisplayTeardownForTesting() {
        cancelPendingNativeCaptureRestart()
        environment.suspendCaptureStream()
        needsNativeCaptureOnNextViewer = true
        lastVirtualDisplayTeardownTime = environment.monotonicSeconds()
        if captureScope.singleWindowID == 0 {
            captureScope.setCaptureSize(width: 0, height: 0)
        }
    }

    /// Main thread. Tears down any virtual display and restores any switched physical mode.
    public func restoreDisplayMode() {
        tearDownVirtualDisplay()
        appliedDisplaySize = nil
        appliedDisplayMode = nil
        if let original = originalDisplayMode {
            Self.setDisplayMode(original, on: physicalDisplay)
            originalDisplayMode = nil
        }
    }

    // MARK: - Auto-scale (§4.9)

    /// Main thread. Halves capture resolution under sustained severe link pressure.
    public func handleScalePressureConstrained(why: String) {
        guard environment.isRunning(), captureScope.singleWindowID == 0 else { return }
        guard !autoScaledDown else { return }
        let scope = captureScope.snapshot()
        guard scope.captureWidth >= 1920 else { return }
        autoScaledDown = true
        captureModified = true
        autoScaleRecoverHoldS = Self.nextAutoScaleRecoverHoldSeconds(current: autoScaleRecoverHoldS,
                                                                     didRecoverBefore: autoScaleRecovered)
        autoScaleFull = (scope.captureWidth, scope.captureHeight, scope.pixelScale)
        let recovery = (pixels: scope.captureWidth * scope.captureHeight, holdUS: autoScaleRecoverHoldS * 1_000_000)
        environment.runOnEncodeQueue { [environment] in
            environment.setAutoScaleRecoveryOnEncodeQueue(recovery)
        }
        let (pw, ph, halfScale) = Self.halvedSize(width: scope.captureWidth, height: scope.captureHeight,
                                                  pointScale: scope.pixelScale)
        environment.onStatus("link constrained (\(why)) — auto-scaling capture to \(pw)×\(ph) (back up unless the link "
                             + "shows it's thin, after \(autoScaleRecoverHoldS) s at least)")
        restartCapture(pixelWidth: pw, pixelHeight: ph, pointScale: halfScale,
                       origin: scope.contentOrigin, inSession: true, atRung: true)
    }

    /// Main thread. Restores the full capture size once the link shows room (`ScaleRecovery`).
    public func handleScaleRecovery(why: String) {
        guard environment.isRunning(), autoScaledDown, captureScope.singleWindowID == 0,
              let full = autoScaleFull else { return }
        autoScaledDown = false
        autoScaleFull = nil
        autoScaleRecovered = true
        environment.runOnEncodeQueue { [environment] in
            environment.setAutoScaleRecoveryOnEncodeQueue(nil)
        }
        let origin = captureScope.snapshot().contentOrigin
        environment.onStatus("no sign of a thin link (\(why)) — capture back to \(full.width)×\(full.height)")
        restartCapture(pixelWidth: full.width, pixelHeight: full.height, pointScale: full.pointScale,
                       origin: origin, inSession: true)
    }

    // MARK: - Session & capture teardown

    /// Main thread. Clears per-session display-choice flags and pending switch state.
    public func endSession() {
        geometrySettled = false
        viewerWantsDisplayList = false
        requestedColorMode = .sRGB8
        displaySwitchInProgress = false
        virtualDisplayRequestGen &+= 1
        environment.runOnEncodeQueue { [weak self] in
            self?.pendingDisplaySelected = nil
            self?.pendingDisplayListAfterSwitch = false
        }
    }

    /// Main thread. Resets all capture/geometry/virtual-display/auto-scale state when
    /// capture stops (`stop()` or `stopCaptureIfIdle()`). Call after any single-window
    /// frame restore has completed.
    public func resetCaptureState() {
        cancelPendingRestore()
        geometrySettled = false
        captureModified = false
        lastScaleRequest = nil
        autoScaledDown = false
        autoScaleFull = nil
        autoScaleRecoverHoldS = 60
        autoScaleRecovered = false
        environment.runOnEncodeQueue { [environment] in
            environment.setAutoScaleRecoveryOnEncodeQueue(nil)
        }
        restoreDisplayMode()
        cancelPendingNativeCaptureRestart()
        needsNativeCaptureOnNextViewer = false
        lastVirtualDisplayTeardownTime = nil
        lastFilter = nil
        setSharedDisplayID(0)
    }
}
